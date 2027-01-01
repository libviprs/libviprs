//! PVec's component streams: layer, line style and provenance (issue #1093, N6.6).
//!
//! Visual semantics and the source-entity audit trail stay out of the geometry. Each stream is
//! optional and independently omittable, and none is read by anything that only wants curves, so
//! a run with every stream off writes the same geometry blocks as a run with every stream on.
//!
//! # Ids
//!
//! A stream refers to an entity by PVec's file-local id, which is the position of the entity in the
//! artifact. [`build_streams`] takes the artifact's `source_ids` (element `i` is the libviprs id of
//! PVec entity `i`) and maps through it, so a row for an entity that carried no geometry and was
//! not written is dropped rather than pointing at a stranger.
//!
//! # Provenance
//!
//! One row per *source entity*, not per emitted curve. An entity reached through INSERTs belongs to
//! the outermost INSERT (the first step of its block path, which is the N4.4 lineage), so every
//! curve one INSERT instance flattens into shares one row, written against the first of them. An
//! entity on the layout itself is its own source entity. The row holds the source handle, since the
//! stream carries nothing else; the block path, layer and warnings are in the conversion report.

use std::collections::BTreeMap;

use pvec_capabilities::Registry;
#[cfg(feature = "pvec-convert")]
use pvec_components::{
    FontClass, FontFace, FontRun, HatchRecord, MAX_FONT_FACES, MAX_FONT_NAME, TextFontStream,
    TextRecord, TextStream, Tiling, TilingPrimitive,
};
use pvec_facade::EntityId as PvecEntityId;
// Also reached by `pdf_to_pvec` and `pdf_clip_stream`, which write streams of their own (#1578).
pub(super) use pvec_facade::components::{
    ClipRecord, ClipRun, ClipStream, Fill, FillAssignment, FillPaintStream, FillRule, FillSource,
    HatchStream, ItemKind, LAYER_FROZEN, LAYER_LOCKED, LAYER_OFF, LayerStream, LineStyleDef,
    LineStyleStream, PaintOrderStream, PaintRun, ProvenanceRecord, ProvenanceStream, Stream,
    StrokePaintStream, StrokeWidth,
};
use thiserror::Error;

use super::ordering::EntityId;
use super::provider::{LayerState, ProvenanceStub};
use super::style::{LineStyleComponent, StrokeWidth as StyleWidth};
use crate::cad::ItemHandle;

/// Which streams a run writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamSelection {
    /// The layer stream.
    pub layer: bool,
    /// The line style stream.
    pub line_style: bool,
    /// The provenance stream.
    pub provenance: bool,
    /// The stroke paint stream: one colour word per stroke whose colour the drawing settles (#1638).
    pub stroke_paint: bool,
}

impl StreamSelection {
    /// Every stream.
    pub const ALL: Self = Self {
        layer: true,
        line_style: true,
        provenance: true,
        stroke_paint: true,
    };
    /// No stream: a geometry-only artifact.
    pub const NONE: Self = Self {
        layer: false,
        line_style: false,
        provenance: false,
        stroke_paint: false,
    };
}

/// What the streams need to know about one source entity.
#[derive(Debug, Clone, Copy)]
pub struct ComponentSource<'a> {
    /// The entity's libviprs id.
    pub id: EntityId,
    /// Where it came from, which also names its layer.
    pub stub: &'a ProvenanceStub,
    /// Its line style, when the run computed one.
    pub style: Option<&'a LineStyleComponent>,
    /// The viewport a model-space entity was drawn through on a sheet (#1563): its provenance row
    /// is then kind 2, the source handle followed by this one.
    pub viewport: Option<ItemHandle>,
    /// The stroke's colour word, `0xRRGGBBAA`, when the drawing settles it (#1638).
    pub paint: Option<u32>,
}

/// A row or table entry left out of a stream because PVec cannot hold it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DroppedRow {
    /// The entity the row was for.
    pub entity: EntityId,
    /// The stream it would have gone in: `layer`, `line-style` or `provenance`.
    pub stream: &'static str,
    /// Why it was left out: `name-too-long`, `too-many-dashes`, `table-full` or `stream-full`.
    pub reason: &'static str,
}

/// The streams a run writes and the rows that did not fit in them.
#[derive(Debug)]
pub struct BuiltStreams {
    /// The streams, in the order layer, line style, provenance.
    pub streams: Vec<Stream>,
    /// The name of each stream in `streams` (`layer`, `line-style`, `provenance`), for the conversion report.
    pub names: Vec<&'static str>,
    /// Every row left out, for the conversion report.
    pub dropped: Vec<DroppedRow>,
}

/// Why the streams could not be built.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum ComponentsError {
    /// PVec refused a payload; the rule it names is the message.
    #[error("PVec refused a component stream: {0}")]
    Refused(String),
}

/// A line style as bit patterns, the key the style table is deduplicated on: its dash lengths, its width
/// (`None`, or a flag for thinnest against explicit and the width's bits), its phase, its visibility and its name.
type StyleKey = (Vec<u64>, Option<(bool, u64)>, u64, bool, String);

/// The streams `select` asks for, built from `rows` and mapped onto the artifact written with
/// `source_ids`. A stream with no row is not emitted.
///
/// A row PVec cannot hold (a layer name past 255 bytes, a dash array past 16 entries, a table past
/// 65536 entries, a stream past 2^20 rows) is left out and listed in [`BuiltStreams::dropped`], so
/// one bad entity costs its own row and not every stream.
///
/// # Errors
///
/// [`ComponentsError::Refused`] when PVec's encoder refuses a payload for a reason not covered
/// above.
pub fn build_streams(
    select: StreamSelection,
    source_ids: &[EntityId],
    layers: &[LayerState],
    rows: &[ComponentSource<'_>],
) -> Result<BuiltStreams, ComponentsError> {
    // PVec's bounds on a component payload, repeated because the facade does not export them.
    // `tests/pvec_1093_degrade.rs` holds each one against the encoder, one past it and at it.
    const MAX_NAME: usize = 255;
    const MAX_DASHES: usize = 16;
    const MAX_TABLE: usize = 65_536;
    const MAX_RECORDS: usize = 1 << 20;
    let mut dropped = Vec::new();
    if select == StreamSelection::NONE {
        return Ok(BuiltStreams {
            streams: Vec::new(),
            names: Vec::new(),
            dropped,
        });
    }
    let registry = Registry::v1();
    // The artifact's id for each libviprs id that was written.
    let pvec_ids: BTreeMap<EntityId, PvecEntityId> = source_ids
        .iter()
        .enumerate()
        .filter_map(|(n, id)| Some((*id, PvecEntityId::new(u32::try_from(n).ok()?).ok()?)))
        .collect();
    let written: Vec<(PvecEntityId, &ComponentSource<'_>)> = rows
        .iter()
        .filter_map(|r| Some((*pvec_ids.get(&r.id)?, r)))
        .collect();
    let mut out = Vec::new();
    let mut stream_names = Vec::new();
    let mut skip = |r: &ComponentSource<'_>, stream, reason| {
        dropped.push(DroppedRow {
            entity: r.id,
            stream,
            reason,
        });
    };
    if select.layer && !written.is_empty() {
        let mut names: Vec<String> = Vec::new();
        let mut index: BTreeMap<&str, u32> = BTreeMap::new();
        let mut assignments = Vec::with_capacity(written.len());
        for (id, r) in &written {
            let name = r.stub.layer.as_str();
            if name.len() > MAX_NAME {
                skip(r, "layer", "name-too-long");
                continue;
            }
            if assignments.len() >= MAX_RECORDS {
                skip(r, "layer", "stream-full");
                continue;
            }
            let n = match index.get(name) {
                Some(n) => *n,
                None => {
                    if names.len() >= MAX_TABLE {
                        skip(r, "layer", "table-full");
                        continue;
                    }
                    let n = u32::try_from(names.len()).unwrap_or(u32::MAX);
                    names.push(name.to_owned());
                    index.insert(name, n);
                    n
                }
            };
            assignments.push((*id, n));
        }
        let flags = names
            .iter()
            .map(|n| {
                layers.iter().find(|l| &l.name == n).map_or(0, |l| {
                    (if l.off { LAYER_OFF } else { 0 })
                        | (if l.frozen { LAYER_FROZEN } else { 0 })
                        | (if l.locked { LAYER_LOCKED } else { 0 })
                })
            })
            .collect();
        let stream = LayerStream {
            names,
            flags,
            assignments,
        };
        if !stream.assignments.is_empty() {
            stream_names.push("layer");
            out.push(
                stream
                    .into_stream(&registry)
                    .map_err(|e| ComponentsError::Refused(e.to_string()))?,
            );
        }
    }
    if select.line_style {
        let mut styles: Vec<LineStyleDef> = Vec::new();
        // The table index of each style seen, keyed on the bit patterns of its numbers.
        let mut seen_styles: BTreeMap<StyleKey, usize> = BTreeMap::new();
        let mut assignments = Vec::new();
        for (id, r) in &written {
            let Some(c) = r.style else { continue };
            let def = LineStyleDef {
                name: c.name.clone(),
                dashes: c
                    .dash
                    .as_ref()
                    .map_or_else(Vec::new, |d| d.array().to_vec()),
                width: c.width.map(|w| match w {
                    StyleWidth::Thinnest => StrokeWidth::Thinnest,
                    StyleWidth::Width(v) => StrokeWidth::Width(v),
                }),
                phase: c.dash.as_ref().map_or(0.0, |d| d.phase()),
                visible: c.visible,
            };
            if def.name.len() > MAX_NAME {
                skip(r, "line-style", "name-too-long");
                continue;
            }
            if def.dashes.len() > MAX_DASHES {
                skip(r, "line-style", "too-many-dashes");
                continue;
            }
            if assignments.len() >= MAX_RECORDS {
                skip(r, "line-style", "stream-full");
                continue;
            }
            let key = (
                def.dashes.iter().map(|d| d.to_bits()).collect(),
                match &def.width {
                    None => None,
                    Some(StrokeWidth::Thinnest) => Some((false, 0)),
                    Some(StrokeWidth::Width(v)) => Some((true, v.to_bits())),
                },
                def.phase.to_bits(),
                def.visible,
                def.name.clone(),
            );
            let n = match seen_styles.get(&key) {
                Some(n) => *n,
                None => {
                    if styles.len() >= MAX_TABLE {
                        skip(r, "line-style", "table-full");
                        continue;
                    }
                    styles.push(def);
                    seen_styles.insert(key, styles.len() - 1);
                    styles.len() - 1
                }
            };
            assignments.push((*id, u32::try_from(n).unwrap_or(u32::MAX)));
        }
        if !assignments.is_empty() {
            let stream = LineStyleStream {
                styles,
                assignments,
            };
            stream_names.push("line-style");
            out.push(
                stream
                    .into_stream(&registry)
                    .map_err(|e| ComponentsError::Refused(e.to_string()))?,
            );
        }
    }
    if select.provenance {
        // One row per written entity, so a pick on any member of a block reference finds its handle
        // (#1606). A block member carries the outermost INSERT's handle, an entity outside a block its
        // own. A model entity seen through a viewport carries the viewport's too (#1563).
        let mut records = Vec::new();
        for (id, r) in &written {
            let handle = match r.stub.block_path.steps().first() {
                Some(step) => Some(step.insert_handle.get()),
                None => r.stub.handle.map(ItemHandle::get),
            };
            let viewport = r.viewport.map(ItemHandle::get);
            if records.len() >= MAX_RECORDS {
                skip(r, "provenance", "stream-full");
                continue;
            }
            // 1 is a DWG source entity; 2 is one seen through a viewport, its 8 byte handle
            // followed by the viewport's, with a source that has no handle written as the null
            // handle 0 so the layout stays 16 bytes.
            let (source_kind, bytes) = match viewport {
                Some(v) => {
                    let mut b = handle.unwrap_or(0).to_be_bytes().to_vec();
                    b.extend_from_slice(&v.to_be_bytes());
                    (2, b)
                }
                None => (
                    1,
                    handle.map_or_else(Vec::new, |h| h.to_be_bytes().to_vec()),
                ),
            };
            records.push(ProvenanceRecord {
                entity: *id,
                source_kind,
                handle: bytes,
            });
        }
        if !records.is_empty() {
            let stream = ProvenanceStream { records };
            stream_names.push("provenance");
            out.push(
                stream
                    .into_stream(&registry)
                    .map_err(|e| ComponentsError::Refused(e.to_string()))?,
            );
        }
    }
    if select.stroke_paint {
        // One table entry per distinct word, in the order the strokes were first seen (#1638).
        let mut colours: Vec<u32> = Vec::new();
        let mut seen_colours: BTreeMap<u32, u32> = BTreeMap::new();
        let mut assignments = Vec::new();
        for (id, r) in &written {
            let Some(word) = r.paint else { continue };
            if assignments.len() >= MAX_RECORDS {
                skip(r, "stroke-paint", "stream-full");
                continue;
            }
            let n = match seen_colours.get(&word) {
                Some(n) => *n,
                None => {
                    if colours.len() >= MAX_TABLE {
                        skip(r, "stroke-paint", "table-full");
                        continue;
                    }
                    let n = u32::try_from(colours.len()).unwrap_or(u32::MAX);
                    colours.push(word);
                    seen_colours.insert(word, n);
                    n
                }
            };
            assignments.push((*id, n));
        }
        if !assignments.is_empty() {
            let stream = StrokePaintStream {
                colours,
                assignments,
            };
            stream_names.push("stroke-paint");
            out.push(
                stream
                    .into_stream(&registry)
                    .map_err(|e| ComponentsError::Refused(e.to_string()))?,
            );
        }
    }
    Ok(BuiltStreams {
        streams: out,
        names: stream_names,
        dropped,
    })
}

#[cfg(feature = "pvec-convert")]
/// A text for the text stream: where it sits in the drawing, how big and which way, and what it says.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct TextBody {
    pub x: f64,
    pub y: f64,
    pub height: f64,
    pub rotation: f64,
    pub text: String,
    pub style: Option<super::provider::TextStyleRef>,
    /// Where the layout anchored the run (0 left, a half centre, 1 right) and the width it gave it, in
    /// the sheet's unit.
    pub anchor: f64,
    pub width: f64,
    /// The width factor and the oblique angle (radians) the text was laid out with, which an SHX run
    /// takes too (#1790).
    pub width_factor: f64,
    pub oblique: f64,
}

#[cfg(feature = "pvec-convert")]
/// The style, anchor and width of each text that names a style, keyed by the index of the text's
/// carrier in the artifact (#1744), so a plot can set the text in the font its style names.
pub(crate) fn text_faces(
    texts: &[(EntityId, TextBody)],
    source_ids: &[EntityId],
) -> BTreeMap<u32, crate::pvec_convert::TextFace> {
    let at: BTreeMap<EntityId, u32> = source_ids
        .iter()
        .enumerate()
        .filter_map(|(n, id)| Some((*id, u32::try_from(n).ok()?)))
        .collect();
    texts
        .iter()
        .filter_map(|(id, t)| {
            Some((
                *at.get(id)?,
                crate::pvec_convert::TextFace {
                    style: t.style.clone()?,
                    anchor: t.anchor,
                    width: t.width,
                    width_factor: t.width_factor,
                    oblique: t.oblique,
                },
            ))
        })
        .collect()
}

#[cfg(feature = "pvec-convert")]
/// A fill for the hatch stream: the pattern's name, angle and scale (`None` for a solid fill) and the
/// colour as red, green, blue and alpha.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct FillBody {
    pub pattern: Option<(String, f64, f64)>,
    pub rgba: u32,
    /// For a pattern fill, its line families placed on the sheet.
    pub lines: Vec<PlacedPatternLine>,
    /// A plot takes the colour as it is and strokes no edge: the paper colour a WIPEOUT blanks with
    /// (#1743), which no plot style table maps and a monochrome plot keeps white, and the fills of an
    /// underlay's page in a plot (#1742).
    pub background: bool,
    /// The fill is the background itself (a wipeout, or a mask in the paper colour), so the PVEC marks
    /// it in the `background_fill` stream: a mask in a colour the plot asked for is not (#1743).
    pub paper: bool,
}

#[cfg(feature = "pvec-convert")]
/// The line families of each pattern hatch, keyed by the artifact index of its first boundary entity.
pub type PatternMap = BTreeMap<u32, Vec<PlacedPatternLine>>;

#[cfg(feature = "pvec-convert")]
/// One line family of a hatch pattern, placed in the artifact's space: the lines run along
/// `direction` (a unit vector) through `origin`, the next one `step` from it, and `dashes` are
/// lengths in the artifact's unit, positive for a dash, negative for a gap, zero for a dot (empty
/// is a continuous line). The PVEC hatch stream keeps only a pattern's name, angle and scale, so
/// these come back beside the artifact for a plot to draw. The fields vary together per family.
#[derive(Debug, Clone, PartialEq)]
pub struct PlacedPatternLine {
    /// A point one of the lines passes through.
    pub origin: [f64; 2],
    /// The direction of the lines, a unit vector.
    pub direction: [f64; 2],
    /// From one line to the next.
    pub step: [f64; 2],
    /// Dash lengths.
    pub dashes: Vec<f64>,
}

/// The entity each record of the text stream and of the hatch stream hangs on (a hatch on the first
/// of its boundary), in record order, so the paint order can put a record where its entity is (#1747),
/// and the hatch records that are a wipeout's paper colour (#1743).
#[cfg(feature = "pvec-convert")]
pub(crate) type Anchors = (
    Vec<EntityId>,
    Vec<EntityId>,
    std::collections::BTreeSet<u32>,
);

#[cfg(feature = "pvec-convert")]
pub(crate) fn pattern_tiling(lines: &[PlacedPatternLine]) -> Option<Tiling> {
    const MAX_MULTIPLE: u32 = 64;
    const MAX_PRIMITIVES: usize = 256;
    const MAX_LINES: f64 = 1024.0;
    const TOLERANCE: f64 = 1e-6;
    let first = lines.first()?;
    let (dx, dy) = (first.direction[0], first.direction[1]);
    let dot = |a: [f64; 2], b: [f64; 2]| a[0] * b[0] + a[1] * b[1];
    let local = |v: [f64; 2]| [v[0] * dx + v[1] * dy, -v[0] * dy + v[1] * dx];
    struct Family {
        origin: [f64; 2],
        direction: [f64; 2],
        normal: [f64; 2],
        step: [f64; 2],
        across: f64,
        along: f64,
        period: f64,
        dashes: Vec<f64>,
    }
    let families: Vec<Family> = lines
        .iter()
        .filter_map(|l| {
            let direction = local(l.direction);
            let normal = [-direction[1], direction[0]];
            let step = local(l.step);
            let origin = local([l.origin[0] - first.origin[0], l.origin[1] - first.origin[1]]);
            let period: f64 = l.dashes.iter().map(|d| d.abs()).sum();
            let across = dot(step, normal);
            (across.is_finite()
                && across.abs() > 1e-12
                && period.is_finite()
                && origin.iter().all(|v| v.is_finite()))
            .then(|| Family {
                origin,
                direction,
                normal,
                step,
                across,
                along: dot(step, direction),
                period,
                dashes: l.dashes.clone(),
            })
        })
        .collect();
    if families.is_empty() {
        return None;
    }
    let whole = |x: f64| (x - x.round()).abs() < TOLERANCE;
    let repeats = |v: [f64; 2]| {
        families.iter().all(|f| {
            let k = dot(v, f.normal) / f.across;
            whole(k)
                && (f.period == 0.0
                    || whole((dot(v, f.direction) - k.round() * f.along) / f.period))
        })
    };
    let size = |axis: [f64; 2]| {
        let mut candidates: Vec<f64> = Vec::new();
        for f in &families {
            let across_axis = dot(axis, f.normal).abs();
            let unit = if across_axis > 1e-9 {
                f.across.abs() / across_axis
            } else if f.period > 0.0 {
                f.period
            } else {
                continue;
            };
            candidates.extend((1..=MAX_MULTIPLE).map(|m| unit * f64::from(m)));
            let along_axis = dot(axis, f.direction).abs();
            if f.period > 0.0 && along_axis > 1e-9 {
                candidates.extend((1..=MAX_MULTIPLE).map(|m| f.period / along_axis * f64::from(m)));
            }
        }
        candidates.sort_by(f64::total_cmp);
        if candidates.is_empty() {
            return families
                .iter()
                .map(|f| f.across.abs())
                .min_by(f64::total_cmp);
        }
        candidates
            .into_iter()
            .find(|c| repeats([axis[0] * c, axis[1] * c]))
    };
    let width = size([1.0, 0.0])?;
    let height = size([0.0, 1.0])?;
    let edge = 1e-9 * width.max(height);
    let mut primitives: Vec<TilingPrimitive> = Vec::new();
    for f in &families {
        let spread = [[0.0, 0.0], [width, 0.0], [0.0, height], [width, height]]
            .map(|c| dot([c[0] - f.origin[0], c[1] - f.origin[1]], f.normal) / f.across);
        let low = spread.iter().copied().fold(f64::INFINITY, f64::min);
        let high = spread.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let (k0, k1) = ((low - 1e-9).ceil(), (high + 1e-9).floor());
        if k1 - k0 > MAX_LINES {
            return None;
        }
        let dot_length = f.across.abs() / 100.0;
        let mut k = k0;
        while k <= k1 {
            let p = [f.origin[0] + k * f.step[0], f.origin[1] + k * f.step[1]];
            k += 1.0;
            let (mut t0, mut t1) = (f64::NEG_INFINITY, f64::INFINITY);
            let mut outside = false;
            for (axis, extent) in [(0, width), (1, height)] {
                if f.direction[axis].abs() < 1e-12 {
                    outside |= p[axis] < -edge || p[axis] > extent + edge;
                } else {
                    let (a, b) = (
                        -p[axis] / f.direction[axis],
                        (extent - p[axis]) / f.direction[axis],
                    );
                    t0 = t0.max(a.min(b));
                    t1 = t1.min(a.max(b));
                }
            }
            if outside || t1.partial_cmp(&t0).is_none_or(std::cmp::Ordering::is_lt) {
                continue;
            }
            let at = |t: f64| [p[0] + t * f.direction[0], p[1] + t * f.direction[1]];
            let (e0, e1) = (at(t0), at(t1));
            if (e0[1] - height).abs() < edge && (e1[1] - height).abs() < edge
                || (e0[0] - width).abs() < edge && (e1[0] - width).abs() < edge
            {
                continue;
            }
            let mut piece = |a: f64, b: f64| {
                primitives.push(TilingPrimitive::Polyline {
                    rgba: 0x0000_00ff,
                    width: 0.0,
                    points: vec![at(a), at(b)],
                });
            };
            if f.period == 0.0 {
                if t1 - t0 > edge {
                    piece(t0, t1);
                }
            } else {
                if (t1 - t0) / f.period * f.dashes.len() as f64 > MAX_PRIMITIVES as f64 {
                    return None;
                }
                let mut start = (t0 / f.period).floor() * f.period;
                'cycles: loop {
                    let mut pos = start;
                    for d in &f.dashes {
                        let (a, b) = (pos, pos + d.abs());
                        pos = b;
                        if a >= t1 {
                            break 'cycles;
                        }
                        if *d < 0.0 {
                            continue;
                        }
                        if b > a {
                            let (lo, hi) = (a.max(t0), b.min(t1));
                            if hi - lo > edge {
                                piece(lo, hi);
                            }
                        } else if a >= t0 && a < t1 {
                            piece(a - dot_length / 2.0, a + dot_length / 2.0);
                        }
                    }
                    start = pos;
                }
            }
            if primitives.len() > MAX_PRIMITIVES {
                return None;
            }
        }
    }
    if primitives.is_empty() {
        return None;
    }
    let cells = [
        dot(first.origin, [dx, dy]) / width,
        dot(first.origin, [-dy, dx]) / height,
    ]
    .map(|c| {
        let snapped = ((c - c.floor()) * 1e4).round() / 1e4;
        if snapped >= 1.0 { 0.0 } else { snapped }
    });
    let shift = [
        cells[0] * width * dx - cells[1] * height * dy,
        cells[0] * width * dy + cells[1] * height * dx,
    ];
    Some(Tiling {
        coloured: false,
        x_step: width,
        y_step: height,
        cell: [0.0, 0.0, width, height],
        transform: [dx, -dy, dy, dx, shift[0], shift[1]],
        primitives,
    })
}

#[cfg(feature = "pvec-convert")]
/// The text and hatch streams for the annotations a run mapped, against the artifact written with
/// `source_ids`. A text hangs on its anchor, a hatch lists its boundary entities; one the writer
/// refused is left out of a boundary (and the hatch with it when none is left), and a record PVec
/// cannot hold is dropped on its own and listed, so one bad record costs itself and not the stream.
///
/// # Errors
///
/// [`ComponentsError::Refused`] when PVec's encoder refuses a payload for a reason not covered above.
pub(crate) fn annotation_streams(
    texts: &[(EntityId, TextBody)],
    fills: &[(Vec<EntityId>, FillBody)],
    source_ids: &[EntityId],
) -> Result<(Vec<Stream>, Vec<DroppedRow>, PatternMap, Anchors), ComponentsError> {
    const MAX_NAME: usize = 255;
    const MAX_TEXT: usize = 4_096;
    const MAX_BOUNDARY: usize = 4_096;
    const MAX_TILINGS: usize = 1_024;
    let registry = Registry::v1();
    let pvec_ids: BTreeMap<EntityId, PvecEntityId> = source_ids
        .iter()
        .enumerate()
        .filter_map(|(n, id)| Some((*id, PvecEntityId::new(u32::try_from(n).ok()?).ok()?)))
        .collect();
    let refused = |e: &dyn std::fmt::Display| ComponentsError::Refused(e.to_string());
    let mut out = Vec::new();
    let mut dropped = Vec::new();
    let mut drop_row = |entity: EntityId, stream, reason| {
        dropped.push(DroppedRow {
            entity,
            stream,
            reason,
        });
    };
    let mut anchors: Anchors = (Vec::new(), Vec::new(), std::collections::BTreeSet::new());
    let mut records = Vec::new();
    let mut faces: Vec<FontFace> = Vec::new();
    let mut runs: Vec<FontRun> = Vec::new();
    for (id, t) in texts {
        let Some(&entity) = pvec_ids.get(id) else {
            continue;
        };
        if ![t.x, t.y, t.rotation].iter().all(|v| v.is_finite())
            || !(t.height.is_finite() && t.height > 0.0)
        {
            drop_row(*id, "text", "bad-number");
            continue;
        }
        let mut text = t.text.as_str();
        if text.len() > MAX_TEXT {
            text = &text[..text.floor_char_boundary(MAX_TEXT)];
        }
        let face = t.style.as_ref().and_then(|style| {
            let file = style.font_file.trim();
            let true_type =
                !style.true_type_font.trim().is_empty() || file.to_ascii_lowercase().ends_with(".ttf");
            let unmodified = t.width_factor == 1.0 && t.oblique == 0.0;
            if unmodified && !true_type && style.style_name.eq_ignore_ascii_case("Standard") {
                return None;
            }
            let file = file.rsplit(['\\', '/']).next().unwrap_or_default();
            let named = match style.true_type_font.trim() {
                "" => file.rsplit_once('.').map_or(file, |(stem, _)| stem),
                family => family,
            };
            let bidi = |c: char| matches!(c, '\u{061c}' | '\u{200e}' | '\u{200f}' | '\u{202a}'..='\u{202e}' | '\u{2066}'..='\u{2069}');
            let mut name: String = named
                .chars()
                .filter(|c| !c.is_control() && !bidi(*c) && *c != '\u{fffd}')
                .collect();
            name.truncate(name.floor_char_boundary(MAX_FONT_NAME));
            let percent = (t.width_factor * 100.0).round();
            let face = FontFace {
                class: if true_type || file.is_empty() {
                    FontClass::Unknown
                } else {
                    FontClass::Stroke
                },
                bold: style.bold,
                italic: style.italic || (t.oblique.is_finite() && t.oblique != 0.0),
                narrow: percent > 0.0 && percent <= 90.0,
                weight: 0,
                width: if t.width_factor != 1.0 && (25.0..=400.0).contains(&percent) {
                    percent as u16
                } else {
                    0
                },
                name,
            };
            let states_something = face.class != FontClass::Unknown
                || face.bold
                || face.italic
                || face.narrow
                || face.width != 0
                || !face.name.is_empty();
            states_something.then_some(face)
        });
        let record = u32::try_from(records.len()).unwrap_or(u32::MAX);
        let index = face.and_then(|face| match faces.iter().position(|known| *known == face) {
            Some(index) => Some(u32::try_from(index).unwrap_or(u32::MAX)),
            None if faces.len() < MAX_FONT_FACES => {
                let index = u32::try_from(faces.len()).unwrap_or(u32::MAX);
                faces.push(face);
                Some(index)
            }
            None => None,
        });
        if let Some(index) = index {
            match runs.last_mut() {
                Some(run) if run.face == index && run.first + run.count == record => run.count += 1,
                _ => runs.push(FontRun {
                    first: record,
                    count: 1,
                    face: index,
                }),
            }
        }
        anchors.0.push(*id);
        records.push(TextRecord {
            entity,
            x: t.x,
            y: t.y,
            height: t.height,
            rotation: t.rotation,
            text: text.to_owned(),
        });
    }
    if !records.is_empty() {
        let text_stream = TextStream { records };
        out.push(
            text_stream
                .into_stream(&registry)
                .map_err(|e| refused(&e))?,
        );
        if !runs.is_empty() {
            let fonts = TextFontStream { faces, runs };
            fonts.validate(&text_stream).map_err(|e| refused(&e))?;
            out.push(fonts.into_stream(&registry).map_err(|e| refused(&e))?);
        }
    }
    let mut records = Vec::new();
    let mut tilings: Vec<Tiling> = Vec::new();
    let mut assignments: Vec<FillAssignment> = Vec::new();
    let mut patterns: BTreeMap<u32, Vec<PlacedPatternLine>> = BTreeMap::new();
    let mut paper: Vec<u32> = Vec::new();
    for (ids, f) in fills {
        let boundary: Vec<PvecEntityId> = ids
            .iter()
            .filter_map(|id| pvec_ids.get(id).copied())
            .collect();
        let Some(first) = ids.first() else { continue };
        if boundary.is_empty() {
            continue;
        }
        if boundary.len() > MAX_BOUNDARY {
            drop_row(*first, "hatch", "too-many-loops");
            continue;
        }
        let fill = match &f.pattern {
            None => Fill::Solid { rgba: f.rgba },
            Some((name, angle, scale)) => {
                if name.len() > MAX_NAME {
                    drop_row(*first, "hatch", "name-too-long");
                    continue;
                }
                if !(angle.is_finite() && scale.is_finite() && *scale > 0.0) {
                    drop_row(*first, "hatch", "bad-number");
                    continue;
                }
                Fill::Pattern {
                    name: name.clone(),
                    angle: *angle,
                    scale: *scale,
                    rgba: f.rgba,
                }
            }
        };
        if !f.lines.is_empty() {
            patterns.insert(boundary[0].index(), f.lines.clone());
            match pattern_tiling(&f.lines) {
                Some(tiling) => {
                    let known = tilings.iter().position(|t| *t == tiling);
                    let at = known.or_else(|| {
                        (tilings.len() < MAX_TILINGS).then(|| {
                            tilings.push(tiling);
                            tilings.len() - 1
                        })
                    });
                    match at {
                        Some(at) => assignments.push(FillAssignment {
                            hatch: u32::try_from(records.len()).unwrap_or(u32::MAX),
                            rule: FillRule::EvenOdd,
                            paint: FillSource::Tiling(at as u32),
                        }),
                        None => drop_row(*first, "fill_paint", "too-many-tilings"),
                    }
                }
                None => drop_row(*first, "fill_paint", "pattern-not-periodic"),
            }
        }
        if f.paper {
            paper.push(u32::try_from(records.len()).unwrap_or(u32::MAX));
        }
        if f.background {
            anchors
                .2
                .insert(u32::try_from(records.len()).unwrap_or(u32::MAX));
        }
        anchors.1.push(*first);
        records.push(HatchRecord { boundary, fill });
    }
    if !records.is_empty() {
        out.push(
            HatchStream { records }
                .into_stream(&registry)
                .map_err(|e| refused(&e))?,
        );
        if !assignments.is_empty() {
            let fill_paint = FillPaintStream {
                gradients: Vec::new(),
                tilings,
                assignments,
            };
            out.push(fill_paint.into_stream(&registry).map_err(|e| refused(&e))?);
        }
        if !paper.is_empty() {
            out.push(
                pvec_components::BackgroundFillStream { hatches: paper }
                    .into_stream(&registry)
                    .map_err(|e| refused(&e))?,
            );
        }
    }
    Ok((out, dropped, patterns, anchors))
}

/// The paint order stream (capability 23) of a sheet (#1747): every stroke, fill, raster and text the
/// artifact holds, back to front. A thing is placed by the rank of the entity it hangs on, and one
/// entity's pieces keep the order raster, fill, stroke, text, as the plot has always stacked them. `drawn` says whether an entity is a visible stroke (a text or fill
/// carrier is not), `ranks` gives an entity's rank, and a hatch's boundary is left out because the
/// fill draws it. `None` when a run list would pass the stream's limit.
///
/// # Errors
///
/// [`ComponentsError::Refused`] when PVec's encoder refuses the payload.
#[cfg(feature = "pvec-convert")]
pub(crate) fn paint_order_stream(
    source_ids: &[EntityId],
    fills: &[(Vec<EntityId>, FillBody)],
    anchors: &Anchors,
    rasters: &[u32],
    drawn: impl Fn(EntityId) -> bool,
    rank: impl Fn(EntityId) -> u32,
) -> Result<Option<Stream>, ComponentsError> {
    let boundary: std::collections::BTreeSet<EntityId> = fills
        .iter()
        .flat_map(|(ids, _)| ids.iter().copied())
        .collect();
    // (rank, kind order, number), sorted; a kind order puts a raster under a fill under a stroke
    // under a text when one entity holds several.
    let mut items: Vec<(u32, u8, ItemKind, u32)> = Vec::new();
    for (n, id) in source_ids.iter().enumerate() {
        if drawn(*id) && !boundary.contains(id) {
            items.push((rank(*id), 2, ItemKind::Stroke, n as u32));
        }
    }
    for (n, id) in anchors.1.iter().enumerate() {
        items.push((rank(*id), 1, ItemKind::Fill, n as u32));
    }
    for (n, id) in anchors.0.iter().enumerate() {
        items.push((rank(*id), 3, ItemKind::Text, n as u32));
    }
    for (n, r) in rasters.iter().enumerate() {
        items.push((*r, 0, ItemKind::Raster, n as u32));
    }
    items.sort_unstable_by_key(|&(r, band, _, n)| (r, band, n));
    let mut runs: Vec<PaintRun> = Vec::new();
    for (_, _, kind, n) in items {
        match runs.last_mut() {
            Some(last) if last.kind == kind && last.first + last.count == n => last.count += 1,
            _ => runs.push(PaintRun {
                kind,
                first: n,
                count: 1,
            }),
        }
    }
    if runs.is_empty() || runs.len() > pvec_components::MAX_PAINT_RUNS {
        return Ok(None);
    }
    PaintOrderStream { runs }
        .into_stream(&Registry::v1())
        .map(Some)
        .map_err(|e| ComponentsError::Refused(e.to_string()))
}
