//! SHAPE entities and the shape elements of complex linetypes (#1751).
//!
//! Neither has an outline in the drawing: a SHAPE names a shape of a compiled shape file through its
//! style, and a complex linetype names the same through the style of each of its elements. The
//! caller's fonts directory (the lookup of #1746) finds the file, `acadrust::shx` reads it, and the
//! strokes come out as lines and arcs carried by the entity that asked for them, so the layer rules,
//! the view pass and every viewport treat them as they do the entity. A file that is not there is
//! a note and the entity keeps what it had: a SHAPE draws nothing and a complex linetype its dashes.
//!
//! A linetype element sits where the table lists it along the pattern, from the start of the curve,
//! at its offset (along the line, then across it), turned from the line's direction by its rotation
//! and scaled by its scale, all of them times the entity's linetype scale and the header's. A
//! polyline with PLINEGEN off starts the pattern anew on each side.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;

use acadrust::shx::ShxFont;

use crate::cad::ItemHandle;
use crate::cad::plot_files::{MAX_PLOT_FONTS, MAX_PLOT_SHX_BYTES};
use crate::cad::support_files::{Lookup, SupportDir};
use crate::pvec::flatten::FlatEntity;
use crate::pvec::provider::{
    Annotation, ComplexLinetype, DwgProvider, Point3, ProvenanceStub, RawEntity, RawGeometry,
    RawVertex, ShapeFact, SourceFact, SourceLinetype, SymbolContent, TextAnchorV,
};

/// The most bytes of shape files a conversion reads in all. A shape file is an SHX like a font, so one
/// file takes the caps of [`crate::cad::plot_files`] ([`MAX_PLOT_SHX_BYTES`] a file, [`MAX_PLOT_FONTS`]
/// files), and only this total is the shape reader's own (#1793).
const MAX_TOTAL_BYTES: usize = 128 * 1024 * 1024;
/// The most elements one entity places, and the most a conversion places in all.
const MAX_PER_ENTITY: usize = 4096;
const MAX_TOTAL: usize = 200_000;
/// A circle or an arc is sampled in steps of this many radians (2.5 degrees).
const STEP: f64 = std::f64::consts::PI / 72.0;

/// Why a shape file gave nothing.
enum Miss {
    NotFound,
    Bad,
}

/// The shape files of a conversion, each read once, and the notes they gave.
pub(super) struct ShapeCtx {
    dir: Option<SupportDir>,
    fonts: HashMap<String, Result<ShxFont, bool>>,
    linetypes: HashMap<String, Option<ComplexLinetype>>,
    bytes: usize,
    placed: usize,
    /// The handle of the next text a linetype places. A text element is not an entity of the
    /// drawing, so it takes one past any a drawing can hold and the provider is never asked for it.
    next_handle: u64,
    /// What the pass has to say, in the vocabulary of the sheet's notes, each once.
    pub notes: Vec<String>,
}

impl ShapeCtx {
    /// A context that looks files up in `dir`; a directory that does not open was refused before
    /// the plot started, so none here is the same as none given.
    pub(super) fn new(dir: Option<&Path>) -> Self {
        Self {
            dir: dir.and_then(|d| SupportDir::open(d).ok()),
            fonts: HashMap::new(),
            linetypes: HashMap::new(),
            bytes: 0,
            placed: 0,
            next_handle: 1 << 62,
            notes: Vec::new(),
        }
    }

    fn note(&mut self, n: String) {
        if !self.notes.contains(&n) {
            self.notes.push(n);
        }
    }

    /// The shape file the style names, read and parsed once.
    fn font(&mut self, file: &str) -> Result<&ShxFont, Miss> {
        let mut stored = file.to_owned();
        if !stored.is_empty()
            && !stored
                .rsplit(['\\', '/'])
                .next()
                .is_some_and(|n| n.contains('.'))
        {
            stored.push_str(".shx");
        }
        let key = stored.to_ascii_lowercase();
        if !self.fonts.contains_key(&key) {
            let loaded = self.load(&stored);
            self.fonts
                .insert(key.clone(), loaded.map_err(|m| matches!(m, Miss::NotFound)));
        }
        match &self.fonts[&key] {
            Ok(f) => Ok(f),
            Err(true) => Err(Miss::NotFound),
            Err(false) => Err(Miss::Bad),
        }
    }

    fn load(&mut self, stored: &str) -> Result<ShxFont, Miss> {
        let Some(dir) = self.dir.as_mut() else {
            return Err(Miss::NotFound);
        };
        let found = match dir.lookup(stored, None) {
            Ok(Lookup::Found(f)) => f,
            Ok(Lookup::NotFound) => return Err(Miss::NotFound),
            Ok(Lookup::Refused(note)) => {
                self.note(note);
                return Err(Miss::Bad);
            }
            Err(e) => {
                self.note(format!("{} {stored}", e.code()));
                return Err(Miss::Bad);
            }
        };
        if self.fonts.len() >= MAX_PLOT_FONTS {
            self.note(format!("plot-file-too-many {stored}"));
            return Err(Miss::Bad);
        }
        let room = MAX_PLOT_SHX_BYTES.min(MAX_TOTAL_BYTES - self.bytes);
        let bytes = match self.dir.as_ref().map(|d| d.read(&found, room)) {
            Some(Ok(b)) => b,
            Some(Err(e)) => {
                self.note(format!("{} {stored}", e.code()));
                return Err(Miss::Bad);
            }
            None => return Err(Miss::NotFound),
        };
        self.bytes += bytes.len();
        ShxFont::parse(&bytes).map_err(|_| {
            self.note(format!("plot-file-unrecognised {stored}"));
            Miss::Bad
        })
    }
}

/// Where a shape stands: its origin, its size, its width factor, its slant and its turn.
struct Place {
    origin: Point3,
    scale: f64,
    x_scale: f64,
    oblique: f64,
    rotation: f64,
}

impl Place {
    fn map(&self, q: [f64; 2]) -> [f64; 2] {
        let x = (q[0] + q[1] * self.oblique.tan()) * self.scale * self.x_scale;
        let y = q[1] * self.scale;
        let (s, c) = self.rotation.sin_cos();
        [
            self.origin[0] + x * c - y * s,
            self.origin[1] + x * s + y * c,
        ]
    }
    /// A circular arc stays one when the map keeps circles round and does not mirror them.
    fn keeps_arcs(&self) -> bool {
        self.scale > 0.0 && self.x_scale == 1.0 && self.oblique == 0.0
    }
}

/// The lines and arcs of shape `code` of `font` at `place`, runs of joined strokes as one polyline.
fn strokes(font: &ShxFont, code: u32, place: &Place) -> Option<Vec<RawGeometry>> {
    let drawn = font.strokes(code, false).ok()?;
    let z = place.origin[2];
    let mut out: Vec<RawGeometry> = Vec::new();
    let mut run: Vec<[f64; 2]> = Vec::new();
    let flush = |run: &mut Vec<[f64; 2]>, out: &mut Vec<RawGeometry>| {
        if run.len() == 2 {
            out.push(RawGeometry::Line {
                start: [run[0][0], run[0][1], z],
                end: [run[1][0], run[1][1], z],
            });
        } else if run.len() > 2 {
            out.push(RawGeometry::Polyline {
                vertices: run
                    .iter()
                    .map(|p| RawVertex {
                        x: p[0],
                        y: p[1],
                        bulge: 0.0,
                    })
                    .collect(),
                closed: false,
                elevation: z,
                normal: [0.0, 0.0, 1.0],
            });
        }
        run.clear();
    };
    for s in drawn.strokes.iter().filter(|s| s.pen_down) {
        let from = place.map(s.from);
        if run
            .last()
            .is_none_or(|l| (l[0] - from[0]).abs() > 1e-9 || (l[1] - from[1]).abs() > 1e-9)
        {
            flush(&mut run, &mut out);
            run.push(from);
        }
        match &s.arc {
            Some(a) if place.keeps_arcs() => {
                flush(&mut run, &mut out);
                let c = place.map(a.center);
                let (a0, a1) = (
                    a.start_angle + place.rotation,
                    a.start_angle + a.sweep + place.rotation,
                );
                let (start, end) = if a.sweep >= 0.0 { (a0, a1) } else { (a1, a0) };
                out.push(RawGeometry::Arc {
                    center: [c[0], c[1], z],
                    radius: a.radius * place.scale,
                    start_angle: start,
                    end_angle: end,
                    normal: [0.0, 0.0, 1.0],
                });
                run.push(place.map(s.to));
            }
            Some(a) => {
                let n = ((a.sweep.abs() / STEP).ceil() as usize).clamp(1, 144);
                for k in 1..=n {
                    let t = a.start_angle + a.sweep * k as f64 / n as f64;
                    run.push(place.map([
                        a.center[0] + a.radius * t.cos(),
                        a.center[1] + a.radius * t.sin(),
                    ]));
                }
            }
            None => run.push(place.map(s.to)),
        }
    }
    flush(&mut run, &mut out);
    Some(out)
}

/// The code of the shape a SHAPE or a linetype element means: its number, or its name in the file.
fn code_of(font: &ShxFont, number: u32, name: &str) -> Option<u32> {
    if number != 0 && font.glyph(number).is_some() {
        return Some(number);
    }
    if !name.is_empty() {
        return font
            .glyphs()
            .find(|g| g.name.eq_ignore_ascii_case(name))
            .map(|g| g.code);
    }
    None
}

/// The points a host curve is walked along: one path, or one for each side of a polyline whose
/// pattern starts anew on each. `None` for a curve this walk does not follow.
fn host_paths(g: &RawGeometry, per_side: bool) -> Option<Vec<Vec<Point3>>> {
    let flat = |n: &Point3| n[0].abs() < 1e-12 && n[1].abs() < 1e-12 && n[2] > 0.0;
    match g {
        RawGeometry::Line { start, end } => Some(vec![vec![*start, *end]]),
        RawGeometry::Arc {
            center,
            radius,
            start_angle,
            end_angle,
            normal,
        } if flat(normal) => {
            // A remainder, not a loop of added turns: a loop never ends for an angle like -1e18 (#1791).
            let mut sweep = end_angle - start_angle;
            if sweep <= 0.0 {
                sweep = sweep % std::f64::consts::TAU + std::f64::consts::TAU;
            }
            if !sweep.is_finite() {
                return None;
            }
            Some(vec![arc_points(*center, *radius, *start_angle, sweep)])
        }
        RawGeometry::Circle {
            center,
            radius,
            normal,
        } if flat(normal) => Some(vec![arc_points(
            *center,
            *radius,
            0.0,
            std::f64::consts::TAU,
        )]),
        RawGeometry::Polyline {
            vertices,
            closed,
            elevation,
            normal,
        } if flat(normal) => {
            let n = vertices.len();
            let sides = if *closed { n } else { n.saturating_sub(1) };
            let mut paths: Vec<Vec<Point3>> = Vec::new();
            let mut current: Vec<Point3> = Vec::new();
            for i in 0..sides {
                let (a, b) = (&vertices[i], &vertices[(i + 1) % n]);
                let side = side_points(a, b, *elevation);
                if per_side {
                    paths.push(side);
                } else if current.is_empty() {
                    current = side;
                } else {
                    current.extend(side.into_iter().skip(1));
                }
            }
            if !per_side {
                paths.push(current);
            }
            Some(paths)
        }
        RawGeometry::Ellipse {
            center,
            major_axis,
            minor_ratio,
            start_parameter,
            end_parameter,
            normal,
        } if flat(normal) => {
            let finite = center.iter().chain(major_axis).all(|v| v.is_finite())
                && minor_ratio.is_finite()
                && *minor_ratio > 0.0
                && start_parameter.is_finite()
                && end_parameter.is_finite();
            if !finite {
                return None;
            }
            let mut sweep = end_parameter - start_parameter;
            if sweep <= 0.0 {
                sweep = sweep % std::f64::consts::TAU + std::f64::consts::TAU;
            }
            if !sweep.is_finite() {
                return None;
            }
            let sweep = sweep.min(std::f64::consts::TAU);
            // The minor semi-axis is the major turned a quarter, times the ratio.
            let minor = [-major_axis[1] * minor_ratio, major_axis[0] * minor_ratio];
            let n = ((sweep / STEP).ceil() as usize).clamp(1, 144);
            Some(vec![
                (0..=n)
                    .map(|k| {
                        let t = start_parameter + sweep * k as f64 / n as f64;
                        let (s, c) = t.sin_cos();
                        [
                            center[0] + major_axis[0] * c + minor[0] * s,
                            center[1] + major_axis[1] * c + minor[1] * s,
                            center[2],
                        ]
                    })
                    .collect(),
            ])
        }
        RawGeometry::Spline {
            degree,
            control_points,
            knots,
            weights,
            periodic,
            ..
        } => spline_points(*degree, control_points, knots, weights, periodic).map(|p| vec![p]),
        _ => None,
    }
}

/// The points of a non-periodic B-spline (rational when it has weights), sampled along its domain, or
/// `None` for one this walk cannot follow: a periodic one, a knot vector that does not fit the degree and
/// the control points, or weights that are not positive numbers (#1791).
fn spline_points(
    degree: u32,
    control: &[Point3],
    knots: &SourceFact<Vec<f64>>,
    weights: &SourceFact<Vec<f64>>,
    periodic: &SourceFact<bool>,
) -> Option<Vec<Point3>> {
    if *periodic.present()? {
        return None;
    }
    let knots = knots.present()?;
    let p = degree as usize;
    let n = control.len();
    if !(1..=16).contains(&p)
        || n <= p
        || n > 100_000
        || knots.len() != n + p + 1
        || knots.iter().any(|k| !k.is_finite())
        || knots.windows(2).any(|w| w[1] < w[0])
        || control.iter().flatten().any(|v| !v.is_finite())
    {
        return None;
    }
    let unit = vec![1.0; n];
    let w = match weights {
        SourceFact::Absent => &unit,
        SourceFact::Present(w) if w.len() == n && w.iter().all(|x| x.is_finite() && *x > 0.0) => w,
        _ => return None,
    };
    let (lo, hi) = (knots[p], knots[n]);
    if hi <= lo {
        return None;
    }
    let samples = (n * 16).clamp(32, 2048);
    let mut out = Vec::with_capacity(samples + 1);
    let mut basis = vec![0.0; p + 1];
    let (mut left, mut right) = (vec![0.0; p + 1], vec![0.0; p + 1]);
    for s in 0..=samples {
        let t = lo + (hi - lo) * s as f64 / samples as f64;
        // The span k with knots[k] <= t < knots[k + 1], the last non-empty one for t = hi.
        let k = if t >= hi {
            (p..n).rev().find(|&k| knots[k] < knots[k + 1])?
        } else {
            (p..n).rev().find(|&k| knots[k] <= t)?
        };
        // The p + 1 basis functions that are not zero on the span (The NURBS Book, A2.2).
        basis[0] = 1.0;
        for j in 1..=p {
            left[j] = t - knots[k + 1 - j];
            right[j] = knots[k + j] - t;
            let mut saved = 0.0;
            for r in 0..j {
                let denom = right[r + 1] + left[j - r];
                let v = if denom == 0.0 { 0.0 } else { basis[r] / denom };
                basis[r] = saved + right[r + 1] * v;
                saved = left[j - r] * v;
            }
            basis[j] = saved;
        }
        let (mut sum, mut weight) = ([0.0; 3], 0.0);
        for (j, b) in basis.iter().enumerate() {
            let i = k - p + j;
            let bw = b * w[i];
            weight += bw;
            for (axis, s) in sum.iter_mut().enumerate() {
                *s += bw * control[i][axis];
            }
        }
        if !(weight.is_finite() && weight > 0.0) {
            return None;
        }
        out.push([sum[0] / weight, sum[1] / weight, sum[2] / weight]);
    }
    Some(out)
}

fn arc_points(c: Point3, r: f64, start: f64, sweep: f64) -> Vec<Point3> {
    let n = ((sweep.abs() / STEP).ceil() as usize).clamp(1, 144);
    (0..=n)
        .map(|k| {
            let t = start + sweep * k as f64 / n as f64;
            [c[0] + r * t.cos(), c[1] + r * t.sin(), c[2]]
        })
        .collect()
}

/// A polyline side from `a` to `b`, sampled when it bulges.
fn side_points(a: &RawVertex, b: &RawVertex, z: f64) -> Vec<Point3> {
    if a.bulge == 0.0 || !a.bulge.is_finite() {
        return vec![[a.x, a.y, z], [b.x, b.y, z]];
    }
    let (dx, dy) = (b.x - a.x, b.y - a.y);
    let len = dx.hypot(dy);
    if len == 0.0 {
        return vec![[a.x, a.y, z], [b.x, b.y, z]];
    }
    let h = len / 2.0 * (1.0 - a.bulge * a.bulge) / (2.0 * a.bulge);
    let c = [
        (a.x + b.x) / 2.0 - dy / len * h,
        (a.y + b.y) / 2.0 + dx / len * h,
    ];
    let r = (a.x - c[0]).hypot(a.y - c[1]);
    let a0 = (a.y - c[1]).atan2(a.x - c[0]);
    let mut pts = arc_points([c[0], c[1], z], r, a0, 4.0 * a.bulge.atan());
    // The ends are the vertices, not what the sampling lands on.
    let last = pts.len() - 1;
    pts[0] = [a.x, a.y, z];
    pts[last] = [b.x, b.y, z];
    pts
}

/// The point at distance `d` along `path` (whose cumulative lengths are `at`) and the angle of the
/// line there.
fn along(path: &[Point3], at: &[f64], d: f64) -> (Point3, f64) {
    let i = at.partition_point(|l| *l < d).clamp(1, path.len() - 1);
    let (a, b) = (path[i - 1], path[i]);
    let seg = at[i] - at[i - 1];
    let t = if seg > 0.0 {
        ((d - at[i - 1]) / seg).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (
        [
            a[0] + (b[0] - a[0]) * t,
            a[1] + (b[1] - a[1]) * t,
            a[2] + (b[2] - a[2]) * t,
        ],
        (b[1] - a[1]).atan2(b[0] - a[0]),
    )
}

/// What the leaves of one pass draw besides themselves.
#[derive(Default)]
pub(super) struct Symbols {
    /// The strokes of their SHAPEs and of the shape elements of their complex linetypes, and a
    /// carrier for each text element, each a leaf of its own with the entity's provenance and
    /// placement.
    pub leaves: Vec<FlatEntity>,
    /// The keys of the SHAPE leaves that were drawn, which are left out.
    pub replaced: BTreeSet<super::LeafKey>,
    /// What each text carrier says, by its handle.
    pub texts: BTreeMap<u64, Annotation>,
    /// For each carrier's key, the key of the entity it came from, whose layer and colour it takes.
    pub inherits: Vec<(super::LeafKey, super::LeafKey)>,
}

pub(super) fn symbol_leaves<P: DwgProvider>(
    provider: &P,
    leaves: &[FlatEntity],
    ctx: &mut ShapeCtx,
) -> Symbols {
    let mut out = Symbols::default();
    let global = Some(provider.global_linetype_scale())
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(1.0);
    for f in leaves {
        let class = f.entity.provenance.class_name.as_str();
        if matches!(f.entity.geometry, RawGeometry::Unmapped { .. }) {
            if class == "SHAPE"
                && let Some(fact) = f
                    .entity
                    .provenance
                    .handle
                    .and_then(|h| provider.shape_fact(h))
                && let Some(geometry) = shape_geometry(&fact, ctx)
            {
                out.replaced.insert(super::flat_key(f));
                out.leaves.extend(carry(f, geometry));
            }
            continue;
        }
        let SourceFact::Present(SourceLinetype::Pattern { name, scale, .. }) =
            &f.entity.style.linetype
        else {
            continue;
        };
        if name.eq_ignore_ascii_case("Continuous") {
            continue;
        }
        let lt = ctx
            .linetypes
            .entry(name.clone())
            .or_insert_with(|| provider.complex_linetype(name))
            .clone();
        let Some(lt) = lt else { continue };
        let entity_scale = Some(*scale)
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(1.0);
        let per_side = matches!(class, "LWPOLYLINE" | "POLYLINE")
            && f.entity
                .provenance
                .handle
                .is_some_and(|h| !provider.polyline_linetype_generation(h));
        let Some(paths) = host_paths(&f.entity.geometry, per_side) else {
            ctx.note(format!("linetype-shape-not-drawn {name}"));
            continue;
        };
        let (geometry, texts) =
            along_pattern(&lt, name, &paths, per_side, entity_scale * global, ctx);
        out.leaves.extend(carry(f, geometry));
        for annotation in texts {
            let handle = ctx.next_handle;
            ctx.next_handle += 1;
            let mut provenance = f.entity.provenance.clone();
            provenance.handle = Some(ItemHandle::new(handle));
            provenance.class_name = "TEXT".to_owned();
            let carrier = text_carrier(f, provenance);
            out.inherits
                .push((super::flat_key(&carrier), super::flat_key(f)));
            out.texts.insert(handle, annotation);
            out.leaves.push(carrier);
        }
    }
    out
}

/// The leaf a text element is drawn from: a TEXT the provider is not asked about.
fn text_carrier(f: &FlatEntity, provenance: ProvenanceStub) -> FlatEntity {
    let mut style = f.entity.style.clone();
    style.linetype = continuous();
    f.carrying(RawEntity {
        geometry: RawGeometry::Unmapped {
            reason: "a text element of a complex linetype".to_owned(),
        },
        provenance,
        style,
    })
}

fn continuous() -> SourceFact<SourceLinetype> {
    SourceFact::Present(SourceLinetype::Pattern {
        name: "Continuous".into(),
        elements: Vec::new(),
        scale: 1.0,
    })
}

/// One leaf for each geometry, with the entity's provenance and style, and a continuous linetype.
fn carry(f: &FlatEntity, geometry: Vec<RawGeometry>) -> Vec<FlatEntity> {
    let mut style = f.entity.style.clone();
    style.linetype = continuous();
    geometry
        .into_iter()
        .map(|geometry| {
            f.carrying(RawEntity {
                geometry,
                provenance: f.entity.provenance.clone(),
                style: style.clone(),
            })
        })
        .collect()
}

/// What a SHAPE draws, or `None` with the note that says why not.
fn shape_geometry(fact: &ShapeFact, ctx: &mut ShapeCtx) -> Option<Vec<RawGeometry>> {
    let file = if fact.file.is_empty() {
        "(no shape file)".to_owned()
    } else {
        fact.file.clone()
    };
    let font = match ctx.font(&fact.file) {
        Ok(f) => f,
        Err(Miss::NotFound) => {
            ctx.note(format!("shape-file-not-found {file}"));
            return None;
        }
        Err(Miss::Bad) => return None,
    };
    let Some(code) = code_of(font, fact.number, &fact.name) else {
        ctx.note(format!("shape-not-in-file {file} {}", fact.number));
        return None;
    };
    let place = Place {
        origin: fact.position,
        scale: fact.size,
        x_scale: fact.x_scale,
        oblique: fact.oblique,
        rotation: fact.rotation,
    };
    strokes(font, code, &place)
}

/// Where a side's pattern starts and ends when it is centred, the way the dashes of an uncut side of a
/// polyline with PLINEGEN off are (#1699): a pattern of whole dash and gap pairs that starts on a dash
/// and whose last dash is not a dot, fitted n >= 1 times, with half of what is left over as a solid
/// lead and as a solid tail. `None` leaves the pattern to start at the side's start.
fn centred(lt: &ComplexLinetype, wanted: bool, side: f64, scale: f64) -> Option<(f64, f64)> {
    if !wanted {
        return None;
    }
    // The pattern as the line style writes it, every element on the alternating slots of a dash
    // array: a gap first, or two gaps in a row, get a zero dash before them.
    let mut slots: Vec<f64> = Vec::new();
    for e in &lt.pen {
        let pen_down = *e >= 0.0 || e.is_nan();
        if pen_down != slots.len().is_multiple_of(2) {
            slots.push(0.0);
        }
        slots.push(e.abs() * scale);
    }
    let n = slots.len();
    let period: f64 = slots.iter().sum();
    if !(n >= 2
        && n.is_multiple_of(2)
        && slots[0] > 0.0
        && slots[n - 2] > 0.0
        && period.is_finite()
        && period > 0.0)
    {
        return None;
    }
    let gap = slots[n - 1];
    let periods = ((side + gap) / period + 1e-9).floor();
    let half = (side - (periods * period - gap)) / 2.0;
    if !(side.is_finite() && periods >= 1.0 && half > 1e-9 * side.max(1.0)) {
        return None;
    }
    Some((half, half + periods * period - gap))
}

/// The elements of `lt` along `paths`, `scale` times as large as the table has them: the
/// geometry of its shapes and the annotations of its texts.
fn along_pattern(
    lt: &ComplexLinetype,
    name: &str,
    paths: &[Vec<Point3>],
    per_side: bool,
    scale: f64,
    ctx: &mut ShapeCtx,
) -> (Vec<RawGeometry>, Vec<Annotation>) {
    let (mut out, mut texts) = (Vec::new(), Vec::new());
    let period = lt.period * scale;
    if !(period.is_finite() && period > 0.0) {
        return (out, texts);
    }
    let mut placed = 0usize;
    'paths: for path in paths {
        if path.len() < 2 {
            continue;
        }
        let mut at = vec![0.0];
        for w in path.windows(2) {
            let last = at[at.len() - 1];
            at.push(last + (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]));
        }
        let total = at[at.len() - 1];
        if !(total.is_finite() && total > 0.0) {
            continue;
        }
        // A straight side of a polyline with PLINEGEN off has its pattern centred, with a solid
        // lead and tail (#1699): the elements sit inside the pattern's extent.
        let (start, reach) =
            centred(lt, path.len() == 2 && per_side, total, scale).unwrap_or((0.0, total));
        let mut k = 0usize;
        while start + k as f64 * period <= reach * (1.0 + 1e-9) {
            for s in &lt.symbols {
                let d = start + k as f64 * period + s.at * scale;
                if d > reach * (1.0 + 1e-9) {
                    break;
                }
                if placed >= MAX_PER_ENTITY || ctx.placed >= MAX_TOTAL {
                    ctx.note(format!("linetype-shape-not-drawn {name}"));
                    break 'paths;
                }
                let (p, tangent) = along(path, &at, d.min(total));
                let (ts, tc) = tangent.sin_cos();
                let (ox, oy) = (s.offset[0] * scale, s.offset[1] * scale);
                let mut turn = if s.absolute {
                    s.rotation
                } else {
                    tangent + s.rotation
                };
                if s.upright {
                    let n = (turn + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU)
                        - std::f64::consts::PI;
                    if n > std::f64::consts::FRAC_PI_2 + 1e-9
                        || n <= -std::f64::consts::FRAC_PI_2 + 1e-9
                    {
                        turn += std::f64::consts::PI;
                    }
                }
                let origin = [p[0] + ox * tc - oy * ts, p[1] + ox * ts + oy * tc, p[2]];
                match &s.content {
                    SymbolContent::Shape(number) => {
                        let font = match ctx.font(&s.file) {
                            Ok(f) => f,
                            Err(_) => {
                                ctx.note(format!("linetype-shape-not-drawn {name}"));
                                return (Vec::new(), texts);
                            }
                        };
                        let Some(code) = code_of(font, *number, "") else {
                            ctx.note(format!("linetype-shape-not-drawn {name}"));
                            return (Vec::new(), texts);
                        };
                        let place = Place {
                            origin,
                            scale: s.scale * scale,
                            x_scale: 1.0,
                            oblique: 0.0,
                            rotation: turn,
                        };
                        if let Some(g) = strokes(font, code, &place) {
                            out.extend(g);
                        }
                    }
                    SymbolContent::Text(text) => {
                        // A style with no fixed height takes the element's scale as the height.
                        let height = if s.style_height > 0.0 {
                            s.style_height * s.scale
                        } else {
                            s.scale
                        } * scale;
                        if text.trim().is_empty() || !(height.is_finite() && height > 0.0) {
                            continue;
                        }
                        texts.push(Annotation::Text {
                            position: origin,
                            height,
                            rotation: turn,
                            content: text.clone(),
                            normal: [0.0, 0.0, 1.0],
                            width_factor: s.width_factor,
                            oblique: 0.0,
                            anchor: (0.0, TextAnchorV::Baseline),
                            fit: None,
                            block_width: 0.0,
                            line_spacing: 1.0,
                        });
                    }
                }
                placed += 1;
                ctx.placed += 1;
            }
            k += 1;
        }
    }
    (out, texts)
}
