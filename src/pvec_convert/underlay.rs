//! A PDF underlay drawn as the strokes of the page it names (#1742).
//!
//! The page is read from the directory the caller gave, by the tail of the path the drawing stores
//! (the shared lookup of #1746), through the PDF vector reader and its limits. Each stroked path
//! becomes a polyline (a Bezier is cut into 12 chords) in the plane of the underlay entity, with the
//! entity's own lineweight and the colour the page strokes it with (grey, then faded toward white,
//! when the entity says). A point of the page lands at
//! `insertion + R(rotation) * (scale * point)`, so a scale of 1 is one PDF point to a drawing unit and
//! the scale AutoCAD stores already holds the unit conversion. The clip, in page units, keeps what is
//! inside it (or outside, when it is inverted). A path that only fills, and the page's images and
//! text, are not drawn, and the sheet says so.

use std::path::Path;

use super::dwg_image::MAX_FILE_BYTES;
use crate::cad::plot_files::PlotFileError;
use crate::cad::support_files::{Lookup, SupportDir};
use crate::pvec::{
    PdfPathSegment, PdfVectorError, PdfVectorLimits, RawGeometry, RawVertex, UnderlayFact,
    extract_page_paths_from_bytes, pdf_layers::pdf_manifest,
};

/// The most polylines one underlay adds to a sheet.
const MAX_POLYLINES: usize = 100_000;
/// The chords a Bezier is cut into.
const CHORDS: usize = 12;

/// Why an underlay's page was not drawn.
pub(super) enum Refused {
    /// The file is not in the directory, or there is no directory.
    NotFound,
    /// The file has no such page.
    Page,
    /// The file is there and unreadable or encrypted.
    Unreadable,
    /// The file is over the size limit.
    OverLimits,
}

/// What an underlay's page draws: the polylines, and whether the page holds more than strokes.
pub(super) struct Drawn {
    /// The strokes in the drawing's coordinates, each with its colour (the page's own, faded and
    /// greyed as the entity says).
    pub lines: Vec<(RawGeometry, [u8; 3])>,
    /// The file's size, which counts against the drawing's total.
    pub bytes: u64,
    /// The PDF has optional content, whose layer overrides are not applied.
    pub layers: bool,
    /// A path was only filled, or the page holds an image or text, none of which is drawn.
    pub left_out: bool,
}

/// Whether `p` is inside `poly` by the even-odd rule.
fn inside(poly: &[[f64; 2]], p: [f64; 2]) -> bool {
    let mut inside = false;
    for (i, a) in poly.iter().enumerate() {
        let b = &poly[(i + 1) % poly.len()];
        if (a[1] > p[1]) != (b[1] > p[1])
            && p[0] < (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]) + a[0]
        {
            inside = !inside;
        }
    }
    inside
}

/// The parts of the polyline `points` (closed when `closed`) that are inside `poly`, or outside it when
/// `keep_inside` is false, each as its own run of points.
fn clip_polyline(
    points: &[[f64; 2]],
    closed: bool,
    poly: &[[f64; 2]],
    keep_inside: bool,
) -> Vec<Vec<[f64; 2]>> {
    let mut runs: Vec<Vec<[f64; 2]>> = Vec::new();
    let count = if closed {
        points.len()
    } else {
        points.len() - 1
    };
    for i in 0..count {
        let (a, b) = (points[i], points[(i + 1) % points.len()]);
        let d = [b[0] - a[0], b[1] - a[1]];
        let mut cuts = vec![0.0, 1.0];
        for (j, e) in poly.iter().enumerate() {
            let f = poly[(j + 1) % poly.len()];
            let g = [f[0] - e[0], f[1] - e[1]];
            let den = d[0] * g[1] - d[1] * g[0];
            if den == 0.0 {
                continue;
            }
            let t = ((e[0] - a[0]) * g[1] - (e[1] - a[1]) * g[0]) / den;
            let s = ((e[0] - a[0]) * d[1] - (e[1] - a[1]) * d[0]) / den;
            if t > 0.0 && t < 1.0 && (0.0..=1.0).contains(&s) {
                cuts.push(t);
            }
        }
        cuts.sort_by(f64::total_cmp);
        for w in cuts.windows(2) {
            if w[1] - w[0] <= 0.0 {
                continue;
            }
            let at = |t: f64| [a[0] + d[0] * t, a[1] + d[1] * t];
            let mid = at((w[0] + w[1]) / 2.0);
            if inside(poly, mid) != keep_inside {
                continue;
            }
            let (p, q) = (at(w[0]), at(w[1]));
            match runs.last_mut() {
                Some(run) if run.last() == Some(&p) => run.push(q),
                _ => runs.push(vec![p, q]),
            }
        }
    }
    runs
}

/// A page colour as the entity shows it: grey by luminance (Rec. 601) when it is monochrome, then
/// moved toward white by the contrast (100 changes nothing), then faded toward white by its fade
/// percent. The contrast curve is a pin until an AutoCAD plot of an adjusted underlay shows it (#1795).
fn shade(rgb: [u8; 3], fact: &UnderlayFact) -> [u8; 3] {
    let mut c = rgb.map(f64::from);
    if fact.monochrome {
        let y = 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2];
        c = [y; 3];
    }
    let k = f64::from(fact.contrast.clamp(20, 100)) / 100.0;
    c = c.map(|v| 255.0 - (255.0 - v) * k);
    let f = f64::from(fact.fade.min(80)) / 100.0;
    c.map(|v| (v + (255.0 - v) * f).round().clamp(0.0, 255.0) as u8)
}

/// The strokes of the page `fact` names, read from `dir`.
pub(super) fn draw(
    dir: Option<&Path>,
    fact: &UnderlayFact,
    map: [f64; 6],
) -> Result<Drawn, Refused> {
    let dir = dir.ok_or(Refused::NotFound)?;
    // The shared lookup of #1746: the tail of the stored path under `dir`, case ignored, confined
    // to `dir`.
    let mut support = SupportDir::open(dir).map_err(|_| Refused::NotFound)?;
    let Ok(Lookup::Found(found)) = support.lookup(&fact.file_name, None) else {
        return Err(Refused::NotFound);
    };
    let bytes = support
        .read(&found, MAX_FILE_BYTES as usize)
        .map_err(|e| match e {
            PlotFileError::TooLarge(_) => Refused::OverLimits,
            _ => Refused::Unreadable,
        })?;
    let layers = pdf_manifest(&bytes).is_ok_and(|m| !m.layers.is_empty());
    let digits: String = fact.page.chars().filter(char::is_ascii_digit).collect();
    let page = digits
        .parse::<usize>()
        .ok()
        .filter(|p| *p >= 1)
        .ok_or(Refused::Page)?;
    let page =
        extract_page_paths_from_bytes(&bytes, page, &PdfVectorLimits::default()).map_err(|e| {
            match e {
                PdfVectorError::PageOutOfRange { .. } => Refused::Page,
                _ => Refused::Unreadable,
            }
        })?;
    let [a, b, c, d, tx, ty] = map;
    let to_world = |p: [f64; 2]| RawVertex {
        x: a * p[0] + c * p[1] + tx,
        y: b * p[0] + d * p[1] + ty,
        bulge: 0.0,
    };
    // The clip as a polygon: two vertices are opposite corners of a rectangle.
    let clip: Vec<[f64; 2]> = match fact.clip.as_slice() {
        [] | [_] => Vec::new(),
        [p, q] => vec![[p[0], p[1]], [q[0], p[1]], [q[0], q[1]], [p[0], q[1]]],
        many => many.to_vec(),
    };
    let mut lines = Vec::new();
    let mut left_out = !page.images.is_empty() || !page.texts.is_empty();
    let emit = |run: Vec<[f64; 2]>,
                closed: bool,
                rgb: [u8; 3],
                lines: &mut Vec<(RawGeometry, [u8; 3])>| {
        if run.len() < 2 {
            return;
        }
        let pieces: Vec<(Vec<[f64; 2]>, bool)> = if clip.len() >= 3 {
            clip_polyline(&run, closed, &clip, !fact.clip_inverted)
                .into_iter()
                .map(|r| (r, false))
                .collect()
        } else {
            vec![(run, closed)]
        };
        for (piece, closed) in pieces {
            lines.push((
                RawGeometry::Polyline {
                    vertices: piece.into_iter().map(to_world).collect(),
                    closed,
                    elevation: fact.elevation,
                    normal: [0.0, 0.0, 1.0],
                },
                rgb,
            ));
        }
    };
    'entities: for entity in &page.entities {
        if !entity.paint.stroke {
            left_out |= entity.paint.fill.is_some();
            continue;
        }
        let rgb = shade(entity.stroke_colour, fact);
        let (mut run, mut closed, mut at): (Vec<[f64; 2]>, bool, [f64; 2]) =
            (Vec::new(), false, [0.0, 0.0]);
        for segment in &entity.segments {
            match *segment {
                PdfPathSegment::MoveTo(p) => {
                    emit(std::mem::take(&mut run), closed, rgb, &mut lines);
                    closed = false;
                    run.push(p);
                    at = p;
                }
                PdfPathSegment::LineTo(p) => {
                    run.push(p);
                    at = p;
                }
                PdfPathSegment::CurveTo { c1, c2, end } => {
                    for k in 1..=CHORDS {
                        let t = k as f64 / CHORDS as f64;
                        let u = 1.0 - t;
                        let at3 = |i: usize| {
                            u * u * u * at[i]
                                + 3.0 * u * u * t * c1[i]
                                + 3.0 * u * t * t * c2[i]
                                + t * t * t * end[i]
                        };
                        run.push([at3(0), at3(1)]);
                    }
                    at = end;
                }
                PdfPathSegment::Close => closed = true,
            }
            if lines.len() >= MAX_POLYLINES {
                break 'entities;
            }
        }
        emit(run, closed, rgb, &mut lines);
    }
    lines.truncate(MAX_POLYLINES);
    Ok(Drawn {
        lines,
        bytes: bytes.len() as u64,
        layers,
        left_out,
    })
}
