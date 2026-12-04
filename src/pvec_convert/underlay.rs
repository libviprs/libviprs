//! A PDF underlay drawn as the strokes of the page it names (#1742).
//!
//! The page is read from the directory the caller gave, by the tail of the path the drawing stores
//! (the shared lookup of #1746), through the PDF vector reader and its limits. Each stroked path
//! becomes a polyline (a Bezier is cut into 12 chords) in the plane of the underlay entity, with the
//! entity's own lineweight and the colour the page strokes it with (grey, then faded toward white,
//! when the entity says). A point of the page lands at
//! `insertion + R(rotation) * (scale * point)`, so a scale of 1 is one PDF point to a drawing unit and
//! the scale AutoCAD stores already holds the unit conversion. The clip, in page units, keeps what is
//! inside it (or outside, when it is inverted).
//!
//! The page's filled paths, text and pictures go through the same routes as the drawing's own
//! (#1806): a fill becomes a solid hatch (flat colour, even-odd, a Bezier cut into chords), a text
//! run a text fitted to the run's baseline, a picture a placed raster, each with the colour shaded
//! the way a stroke's is (monochrome, contrast, then fade; pictures pixel by pixel). The clip cuts a
//! fill when it is convex and keeps the inside; any other clip keeps a fill it does not touch and
//! leaves out one it cuts. Text belongs to the clip by where it starts, a picture is cut by it
//! pixel by pixel. The page's own clip paths, shadings and tiling patterns, soft masks and
//! non-zero overlaps are not applied: a shading or tiling fill is left out, and the plot says
//! `underlay-content-not-drawn` for whatever was left out.

use std::path::Path;

use super::dwg_image::MAX_FILE_BYTES;
use crate::cad::plot_files::PlotFileError;
use crate::cad::support_files::{Lookup, SupportDir};
use crate::pvec::pdf_image::decode_for_placement;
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

/// What an underlay's page draws: the polylines, fills, text and pictures, and whether the page holds
/// more than what is drawn.
pub(super) struct Drawn {
    /// The strokes in the drawing's coordinates, each with its colour (the page's own, faded and
    /// greyed as the entity says).
    pub lines: Vec<(RawGeometry, [u8; 3])>,
    /// The file's size, which counts against the drawing's total.
    pub bytes: u64,
    /// The PDF has optional content, whose layer overrides are not applied.
    pub layers: bool,
    /// The filled regions, even-odd.
    pub fills: Vec<Fill>,
    /// The text runs.
    pub texts: Vec<Text>,
    /// The pictures.
    pub pictures: Vec<Picture>,
    /// Something on the page is not drawn: a shading or tiling fill, a fill or text a limit or the
    /// plot's choice (texts, fills) leaves out, a fill a clip that is not convex cuts, a picture the
    /// bake refuses.
    pub left_out: bool,
}

/// Whether `p` is inside `poly` by the even-odd rule.
pub(super) fn inside(poly: &[[f64; 2]], p: [f64; 2]) -> bool {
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

/// A filled region of the page, in the drawing's coordinates.
pub(super) struct Fill {
    /// The closed rings, even-odd.
    pub rings: Vec<Vec<[f64; 2]>>,
    /// The colour as the entity shows it, and the page's alpha.
    pub rgba: [u8; 4],
}

/// A run of the page's text, in the drawing's coordinates.
pub(super) struct Text {
    pub content: String,
    /// The start of the baseline.
    pub at: [f64; 2],
    /// The cap height.
    pub height: f64,
    /// The angle of the baseline, radians.
    pub rotation: f64,
    /// The length of the baseline, which the glyphs are fitted to.
    pub length: f64,
    /// The colour as the entity shows it.
    pub rgb: [u8; 3],
}

/// A picture of the page, baked with the entity's shade, with the frame that places it.
pub(super) struct Picture {
    pub width: u32,
    pub height: u32,
    /// RGBA, already greyed, moved toward white and faded.
    pub rgba: Vec<u8>,
    /// The lower-left corner of the picture, and one pixel along its bottom edge and up its left edge.
    pub insert: [f64; 2],
    pub u: [f64; 2],
    pub v: [f64; 2],
    /// The entity's clip in pixel units of this picture (the frame's own convention, an edge being a
    /// vertex plus one half), empty for none.
    pub clip: Vec<[f64; 2]>,
    pub clip_inverted: bool,
}

/// The most fills and text runs one underlay adds to a sheet, and the most pictures.
const MAX_CONTENT: usize = 20_000;
const MAX_PICTURES: usize = 64;
/// The most pixels one picture may have, and all the pictures of one page together. Every picture is
/// decoded before any is placed, so the total bounds what a page holds in memory (256 MiB of RGBA).
const MAX_PICTURE_PIXELS: u64 = 16 << 20;
const MAX_PAGE_PICTURE_PIXELS: u64 = 64 << 20;

/// Whether segment a-b crosses segment c-d.
pub(super) fn crosses(a: [f64; 2], b: [f64; 2], c: [f64; 2], d: [f64; 2]) -> bool {
    let o = |p: [f64; 2], q: [f64; 2], r: [f64; 2]| {
        (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    };
    o(a, b, c) * o(a, b, d) < 0.0 && o(c, d, a) * o(c, d, b) < 0.0
}

/// Whether the polygon turns one way only.
pub(super) fn convex(poly: &[[f64; 2]]) -> bool {
    let n = poly.len();
    let mut sign = 0.0f64;
    for i in 0..n {
        let (a, b, c) = (poly[i], poly[(i + 1) % n], poly[(i + 2) % n]);
        let z = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]);
        if z != 0.0 {
            if sign != 0.0 && z.signum() != sign.signum() {
                return false;
            }
            sign = z;
        }
    }
    true
}

/// The ring cut to the convex counter-clockwise polygon `clip` (Sutherland-Hodgman).
pub(super) fn cut_ring(ring: &[[f64; 2]], clip: &[[f64; 2]]) -> Vec<[f64; 2]> {
    let mut out = ring.to_vec();
    for i in 0..clip.len() {
        let (a, b) = (clip[i], clip[(i + 1) % clip.len()]);
        let side = |p: [f64; 2]| (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]);
        let input = std::mem::take(&mut out);
        for j in 0..input.len() {
            let (p, q) = (input[j], input[(j + 1) % input.len()]);
            let (sp, sq) = (side(p), side(q));
            if sp >= 0.0 {
                out.push(p);
            }
            if (sp >= 0.0) != (sq >= 0.0) {
                let t = sp / (sp - sq);
                out.push([p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t]);
            }
        }
        if out.is_empty() {
            break;
        }
    }
    out
}

/// The signed area, positive for counter-clockwise.
pub(super) fn area(poly: &[[f64; 2]]) -> f64 {
    (0..poly.len())
        .map(|i| {
            let (a, b) = (poly[i], poly[(i + 1) % poly.len()]);
            a[0] * b[1] - b[0] * a[1]
        })
        .sum::<f64>()
        / 2.0
}

/// The subpaths of a path, each as its points (a Bezier cut into chords) and whether it closed.
fn subpaths(segments: &[PdfPathSegment]) -> Vec<(Vec<[f64; 2]>, bool)> {
    let mut out = Vec::new();
    let (mut run, mut closed, mut at): (Vec<[f64; 2]>, bool, [f64; 2]) =
        (Vec::new(), false, [0.0, 0.0]);
    for segment in segments {
        match *segment {
            PdfPathSegment::MoveTo(p) => {
                out.push((std::mem::take(&mut run), closed));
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
    }
    out.push((run, closed));
    out
}

/// The strokes, fills, text and pictures of the page `fact` names, read from `dir`. A part whose
/// choice is off (`texts`, `fills`) is left out and counted as such.
pub(super) fn draw(
    dir: Option<&Path>,
    fact: &UnderlayFact,
    map: [f64; 6],
    texts: bool,
    fills: bool,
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
    let w2 = |p: [f64; 2]| [a * p[0] + c * p[1] + tx, b * p[0] + d * p[1] + ty];
    // The clip as a polygon: two vertices are opposite corners of a rectangle.
    let clip: Vec<[f64; 2]> = match fact.clip.as_slice() {
        [] | [_] => Vec::new(),
        [p, q] => vec![[p[0], p[1]], [q[0], p[1]], [q[0], q[1]], [p[0], q[1]]],
        many => many.to_vec(),
    };
    let keeps = |p: [f64; 2]| clip.len() < 3 || inside(&clip, p) != fact.clip_inverted;
    let mut lines = Vec::new();
    let mut left_out = false;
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
    let mut out_fills: Vec<Fill> = Vec::new();
    // Fills and text share one cap. The page's runs of text keep their room, so a fill takes what they
    // leave, and all of it when texts are off.
    let text_room = if texts { page.texts.len() } else { 0 };
    'entities: for entity in &page.entities {
        // The fill rule is not read: every fill is drawn even-odd.
        if entity.paint.fill.is_some() {
            if !fills {
                left_out = true;
            } else if entity.fill_pattern.is_some() || entity.soft_masked {
                // A shading or tiling pattern, or a soft mask, is not a flat colour.
                left_out = true;
            } else if out_fills.len() + text_room >= MAX_CONTENT {
                left_out = true;
            } else {
                let rings: Vec<Vec<[f64; 2]>> = subpaths(&entity.segments)
                    .into_iter()
                    .map(|(r, _)| r)
                    .filter(|r| r.len() >= 3)
                    .collect();
                let [r, g, b] = shade(entity.fill_colour, fact);
                let rgba = [r, g, b, entity.fill_alpha];
                if clip.len() < 3 {
                    if !rings.is_empty() {
                        out_fills.push(Fill {
                            rings: rings
                                .iter()
                                .map(|r| r.iter().map(|p| w2(*p)).collect())
                                .collect(),
                            rgba,
                        });
                    }
                } else if !fact.clip_inverted && convex(&clip) {
                    let mut poly = clip.clone();
                    if area(&poly) < 0.0 {
                        poly.reverse();
                    }
                    let cut: Vec<Vec<[f64; 2]>> = rings
                        .iter()
                        .map(|r| cut_ring(r, &poly))
                        .filter(|r| r.len() >= 3)
                        .collect();
                    if !cut.is_empty() {
                        out_fills.push(Fill {
                            rings: cut
                                .iter()
                                .map(|r| r.iter().map(|p| w2(*p)).collect())
                                .collect(),
                            rgba,
                        });
                    }
                } else {
                    // A clip that is not convex, or that keeps the outside: a fill that the boundary
                    // does not touch is whole or gone, one it cuts is left out.
                    let cuts = rings.iter().any(|r| {
                        (0..r.len()).any(|i| {
                            let (p, q) = (r[i], r[(i + 1) % r.len()]);
                            (0..clip.len())
                                .any(|j| crosses(p, q, clip[j], clip[(j + 1) % clip.len()]))
                        })
                    }) || rings.iter().filter(|r| inside(r, clip[0])).count() % 2 == 1;
                    if cuts {
                        left_out = true;
                    } else if rings.first().is_some_and(|r| keeps(r[0])) {
                        out_fills.push(Fill {
                            rings: rings
                                .iter()
                                .map(|r| r.iter().map(|p| w2(*p)).collect())
                                .collect(),
                            rgba,
                        });
                    }
                }
            }
        }
        if !entity.paint.stroke {
            continue;
        }
        let rgb = shade(entity.stroke_colour, fact);
        for (run, closed) in subpaths(&entity.segments) {
            emit(run, closed, rgb, &mut lines);
            if lines.len() >= MAX_POLYLINES {
                break 'entities;
            }
        }
    }
    lines.truncate(MAX_POLYLINES);
    let mut out_texts: Vec<Text> = Vec::new();
    for run in &page.texts {
        if !texts {
            left_out = true;
            continue;
        }
        if run.text.trim().is_empty() {
            continue;
        }
        // A run belongs to the clip by where it starts.
        if !keeps(run.start) {
            continue;
        }
        let (s, e) = (w2(run.start), w2(run.end));
        let scale = (a * d - b * c).abs().sqrt();
        let height = run.cap_height * scale;
        if !(height.is_finite() && height > 0.0) || out_fills.len() + out_texts.len() >= MAX_CONTENT
        {
            left_out = true;
            continue;
        }
        out_texts.push(Text {
            content: run.text.clone(),
            at: s,
            height,
            rotation: (e[1] - s[1]).atan2(e[0] - s[0]),
            length: (e[0] - s[0]).hypot(e[1] - s[1]),
            rgb: shade(run.fill_colour, fact),
        });
    }
    let mut pictures: Vec<Picture> = Vec::new();
    let mut decoded_pixels = 0u64;
    for (index, image) in page.images.iter().enumerate() {
        let size = u64::from(image.width.unwrap_or(0)) * u64::from(image.height.unwrap_or(0));
        // A picture over the size of one is refused by the decode below and costs nothing here.
        if pictures.len() >= MAX_PICTURES
            || (size <= MAX_PICTURE_PIXELS && decoded_pixels + size > MAX_PAGE_PICTURE_PIXELS)
        {
            left_out = true;
            continue;
        }
        let Ok((w, h, mut rgba)) = decode_for_placement(&page, index, MAX_PICTURE_PIXELS) else {
            left_out = true;
            continue;
        };
        decoded_pixels += u64::from(w) * u64::from(h);
        for px in rgba.as_chunks_mut::<4>().0 {
            let [r, g, b] = shade([px[0], px[1], px[2]], fact);
            px[..3].copy_from_slice(&[r, g, b]);
        }
        let [ia, ib, ic, id, ie, iff] = image.ctm;
        let (wf, hf) = (f64::from(w), f64::from(h));
        let lin = |p: [f64; 2]| [a * p[0] + c * p[1], b * p[0] + d * p[1]];
        let (ux, vy) = (lin([ia / wf, ib / wf]), lin([ic / hf, id / hf]));
        // The clip, in the pixels of this picture: unit square coordinates through the inverse of
        // the matrix, then (s * w, (1 - t) * h), less the half the frame adds.
        let det = ia * id - ib * ic;
        let pixel = |p: [f64; 2]| {
            let (x, y) = (p[0] - ie, p[1] - iff);
            let s = (id * x - ic * y) / det;
            let t = (-ib * x + ia * y) / det;
            [s * wf - 0.5, (1.0 - t) * hf - 0.5]
        };
        pictures.push(Picture {
            width: w,
            height: h,
            rgba,
            insert: w2([ie, iff]),
            u: ux,
            v: vy,
            clip: if clip.len() >= 3 {
                clip.iter().map(|p| pixel(*p)).collect()
            } else {
                Vec::new()
            },
            clip_inverted: fact.clip_inverted,
        });
    }
    Ok(Drawn {
        lines,
        fills: out_fills,
        texts: out_texts,
        pictures,
        bytes: bytes.len() as u64,
        layers,
        left_out,
    })
}
