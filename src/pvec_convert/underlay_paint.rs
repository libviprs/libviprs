//! The shading and tiling fills of a PDF underlay's page, as flat fills (#1742).
//!
//! A fill painted with a pattern goes in as its entity and its rings in page points (even-odd) and
//! comes out as flat fills in painting order, still in page points, for the caller to clip, shade and
//! place like any other fill.
//!
//! An axial or radial shading becomes bands of one colour each, cut to the fill: strips across the
//! axis, or the rings between two circles, at most [`MAX_BANDS`] of them for a fill and
//! [`MAX_ALL_BANDS`] for an underlay, a circle being a polygon only as fine as its size on the page
//! needs. A tiling pattern's cell is
//! repeated over the fill, cut to its cell box and to the fill, at most [`MAX_TILES`] times; a cell
//! stroke becomes one quad per segment (butt ends, no joins) and an uncoloured cell takes the fill's
//! colour. Nothing is drawn in part and nothing is stood in for by a flat colour: a fill over a cap,
//! a radial shading whose circles are not nested, and a concave cell shape that crosses a concave
//! fill are all refused whole.

use super::underlay::{area, convex, crosses, cut_ring, inside};
use crate::pvec::pdf_shading::{PdfFillPattern, PdfGradientKind, PdfGradientStop, PdfShading};
use crate::pvec::pdf_tiling::{PdfTiling, PdfTilingPrimitive};
use crate::pvec::{PdfPathEntity, PdfVectorPage};

/// The most bands one shading fill becomes, the extended ends included.
const MAX_BANDS: usize = 64;
/// The most bands the shading fills of one underlay are cut into together.
pub(super) const MAX_ALL_BANDS: usize = 4096;
/// The most cells one tiling fill repeats.
const MAX_TILES: f64 = 4096.0;
/// The most points the cuts of all the pattern fills of one page visit. It bounds the time and the
/// memory of a fill with a very long outline under many bands or cells.
pub(super) const MAX_WORK: u64 = 1 << 26;
/// The most sides of the polygon that stands for a circle of a radial shading, the fewest, and how
/// far in page points it may stand off its circle while the most allows it.
const MAX_SIDES: usize = 64;
const MIN_SIDES: usize = 8;
const SAG: f64 = 0.05;
/// The most one colour channel changes inside a band, while the cap allows it.
const STEP: u32 = 4;
/// The width in page points of a cell stroke of width zero, the thinnest line.
const HAIRLINE: f64 = 0.25;

type Ring = Vec<[f64; 2]>;

/// One flat fill of a pattern: closed rings in page points, even-odd, and its colour.
pub(super) struct Flat {
    pub rings: Vec<Ring>,
    pub rgb: [u8; 3],
}

/// The flat fills that paint the pattern of `entity` over `rings`. `None` when the fill is not
/// drawn: a pattern this cannot band or tile, more than `room` fills, more tiles than the cap, more
/// bands than `bands_left` or more cutting than `work` has left, both of which the call spends.
pub(super) fn paint(
    entity: &PdfPathEntity,
    page: &PdfVectorPage,
    rings: &[Ring],
    room: usize,
    bands_left: &mut usize,
    work: &mut u64,
) -> Option<Vec<Flat>> {
    match entity.fill_pattern? {
        PdfFillPattern::Shading(i) => shading(page.shadings.get(i)?, rings, room, bands_left, work),
        PdfFillPattern::Tiling(i) => {
            tiling(page.tilings.get(i)?, entity.fill_colour, rings, room, work)
        }
    }
}

/// `rings` taken from page points into the space `matrix` (PDF's `[a b c d e f]`) maps from.
fn into_space([a, b, c, d, e, f]: [f64; 6], rings: &[Ring]) -> Option<Vec<Ring>> {
    let det = a * d - b * c;
    if !(det.is_finite() && det != 0.0) {
        return None;
    }
    let back = |p: &[f64; 2]| {
        let (x, y) = (p[0] - e, p[1] - f);
        [(d * x - c * y) / det, (a * y - b * x) / det]
    };
    let out: Vec<Ring> = rings.iter().map(|r| r.iter().map(back).collect()).collect();
    out.iter()
        .flatten()
        .all(|p| p[0].is_finite() && p[1].is_finite())
        .then_some(out)
}

/// `rings` taken back into page points.
fn into_page([a, b, c, d, e, f]: [f64; 6], rings: Vec<Ring>) -> Vec<Ring> {
    rings
        .into_iter()
        .map(|r| {
            r.into_iter()
                .map(|p| [a * p[0] + c * p[1] + e, b * p[0] + d * p[1] + f])
                .collect()
        })
        .collect()
}

/// The box `[x0, y0, x1, y1]` around `points`.
fn bounds<'a>(points: impl IntoIterator<Item = &'a [f64; 2]>) -> [f64; 4] {
    points.into_iter().fold(
        [
            f64::INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
        ],
        |b, p| {
            [
                b[0].min(p[0]),
                b[1].min(p[1]),
                b[2].max(p[0]),
                b[3].max(p[1]),
            ]
        },
    )
}

/// The corners of the box `[x0, y0, x1, y1]`, counter-clockwise.
fn corners([x0, y0, x1, y1]: [f64; 4]) -> [[f64; 2]; 4] {
    [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
}

/// Takes `points` out of the work left, `None` when there is not that much.
fn spend(work: &mut u64, points: usize) -> Option<()> {
    match work.checked_sub(points as u64) {
        Some(left) => {
            *work = left;
            Some(())
        }
        None => {
            *work = 0;
            None
        }
    }
}

/// The part of the region `rings` inside the convex counter-clockwise polygon `clip`: each ring cut
/// on its own, which keeps the winding of every point inside, so even-odd still holds.
fn cut(rings: &[Ring], clip: &[[f64; 2]], work: &mut u64) -> Option<Vec<Ring>> {
    let window = bounds(clip);
    let least = area(clip).abs() * 1e-9;
    let mut out = Vec::new();
    for ring in rings {
        spend(work, ring.len())?;
        let b = bounds(ring);
        if b[0] >= window[2] || b[2] <= window[0] || b[1] >= window[3] || b[3] <= window[1] {
            continue;
        }
        spend(work, ring.len().saturating_mul(clip.len()))?;
        let piece = cut_ring(ring, clip);
        if piece.len() >= 3 && area(&piece).abs() > least {
            out.push(piece);
        }
    }
    Some(out)
}

/// The colour of the ramp at `t`.
fn colour_at(stops: &[PdfGradientStop], t: f64) -> [u8; 3] {
    let after = stops.partition_point(|s| s.offset <= t);
    if after == 0 {
        return stops[0].rgb;
    }
    let Some(next) = stops.get(after) else {
        return stops[after - 1].rgb;
    };
    let last = &stops[after - 1];
    let k = (t - last.offset) / (next.offset - last.offset);
    std::array::from_fn(|i| {
        let (a, b) = (f64::from(last.rgb[i]), f64::from(next.rgb[i]));
        (a + (b - a) * k).round() as u8
    })
}

/// The ramp from `lo` to `hi` as at most `most` bands `(from, to, colour)`: cut at the stops, so a
/// hard step stays hard, and finely enough that a channel moves by [`STEP`] at most inside a band.
/// When that takes more than `most`, the range is cut evenly.
fn bands(stops: &[PdfGradientStop], lo: f64, hi: f64, most: usize) -> Vec<(f64, f64, [u8; 3])> {
    let mut cuts = vec![lo];
    cuts.extend(
        stops
            .iter()
            .map(|s| s.offset)
            .filter(|t| *t > lo && *t < hi),
    );
    cuts.push(hi);
    cuts.dedup();
    let mut edges = vec![lo];
    for w in cuts.windows(2) {
        // Just inside the piece, so a hard step at either end does not count as a slope.
        let nudge = (w[1] - w[0]) * 1e-6;
        let (a, b) = (
            colour_at(stops, w[0] + nudge),
            colour_at(stops, w[1] - nudge),
        );
        let change = (0..3).map(|i| u32::from(a[i].abs_diff(b[i]))).max();
        let n = change.unwrap_or(0).div_ceil(STEP).max(1);
        edges.extend((1..=n).map(|k| w[0] + (w[1] - w[0]) * f64::from(k) / f64::from(n)));
        if edges.len() > most + 1 {
            edges = (0..=most)
                .map(|k| lo + (hi - lo) * k as f64 / most as f64)
                .collect();
            break;
        }
    }
    edges
        .windows(2)
        .map(|w| (w[0], w[1], colour_at(stops, (w[0] + w[1]) / 2.0)))
        .collect()
}

/// Takes `count` bands out of those left, `None` when there are not that many.
fn take(bands_left: &mut usize, count: usize) -> Option<()> {
    *bands_left = bands_left.checked_sub(count)?;
    Some(())
}

fn shading(
    s: &PdfShading,
    rings: &[Ring],
    room: usize,
    bands_left: &mut usize,
    work: &mut u64,
) -> Option<Vec<Flat>> {
    if s.stops.len() < 2 {
        return None;
    }
    let mut region = into_space(s.matrix, rings)?;
    if let Some([x0, y0, x1, y1]) = s.bbox {
        let window = corners([x0.min(x1), y0.min(y1), x0.max(x1), y0.max(y1)]);
        region = cut(&region, &window, work)?;
    }
    if region.is_empty() {
        return Some(Vec::new());
    }
    let pieces = match (s.kind, s.coords.as_slice()) {
        (PdfGradientKind::Axial, &[x0, y0, x1, y1]) => {
            axial(s, [x0, y0], [x1 - x0, y1 - y0], &region, bands_left, work)?
        }
        (PdfGradientKind::Radial, &[x0, y0, r0, x1, y1, r1]) => {
            radial(s, [[x0, y0], [x1, y1]], [r0, r1], &region, bands_left, work)?
        }
        _ => return None,
    };
    (pieces.len() <= room).then(|| {
        pieces
            .into_iter()
            .map(|(rings, rgb)| Flat {
                rings: into_page(s.matrix, rings),
                rgb,
            })
            .collect()
    })
}

type Pieces = Vec<(Vec<Ring>, [u8; 3])>;

/// The strips of an axial shading from `from` along `axis` over `region`, in gradient space.
fn axial(
    s: &PdfShading,
    from: [f64; 2],
    axis: [f64; 2],
    region: &[Ring],
    bands_left: &mut usize,
    work: &mut u64,
) -> Option<Pieces> {
    let square = axis[0] * axis[0] + axis[1] * axis[1];
    if !(square.is_finite() && square > 0.0) {
        return None;
    }
    // Each point as how far along the axis and how far across it, in axis lengths.
    let along: Vec<[f64; 2]> = region
        .iter()
        .flatten()
        .map(|p| {
            let d = [p[0] - from[0], p[1] - from[1]];
            [
                (d[0] * axis[0] + d[1] * axis[1]) / square,
                (d[1] * axis[0] - d[0] * axis[1]) / square,
            ]
        })
        .collect();
    let [lo, left, hi, right] = bounds(&along);
    let (left, right) = (left - 1.0, right + 1.0);
    let mut spans = Vec::new();
    if s.extend[0] && lo < 0.0 {
        spans.push((lo - 1.0, hi.min(0.0), s.stops[0].rgb));
    }
    let after =
        (s.extend[1] && hi > 1.0).then(|| (lo.max(1.0), hi + 1.0, s.stops[s.stops.len() - 1].rgb));
    if lo.max(0.0) < hi.min(1.0) {
        let most = MAX_BANDS - spans.len() - usize::from(after.is_some());
        spans.extend(bands(&s.stops, lo.max(0.0), hi.min(1.0), most));
    }
    spans.extend(after);
    let mut out: Vec<(f64, f64, [u8; 3])> = Vec::new();
    for span in spans {
        match out.last_mut() {
            Some(last) if last.2 == span.2 && last.1 >= span.0 => last.1 = span.1,
            _ => out.push(span),
        }
    }
    take(bands_left, out.len())?;
    let mut pieces = Pieces::new();
    for (a, b, rgb) in out {
        let at = |t: f64, u: f64| {
            [
                from[0] + t * axis[0] - u * axis[1],
                from[1] + t * axis[1] + u * axis[0],
            ]
        };
        let strip = [at(a, left), at(b, left), at(b, right), at(a, right)];
        let rings = cut(region, &strip, work)?;
        if !rings.is_empty() {
            pieces.push((rings, rgb));
        }
    }
    Some(pieces)
}

/// The rings of a radial shading between the circles at `centres` with `radii` over `region`. Only
/// nested circles are read, where every point lies on one circle of the family.
fn radial(
    s: &PdfShading,
    centres: [[f64; 2]; 2],
    radii: [f64; 2],
    region: &[Ring],
    bands_left: &mut usize,
    work: &mut u64,
) -> Option<Pieces> {
    let apart = (centres[1][0] - centres[0][0]).hypot(centres[1][1] - centres[0][1]);
    let [r0, r1] = radii;
    if !(r0 >= 0.0 && r1 >= 0.0 && r0 != r1 && apart <= (r1 - r0).abs()) {
        return None;
    }
    // The most the shading's matrix stretches a length on its way to the page.
    let [a, b, c, d, _, _] = s.matrix;
    let (square, det) = (a * a + b * b + c * c + d * d, (a * d - b * c).abs());
    let stretch = ((square + (square * square - 4.0 * det * det).max(0.0).sqrt()) / 2.0).sqrt();
    let disk = |t: f64| -> Option<Ring> {
        let r = r0 + (r1 - r0) * t;
        (r > 0.0).then(|| {
            let c: [f64; 2] =
                std::array::from_fn(|i| centres[0][i] + (centres[1][i] - centres[0][i]) * t);
            // The sides that keep the polygon within SAG of the circle: its sagitta is about
            // the radius times half the square of pi over the sides.
            let sides = (std::f64::consts::PI * (r * stretch / (2.0 * SAG)).sqrt()).ceil();
            let sides = (sides as usize).clamp(MIN_SIDES, MAX_SIDES);
            (0..sides)
                .map(|k| {
                    let a = std::f64::consts::TAU * k as f64 / sides as f64;
                    [c[0] + r * a.cos(), c[1] + r * a.sin()]
                })
                .collect()
        })
    };
    // The part of the region inside the circle at `t`, and whether that is all of it.
    let within = |t: f64, work: &mut u64| -> Option<(Vec<Ring>, bool)> {
        let Some(d) = disk(t) else {
            return Some((Vec::new(), false));
        };
        let points: usize = region.iter().map(Vec::len).sum();
        spend(work, points.saturating_mul(d.len()))?;
        let all = region.iter().flatten().all(|p| {
            (0..d.len()).all(|k| {
                let (a, b) = (d[k], d[(k + 1) % d.len()]);
                (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= 0.0
            })
        });
        Some((cut(region, &d, work)?, all))
    };
    let mut pieces = Pieces::new();
    // An extended end covers what lies beyond its circle: outside the larger, inside the smaller.
    let extended = |end: usize, work: &mut u64, pieces: &mut Pieces| -> Option<()> {
        if !s.extend[end] {
            return Some(());
        }
        let rgb = s.stops[if end == 0 { 0 } else { s.stops.len() - 1 }].rgb;
        let (mut rings, all) = within(end as f64, work)?;
        if radii[end] > radii[1 - end] {
            if all {
                return Some(());
            }
            rings.extend_from_slice(region);
        }
        if !rings.is_empty() {
            pieces.push((rings, rgb));
        }
        Some(())
    };
    let ends = usize::from(s.extend[0]) + usize::from(s.extend[1]);
    let spans = bands(&s.stops, 0.0, 1.0, MAX_BANDS - ends);
    take(bands_left, spans.len() + ends)?;
    extended(0, work, &mut pieces)?;
    let mut inner = within(0.0, work)?;
    for (_, to, rgb) in spans {
        let outer = within(to, work)?;
        let last = std::mem::replace(&mut inner, outer);
        let (small, large) = if r1 > r0 {
            (&last, &inner)
        } else {
            (&inner, &last)
        };
        // All of the region inside the smaller circle leaves nothing between the two.
        if !small.1 {
            let rings: Vec<Ring> = small.0.iter().chain(&large.0).cloned().collect();
            if !rings.is_empty() {
                pieces.push((rings, rgb));
            }
        }
    }
    extended(1, work, &mut pieces)?;
    Some(pieces)
}

fn tiling(
    t: &PdfTiling,
    fill: [u8; 3],
    rings: &[Ring],
    room: usize,
    work: &mut u64,
) -> Option<Vec<Flat>> {
    let region = into_space(t.matrix, rings)?;
    let [bx0, by0, bx1, by1] = bounds(region.iter().flatten());
    let [x0, y0, x1, y1] = t.cell;
    let [sx, sy] = t.steps;
    if !(sx > 0.0 && sy > 0.0) {
        return None;
    }
    // The cells whose box overlaps the fill's.
    let first = [
        ((bx0 - x1) / sx).floor() + 1.0,
        ((by0 - y1) / sy).floor() + 1.0,
    ];
    let last = [
        ((bx1 - x0) / sx).ceil() - 1.0,
        ((by1 - y0) / sy).ceil() - 1.0,
    ];
    let count = [0, 1].map(|i| (last[i] - first[i] + 1.0).max(0.0));
    let tiles = count[0] * count[1];
    if tiles.is_nan() || tiles > MAX_TILES {
        return None;
    }
    // No column or no row: the fill lies between cells, however many rows of them it spans.
    if tiles == 0.0 {
        return Some(Vec::new());
    }
    let [a, b, c, d, _, _] = t.matrix;
    let scale = (a * d - b * c).abs().sqrt();
    // The shapes of one cell, in painting order, each cut to the cell box.
    let window = corners(t.cell);
    let mut shapes: Vec<(Ring, [u8; 3])> = Vec::new();
    for primitive in &t.primitives {
        let (own, outlines): (&[u8; 3], Vec<Ring>) = match primitive {
            PdfTilingPrimitive::Polygon { rgb, points, .. } => (rgb, vec![points.clone()]),
            PdfTilingPrimitive::Polyline { rgb, width, points } => {
                let width = if *width > 0.0 {
                    *width
                } else {
                    HAIRLINE / scale
                };
                let quads = points.windows(2).filter_map(|w| {
                    let (p, q) = (w[0], w[1]);
                    let length = (q[0] - p[0]).hypot(q[1] - p[1]);
                    let k = width / 2.0 / length;
                    let n = [-(q[1] - p[1]) * k, (q[0] - p[0]) * k];
                    (length > 0.0).then(|| {
                        vec![
                            [p[0] - n[0], p[1] - n[1]],
                            [q[0] - n[0], q[1] - n[1]],
                            [q[0] + n[0], q[1] + n[1]],
                            [p[0] + n[0], p[1] + n[1]],
                        ]
                    })
                });
                (rgb, quads.collect())
            }
        };
        let rgb = if t.coloured { *own } else { fill };
        for outline in outlines {
            spend(work, outline.len() * 4)?;
            let mut shape = cut_ring(&outline, &window);
            if shape.len() >= 3 {
                if area(&shape) < 0.0 {
                    shape.reverse();
                }
                shapes.push((shape, rgb));
            }
        }
    }
    let whole = match region.as_slice() {
        [one] if convex(one) => {
            let mut one = one.clone();
            if area(&one) < 0.0 {
                one.reverse();
            }
            Some(one)
        }
        _ => None,
    };
    let mut out = Vec::new();
    if shapes.is_empty() {
        return Some(out);
    }
    for row in 0..count[1] as u32 {
        for column in 0..count[0] as u32 {
            let shift = [
                (first[0] + f64::from(column)) * sx,
                (first[1] + f64::from(row)) * sy,
            ];
            for (shape, rgb) in &shapes {
                spend(work, shape.len())?;
                let shape: Ring = shape
                    .iter()
                    .map(|p| [p[0] + shift[0], p[1] + shift[1]])
                    .collect();
                let b = bounds(&shape);
                if b[0] >= bx1 || b[2] <= bx0 || b[1] >= by1 || b[3] <= by0 {
                    continue;
                }
                let met = meet(shape, &region, whole.as_deref(), work)?;
                if met.is_empty() {
                    continue;
                }
                if out.len() >= room {
                    return None;
                }
                out.push(Flat {
                    rings: into_page(t.matrix, met),
                    rgb: *rgb,
                });
            }
        }
    }
    Some(out)
}

/// The part of the counter-clockwise `shape` inside the even-odd `region`, whose one convex ring is
/// `whole` when it is that. A convex shape cuts any region; a concave one is cut by a convex region,
/// or is taken apart from a region whose outline it does not cross. `None` when both are concave and
/// they cross.
fn meet(
    shape: Ring,
    region: &[Ring],
    whole: Option<&[[f64; 2]]>,
    work: &mut u64,
) -> Option<Vec<Ring>> {
    if convex(&shape) {
        return cut(region, &shape, work);
    }
    if let Some(clip) = whole {
        return cut(std::slice::from_ref(&shape), clip, work);
    }
    let mut inner = Vec::new();
    let mut covered = false;
    for ring in region {
        spend(work, ring.len().saturating_mul(shape.len()))?;
        let touches = (0..ring.len()).any(|i| {
            let (p, q) = (ring[i], ring[(i + 1) % ring.len()]);
            (0..shape.len()).any(|j| crosses(p, q, shape[j], shape[(j + 1) % shape.len()]))
        });
        if touches {
            return None;
        }
        if ring.first().is_some_and(|p| inside(&shape, *p)) {
            inner.push(ring.clone());
        } else {
            covered ^= inside(ring, shape[0]);
        }
    }
    if covered {
        inner.push(shape);
    }
    Some(inner)
}

#[cfg(test)]
mod tests {
    use lopdf::{Dictionary, Document, Object, Stream, dictionary};

    use super::*;
    use crate::pvec::{PdfVectorLimits, extract_page_paths_from_bytes};

    fn reals(v: &[f64]) -> Object {
        Object::Array(v.iter().map(|x| Object::Real(*x as f32)).collect())
    }

    /// A shading dictionary of `kind` along `coords`, from `c0` to `c1` in RGB.
    fn ramp(kind: i64, coords: &[f64], c0: [f64; 3], c1: [f64; 3], extend: bool) -> Dictionary {
        dictionary! {
            "ShadingType" => kind,
            "ColorSpace" => "DeviceRGB",
            "Coords" => reals(coords),
            "Extend" => vec![extend.into(), extend.into()],
            "Function" => dictionary! {
                "FunctionType" => 2, "Domain" => reals(&[0.0, 1.0]),
                "C0" => reals(&c0), "C1" => reals(&c1), "N" => 1,
            },
        }
    }

    /// A tiling pattern `(paint type, step, cell content)` with a square cell box of the step.
    fn cell(paint: i64, step: f64, content: &str) -> Stream {
        Stream::new(
            dictionary! {
                "Type" => "Pattern", "PatternType" => 1, "PaintType" => paint, "TilingType" => 1,
                "BBox" => reals(&[0.0, 0.0, step, step]),
                "XStep" => Object::Real(step as f32), "YStep" => Object::Real(step as f32),
                "Resources" => Dictionary::new(),
            },
            content.as_bytes().to_vec(),
        )
    }

    /// The fills of the pattern `/P` over what `path` outlines on a page 200 x 200 pt.
    struct Page(PdfVectorPage);

    impl Page {
        fn new(pattern: impl Into<Object>, content: &str) -> Self {
            let mut doc = Document::with_version("1.5");
            let pattern = match pattern.into() {
                Object::Stream(s) => Object::Reference(doc.add_object(s)),
                shading => {
                    Object::Dictionary(dictionary! { "PatternType" => 2, "Shading" => shading })
                }
            };
            let pages = doc.new_object_id();
            let contents =
                doc.add_object(Stream::new(Dictionary::new(), content.as_bytes().to_vec()));
            let leaf = doc.add_object(dictionary! {
                "Type" => "Page", "Parent" => pages, "Contents" => contents,
                "MediaBox" => vec![0.into(), 0.into(), 200.into(), 200.into()],
                "Resources" => dictionary! { "Pattern" => dictionary! { "P" => pattern } },
            });
            let tree = dictionary! { "Type" => "Pages", "Kids" => vec![leaf.into()], "Count" => 1 };
            doc.objects.insert(pages, Object::Dictionary(tree));
            let catalog = doc.add_object(dictionary! { "Type" => "Catalog", "Pages" => pages });
            doc.trailer.set("Root", catalog);
            let mut bytes = Vec::new();
            doc.save_to(&mut bytes).unwrap();
            Page(extract_page_paths_from_bytes(&bytes, 1, &PdfVectorLimits::default()).unwrap())
        }

        fn rings(&self) -> Vec<Ring> {
            let mut out: Vec<Ring> = Vec::new();
            for segment in &self.0.entities[0].segments {
                match *segment {
                    crate::pvec::PdfPathSegment::MoveTo(p) => out.push(vec![p]),
                    crate::pvec::PdfPathSegment::LineTo(p) => out.last_mut().unwrap().push(p),
                    _ => {}
                }
            }
            out
        }

        fn paint(&self, room: usize, work: &mut u64) -> Option<Vec<Flat>> {
            let mut bands = MAX_ALL_BANDS;
            paint(
                &self.0.entities[0],
                &self.0,
                &self.rings(),
                room,
                &mut bands,
                work,
            )
        }

        fn fills(&self) -> Vec<Flat> {
            let mut work = MAX_WORK;
            self.paint(usize::MAX, &mut work).expect("drawn")
        }
    }

    const FILL: &str = "/Pattern cs /P scn ";

    fn filled(pattern: impl Into<Object>, path: &str) -> Page {
        Page::new(pattern, &format!("{FILL}{path} f*"))
    }

    /// The colours of the fills that cover `p`, in painting order.
    fn at(fills: &[Flat], p: [f64; 2]) -> Vec<[u8; 3]> {
        fills
            .iter()
            .filter(|f| f.rings.iter().filter(|r| inside(r, p)).count() % 2 == 1)
            .map(|f| f.rgb)
            .collect()
    }

    const BLACK: [f64; 3] = [0.0, 0.0, 0.0];
    const WHITE: [f64; 3] = [1.0, 1.0, 1.0];
    const RED: [f64; 3] = [1.0, 0.0, 0.0];

    #[test]
    fn issue_1742_a_black_to_white_ramp_stops_at_64_bands() {
        let p = filled(
            ramp(2, &[0.0, 0.0, 200.0, 0.0], BLACK, WHITE, false),
            "0 0 200 100 re",
        );
        let fills = p.fills();
        assert_eq!(fills.len(), 64);
        let greys: Vec<u8> = fills.iter().map(|f| f.rgb[0]).collect();
        assert!(greys.windows(2).all(|w| w[0] < w[1]), "{greys:?}");
        for k in 0..100 {
            let x = 0.7 + 2.0 * f64::from(k);
            let here = at(&fills, [x, 50.3]);
            assert_eq!(here.len(), 1, "one band at {x}");
            assert!(
                (f64::from(here[0][0]) - x / 200.0 * 255.0).abs() <= 3.0,
                "{x} {here:?}"
            );
        }
    }

    #[test]
    fn issue_1742_the_extended_ends_count_among_the_64_bands() {
        let p = filled(
            ramp(2, &[50.0, 0.0, 150.0, 0.0], BLACK, WHITE, true),
            "0 0 200 100 re",
        );
        let fills = p.fills();
        assert!(fills.len() <= 64 && fills.len() >= 62, "{}", fills.len());
        assert_eq!(at(&fills, [10.0, 50.3]), [[0, 0, 0]]);
        assert_eq!(at(&fills, [190.0, 50.3]), [[255, 255, 255]]);
    }

    #[test]
    fn issue_1742_without_extend_nothing_is_painted_beyond_the_axis() {
        let p = filled(
            ramp(2, &[50.0, 0.0, 150.0, 0.0], BLACK, WHITE, false),
            "0 0 200 100 re",
        );
        let fills = p.fills();
        assert!(at(&fills, [10.0, 50.3]).is_empty());
        assert!(at(&fills, [190.0, 50.3]).is_empty());
        assert_eq!(at(&fills, [100.2, 50.3]).len(), 1);
    }

    #[test]
    fn issue_1742_a_flat_ramp_takes_few_bands() {
        let p = filled(
            ramp(2, &[0.0, 0.0, 200.0, 0.0], [0.2; 3], [0.24; 3], false),
            "0 0 200 100 re",
        );
        let n = p.fills().len();
        assert!((1..=4).contains(&n), "{n}");
    }

    #[test]
    fn issue_1742_bands_follow_a_turned_axis_and_keep_an_even_odd_hole() {
        let p = filled(
            ramp(2, &[0.0, 0.0, 100.0, 100.0], BLACK, RED, true),
            "0 0 100 100 re 30 30 40 40 re",
        );
        let fills = p.fills();
        assert!(at(&fills, [50.1, 50.3]).is_empty(), "the hole");
        for q in [[10.0, 15.3], [90.0, 80.2], [10.0, 90.4], [150.0, 50.0]] {
            let n = usize::from(q[0] < 100.0);
            assert_eq!(at(&fills, q).len(), n, "{q:?}");
        }
        // Points on one line across the axis take one colour.
        assert_eq!(at(&fills, [10.0, 90.0]), at(&fills, [90.1, 10.1]));
    }

    #[test]
    fn issue_1742_a_radial_shading_becomes_rings_that_do_not_overlap() {
        let p = filled(
            ramp(
                3,
                &[100.0, 100.0, 0.0, 100.0, 100.0, 50.0],
                BLACK,
                WHITE,
                false,
            ),
            "0 0 200 200 re",
        );
        let fills = p.fills();
        assert!(fills.len() <= 64 && fills.len() > 30, "{}", fills.len());
        for r in [1.3, 10.7, 25.2, 49.0] {
            let here = at(&fills, [100.0 + r * 0.6, 100.0 + r * 0.8]);
            assert_eq!(here.len(), 1, "{r}");
            assert!(
                (f64::from(here[0][0]) - r / 50.0 * 255.0).abs() <= 4.0,
                "{r} {here:?}"
            );
        }
        assert!(at(&fills, [160.0, 100.3]).is_empty(), "no extend");
    }

    #[test]
    fn issue_1742_a_radial_shading_extends_outward_and_shrinks_too() {
        let grow = filled(
            ramp(
                3,
                &[100.0, 100.0, 20.0, 110.0, 100.0, 60.0],
                BLACK,
                WHITE,
                true,
            ),
            "0 0 200 200 re",
        );
        let fills = grow.fills();
        assert!(fills.len() <= 64, "{}", fills.len());
        assert_eq!(at(&fills, [100.3, 100.1]), [[0, 0, 0]]);
        assert_eq!(at(&fills, [3.0, 3.1]), [[255, 255, 255]]);
        let shrink = filled(
            ramp(
                3,
                &[100.0, 100.0, 60.0, 100.0, 100.0, 20.0],
                BLACK,
                WHITE,
                true,
            ),
            "0 0 200 200 re",
        );
        let fills = shrink.fills();
        assert_eq!(at(&fills, [100.3, 100.1]), [[255, 255, 255]]);
        assert_eq!(at(&fills, [3.0, 3.1]), [[0, 0, 0]]);
        let mid = at(&fills, [140.2, 100.1]);
        assert_eq!(mid.len(), 1);
        assert!(mid[0][0].abs_diff(128) <= 6, "{mid:?}");
    }

    #[test]
    fn issue_1742_a_fill_over_the_bands_left_is_not_drawn_and_spends_none() {
        for coords in [
            &[0.0, 0.0, 200.0, 0.0][..],
            &[100.0, 100.0, 0.0, 100.0, 100.0, 150.0],
        ] {
            let kind = if coords.len() == 4 { 2 } else { 3 };
            let p = filled(ramp(kind, coords, BLACK, WHITE, false), "0 0 200 200 re");
            let paint = |bands: &mut usize| {
                paint(
                    &p.0.entities[0],
                    &p.0,
                    &p.rings(),
                    usize::MAX,
                    bands,
                    &mut { MAX_WORK },
                )
            };
            let mut bands = 63;
            assert!(paint(&mut bands).is_none());
            assert_eq!(bands, 63);
            let mut bands = 70;
            assert!(paint(&mut bands).is_some());
            assert_eq!(bands, 6);
        }
    }

    #[test]
    fn issue_1742_radial_circles_that_are_not_nested_are_not_drawn() {
        let p = filled(
            ramp(
                3,
                &[20.0, 100.0, 10.0, 180.0, 100.0, 20.0],
                BLACK,
                WHITE,
                true,
            ),
            "0 0 200 200 re",
        );
        assert!(p.paint(usize::MAX, &mut { MAX_WORK }).is_none());
    }

    /// A red square of half the step in each cell.
    fn dots(step: f64) -> Stream {
        cell(
            1,
            step,
            &format!("1 0 0 rg 0 0 {h} {h} re f", h = step / 2.0),
        )
    }

    #[test]
    fn issue_1742_4096_tiles_are_drawn_and_one_column_more_is_not() {
        let at_cap = filled(dots(2.0), "0 0 128 128 re");
        assert_eq!(at_cap.fills().len(), 4096);
        let over = filled(dots(2.0), "0 0 130 128 re");
        assert!(over.paint(usize::MAX, &mut { MAX_WORK }).is_none());
    }

    #[test]
    fn issue_1742_a_long_fill_between_two_columns_of_cells_costs_nothing() {
        let mut gapped = cell(1, 1.0, "1 0 0 rg 0 0 1 1 re f");
        gapped.dict.set("XStep", Object::Real(10.0));
        let p = filled(gapped, "2 0 1 1000000000 re");
        assert_eq!(
            p.paint(usize::MAX, &mut { MAX_WORK }).map(|f| f.len()),
            Some(0)
        );
    }

    #[test]
    fn issue_1742_a_fill_over_the_room_left_is_not_drawn() {
        let p = filled(dots(10.0), "0 0 50 50 re");
        assert_eq!(p.paint(25, &mut { MAX_WORK }).map(|f| f.len()), Some(25));
        assert!(p.paint(24, &mut { MAX_WORK }).is_none());
    }

    #[test]
    fn issue_1742_a_fill_over_the_work_left_is_not_drawn_and_spends_it() {
        for p in [
            filled(dots(10.0), "0 0 50 50 re"),
            filled(
                ramp(2, &[0.0, 0.0, 50.0, 0.0], BLACK, WHITE, false),
                "0 0 50 50 re",
            ),
        ] {
            let mut work = 100;
            assert!(p.paint(usize::MAX, &mut work).is_none());
            assert_eq!(work, 0);
        }
    }

    #[test]
    fn issue_1742_tiles_are_cut_to_the_fill_and_to_the_cell_box() {
        // A cell 10 pt square holding a square that overhangs its box.
        let p = filled(cell(1, 10.0, "1 0 0 rg 5 5 20 20 re f"), "2 2 25 25 re");
        let fills = p.fills();
        assert_eq!(at(&fills, [7.1, 7.3]), [[255, 0, 0]]);
        assert!(at(&fills, [12.1, 12.3]).is_empty(), "past the cell box");
        assert_eq!(at(&fills, [17.1, 17.3]), [[255, 0, 0]]);
        assert!(at(&fills, [27.5, 27.4]).is_empty(), "past the fill");
    }

    #[test]
    fn issue_1742_an_uncoloured_cell_takes_the_colour_of_the_fill() {
        let p = Page::new(
            cell(2, 10.0, "0 0 5 5 re f"),
            "/CS cs 0 1 0 /P scn 0 0 20 20 re f",
        );
        let fills = p.fills();
        assert_eq!(fills.len(), 4);
        assert!(fills.iter().all(|f| f.rgb == [0, 255, 0]));
    }

    #[test]
    fn issue_1742_a_cell_stroke_becomes_a_quad_of_its_width() {
        let p = filled(cell(1, 10.0, "0 0 1 RG 2 w 0 5 m 10 5 l S"), "0 0 20 10 re");
        let fills = p.fills();
        assert_eq!(fills.len(), 2);
        assert_eq!(at(&fills, [3.0, 5.9]), [[0, 0, 255]]);
        assert!(at(&fills, [3.0, 6.1]).is_empty());
    }

    #[test]
    fn issue_1742_a_concave_shape_needs_a_convex_fill_or_one_it_does_not_cross() {
        const ELL: &str = "1 0 0 rg 1 1 m 9 1 l 9 3 l 3 3 l 3 9 l 1 9 l f";
        // A convex fill cuts the concave shape.
        let p = filled(cell(1, 10.0, ELL), "0 0 2 10 re");
        assert_eq!(at(&p.fills(), [1.5, 5.0]).len(), 1);
        // A concave fill that holds the shape whole keeps it.
        let held = filled(cell(1, 50.0, ELL), "0 0 m 30 0 l 30 30 l 15 15 l 0 30 l h");
        assert_eq!(at(&held.fills(), [2.0, 5.0]).len(), 1);
        // One that crosses it refuses.
        let crossed = filled(cell(1, 10.0, ELL), "0 0 m 30 0 l 2 2 l 0 30 l h");
        assert!(crossed.paint(usize::MAX, &mut { MAX_WORK }).is_none());
    }
}
