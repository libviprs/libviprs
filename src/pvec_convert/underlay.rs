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
//! the way a stroke's is (monochrome, contrast, then fade; pictures pixel by pixel). The entity's
//! clip cuts a fill when it is convex and keeps the inside; any other clip keeps a fill it does not
//! touch and leaves out one it cuts, and a picture is cut by it pixel by pixel.
//!
//! Everything is handed on in the order the page paints it, and the plot gives a fill no edge of
//! its own.
//!
//! The page's own clip paths apply too, each under its winding rule. They cut strokes exactly, cut a
//! fill when the clip is one convex ring (otherwise it is kept, dropped, or left out when the clip
//! goes through it) and cut a picture pixel by pixel. A form's `/BBox` cuts everything the form
//! paints the same way.
//!
//! A run of text a clip leaves wholly inside is drawn, one wholly outside is not, and one a clip
//! goes through keeps the whole characters that are inside, placed by the advances of the plot's
//! own font fitted to the run's length. No glyph outline is cut, and a clip to the shapes of text
//! (`Tr` 4 to 7) is not applied, which a path painted under one says.
//!
//! A fill painted with an axial or radial shading pattern or a tiling pattern becomes flat fills
//! (bands, or the cell repeated), shaded and clipped like any other, within the caps of
//! `underlay_paint`. A shading painted with `sh`, a function or mesh shading, a tiling cell that shows
//! text or a picture, any other pattern the reader does not read and a soft mask are not drawn, and
//! non-zero overlaps are drawn even-odd. The plot says `underlay-content-not-drawn` for all of
//! these and for whatever was left out, a run of text cut short included.

use std::collections::BTreeMap;
use std::path::Path;

use super::dwg_image::MAX_FILE_BYTES;
use super::underlay_paint::{self, Flat};
use crate::cad::plot_files::PlotFileError;
use crate::cad::support_files::{Lookup, SupportDir};
use crate::pvec::dwg_acadrust::run_advance;
use crate::pvec::pdf_image::{PdfImageError, decode_for_placement};
use crate::pvec::{
    PdfFillRule, PdfPathSegment, PdfVectorError, PdfVectorLimits, RawGeometry, RawVertex,
    UnderlayFact, extract_page_paths_from_bytes, pdf_layers::pdf_manifest,
};

/// The most polylines one underlay adds to a sheet.
const MAX_POLYLINES: usize = 100_000;
/// The chords a Bezier is cut into.
const CHORDS: usize = 12;
/// The most work the page's clips (and the cutting of text) take for one underlay, in points tested
/// against clip edges. What would take more is left out.
const MAX_CLIP_WORK: u64 = 50_000_000;
/// How near, in page points, a point is to a clip's edge to be on it, which counts as inside.
const ON_EDGE: f64 = 1e-6;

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

/// What an underlay's page draws: what it paints, and whether the page holds more than that.
pub(super) struct Drawn {
    /// The strokes, fills, text and pictures, in the order the page paints them.
    pub parts: Vec<Part>,
    /// The file's size, which counts against the drawing's total.
    pub bytes: u64,
    /// The PDF has optional content, whose layer overrides are not applied.
    pub layers: bool,
    /// Something on the page is not drawn as it is: an `sh` paint, a pattern that is not read or over
    /// a cap, a soft-masked fill, a fill or text a limit or the
    /// plot's choice (texts, fills) leaves out, a fill a clip that is not convex cuts, part of a run
    /// of text a clip goes through, a picture the bake refuses.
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

/// The parts of the polyline `points` (closed when `closed`) that `keep` wants, cut where they cross
/// an edge of `rings` and asked at the middle of each part, each as its own run of points.
fn clip_polyline(
    points: &[[f64; 2]],
    closed: bool,
    rings: &[Vec<[f64; 2]>],
    mut keep: impl FnMut([f64; 2]) -> bool,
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
        let edges = rings
            .iter()
            .flat_map(|r| r.iter().zip(r.iter().cycle().skip(1)));
        for (e, f) in edges {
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
            // The end of the segment as it is, so that the next segment goes on from the same point.
            let at = |t: f64| {
                if t == 1.0 {
                    b
                } else {
                    [a[0] + d[0] * t, a[1] + d[1] * t]
                }
            };
            let mid = at((w[0] + w[1]) / 2.0);
            if !keep(mid) {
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

/// One thing the page paints, in the drawing's coordinates.
pub(super) enum Part {
    /// A stroke, with its colour (the page's own, faded and greyed as the entity says).
    Stroke(RawGeometry, [u8; 3]),
    /// A filled region, even-odd.
    Fill(Fill),
    /// A run of text.
    Text(Text),
    /// A picture.
    Picture(Picture),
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

/// Whether the polygon turns one way only, and goes round once (a pentagram turns one way and goes
/// round twice).
pub(super) fn convex(poly: &[[f64; 2]]) -> bool {
    let mut corners = poly.to_vec();
    corners.dedup();
    if corners.len() > 1 && corners.first() == corners.last() {
        corners.pop();
    }
    let n = corners.len();
    let (mut sign, mut turned) = (0.0f64, 0.0f64);
    for i in 0..n {
        let (a, b, c) = (corners[i], corners[(i + 1) % n], corners[(i + 2) % n]);
        let (u, v) = ([b[0] - a[0], b[1] - a[1]], [c[0] - b[0], c[1] - b[1]]);
        let mut z = u[0] * v[1] - u[1] * v[0];
        // The chords of a straight Bezier turn by rounding only.
        if z.abs() <= 1e-9 * u[0].hypot(u[1]) * v[0].hypot(v[1]) {
            z = 0.0;
        }
        if z != 0.0 {
            if sign != 0.0 && z.signum() != sign {
                return false;
            }
            sign = z.signum();
        }
        turned += z.atan2(u[0] * v[0] + u[1] * v[1]);
    }
    sign == 0.0 || (turned.abs() - std::f64::consts::TAU).abs() < 1e-6
}

/// `[x0, y0, x1, y1]` around the points, inside out when there are none.
fn bounds<'a>(points: impl IntoIterator<Item = &'a [f64; 2]>) -> [f64; 4] {
    let none = [
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    ];
    points.into_iter().fold(none, |b, p| {
        [
            b[0].min(p[0]),
            b[1].min(p[1]),
            b[2].max(p[0]),
            b[3].max(p[1]),
        ]
    })
}

/// Whether `p` is within [`ON_EDGE`] of an edge of `rings`.
fn on_edge(rings: &[Vec<[f64; 2]>], p: [f64; 2]) -> bool {
    rings.iter().any(|r| {
        r.iter().zip(r.iter().cycle().skip(1)).any(|(a, b)| {
            let d = [b[0] - a[0], b[1] - a[1]];
            let long = d[0] * d[0] + d[1] * d[1];
            let t = if long > 0.0 {
                (((p[0] - a[0]) * d[0] + (p[1] - a[1]) * d[1]) / long).clamp(0.0, 1.0)
            } else {
                0.0
            };
            (p[0] - a[0] - d[0] * t).hypot(p[1] - a[1] - d[1] * t) <= ON_EDGE
        })
    })
}

/// Whether `rings` cover `p`, by the even-odd rule or the non-zero one.
fn covers(rings: &[Vec<[f64; 2]>], p: [f64; 2], even_odd: bool) -> bool {
    if even_odd {
        return rings.iter().filter(|r| inside(r, p)).count() % 2 == 1;
    }
    let mut winding = 0i64;
    for r in rings {
        for (a, b) in r.iter().zip(r.iter().cycle().skip(1)) {
            if (a[1] > p[1]) != (b[1] > p[1])
                && p[0] < (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]) + a[0]
            {
                winding += if b[1] > a[1] { 1 } else { -1 };
            }
        }
    }
    winding != 0
}

/// A clip in force on the page, in page space: its rings under its winding rule. A clip with no
/// ring that encloses anything leaves nothing.
struct Region {
    rings: Vec<Vec<[f64; 2]>>,
    even_odd: bool,
    /// One ring that is convex, which cuts a fill exactly.
    convex: bool,
    bounds: [f64; 4],
    edges: usize,
}

impl Region {
    fn new(rings: impl IntoIterator<Item = Vec<[f64; 2]>>, even_odd: bool) -> Self {
        let rings: Vec<Vec<[f64; 2]>> = rings
            .into_iter()
            .filter_map(|mut r| {
                let same = |a: [f64; 2], b: [f64; 2]| (a[0] - b[0]).hypot(a[1] - b[1]) <= ON_EDGE;
                r.dedup_by(|a, b| same(*a, *b));
                while r.len() > 1 && same(r[0], r[r.len() - 1]) {
                    r.pop();
                }
                let [x0, y0, x1, y1] = bounds(&r);
                (r.len() >= 3 && x1 - x0 > ON_EDGE && y1 - y0 > ON_EDGE).then_some(r)
            })
            .collect();
        Region {
            even_odd,
            convex: rings.len() == 1 && convex(&rings[0]),
            bounds: bounds(rings.iter().flatten()),
            edges: rings.iter().map(Vec::len).sum(),
            rings,
        }
    }

    /// Whether `p` is inside the clip or on its edge.
    fn holds(&self, p: [f64; 2]) -> bool {
        !self.misses([p[0], p[1], p[0], p[1]])
            && (on_edge(&self.rings, p) || covers(&self.rings, p, self.even_odd))
    }

    /// Whether the box `b` is clear of the clip's.
    fn misses(&self, b: [f64; 4]) -> bool {
        self.rings.is_empty()
            || b[0] > self.bounds[2] + ON_EDGE
            || b[1] > self.bounds[3] + ON_EDGE
            || b[2] < self.bounds[0] - ON_EDGE
            || b[3] < self.bounds[1] - ON_EDGE
    }

    /// Takes the work of testing `points` against this clip out of `work`, false when it is not
    /// there to take.
    fn charge(&self, points: usize, work: &mut u64) -> bool {
        let cost = (points as u64).saturating_mul(self.edges.max(1) as u64);
        match work.checked_sub(cost) {
            Some(left) => {
                *work = left;
                true
            }
            None => false,
        }
    }

    /// Where the closed rings `item` (even-odd) lie: wholly inside the clip, wholly outside it, or
    /// `None` when its edge goes through them.
    fn relate(&self, item: &[Vec<[f64; 2]>]) -> Option<bool> {
        if self.misses(bounds(item.iter().flatten())) {
            return Some(false);
        }
        fn edges(rings: &[Vec<[f64; 2]>]) -> impl Iterator<Item = ([f64; 2], [f64; 2])> + '_ {
            rings
                .iter()
                .flat_map(|r| r.iter().copied().zip(r.iter().copied().cycle().skip(1)))
        }
        // How far `p` is to the left of the line a-b.
        let side = |a: [f64; 2], b: [f64; 2], p: [f64; 2]| {
            let d = [b[0] - a[0], b[1] - a[1]];
            let long = d[0].hypot(d[1]);
            if long > 0.0 {
                (d[0] * (p[1] - a[1]) - d[1] * (p[0] - a[0])) / long
            } else {
                0.0
            }
        };
        let apart = |x: f64, y: f64| (x > ON_EDGE && y < -ON_EDGE) || (x < -ON_EDGE && y > ON_EDGE);
        let crossed = edges(item).any(|(a, b)| {
            edges(&self.rings).any(|(c, d)| {
                apart(side(a, b, c), side(a, b, d)) && apart(side(c, d, a), side(c, d, b))
            })
        });
        // A corner or the middle of an edge of the clip inside the item: the clip runs through it.
        let through = |p: [f64; 2]| covers(item, p, true) && !on_edge(item, p);
        if crossed
            || edges(&self.rings)
                .any(|(c, d)| through(c) || through([(c[0] + d[0]) / 2.0, (c[1] + d[1]) / 2.0]))
        {
            return None;
        }
        let (mut within, mut without) = (false, false);
        for (a, b) in edges(item) {
            for p in [a, [(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0]] {
                if !self.holds(p) {
                    without = true;
                } else if !on_edge(&self.rings, p) {
                    within = true;
                }
            }
        }
        match (within, without) {
            (true, true) => None,
            (true, false) => Some(true),
            (false, true) => Some(false),
            // All of it on the edge: the middle of the first ring says which side.
            (false, false) => {
                let ring = item.first()?;
                let n = ring.len() as f64;
                let sum = ring
                    .iter()
                    .fold([0.0, 0.0], |s, p| [s[0] + p[0], s[1] + p[1]]);
                Some(self.holds([sum[0] / n, sum[1] / n]))
            }
        }
    }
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

/// Moves a walk over the forms to `at`, leaving in `open` those painting it. `range` gives a form's
/// range, `None` past the last form; ranges nest and their starts never go down.
fn forms_at(
    range: impl Fn(usize) -> Option<(u64, u64)>,
    at: u64,
    open: &mut Vec<usize>,
    next: &mut usize,
) {
    while range(*next).is_some_and(|r| r.0 <= at) {
        open.push(*next);
        *next += 1;
    }
    open.retain(|&f| range(f).is_some_and(|r| r.1 > at));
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
    // The page's own clips, by the sequence of the path that set each, and the boxes of its forms.
    let page_clips: BTreeMap<u64, Region> = page
        .entities
        .iter()
        .filter_map(|e| {
            let rule = e.clip?;
            let rings = subpaths(&e.segments).into_iter().map(|(r, _)| r);
            Some((
                e.provenance.sequence,
                Region::new(rings, rule == PdfFillRule::EvenOdd),
            ))
        })
        .collect();
    let form_boxes: Vec<Region> = page
        .form_clips
        .iter()
        .map(|f| Region::new([f.corners.to_vec()], false))
        .collect();
    // The entity's clip as a region, for the text and the pattern fills it goes through.
    let entity_clip = (clip.len() >= 3).then(|| Region::new([clip.clone()], true));
    let mut work = MAX_CLIP_WORK;
    let mut paint_work = underlay_paint::MAX_WORK;
    let mut bands_left = underlay_paint::MAX_ALL_BANDS;
    // The strokes and fills, each with the sequence of its path.
    let mut paths: Vec<(u64, Part)> = Vec::new();
    let mut strokes = 0usize;
    let mut left_out = false;
    // Adds the pieces of a run that the entity's clip keeps, and says whether the cap on strokes
    // left one out.
    let emit = |run: Vec<[f64; 2]>,
                closed: bool,
                rgb: [u8; 3],
                sequence: u64,
                strokes: &mut usize,
                paths: &mut Vec<(u64, Part)>| {
        if run.len() < 2 {
            return false;
        }
        let pieces: Vec<(Vec<[f64; 2]>, bool)> = if clip.len() >= 3 {
            let kept = |mid| inside(&clip, mid) != fact.clip_inverted;
            clip_polyline(&run, closed, std::slice::from_ref(&clip), kept)
                .into_iter()
                .map(|r| (r, false))
                .collect()
        } else {
            vec![(run, closed)]
        };
        for (piece, closed) in pieces {
            if *strokes >= MAX_POLYLINES {
                return true;
            }
            *strokes += 1;
            let line = RawGeometry::Polyline {
                vertices: piece.into_iter().map(to_world).collect(),
                closed,
                elevation: fact.elevation,
                normal: [0.0, 0.0, 1.0],
            };
            paths.push((sequence, Part::Stroke(line, rgb)));
        }
        false
    };
    let mut filled = 0usize;
    // Fills and text share one cap. The page's runs of text keep their room, so a fill takes what they
    // leave, and all of it when texts are off.
    let text_room = if texts { page.texts.len() } else { 0 };
    // The forms painting the entity at hand.
    let mut open_forms: Vec<usize> = Vec::new();
    let mut next_form = 0;
    let path_range = |f: usize| {
        page.form_clips
            .get(f)
            .map(|c| (c.first_sequence, c.end_sequence))
    };
    // The same ranges as the runs of text and the pictures are counted.
    let order_range = |f: usize| {
        page.form_clips
            .get(f)
            .map(|c| (c.first_paint_order, c.end_paint_order))
    };
    'entities: for entity in &page.entities {
        let sequence = entity.provenance.sequence;
        forms_at(path_range, sequence, &mut open_forms, &mut next_form);
        // A clip to the shapes of text is not computed, so what is painted under one is not cut.
        left_out |= entity.text_clipped && (entity.paint.fill.is_some() || entity.paint.stroke);
        let in_force: Vec<&Region> = entity
            .active_clips
            .iter()
            .filter_map(|s| page_clips.get(s))
            .chain(open_forms.iter().map(|&f| &form_boxes[f]))
            .collect();
        // The fill rule is not read: every fill is drawn even-odd.
        if entity.paint.fill.is_some() {
            if !fills {
                left_out = true;
            } else {
                let mut rings: Vec<Vec<[f64; 2]>> = subpaths(&entity.segments)
                    .into_iter()
                    .map(|(r, _)| r)
                    .filter(|r| r.len() >= 3)
                    .collect();
                // The page's clips first. A convex one cuts the rings; any other keeps or drops
                // them whole, and a fill it goes through is left out.
                for region in &in_force {
                    if rings.is_empty() || region.misses(bounds(rings.iter().flatten())) {
                        rings.clear();
                        break;
                    }
                    if !region.charge(rings.iter().map(Vec::len).sum(), &mut work) {
                        left_out = true;
                        rings.clear();
                    } else if region.convex {
                        let mut poly = region.rings[0].clone();
                        if area(&poly) < 0.0 {
                            poly.reverse();
                        }
                        rings = rings
                            .iter()
                            .map(|r| cut_ring(r, &poly))
                            .filter(|r| r.len() >= 3 && area(r).abs() > ON_EDGE)
                            .collect();
                    } else {
                        match region.relate(&rings) {
                            Some(true) => {}
                            Some(false) => rings.clear(),
                            None => {
                                left_out = true;
                                rings.clear();
                            }
                        }
                    }
                }
                if rings.is_empty() {
                    // Nothing of it is left to fill.
                } else if entity.soft_masked || entity.pattern_unread {
                    // A soft mask is not evaluated, and a pattern that is not read has no colour
                    // that would stand for it.
                    left_out = true;
                } else {
                    // A flat fill is itself, a pattern the flat fills that paint it.
                    let room = MAX_CONTENT.saturating_sub(filled + text_room);
                    let patterned = entity.fill_pattern.is_some();
                    let painted = if patterned {
                        underlay_paint::paint(
                            entity,
                            &page,
                            &rings,
                            room,
                            &mut bands_left,
                            &mut paint_work,
                        )
                    } else {
                        (room > 0).then(|| {
                            vec![Flat {
                                rings,
                                rgb: entity.fill_colour,
                            }]
                        })
                    };
                    left_out |= painted.is_none();
                    for Flat { rings, rgb } in painted.into_iter().flatten() {
                        // The bands and cells of a pattern are many, so the entity's clip is paid
                        // for out of the same work as the page's.
                        if let Some(region) = entity_clip.as_ref().filter(|_| patterned)
                            && !region.charge(rings.iter().map(Vec::len).sum(), &mut work)
                        {
                            left_out = true;
                            break;
                        }
                        let [r, g, b] = shade(rgb, fact);
                        let rgba = [r, g, b, entity.fill_alpha];
                        if clip.len() < 3 {
                            if !rings.is_empty() {
                                filled += 1;
                                paths.push((
                                    sequence,
                                    Part::Fill(Fill {
                                        rings: rings
                                            .iter()
                                            .map(|r| r.iter().map(|p| w2(*p)).collect())
                                            .collect(),
                                        rgba,
                                    }),
                                ));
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
                                filled += 1;
                                paths.push((
                                    sequence,
                                    Part::Fill(Fill {
                                        rings: cut
                                            .iter()
                                            .map(|r| r.iter().map(|p| w2(*p)).collect())
                                            .collect(),
                                        rgba,
                                    }),
                                ));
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
                            }) || rings.iter().filter(|r| inside(r, clip[0])).count()
                                % 2
                                == 1;
                            if cuts {
                                left_out = true;
                            } else if rings.first().is_some_and(|r| keeps(r[0])) {
                                filled += 1;
                                paths.push((
                                    sequence,
                                    Part::Fill(Fill {
                                        rings: rings
                                            .iter()
                                            .map(|r| r.iter().map(|p| w2(*p)).collect())
                                            .collect(),
                                        rgba,
                                    }),
                                ));
                            }
                        }
                    }
                }
            }
        }
        if !entity.paint.stroke {
            continue;
        }
        let rgb = shade(entity.stroke_colour, fact);
        for (run, closed) in subpaths(&entity.segments) {
            if run.len() < 2 {
                continue;
            }
            // The underlay has all the strokes it may add: this one and the rest are left out.
            if strokes >= MAX_POLYLINES {
                left_out = true;
                break 'entities;
            }
            let mut pieces = vec![(run, closed)];
            for region in &in_force {
                let mut kept: Vec<(Vec<[f64; 2]>, bool)> = Vec::new();
                for (run, closed) in pieces {
                    if region.misses(bounds(&run)) {
                        continue;
                    }
                    if !region.charge(run.len(), &mut work) {
                        left_out = true;
                        continue;
                    }
                    if region.convex && run.iter().all(|p| region.holds(*p)) {
                        kept.push((run, closed));
                        continue;
                    }
                    let mut spent = false;
                    let mut parts = clip_polyline(&run, closed, &region.rings, |mid| {
                        spent |= !region.charge(1, &mut work);
                        !spent && region.holds(mid)
                    });
                    if spent {
                        left_out = true;
                    } else if closed
                        && parts.len() == 1
                        && parts[0].len() == run.len() + 1
                        && parts[0].first() == parts[0].last()
                    {
                        // A closed run the clip does not cut stays closed.
                        parts[0].pop();
                        kept.extend(parts.into_iter().map(|p| (p, true)));
                    } else {
                        kept.extend(parts.into_iter().map(|p| (p, false)));
                    }
                }
                pieces = kept;
            }
            for (run, closed) in pieces {
                left_out |= emit(run, closed, rgb, sequence, &mut strokes, &mut paths);
            }
        }
    }
    // A shading painted with `sh` is not drawn: the reader does not record the alpha it is painted
    // with. Nor is a shading or a tiling cell the reader does not read, and both are said.
    left_out |=
        !page.shading_ops.is_empty() || page.shadings_not_sampled > 0 || page.tilings_not_read > 0;
    // The runs of text and the pictures, each with the count of paths painted before it and its
    // place among the two.
    let mut runs: Vec<(u64, u64, Part)> = Vec::new();
    let (mut open_forms, mut next_form) = (Vec::new(), 0);
    for run in &page.texts {
        forms_at(
            order_range,
            run.paint_order,
            &mut open_forms,
            &mut next_form,
        );
        if !texts {
            left_out = true;
            continue;
        }
        if run.text.trim().is_empty() {
            continue;
        }
        let scale = (a * d - b * c).abs().sqrt();
        let height = run.cap_height * scale;
        if !(height.is_finite() && height > 0.0) {
            left_out = true;
            continue;
        }
        // Each clip on the run, and the side of it that is kept.
        let in_force: Vec<(&Region, bool)> = run
            .active_clips
            .iter()
            .filter_map(|s| page_clips.get(s))
            .chain(open_forms.iter().map(|&f| &form_boxes[f]))
            .map(|r| (r, true))
            .chain(entity_clip.iter().map(|r| (r, !fact.clip_inverted)))
            .collect();
        let along = [run.end[0] - run.start[0], run.end[1] - run.start[1]];
        let point = |f: f64| [run.start[0] + along[0] * f, run.start[1] + along[1] * f];
        let long = along[0].hypot(along[1]);
        let up = if long > 0.0 {
            [
                -along[1] / long * run.cap_height,
                along[0] / long * run.cap_height,
            ]
        } else {
            [0.0, run.cap_height]
        };
        // The box of the run from one fraction of its length to another, baseline to cap height.
        let boxed = |from: f64, to: f64| {
            let (p, q) = (point(from), point(to));
            [vec![
                p,
                q,
                [q[0] + up[0], q[1] + up[1]],
                [p[0] + up[0], p[1] + up[1]],
            ]]
        };
        let (mut whole, mut gone) = (true, false);
        for &(region, side) in &in_force {
            if !region.charge(4, &mut work) {
                (left_out, gone) = (true, true);
                break;
            }
            match region.relate(&boxed(0.0, 1.0)) {
                Some(within) if within == side => {}
                Some(_) => {
                    gone = true;
                    break;
                }
                None => whole = false,
            }
        }
        if gone {
            continue;
        }
        // The parts drawn, each with where it starts and ends as fractions of the run.
        let mut parts: Vec<(String, f64, f64)> = Vec::new();
        if whole {
            parts.push((run.text.clone(), 0.0, 1.0));
        } else {
            // The clip goes through the run: the whole characters on the kept side, placed by the
            // plot font's advances fitted to the run's length.
            left_out = true;
            let total = run_advance(&run.text);
            let (mut done, mut joins) = (0.0, false);
            for ch in run.text.chars() {
                let next = done + run_advance(ch.encode_utf8(&mut [0; 4]));
                let (from, to) = (done / total, next / total);
                done = next;
                let kept = in_force.iter().all(|&(region, side)| {
                    region.charge(4, &mut work) && region.relate(&boxed(from, to)) == Some(side)
                });
                // A space goes on with a part and never starts one.
                if !kept {
                    joins = false;
                } else if joins && let Some(part) = parts.last_mut() {
                    part.0.push(ch);
                    if !ch.is_whitespace() {
                        part.2 = to;
                    }
                } else if !ch.is_whitespace() {
                    parts.push((ch.to_string(), from, to));
                    joins = true;
                }
            }
        }
        for (content, from, to) in parts {
            if filled + runs.len() >= MAX_CONTENT {
                left_out = true;
                break;
            }
            let (s, e) = (w2(point(from)), w2(point(to)));
            let text = Text {
                content: content.trim_end().to_owned(),
                at: s,
                height,
                rotation: (e[1] - s[1]).atan2(e[0] - s[0]),
                length: (e[0] - s[0]).hypot(e[1] - s[1]),
                rgb: shade(run.fill_colour, fact),
            };
            runs.push((run.sequence, run.paint_order, Part::Text(text)));
        }
    }
    let mut pictures: Vec<(u64, u64, Part)> = Vec::new();
    let mut decoded_pixels = 0u64;
    let (mut open_forms, mut next_form) = (Vec::new(), 0);
    for (index, image) in page.images.iter().enumerate() {
        forms_at(
            order_range,
            image.paint_order,
            &mut open_forms,
            &mut next_form,
        );
        let size = u64::from(image.width.unwrap_or(0)) * u64::from(image.height.unwrap_or(0));
        // A picture over the size of one is refused by the decode below and costs nothing here.
        if pictures.len() >= MAX_PICTURES
            || (size <= MAX_PICTURE_PIXELS && decoded_pixels + size > MAX_PAGE_PICTURE_PIXELS)
        {
            left_out = true;
            continue;
        }
        let [ia, ib, ic, id, ie, iff] = image.ctm;
        let frame = bounds(&[
            [ie, iff],
            [ie + ia, iff + ib],
            [ie + ic, iff + id],
            [ie + ia + ic, iff + ib + id],
        ]);
        let in_force = || image.active_clips.iter().filter_map(|s| page_clips.get(s));
        // A picture clear of a clip on it is not there to draw.
        let boxes = || open_forms.iter().map(|&f| &form_boxes[f]);
        if in_force().chain(boxes()).any(|r| r.misses(frame)) {
            continue;
        }
        // The bake tests every row against every edge of a clip, so a clip of many edges takes work.
        let rows = image.height.unwrap_or(0) as usize;
        if !in_force()
            .filter(|r| r.edges > 8)
            .chain(boxes())
            .all(|r| r.charge(rows, &mut work))
        {
            left_out = true;
            continue;
        }
        let (w, h, mut rgba) = match decode_for_placement(&page, index, MAX_PICTURE_PIXELS) {
            Ok(decoded) => decoded,
            // The page's clips leave nothing of it.
            Err(PdfImageError::FullyClipped) => continue,
            Err(_) => {
                left_out = true;
                continue;
            }
        };
        decoded_pixels += u64::from(w) * u64::from(h);
        if !open_forms.is_empty() {
            // The boxes of the forms around it are convex, so each row of pixels keeps one span:
            // where the centres of its pixels are inside every box.
            let boxed: Vec<Vec<[f64; 2]>> = boxes()
                .map(|r| {
                    let mut ring = r.rings[0].clone();
                    if area(&ring) < 0.0 {
                        ring.reverse();
                    }
                    ring
                })
                .collect();
            for (y, row) in rgba.chunks_mut(w as usize * 4).enumerate() {
                let t = 1.0 - (y as f64 + 0.5) / f64::from(h);
                let (x0, y0) = (ie + ic * t, iff + id * t);
                // The span along the row, as fractions of the picture's width.
                let (mut from, mut to) = (0.0f64, 1.0f64);
                for ring in &boxed {
                    for (p, q) in ring.iter().zip(ring.iter().cycle().skip(1)) {
                        let d = [q[0] - p[0], q[1] - p[1]];
                        // How far inside the edge the row starts, and what it gains to its end.
                        let at = d[0] * (y0 - p[1]) - d[1] * (x0 - p[0]);
                        let gain = d[0] * ib - d[1] * ia;
                        if gain > 0.0 {
                            from = from.max(-at / gain);
                        } else if gain < 0.0 {
                            to = to.min(-at / gain);
                        } else if at < 0.0 {
                            to = -1.0;
                        }
                    }
                }
                for (x, px) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    let s = (x as f64 + 0.5) / f64::from(w);
                    if s < from || s > to {
                        px[3] = 0;
                    }
                }
            }
            // Nothing of it is inside.
            if rgba.as_chunks::<4>().0.iter().all(|px| px[3] == 0) {
                continue;
            }
        }
        for px in rgba.as_chunks_mut::<4>().0 {
            let [r, g, b] = shade([px[0], px[1], px[2]], fact);
            px[..3].copy_from_slice(&[r, g, b]);
        }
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
        let picture = Picture {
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
        };
        pictures.push((
            image.provenance.sequence,
            image.paint_order,
            Part::Picture(picture),
        ));
    }
    // Each of the three lists is in page order already, so they are merged and nothing is sorted:
    // the runs and the pictures by the count they share, and each of those before the first path
    // painted after it.
    let mut parts = Vec::with_capacity(paths.len() + runs.len() + pictures.len());
    let mut runs = runs.into_iter().peekable();
    let mut pictures = pictures.into_iter().peekable();
    let mut before = |sequence: u64, parts: &mut Vec<Part>| {
        loop {
            let run = runs.peek().filter(|r| r.0 <= sequence).map(|r| r.1);
            let picture = pictures.peek().filter(|p| p.0 <= sequence).map(|p| p.1);
            let next = match (run, picture) {
                (Some(r), Some(p)) if p < r => pictures.next(),
                (Some(_), _) => runs.next(),
                (None, Some(_)) => pictures.next(),
                (None, None) => break,
            };
            parts.extend(next.map(|(_, _, part)| part));
        }
    };
    for (sequence, part) in paths {
        before(sequence, &mut parts);
        parts.push(part);
    }
    before(u64::MAX, &mut parts);
    Ok(Drawn {
        parts,
        bytes: bytes.len() as u64,
        layers,
        left_out,
    })
}
