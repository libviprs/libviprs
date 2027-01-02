use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use pvec_facade::Curve;
use pvec_facade::components::LineStyleStream;
use pvec_geometry::Curve2d;
use resvg::tiny_skia::{FillRule, Paint, Path as SkPath, PathBuilder, Pixmap, Stroke, Transform};
use thiserror::Error;

use super::components::{FillBody, TextBody};
use super::normalized::Normalized2DGeometry;
use super::ordering::EntityId;
use super::publish::{OpenError, open_published};
use crate::cancel::CancelToken;
use crate::thumbnail::{MAX_THUMBNAIL_SIDE, ThumbnailStyle, encode_coverage};

pub(crate) const INK_UNSET: u16 = 0xFFFE;
pub(crate) const INK_HIDDEN: u16 = 0xFFFF;
pub const HATCH_SOLID_SPACING_PX: f64 = 2.0;

#[derive(Debug, Error)]
#[non_exhaustive]
pub enum ThumbnailError {
    #[error("a thumbnail needs a width of at least one pixel")]
    ZeroWidth,
    #[error("the artifact could not be read: {0}")]
    Artifact(String),
    #[error("the picture could not be made: {0}")]
    Raster(String),
    #[error("a {width} x {height} thumbnail is over the {max} pixel side limit")]
    TooLarge { width: u32, height: u32, max: u32 },
    #[error("the thumbnail needs about {needed} bytes, over the {ceiling} byte allocation limit")]
    OverBudget { needed: u64, ceiling: u64 },
    #[error("the thumbnail was cancelled")]
    Cancelled,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct ThumbnailStats {
    pub width: u32,
    pub height: u32,
    pub curves: u64,
    pub segments: u64,
    pub dots: u64,
    pub hidden: u64,
    pub tints: u64,
    pub batch_peak_segments: u64,
    pub canvas_bytes: u64,
    pub hairline_segments: u64,
}

pub(crate) struct View {
    x0: f64,
    y0: f64,
    width_px: u32,
    height_px: u32,
    sx: f64,
    sy: f64,
    px_per_mm: f64,
    supersample: u32,
    canvas: [u32; 2],
}

#[derive(Default)]
pub(crate) struct Scene<'s> {
    pub texts: &'s [(EntityId, TextBody)],
    pub fills: &'s [(Vec<EntityId>, FillBody)],
}

pub(crate) struct Request {
    pub width_px: u32,
    pub margin: f64,
    pub mm_per_unit: Option<f64>,
    pub area: Option<[f64; 4]>,
    pub frame_area: Option<[f64; 4]>,
    pub ceiling: Option<u64>,
    pub style: ThumbnailStyle,
    pub supersample: u32,
}

pub(crate) fn budget_bytes(width_px: u32, height_px: u32) -> u64 {
    const FIXED_BYTES: u64 = 2 << 20;
    5 * u64::from(width_px) * u64::from(height_px) + FIXED_BYTES
}

impl View {
    fn new(lo: [f64; 2], hi: [f64; 2], request: &Request) -> Result<Self, ThumbnailError> {
        const MODEL_PAPER_MM: f64 = 841.0;
        let width_px = request.width_px;
        if width_px == 0 {
            return Err(ThumbnailError::ZeroWidth);
        }
        let longer = (hi[0] - lo[0]).max(hi[1] - lo[1]);
        let pad = if longer.is_finite() {
            longer * request.margin
        } else {
            0.0
        };
        let (x0, y0) = (lo[0] - pad, lo[1] - pad);
        let (w, h) = (hi[0] - lo[0] + 2.0 * pad, hi[1] - lo[1] + 2.0 * pad);
        let (w, h) = if w > 0.0 && h > 0.0 {
            (w, h)
        } else {
            (1.0, 1.0)
        };
        let too_large = |height: f64| ThumbnailError::TooLarge {
            width: width_px,
            height: (height.round() as u32).max(1),
            max: MAX_THUMBNAIL_SIDE,
        };
        let natural = f64::from(width_px) * h / w;
        if width_px > MAX_THUMBNAIL_SIDE {
            return Err(too_large(natural));
        }
        let side = f64::from(MAX_THUMBNAIL_SIDE);
        let (x0, w) = if natural > side && h.is_finite() {
            let wide = h * f64::from(width_px) / side;
            (x0 - (wide - w) / 2.0, wide)
        } else {
            (x0, w)
        };
        let height = f64::from(width_px) * h / w;
        if height.round() > side {
            return Err(too_large(height));
        }
        let height_px = (height.round() as u32).max(1);
        let supersample = request.supersample.clamp(1, 8);
        let canvas = width_px
            .checked_mul(supersample)
            .zip(height_px.checked_mul(supersample))
            .map(|(cw, ch)| [cw, ch])
            .ok_or_else(|| too_large(height))?;
        let needed = budget_bytes(canvas[0], canvas[1]);
        if let Some(ceiling) = request.ceiling.filter(|c| needed > *c) {
            return Err(ThumbnailError::OverBudget { needed, ceiling });
        }
        let (sx, sy) = (f64::from(width_px) / w, f64::from(height_px) / h);
        let px_per_mm = match request.mm_per_unit {
            Some(mm) if mm > 0.0 => sx / mm,
            _ => f64::from(width_px) / MODEL_PAPER_MM,
        };
        Ok(Self {
            x0,
            y0,
            width_px,
            height_px,
            sx,
            sy,
            px_per_mm,
            supersample,
            canvas,
        })
    }
}

fn union(a: Option<[f64; 4]>, b: Option<[f64; 4]>) -> Option<[f64; 4]> {
    match (a, b) {
        (Some(a), Some(b)) => Some([
            a[0].min(b[0]),
            a[1].min(b[1]),
            a[2].max(b[2]),
            a[3].max(b[3]),
        ]),
        (a, b) => a.or(b),
    }
}

pub(crate) fn from_geometries(
    request: &Request,
    scene: &Scene<'_>,
    geometries: &[(EntityId, Normalized2DGeometry)],
    inks: &[u16],
    cancel: &CancelToken,
) -> Result<(Vec<u8>, ThumbnailStats), ThumbnailError> {
    let extent = geometries
        .iter()
        .filter_map(|(_, g)| g.geometry()?.bounds().ok())
        .map(|b| [b.min().x, b.min().y, b.max().x, b.max().y])
        .reduce(|a, b| union(Some(a), Some(b)).unwrap_or(a));
    let frame = match extent {
        Some(e) => union(request.frame_area, Some(e)),
        None => request.area,
    }
    .ok_or_else(|| ThumbnailError::Raster("there is nothing to frame".into()))?;
    let view = View::new([frame[0], frame[1]], [frame[2], frame[3]], request)?;
    let items = geometries.iter().enumerate().filter_map(|(n, (id, g))| {
        g.geometry()
            .map(|c| (*id, c, inks.get(n).copied().unwrap_or(INK_UNSET)))
    });
    draw_scene(&view, items, scene, request, cancel)
}

pub(crate) fn from_artifact(
    artifact: &Path,
    request: &Request,
    cancel: &CancelToken,
) -> Result<(Vec<u8>, ThumbnailStats), ThumbnailError> {
    if request.width_px == 0 {
        return Err(ThumbnailError::ZeroWidth);
    }
    let reader =
        open_published(artifact).map_err(|e: OpenError| ThumbnailError::Artifact(e.to_string()))?;
    let bounds = reader.manifest().bounds;
    let curves = reader
        .entities()
        .map_err(|e| ThumbnailError::Artifact(e.to_string()))?;
    let hidden: BTreeSet<pvec_facade::EntityId> = reader
        .streams()
        .ok()
        .and_then(|(streams, _)| {
            streams
                .into_iter()
                .find(|s| s.capability == LineStyleStream::CAPABILITY)
        })
        .and_then(|s| LineStyleStream::decode(&s.payload).ok())
        .map(|styles| {
            styles
                .assignments
                .iter()
                .filter(|(_, i)| styles.styles.get(*i as usize).is_some_and(|d| !d.visible))
                .map(|(id, _)| *id)
                .collect()
        })
        .unwrap_or_default();
    let (lo, hi) = if curves.is_empty() {
        match request.area {
            Some(a) => ([a[0], a[1]], [a[2], a[3]]),
            None => (bounds.min, bounds.max),
        }
    } else {
        (bounds.min, bounds.max)
    };
    let view = View::new(lo, hi, request)?;
    let items = curves.iter().enumerate().map(|(n, (id, c))| {
        let ink = if hidden.contains(id) {
            INK_HIDDEN
        } else {
            INK_UNSET
        };
        (EntityId::at(n as u64), c, ink)
    });
    draw_scene(&view, items, &Scene::default(), request, cancel)
}

pub fn thumbnail(artifact: &Path, width_px: u32) -> Result<Vec<u8>, ThumbnailError> {
    let request = Request {
        width_px,
        margin: 0.0,
        mm_per_unit: None,
        area: None,
        frame_area: None,
        ceiling: None,
        style: ThumbnailStyle::default(),
        supersample: 1,
    };
    from_artifact(artifact, &request, &CancelToken::new()).map(|(png, _)| png)
}

struct Pen<'t> {
    groups: BTreeMap<u16, PathBuilder>,
    pending: u64,
    peak: u64,
    cancel: &'t CancelToken,
    cancelled: bool,
    direct: bool,
    hairlines: u64,
    unsettled: bool,
}

impl Pen<'_> {
    fn add(
        &mut self,
        key: u16,
        run: &[[f64; 2]],
        canvas: &mut Pixmap,
        look: &dyn Fn(u16) -> (f32, u8),
    ) {
        const BATCH_SEGMENTS: u64 = 65_536;
        const HAIRLINE_WIDTH: f32 = 1.0015;
        const SUBSAMPLES: f64 = 4.0;

        fn hairline(canvas: &mut Pixmap, from: [f64; 2], to: [f64; 2], alpha: u8) {
            let (cw, ch) = (canvas.width() as usize, canvas.height() as usize);
            let steep = (to[1] - from[1]).abs() > (to[0] - from[0]).abs();
            let swap = |p: [f64; 2]| if steep { [p[1], p[0]] } else { p };
            let (mut a, mut b) = (swap(from), swap(to));
            if a[0] > b[0] {
                std::mem::swap(&mut a, &mut b);
            }
            let (major, minor) = if steep { (ch, cw) } else { (cw, ch) };
            let (first, last) = (a[0].max(0.0), b[0].min(major as f64));
            if last <= first {
                return;
            }
            let slope = (b[1] - a[1]) / (b[0] - a[0]);
            let half = (1.0 + slope * slope).sqrt() / 2.0 * SUBSAMPLES;
            let data = canvas.data_mut();
            let columns = (first * SUBSAMPLES - 0.5).ceil().max(0.0) as usize
                ..((last * SUBSAMPLES - 0.5).ceil().max(0.0) as usize).min(major * 4);
            for column in columns {
                let along = (column as f64 + 0.5) / SUBSAMPLES;
                let centre = (a[1] + slope * (along - a[0])) * SUBSAMPLES;
                let rows = ((centre - half - 0.5).ceil().max(0.0) as usize)
                    ..((centre + half - 0.5).ceil().max(0.0) as usize).min(minor * 4);
                for row in rows {
                    let (i, sub_i) = (column / 4, column % 4);
                    let (j, sub_j) = (row / 4, row % 4);
                    let (x, y, sub_x, sub_y) = if steep {
                        (j, i, sub_j, sub_i)
                    } else {
                        (i, j, sub_i, sub_j)
                    };
                    let at = (y * cw + x) * 4;
                    let mask =
                        u16::from_le_bytes([data[at], data[at + 1]]) | 1 << (sub_y * 4 + sub_x);
                    data[at..at + 2].copy_from_slice(&mask.to_le_bytes());
                    data[at + 2] = data[at + 2].max(alpha);
                }
            }
        }

        let (width, alpha) = look(key);
        let drawn_direct = self.direct && width <= HAIRLINE_WIDTH;
        let mut at = 0;
        while at + 1 < run.len() && !self.cancelled {
            let end = (at + BATCH_SEGMENTS as usize).min(run.len() - 1);
            let segments = (end - at) as u64;
            if self.pending + segments > BATCH_SEGMENTS {
                self.flush(canvas, look);
                if self.cancelled {
                    return;
                }
            }
            if drawn_direct {
                for pair in run[at..=end].windows(2) {
                    hairline(canvas, pair[0], pair[1], alpha);
                }
                self.hairlines += segments;
                self.unsettled = true;
            } else {
                let path = self.groups.entry(key).or_default();
                path.move_to(run[at][0] as f32, run[at][1] as f32);
                for p in &run[at + 1..=end] {
                    path.line_to(p[0] as f32, p[1] as f32);
                }
            }
            self.pending += segments;
            self.peak = self.peak.max(self.pending);
            at = end;
        }
    }

    fn settle(&mut self, canvas: &mut Pixmap) {
        if !self.unsettled {
            return;
        }
        for pixel in canvas.data_mut().as_chunks_mut::<4>().0 {
            let mask = u16::from_le_bytes([pixel[0], pixel[1]]);
            if mask == 0 {
                continue;
            }
            let ink = (f64::from(pixel[2]) * f64::from(mask.count_ones()) / 16.0).round() as u32;
            let held = u32::from(pixel[3]);
            pixel[3] = (ink + (held * (255 - ink) + 127) / 255) as u8;
            pixel[..3].fill(0);
        }
        self.unsettled = false;
    }

    fn flush(&mut self, canvas: &mut Pixmap, look: &dyn Fn(u16) -> (f32, u8)) {
        self.settle(canvas);
        if self.cancel.is_cancelled() {
            self.cancelled = true;
            self.groups.clear();
            self.pending = 0;
            return;
        }
        for (key, path) in std::mem::take(&mut self.groups) {
            let Some(path) = path.finish() else { continue };
            let (width, alpha) = look(key);
            let mut paint = Paint::default();
            paint.set_color_rgba8(0, 0, 0, alpha);
            paint.anti_alias = true;
            let stroke = Stroke {
                width,
                ..Stroke::default()
            };
            canvas.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
        }
        self.pending = 0;
    }
}

fn refine(
    at: &dyn Fn(f64) -> Option<[f64; 2]>,
    span: [(f64, [f64; 2]); 2],
    tolerance: f64,
    depth: u32,
    points: &mut Vec<[f64; 2]>,
) {
    let [(t0, p0), (t1, p1)] = span;
    let tm = (t0 + t1) / 2.0;
    match at(tm) {
        Some(pm) if depth > 0 => {
            let mid = [(p0[0] + p1[0]) / 2.0, (p0[1] + p1[1]) / 2.0];
            if (pm[0] - mid[0]).powi(2) + (pm[1] - mid[1]).powi(2) <= tolerance * tolerance {
                points.push(p1);
            } else {
                refine(at, [(t0, p0), (tm, pm)], tolerance, depth - 1, points);
                refine(at, [(tm, pm), (t1, p1)], tolerance, depth - 1, points);
            }
        }
        _ => points.push(p1),
    }
}

fn along(
    curve: &dyn Curve2d,
    to_px: &dyn Fn(f64, f64) -> [f64; 2],
    tolerance: f64,
    seeds: usize,
    points: &mut Vec<[f64; 2]>,
) {
    const MAX_DEPTH: u32 = 14;
    let d = curve.domain();
    let (lo, hi) = (d.lo(), d.hi());
    let at = |t: f64| {
        curve
            .eval(t.clamp(lo, hi))
            .ok()
            .map(|p| to_px(p.x, p.y))
            .filter(|p| p[0].is_finite() && p[1].is_finite())
    };
    let Some(mut prev) = at(lo) else { return };
    points.push(prev);
    let mut t_prev = lo;
    for i in 1..=seeds {
        let t = lo + (hi - lo) * i as f64 / seeds as f64;
        let Some(p) = at(t) else { return };
        refine(&at, [(t_prev, prev), (t, p)], tolerance, MAX_DEPTH, points);
        (t_prev, prev) = (t, p);
    }
}

fn flatten(
    curve: &Curve,
    to_px: &dyn Fn(f64, f64) -> [f64; 2],
    tolerance: f64,
    extent: f64,
    points: &mut Vec<[f64; 2]>,
    emit: &mut dyn FnMut(&[[f64; 2]]),
) {
    const SEEDS: usize = 8;
    const SEED_SPAN_PX: f64 = 4.0;
    points.clear();
    match curve {
        Curve::Line(_) => {}
        Curve::Trimmed(t) if matches!(t.basis(), Curve::Line(_)) => {
            let d = t.domain();
            for u in [d.lo(), d.hi()] {
                let Ok(p) = t.eval(u) else {
                    points.clear();
                    break;
                };
                let q = to_px(p.x, p.y);
                if !(q[0].is_finite() && q[1].is_finite()) {
                    points.clear();
                    break;
                }
                points.push(q);
            }
        }
        Curve::Polyline(p) => {
            let vertices = p.vertices();
            for (i, v) in vertices.iter().enumerate() {
                let q = to_px(v.x, v.y);
                if !(q[0].is_finite() && q[1].is_finite()) {
                    if points.len() > 1 {
                        emit(points);
                    }
                    points.clear();
                    continue;
                }
                let far = points.last().is_none_or(|l| {
                    (q[0] - l[0]).powi(2) + (q[1] - l[1]).powi(2) >= tolerance * tolerance
                        || i + 1 == vertices.len()
                });
                if far {
                    points.push(q);
                }
            }
        }
        Curve::Composite(c) => {
            let mut scratch = Vec::new();
            for s in c.segments() {
                flatten(s, to_px, tolerance, extent, &mut scratch, emit);
            }
        }
        other => along(
            other,
            to_px,
            tolerance,
            ((extent / SEED_SPAN_PX).ceil() as usize).clamp(1, SEEDS),
            points,
        ),
    }
    if points.len() > 1 {
        emit(points);
    }
}

fn box_average(canvas: &[u8], width: usize, height: usize, k: usize) -> Vec<u8> {
    let stride = width * k;
    (0..height)
        .flat_map(|y| (0..width).map(move |x| (x, y)))
        .map(|(x, y)| {
            let sum: u32 = (0..k)
                .flat_map(|j| (0..k).map(move |i| (i, j)))
                .map(|(i, j)| u32::from(canvas[(y * k + j) * stride + x * k + i]))
                .sum();
            ((sum + (k * k / 2) as u32) / (k * k) as u32) as u8
        })
        .collect()
}

fn draw_scene<'c>(
    view: &View,
    items: impl Iterator<Item = (EntityId, &'c Curve, u16)>,
    scene: &Scene<'_>,
    request: &Request,
    cancel: &CancelToken,
) -> Result<(Vec<u8>, ThumbnailStats), ThumbnailError> {
    const DEFAULT_HUNDREDTHS: u16 = 25;
    const DOT_EXTENT_PX: f64 = 0.5;
    const TOLERANCE_PX: f64 = 0.25;
    const REFERENCE_TOLERANCE_PX: f64 = 0.05;
    const HAIRLINE_GUARD: f64 = 1.001;
    const TEXT_TINT: f32 = 0.2;
    const CANCEL_EVERY: usize = 4096;
    let k = view.supersample;
    let scale = f64::from(k);
    let [cw, ch] = view.canvas;
    let mut canvas = Pixmap::new(cw, ch)
        .ok_or_else(|| ThumbnailError::Raster(format!("{cw} x {ch} is not a size")))?;
    let (sx, sy) = (view.sx * scale, view.sy * scale);
    let height = f64::from(ch);
    let to_px = move |x: f64, y: f64| [(x - view.x0) * sx, height - (y - view.y0) * sy];
    let (tolerance, dot_extent) = if k > 1 {
        (REFERENCE_TOLERANCE_PX, 0.0)
    } else {
        (TOLERANCE_PX, DOT_EXTENT_PX)
    };
    let weight = |h: u16| {
        let hundredths = if h == INK_UNSET {
            DEFAULT_HUNDREDTHS
        } else {
            h.min(2000)
        };
        f64::from(hundredths) / 100.0 * view.px_per_mm
    };
    let look = |h: u16| {
        let lw = weight(h);
        let cover = if lw < 1.0 { lw.clamp(0.25, 1.0) } else { 1.0 };
        (
            (lw.max(HAIRLINE_GUARD) * scale) as f32,
            (cover * 255.0).round() as u8,
        )
    };

    let mut stats = ThumbnailStats {
        width: view.width_px,
        height: view.height_px,
        canvas_bytes: budget_bytes(cw, ch),
        ..ThumbnailStats::default()
    };
    let fill_of: BTreeMap<EntityId, usize> = scene
        .fills
        .iter()
        .enumerate()
        .filter(|(_, (_, f))| !f.background)
        .flat_map(|(i, (ids, _))| ids.iter().map(move |id| (*id, i)))
        .collect();
    let mut rings: Vec<Vec<Vec<[f64; 2]>>> = vec![Vec::new(); scene.fills.len()];
    let mut pen = Pen {
        groups: BTreeMap::new(),
        pending: 0,
        peak: 0,
        cancel,
        cancelled: false,
        direct: k == 1,
        hairlines: 0,
        unsettled: false,
    };
    let mut points: Vec<[f64; 2]> = Vec::new();
    let (lo, hi) = (
        [-2.0 * scale, -2.0 * scale],
        [f64::from(cw) + 2.0 * scale, height + 2.0 * scale],
    );

    for (n, (id, curve, ink)) in items.enumerate() {
        if n % CANCEL_EVERY == 0 && cancel.is_cancelled() {
            return Err(ThumbnailError::Cancelled);
        }
        if let Some(&f) = fill_of.get(&id) {
            flatten(
                curve,
                &to_px,
                tolerance,
                f64::INFINITY,
                &mut points,
                &mut |run| {
                    rings[f].push(run.to_vec());
                },
            );
        }
        if ink == INK_HIDDEN {
            stats.hidden += 1;
            continue;
        }
        let Ok(b) = curve.bounds() else { continue };
        let (a, z) = (to_px(b.min().x, b.min().y), to_px(b.max().x, b.max().y));
        let (bx0, bx1) = (a[0].min(z[0]), a[0].max(z[0]));
        let (by0, by1) = (a[1].min(z[1]), a[1].max(z[1]));
        if bx1 < lo[0] || by1 < lo[1] || bx0 > hi[0] || by0 > hi[1] {
            continue;
        }
        stats.curves += 1;
        let extent = ((bx1 - bx0).powi(2) + (by1 - by0).powi(2)).sqrt();
        if extent < dot_extent * scale {
            let (cx, cy) = ((bx0 + bx1) / 2.0, (by0 + by1) / 2.0);
            if cx >= 0.0 && cy >= 0.0 && cx < f64::from(cw) && cy < height {
                let at = (cy as usize * cw as usize + cx as usize) * 4 + 3;
                let (_, alpha) = look(ink);
                let add = f64::from(alpha) * (extent / scale).min(1.0);
                let data = canvas.data_mut();
                let held = f64::from(data[at]);
                data[at] = (held + add * (255.0 - held) / 255.0).round() as u8;
                stats.dots += 1;
            }
            continue;
        }
        flatten(curve, &to_px, tolerance, extent, &mut points, &mut |run| {
            pen.add(ink, run, &mut canvas, &look);
            stats.segments += run.len() as u64 - 1;
        });
        if pen.cancelled {
            return Err(ThumbnailError::Cancelled);
        }
    }
    pen.flush(&mut canvas, &look);
    if pen.cancelled {
        return Err(ThumbnailError::Cancelled);
    }
    stats.batch_peak_segments = pen.peak;
    stats.hairline_segments = pen.hairlines;

    let fill_with = |canvas: &mut Pixmap, path: SkPath, alpha: f32| {
        let mut paint = Paint::default();
        paint.set_color_rgba8(0, 0, 0, (alpha * 255.0).round() as u8);
        paint.anti_alias = true;
        canvas.fill_path(
            &path,
            &paint,
            FillRule::EvenOdd,
            Transform::identity(),
            None,
        );
    };
    for (i, (_, fill)) in scene.fills.iter().enumerate() {
        let mut builder = PathBuilder::new();
        for ring in rings[i].iter().filter(|r| r.len() > 2) {
            builder.move_to(ring[0][0] as f32, ring[0][1] as f32);
            for p in &ring[1..] {
                builder.line_to(p[0] as f32, p[1] as f32);
            }
            builder.close();
        }
        let Some(path) = builder.finish() else {
            continue;
        };
        let spacing = fill
            .lines
            .iter()
            .map(|l| (l.step[0].powi(2) + l.step[1].powi(2)).sqrt() * view.sx)
            .fold(f64::INFINITY, f64::min);
        let solid = fill
            .pattern
            .as_ref()
            .is_none_or(|(name, _, _)| name.eq_ignore_ascii_case("SOLID"))
            || spacing < HATCH_SOLID_SPACING_PX;
        let alpha = if solid {
            1.0
        } else {
            (1.0 / spacing).clamp(0.08, 0.5) as f32
        };
        fill_with(&mut canvas, path, alpha);
        stats.tints += 1;
    }
    for (_, text) in scene.texts {
        let (s, c) = text.rotation.sin_cos();
        let corner = |along: f64, up: f64| {
            let p = to_px(text.x + c * along - s * up, text.y + s * along + c * up);
            (p[0] as f32, p[1] as f32)
        };
        if text.height * sy < scale || !text.width.is_finite() || text.width <= 0.0 {
            continue;
        }
        let mut builder = PathBuilder::new();
        let first = corner(0.0, 0.0);
        builder.move_to(first.0, first.1);
        for (a, u) in [
            (text.width, 0.0),
            (text.width, text.height),
            (0.0, text.height),
        ] {
            let p = corner(a, u);
            builder.line_to(p.0, p.1);
        }
        builder.close();
        if let Some(path) = builder.finish() {
            fill_with(&mut canvas, path, TEXT_TINT);
            stats.tints += 1;
        }
    }

    let alpha: Vec<u8> = canvas
        .data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|p| p[3])
        .collect();
    drop(canvas);
    let coverage = if k > 1 {
        box_average(
            &alpha,
            view.width_px as usize,
            view.height_px as usize,
            k as usize,
        )
    } else {
        alpha
    };
    let png = encode_coverage(&coverage, view.width_px, view.height_px, &request.style)
        .map_err(|e| ThumbnailError::Raster(e.to_string()))?;
    Ok((png, stats))
}

#[cfg(test)]
mod tests {
    use super::*;
    use pvec_geometry::{Point2, Polyline};

    #[test]
    fn a_batch_flush_checks_for_cancellation() {
        let zigzag = |x0: f64| {
            let points: Vec<Point2> = (0..70_000)
                .map(|i| Point2::new(x0 + f64::from(i % 2) * 5.0, f64::from(i) * 0.01))
                .collect();
            Curve::Polyline(Polyline::new(points).unwrap())
        };
        let (first, second) = (zigzag(0.0), zigzag(10.0));
        let cancel = CancelToken::new();
        let request = Request {
            width_px: 512,
            margin: 0.0,
            mm_per_unit: None,
            area: None,
            frame_area: None,
            ceiling: None,
            style: ThumbnailStyle::default(),
            supersample: 1,
        };
        let view = View::new([0.0, 0.0], [700.0, 700.0], &request).unwrap();
        let items = [(&first, 0u64), (&second, 1)].into_iter().map(|(c, n)| {
            if n == 1 {
                cancel.cancel();
            }
            (EntityId::at(n), c, INK_UNSET)
        });
        let result = draw_scene(&view, items, &Scene::default(), &request, &cancel);
        assert!(matches!(result, Err(ThumbnailError::Cancelled)));
    }
}
