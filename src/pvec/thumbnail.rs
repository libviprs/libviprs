use std::path::Path;

use pvec_facade::Curve;
use pvec_geometry::Curve2d;
use resvg::tiny_skia::{Color, Paint, PathBuilder, Pixmap, Stroke, Transform};
use thiserror::Error;

use super::publish::{OpenError, open_published};
use crate::thumbnail::{ThumbnailStyle, encode_coverage};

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
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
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
}

pub fn thumbnail(artifact: &Path, width_px: u32) -> Result<Vec<u8>, ThumbnailError> {
    if width_px == 0 {
        return Err(ThumbnailError::ZeroWidth);
    }
    let reader =
        open_published(artifact).map_err(|e: OpenError| ThumbnailError::Artifact(e.to_string()))?;
    let bounds = reader.manifest().bounds;
    let curves = reader
        .entities()
        .map_err(|e| ThumbnailError::Artifact(e.to_string()))?;
    draw(
        bounds.min,
        bounds.max,
        curves.iter().map(|(_, c)| c),
        width_px,
        0.0,
        &ThumbnailStyle::default(),
        1,
    )
}

pub(crate) fn draw<'a>(
    lo: [f64; 2],
    hi: [f64; 2],
    curves: impl Iterator<Item = &'a Curve>,
    width_px: u32,
    margin: f64,
    style: &ThumbnailStyle,
    _supersample: u32,
) -> Result<Vec<u8>, ThumbnailError> {
    let longer = (hi[0] - lo[0]).max(hi[1] - lo[1]);
    let pad = if longer.is_finite() {
        longer * margin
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
    let height_px = ((f64::from(width_px) * h / w).round() as u32).max(1);
    let (sx, sy) = (f64::from(width_px) / w, f64::from(height_px) / h);
    let to_px = |x: f64, y: f64| {
        (
            ((x - x0) * sx) as f32,
            (f64::from(height_px) - (y - y0) * sy) as f32,
        )
    };

    let mut path = PathBuilder::new();
    for curve in curves {
        stroke_curve(&mut path, curve, &to_px);
    }
    let mut pixmap = Pixmap::new(width_px, height_px)
        .ok_or_else(|| ThumbnailError::Raster(format!("{width_px} x {height_px} is not a size")))?;
    pixmap.fill(Color::WHITE);
    if let Some(path) = path.finish() {
        let mut paint = Paint::default();
        paint.set_color(Color::BLACK);
        paint.anti_alias = true;
        let stroke = Stroke {
            width: 1.0,
            ..Stroke::default()
        };
        pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
    }
    let coverage: Vec<u8> = pixmap
        .data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|p| 255 - p[0])
        .collect();
    let png = encode_coverage(&coverage, width_px, height_px, style)
        .map_err(|e| ThumbnailError::Raster(e.to_string()))?;
    Ok(png)
}

fn stroke_curve(path: &mut PathBuilder, curve: &Curve, to_px: &dyn Fn(f64, f64) -> (f32, f32)) {
    const CURVED: usize = 96;

    let mut run = |points: &mut dyn Iterator<Item = (f64, f64)>| {
        let mut first = true;
        for (x, y) in points {
            let (px, py) = to_px(x, y);
            if !(px.is_finite() && py.is_finite()) {
                first = true;
            } else if first {
                path.move_to(px, py);
                first = false;
            } else {
                path.line_to(px, py);
            }
        }
    };
    let mut along = |c: &dyn Curve2d, n: usize| {
        let d = c.domain();
        let mut pts = (0..=n).filter_map(|i| {
            let t = d.lo() + d.width() * (i as f64) / (n as f64);
            c.eval(t.min(d.hi())).ok().map(|p| (p.x, p.y))
        });
        run(&mut pts);
    };
    match curve {
        Curve::Line(_) => {}
        Curve::Trimmed(t) if matches!(t.basis(), Curve::Line(_)) => along(t, 1),
        Curve::Polyline(p) => run(&mut p.vertices().iter().map(|v| (v.x, v.y))),
        Curve::Composite(c) => {
            for s in c.segments() {
                stroke_curve(path, s, to_px);
            }
        }
        other => along(other, CURVED),
    }
}
