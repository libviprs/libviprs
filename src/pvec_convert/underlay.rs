//! A PDF underlay drawn as the strokes of the page it names (#1742).
//!
//! The page is read from the directory the caller gave, by the last component of the path the drawing
//! stores, through the PDF vector reader and its limits. Each stroked path becomes a polyline (a Bezier
//! is cut into 12 chords) in the plane of the underlay entity, with the entity's own colour and
//! lineweight: the page's own stroke colours are not carried. A point of the page lands at
//! `insertion + R(rotation) * (scale * point)`, so a scale of 1 is one PDF point to a drawing unit and
//! the scale AutoCAD stores already holds the unit conversion. A path that only fills, and the page's
//! images and text, are not drawn, and the sheet says so.

use std::fs;
use std::path::Path;

use super::dwg_image::locate;
use crate::pvec::{
    PdfPathSegment, PdfVectorError, PdfVectorLimits, RawGeometry, RawVertex, UnderlayFact,
    extract_page_paths_from_bytes,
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
    /// The file is there and unreadable, encrypted or over a limit, and why.
    Unreadable(String),
}

/// What an underlay's page draws: the polylines, and whether the page holds more than strokes.
pub(super) struct Drawn {
    /// The strokes, in the drawing's coordinates.
    pub lines: Vec<RawGeometry>,
    /// A path was only filled, or the page holds an image or text, none of which is drawn.
    pub left_out: bool,
}

/// The strokes of the page `fact` names, read from `dir`.
pub(super) fn draw(
    dir: Option<&Path>,
    fact: &UnderlayFact,
    map: [f64; 6],
) -> Result<Drawn, Refused> {
    let dir = dir.ok_or(Refused::NotFound)?;
    let (file, _) = locate(dir, &fact.file_name).map_err(|_| Refused::NotFound)?;
    let bytes = fs::read(&file).map_err(|e| Refused::Unreadable(e.to_string()))?;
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
                other => Refused::Unreadable(other.to_string()),
            }
        })?;
    let [a, b, c, d, tx, ty] = map;
    let to_world = |p: [f64; 2]| RawVertex {
        x: a * p[0] + c * p[1] + tx,
        y: b * p[0] + d * p[1] + ty,
        bulge: 0.0,
    };
    let mut lines = Vec::new();
    let mut left_out = !page.images.is_empty() || !page.texts.is_empty();
    'entities: for entity in &page.entities {
        if !entity.paint.stroke {
            left_out |= entity.paint.fill.is_some();
            continue;
        }
        let mut run: Vec<RawVertex> = Vec::new();
        let mut closed = false;
        let flush = |run: &mut Vec<RawVertex>, closed: &mut bool, lines: &mut Vec<RawGeometry>| {
            if run.len() >= 2 {
                lines.push(RawGeometry::Polyline {
                    vertices: std::mem::take(run),
                    closed: *closed,
                    elevation: fact.elevation,
                    normal: [0.0, 0.0, 1.0],
                });
            }
            run.clear();
            *closed = false;
        };
        let mut at = [0.0, 0.0];
        for segment in &entity.segments {
            match *segment {
                PdfPathSegment::MoveTo(p) => {
                    flush(&mut run, &mut closed, &mut lines);
                    run.push(to_world(p));
                    at = p;
                }
                PdfPathSegment::LineTo(p) => {
                    run.push(to_world(p));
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
                        run.push(to_world([at3(0), at3(1)]));
                    }
                    at = end;
                }
                PdfPathSegment::Close => closed = true,
                _ => {}
            }
            if lines.len() >= MAX_POLYLINES {
                break 'entities;
            }
        }
        flush(&mut run, &mut closed, &mut lines);
    }
    lines.truncate(MAX_POLYLINES);
    Ok(Drawn { lines, left_out })
}
