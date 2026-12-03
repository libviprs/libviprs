//! A bounded player for the Windows metafile (WMF) preview of an embedded OLE object (issue #1748).
//!
//! Older Office files, and anything an application saves as `CF_METAFILEPICT`, cache their picture
//! as a WMF instead of an EMF (#1705). [`play`] reads that record stream and gives back the same
//! [`EmfDrawing`] the enhanced metafile player does, already mapped onto the frame's two corners, so
//! the conversion carries both alike. Nothing is rasterised and nothing is read from disk.
//!
//! The player knows the records Office writes for a table: window origin and extent, the pen, brush
//! and font objects with select and delete, save and restore, `MoveTo`, `LineTo`, `Polyline`,
//! `Polygon`, `PolyPolygon`, `Rectangle`, text alignment, `TextOut` and `ExtTextOut`. Any other record
//! is counted and named in the drawing's notes. A record that is malformed, or a preview over a limit,
//! is a typed [`EmfRefusal`] and nothing of it is drawn, with the same caps as the EMF player.
//!
//! The window (origin and extent, a negative extent flips the axis) is what lands on the corners: its
//! origin is the upper-left corner and its far edge the lower-right one. A metafile with no window
//! records uses the box of its placeable header. The viewport changes nothing about that, since the
//! picture is stretched to the frame either way. Pen and text colours and pen widths are not carried
//! (a stroke takes the entity's own style), as for an EMF.

use std::collections::BTreeMap;

use super::emf::{
    ASCENT, CAP_HEIGHT, CELL_PER_EM, DESCENT, EmfDrawing, EmfRefusal, EmfShape, rgba,
};

/// The most bytes of a preview the player reads, records it plays, shapes it carries, object slots
/// it keeps, device contexts it keeps saved, characters of one text run and of all of them, points
/// of one polyline shape (a longer chain goes on in the next shape) and notes.
const MAX_BYTES: usize = 8 << 20;
const MAX_RECORDS: u32 = 200_000;
const MAX_SHAPES: usize = 4096;
const MAX_OBJECTS: usize = 4096;
const MAX_DEPTH: usize = 64;
const MAX_RUN_CHARS: usize = 4096;
const MAX_TEXT_CHARS: usize = 1 << 17;
const MAX_POINTS: usize = 1024;
const MAX_NOTES: usize = 64;

/// What a slot of the object table holds. Every `Create*` record takes the lowest free slot, whatever
/// it makes, so the kinds the player does not use are kept as `Other` to keep the indices right.
#[derive(Clone, Copy)]
enum Object {
    Pen { visible: bool },
    Brush { rgba: Option<u32> },
    Font { em: f64, escapement: f64 },
    Other,
}

/// The device context the records change.
#[derive(Clone, Copy)]
struct Dc {
    pen_visible: bool,
    brush: Option<u32>,
    em: f64,
    escapement: f64,
    align: u16,
    at: [i16; 2],
}

fn i16_at(p: &[u8], at: usize) -> Option<i16> {
    Some(i16::from_le_bytes(p.get(at..at + 2)?.try_into().ok()?))
}

fn u16_at(p: &[u8], at: usize) -> Option<u16> {
    i16_at(p, at).map(|v| v as u16)
}

/// The records of the stream that starts at `from`: index, function, parameters. A record shorter
/// than its three-word header or running past the end is a [`EmfRefusal::BadRecord`], and so is a
/// stream that ends inside a header; the end record, or the end of the bytes between records, ends it.
fn records(
    bytes: &[u8],
    from: usize,
) -> impl Iterator<Item = Result<(u32, u16, &[u8]), EmfRefusal>> + '_ {
    let mut at = from;
    let mut index = 0u32;
    let mut done = false;
    std::iter::from_fn(move || {
        if done || at == bytes.len() {
            return None;
        }
        let bad = EmfRefusal::BadRecord { index };
        let step = (|| {
            let words = u32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?) as usize;
            let func = u16::from_le_bytes(bytes.get(at + 4..at + 6)?.try_into().ok()?);
            let end = words.checked_mul(2)?.checked_add(at)?;
            (words >= 3 && end <= bytes.len()).then(|| (end, func, &bytes[at + 6..end]))
        })();
        let Some((end, func, params)) = step else {
            done = true;
            return Some(Err(bad));
        };
        at = end;
        index += 1;
        if func == 0 {
            done = true;
            return None;
        }
        if index > MAX_RECORDS {
            done = true;
            return Some(Err(EmfRefusal::TooManyRecords { limit: MAX_RECORDS }));
        }
        Some(Ok((index - 1, func, params)))
    })
}

/// Plays `bytes` and maps the picture onto the rectangle whose upper-left and lower-right corners
/// are `upper_left` and `lower_right`.
///
/// # Errors
///
/// An [`EmfRefusal`] for a preview that is not a WMF, is malformed, or is over a limit.
pub fn play(
    bytes: &[u8],
    upper_left: [f64; 2],
    lower_right: [f64; 2],
) -> Result<EmfDrawing, EmfRefusal> {
    if bytes.len() > MAX_BYTES {
        return Err(EmfRefusal::TooLarge { limit: MAX_BYTES });
    }
    // An optional placeable header (its box is the picture's), then the 18-byte standard header.
    let (head, placeable) = if bytes.get(..4) == Some(&0x9AC6_CDD7u32.to_le_bytes()) {
        let b = [6, 8, 10, 12].map(|o| i16_at(bytes, o));
        let [Some(l), Some(t), Some(r), Some(b)] = b else {
            return Err(EmfRefusal::NotAMetafile);
        };
        (22, Some([l, t, r, b].map(f64::from)))
    } else {
        (0, None)
    };
    let kind = u16_at(bytes, head);
    if !matches!(kind, Some(1 | 2)) || u16_at(bytes, head + 2) != Some(9) || bytes.len() < head + 18
    {
        return Err(EmfRefusal::NotAMetafile);
    }
    let start = head + 18;

    // The first window origin and extent name what lands on the corners; both records name y first.
    let (mut org, mut ext) = (None, None);
    for r in records(bytes, start) {
        let (_, func, p) = r?;
        match func {
            0x020B if org.is_none() => {
                org = Some(
                    [
                        i16_at(p, 2).ok_or(EmfRefusal::NotAMetafile)?,
                        i16_at(p, 0).unwrap_or(0),
                    ]
                    .map(f64::from),
                );
            }
            0x020C if ext.is_none() => {
                ext = Some(
                    [
                        i16_at(p, 2).ok_or(EmfRefusal::NotAMetafile)?,
                        i16_at(p, 0).unwrap_or(0),
                    ]
                    .map(f64::from),
                );
            }
            _ => {}
        }
    }
    let (origin, size) = match (ext, placeable) {
        (Some(e), _) => (org.unwrap_or([0.0; 2]), e),
        (None, Some(b)) => ([b[0], b[1]], [b[2] - b[0], b[3] - b[1]]),
        (None, None) => return Err(EmfRefusal::NoExtent),
    };
    let spread = [
        lower_right[0] - upper_left[0],
        lower_right[1] - upper_left[1],
    ];
    if !(size[0] != 0.0
        && size[1] != 0.0
        && spread.iter().all(|v| v.is_finite())
        && upper_left.iter().all(|v| v.is_finite()))
    {
        return Err(EmfRefusal::NoExtent);
    }
    let scale = [spread[0] / size[0], spread[1] / size[1]];
    let place = |p: [f64; 2]| {
        [
            upper_left[0] + (p[0] - origin[0]) * scale[0],
            upper_left[1] + (p[1] - origin[1]) * scale[1],
        ]
    };
    let map = |p: [i16; 2]| place([f64::from(p[0]), f64::from(p[1])]);

    let mut shapes: Vec<EmfShape> = Vec::new();
    let mut unknown: BTreeMap<u16, u32> = BTreeMap::new();
    let mut patterns = 0u32;
    let mut objects: Vec<Option<Object>> = Vec::new();
    let mut saved: Vec<Dc> = Vec::new();
    let mut chars = 0usize;
    // The last shape if it is a polyline a `LineTo` may go on with, and where its pen is.
    let mut open: Option<usize> = None;
    let mut dc = Dc {
        pen_visible: true,
        brush: Some(rgba(0x00FF_FFFF)),
        em: 16.0,
        escapement: 0.0,
        align: 0,
        at: [0, 0],
    };
    // A ring's outline is drawn as the chain of its edges, cut at the point cap.
    let outline = |shapes: &mut Vec<EmfShape>, ring: &[[i16; 2]], closed: bool| {
        let mut pts: Vec<[f64; 2]> = ring.iter().map(|p| map(*p)).collect();
        if closed && let Some(first) = pts.first().copied() {
            pts.push(first);
        }
        let mut from = 0;
        while from + 1 < pts.len() {
            let to = (from + MAX_POINTS).min(pts.len());
            shapes.push(EmfShape::Line(pts[from..to].to_vec()));
            from = to - 1;
        }
    };

    for r in records(bytes, start) {
        let (index, func, p) = r?;
        let bad = EmfRefusal::BadRecord { index };
        let point = |at: usize| -> Option<[i16; 2]> { Some([i16_at(p, at + 2)?, i16_at(p, at)?]) };
        if !matches!(func, 0x0213) {
            // Only a run of `LineTo`s makes one polyline.
            open = None;
        }
        match func {
            // The window is read once above; a later one changes nothing.
            0x020B | 0x020C => {}
            0x001E => {
                if saved.len() >= MAX_DEPTH {
                    return Err(EmfRefusal::TooDeep);
                }
                saved.push(dc);
            }
            0x0127 => {
                let n = i16_at(p, 0).ok_or(bad)?;
                let keep = if n < 0 {
                    saved.len().saturating_sub(usize::from(n.unsigned_abs()))
                } else {
                    usize::from(n.unsigned_abs())
                        .saturating_sub(1)
                        .min(saved.len())
                };
                if let Some(prev) = saved.get(keep).copied() {
                    dc = Dc { at: dc.at, ..prev };
                }
                saved.truncate(keep);
            }
            0x02FA | 0x02FB | 0x02FC | 0x00F7 | 0x01F9 | 0x0142 | 0x06FF => {
                let made = match func {
                    0x02FA => Object::Pen {
                        visible: u16_at(p, 0).ok_or(bad)? & 0xF != 5,
                    },
                    0x02FC => {
                        let style = u16_at(p, 0).ok_or(bad)?;
                        let color = u32::from_le_bytes([
                            *p.get(2).ok_or(bad)?,
                            *p.get(3).ok_or(bad)?,
                            *p.get(4).ok_or(bad)?,
                            0,
                        ]);
                        if style > 1 {
                            patterns += 1;
                        }
                        Object::Brush {
                            rgba: (style == 0).then(|| rgba(color)),
                        }
                    }
                    0x02FB => {
                        let h = i16_at(p, 0).ok_or(bad)?;
                        let em = match h {
                            h if h < 0 => f64::from(h.unsigned_abs()),
                            0 => 16.0,
                            h => f64::from(h) / CELL_PER_EM,
                        };
                        Object::Font {
                            em,
                            escapement: f64::from(i16_at(p, 4).ok_or(bad)?) / 10.0,
                        }
                    }
                    _ => Object::Other,
                };
                let slot = match objects.iter().position(Option::is_none) {
                    Some(i) => i,
                    None if objects.len() < MAX_OBJECTS => {
                        objects.push(None);
                        objects.len() - 1
                    }
                    None => return Err(EmfRefusal::TooManyObjects { limit: MAX_OBJECTS }),
                };
                objects[slot] = Some(made);
            }
            0x012D => {
                match objects
                    .get(usize::from(u16_at(p, 0).ok_or(bad)?))
                    .copied()
                    .flatten()
                {
                    Some(Object::Pen { visible }) => dc.pen_visible = visible,
                    Some(Object::Brush { rgba }) => dc.brush = rgba,
                    Some(Object::Font { em, escapement }) => {
                        dc.em = em;
                        dc.escapement = escapement;
                    }
                    Some(Object::Other) | None => {}
                }
            }
            0x01F0 => {
                if let Some(slot) = objects.get_mut(usize::from(u16_at(p, 0).ok_or(bad)?)) {
                    *slot = None;
                }
            }
            0x012E => dc.align = u16_at(p, 0).ok_or(bad)?,
            0x0214 => dc.at = point(0).ok_or(bad)?,
            0x0213 => {
                let to = point(0).ok_or(bad)?;
                let from = dc.at;
                dc.at = to;
                if dc.pen_visible {
                    let (a, b) = (map(from), map(to));
                    match open {
                        Some(i)
                            if matches!(&shapes[i], EmfShape::Line(l)
                                if l.len() < MAX_POINTS && l.last() == Some(&a)) =>
                        {
                            if let EmfShape::Line(l) = &mut shapes[i] {
                                l.push(b);
                            }
                        }
                        _ => {
                            shapes.push(EmfShape::Line(vec![a, b]));
                            open = Some(shapes.len() - 1);
                        }
                    }
                } else {
                    open = None;
                }
            }
            0x0325 | 0x0324 => {
                let n = usize::try_from(i16_at(p, 0).ok_or(bad)?).map_err(|_| bad)?;
                if n == 0 || p.len() < 2 + n * 4 {
                    return Err(bad);
                }
                let ring: Vec<[i16; 2]> = (0..n)
                    .map(|i| [i16_at(p, 2 + i * 4), i16_at(p, 4 + i * 4)])
                    .map(|v| [v[0].unwrap_or(0), v[1].unwrap_or(0)])
                    .collect();
                if func == 0x0324 {
                    if let Some(color) = dc.brush {
                        shapes.push(EmfShape::Fill {
                            ring: ring.iter().map(|p| map(*p)).collect(),
                            rgba: color,
                        });
                    }
                    if dc.pen_visible {
                        outline(&mut shapes, &ring, true);
                    }
                } else if dc.pen_visible {
                    outline(&mut shapes, &ring, false);
                }
            }
            0x0538 => {
                let polys = usize::from(u16_at(p, 0).ok_or(bad)?);
                let counts: Vec<usize> = (0..polys)
                    .map(|i| u16_at(p, 2 + i * 2).map(usize::from))
                    .collect::<Option<_>>()
                    .ok_or(bad)?;
                let total: usize = counts.iter().sum();
                let first = 2 + polys * 2;
                if polys == 0 || counts.contains(&0) || p.len() < first + total * 4 {
                    return Err(bad);
                }
                let mut at = first;
                for n in counts {
                    let ring: Vec<[i16; 2]> = (0..n)
                        .map(|i| [i16_at(p, at + i * 4), i16_at(p, at + 2 + i * 4)])
                        .map(|v| [v[0].unwrap_or(0), v[1].unwrap_or(0)])
                        .collect();
                    at += n * 4;
                    if let Some(color) = dc.brush {
                        shapes.push(EmfShape::Fill {
                            ring: ring.iter().map(|p| map(*p)).collect(),
                            rgba: color,
                        });
                    }
                    if dc.pen_visible {
                        outline(&mut shapes, &ring, true);
                    }
                    if shapes.len() > MAX_SHAPES {
                        return Err(EmfRefusal::TooManyShapes { limit: MAX_SHAPES });
                    }
                }
            }
            0x041B => {
                // Bottom, right, top, left, in that order.
                let [b, r, t, l] = [0, 2, 4, 6].map(|o| i16_at(p, o));
                let (Some(b), Some(r), Some(t), Some(l)) = (b, r, t, l) else {
                    return Err(bad);
                };
                let ring = [[l, t], [r, t], [r, b], [l, b]];
                if let Some(color) = dc.brush {
                    shapes.push(EmfShape::Fill {
                        ring: ring.iter().map(|p| map(*p)).collect(),
                        rgba: color,
                    });
                }
                if dc.pen_visible {
                    for i in 0..4 {
                        shapes.push(EmfShape::Line(vec![map(ring[i]), map(ring[(i + 1) % 4])]));
                    }
                }
            }
            0x0A32 | 0x0521 => {
                let (n, at, string): (usize, [i16; 2], usize) = if func == 0x0A32 {
                    // y, x, count, options, an optional clip box, the string.
                    let n = i16_at(p, 4).ok_or(bad)?;
                    let options = u16_at(p, 6).ok_or(bad)?;
                    let n = usize::try_from(n).map_err(|_| bad)?;
                    let at = [i16_at(p, 2).ok_or(bad)?, i16_at(p, 0).ok_or(bad)?];
                    (n, at, 8 + if options & 0x6 != 0 { 8 } else { 0 })
                } else {
                    // The count, the string padded to a word, then y and x.
                    let n = usize::from(u16_at(p, 0).ok_or(bad)?);
                    let end = 2 + n.div_ceil(2) * 2;
                    (
                        n,
                        [i16_at(p, end + 2).ok_or(bad)?, i16_at(p, end).ok_or(bad)?],
                        2,
                    )
                };
                if n > MAX_RUN_CHARS {
                    return Err(bad);
                }
                let raw = string
                    .checked_add(n)
                    .and_then(|e| p.get(string..e))
                    .ok_or(bad)?;
                chars += n;
                if chars > MAX_TEXT_CHARS {
                    return Err(EmfRefusal::TooMuchText {
                        limit: MAX_TEXT_CHARS,
                    });
                }
                let text: String = raw
                    .iter()
                    .map(|b| {
                        if *b < 0x20 || *b == 0x7F {
                            ' '
                        } else {
                            char::from(*b)
                        }
                    })
                    .collect();
                if !text.trim().is_empty() {
                    // The reference point is the baseline, the top or the bottom of the cell; y grows
                    // down the picture.
                    let down = match dc.align & 0x18 {
                        0x18 => 0.0,
                        0x08 => -DESCENT,
                        _ => ASCENT,
                    } * dc.em;
                    let anchor = match dc.align & 0x6 {
                        0x2 => 1.0,
                        0x6 => 0.5,
                        _ => 0.0,
                    };
                    let at = place([f64::from(at[0]), f64::from(at[1]) + down]);
                    shapes.push(EmfShape::Text {
                        at,
                        height: CAP_HEIGHT * dc.em * scale[1].abs(),
                        rotation: dc.escapement.to_radians(),
                        anchor,
                        text,
                    });
                }
            }
            _ => *unknown.entry(func).or_default() += 1,
        }
        if shapes.len() > MAX_SHAPES {
            return Err(EmfRefusal::TooManyShapes { limit: MAX_SHAPES });
        }
    }
    let mut notes: Vec<String> = unknown
        .into_iter()
        .map(|(func, n)| format!("WMF record type {func:#06x} not played ({n})"))
        .collect();
    if patterns > 0 {
        notes.push(format!(
            "WMF pattern and hatch brushes not played ({patterns})"
        ));
    }
    notes.truncate(MAX_NOTES);
    Ok(EmfDrawing { shapes, notes })
}
