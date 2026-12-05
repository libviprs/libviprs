//! Drawing a custom object from the proxy graphics saved with it (issue #1749).
//!
//! AutoCAD keeps, next to every custom object (an AEC wall, a Civil 3D alignment, an RTEXT, any
//! class whose object enabler is missing), a metafile of what it looked like when it was saved. A
//! plot draws that metafile, so an object nobody has the enabler for still shows. This module reads
//! the metafile through acadrust's checked decoder and turns it into what the conversion draws: open
//! and closed polylines (a circle and an arc keep their exact curve as bulges when the plane they
//! lie in is parallel to the sheet), solid regions, and text runs, all in the coordinates of the block the
//! object sits in and projected onto the sheet's plane.
//!
//! The metafile is a stream of records: primitives, trait records that colour what follows (colour,
//! true colour, layer, lineweight, fill) and a stack of model transforms. A pop with nothing pushed
//! is ignored, a push past 16 deep is skipped with its pop, and a record the decoder does not know
//! is counted by its type and left out; the rest still draws. Nothing here reads a file: the
//! bytes are the entity's own, behind the byte cap in [`MAX_BYTES`] and the record and nesting caps of acadrust's checked decoder.

use std::collections::BTreeSet;

use acadrust::entities::{
    CheckedProxyGraphicRecord as R, CheckedProxyGraphics, ProxyGraphicCommand as C,
};
use acadrust::types::Vector3;

/// The most bytes of graphics one entity may carry.
pub(crate) const MAX_BYTES: usize = 1 << 20;
/// A circle drawn through a transform that is not a similarity is cut into this many chords, and an
/// arc into at least one in this many degrees.
const CIRCLE_CHORDS: usize = 72;

/// How a primitive is coloured: by the object (`Inherit`), by an index, or by a true colour.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Paint {
    Inherit,
    Aci(u8),
    True([u8; 3]),
}

/// An open or closed polyline: points as `[x, y, bulge]`, the bulge of the segment that starts there.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Stroke {
    pub points: Vec<[f64; 3]>,
    pub closed: bool,
    pub paint: Paint,
    /// In hundredths of a millimetre, when the graphics set one.
    pub lineweight: Option<i32>,
    /// The layer table index the graphics put it on.
    pub layer: Option<u32>,
}

/// A solid region.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Fill {
    pub ring: Vec<[f64; 2]>,
    pub paint: Paint,
    pub layer: Option<u32>,
}

/// A run of text.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Text {
    pub at: [f64; 2],
    pub height: f64,
    pub rotation: f64,
    pub width_factor: f64,
    pub content: String,
    pub paint: Paint,
    pub layer: Option<u32>,
}

/// What a metafile draws.
#[derive(Debug, Default)]
pub(crate) struct Drawn {
    pub strokes: Vec<Stroke>,
    pub fills: Vec<Fill>,
    pub texts: Vec<Text>,
    /// The record types the player does not draw (and the ones it could not apply), once each.
    pub skipped: BTreeSet<u32>,
    /// The metafile holds an extents record and nothing else that draws: only the box was saved.
    pub box_only: bool,
}

/// Why a metafile draws nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Refusal {
    /// More bytes or records than the caps.
    TooLarge,
    /// The bytes are not a whole metafile.
    Unreadable,
}

type Matrix = [[f64; 4]; 4];

const IDENTITY: Matrix = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

fn product(a: &Matrix, b: &Matrix) -> Matrix {
    let mut out = [[0.0; 4]; 4];
    for (r, row) in out.iter_mut().enumerate() {
        for (c, cell) in row.iter_mut().enumerate() {
            *cell = (0..4).map(|k| a[r][k] * b[k][c]).sum();
        }
    }
    out
}

/// A point through the matrix, translation included.
fn point(m: &Matrix, p: Vector3) -> [f64; 3] {
    [0, 1, 2].map(|r| m[r][0] * p.x + m[r][1] * p.y + m[r][2] * p.z + m[r][3])
}

/// A direction through the matrix: its linear part alone.
fn direction(m: &Matrix, p: [f64; 3]) -> [f64; 3] {
    [0, 1, 2].map(|r| m[r][0] * p[0] + m[r][1] * p[1] + m[r][2] * p[2])
}

fn vec3(v: Vector3) -> [f64; 3] {
    [v.x, v.y, v.z]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn length(a: [f64; 3]) -> f64 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}

fn unit(a: [f64; 3]) -> Option<[f64; 3]> {
    let l = length(a);
    (l.is_finite() && l > 1e-12).then(|| a.map(|v| v / l))
}

/// The scale of the matrix when it turns, moves and scales evenly (a similarity), else `None`.
fn similarity(m: &Matrix) -> Option<f64> {
    let axes = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]].map(|a| direction(m, a));
    let s = length(axes[0]);
    let near = |a: f64, b: f64| (a - b).abs() <= 1e-9 * a.abs().max(b.abs()).max(1.0);
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    (s > 1e-12
        && near(length(axes[1]), s)
        && near(length(axes[2]), s)
        && dot(axes[0], axes[1]).abs() <= 1e-9 * s * s
        && dot(axes[0], axes[2]).abs() <= 1e-9 * s * s
        && dot(axes[1], axes[2]).abs() <= 1e-9 * s * s)
        .then_some(s)
}

/// An arbitrary perpendicular pair to the unit normal `n`, the arbitrary axis algorithm's.
fn plane_axes(n: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let seed = if n[0].abs() < 1.0 / 64.0 && n[1].abs() < 1.0 / 64.0 {
        [0.0, 1.0, 0.0]
    } else {
        [0.0, 0.0, 1.0]
    };
    let u = unit(cross(seed, n)).unwrap_or([1.0, 0.0, 0.0]);
    (u, cross(n, u))
}

/// The trait records in force.
#[derive(Clone, Copy)]
struct Traits {
    paint: Paint,
    lineweight: Option<i32>,
    layer: Option<u32>,
    fill: bool,
}

/// The circle through three points: its centre, radius and unit normal, or `None` when they are in a line.
fn circle_through(p: [Vector3; 3]) -> Option<([f64; 3], f64, [f64; 3])> {
    let [a, b, c] = p.map(vec3);
    let sub = |x: [f64; 3], y: [f64; 3]| [x[0] - y[0], x[1] - y[1], x[2] - y[2]];
    let (ab, ac) = (sub(b, a), sub(c, a));
    let n = cross(ab, ac);
    let nn = n[0] * n[0] + n[1] * n[1] + n[2] * n[2];
    if !(nn.is_finite() && nn > 1e-18) {
        return None;
    }
    let (ab2, ac2) = (
        ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2],
        ac[0] * ac[0] + ac[1] * ac[1] + ac[2] * ac[2],
    );
    // centre = a + ((|ab|^2 ac - |ac|^2 ab) x n) / (2 |n|^2) written the stable way round.
    let t = cross(
        [
            ab2 * ac[0] - ac2 * ab[0],
            ab2 * ac[1] - ac2 * ab[1],
            ab2 * ac[2] - ac2 * ab[2],
        ],
        n,
    );
    let centre = [
        a[0] + t[0] / (2.0 * nn),
        a[1] + t[1] / (2.0 * nn),
        a[2] + t[2] / (2.0 * nn),
    ];
    let radius = length(sub(a, centre));
    Some((centre, radius, unit(n)?))
}

struct Player {
    m: Matrix,
    stack: Vec<Matrix>,
    traits: Traits,
    out: Drawn,
}

impl Player {
    fn stroke(&mut self, points: Vec<[f64; 3]>, closed: bool) {
        if points.len() >= 2 {
            self.out.strokes.push(Stroke {
                points,
                closed,
                paint: self.traits.paint,
                lineweight: self.traits.lineweight,
                layer: self.traits.layer,
            });
        }
    }

    /// A polyline of 3D points, projected.
    fn polyline(&mut self, pts: &[Vector3], closed: bool) {
        let points = pts
            .iter()
            .map(|p| {
                let q = point(&self.m, *p);
                [q[0], q[1], 0.0]
            })
            .collect();
        self.stroke(points, closed);
    }

    /// An arc of the circle (`centre`, `radius`, unit `normal`) from the direction `start` through the
    /// signed `sweep` (counter-clockwise about the normal when positive), or the whole circle when the
    /// sweep is a full turn.
    fn arc(
        &mut self,
        centre: [f64; 3],
        radius: f64,
        normal: [f64; 3],
        start: [f64; 3],
        sweep: f64,
    ) {
        if !(radius.is_finite() && radius > 0.0 && sweep.is_finite() && sweep != 0.0) {
            return;
        }
        let Some(u) = unit(start).or_else(|| Some(plane_axes(normal).0)) else {
            return;
        };
        let v = cross(normal, u);
        let full = sweep.abs() >= std::f64::consts::TAU - 1e-9;
        let sweep = if full { std::f64::consts::TAU } else { sweep };
        let on = |t: f64| {
            let (s, c) = t.sin_cos();
            Vector3::new(
                centre[0] + radius * (c * u[0] + s * v[0]),
                centre[1] + radius * (c * u[1] + s * v[1]),
                centre[2] + radius * (c * u[2] + s * v[2]),
            )
        };
        // Exact when the plane stays parallel to the sheet and the map keeps shapes: the chords are
        // bulges. A half turn at most to a segment, so the bulge stays finite and well conditioned.
        if similarity(&self.m).is_some() {
            let (eu, ev) = (direction(&self.m, u), direction(&self.m, v));
            let flat = eu[2].abs() <= 1e-9 * length(eu) && ev[2].abs() <= 1e-9 * length(ev);
            if flat {
                // The way the parameter runs on the sheet: counter-clockwise, or mirrored.
                let turn = eu[0] * ev[1] - eu[1] * ev[0];
                let signed = if turn >= 0.0 { sweep } else { -sweep };
                let pieces = if full {
                    2
                } else {
                    (sweep.abs() / std::f64::consts::PI).ceil() as usize
                };
                let bulge = (signed / (4.0 * pieces as f64)).tan();
                let mut points: Vec<[f64; 3]> = (0..=pieces)
                    .map(|i| {
                        let q = point(&self.m, on(sweep * i as f64 / pieces as f64));
                        [q[0], q[1], bulge]
                    })
                    .collect();
                if full {
                    points.pop();
                } else if let Some(last) = points.last_mut() {
                    last[2] = 0.0;
                }
                self.stroke(points, full);
                return;
            }
        }
        // Anything else is cut into chords and projected: an ellipse on the sheet, an edge-on circle.
        let chords = ((sweep.abs() / std::f64::consts::TAU) * CIRCLE_CHORDS as f64)
            .ceil()
            .max(2.0) as usize;
        let pts: Vec<Vector3> = (0..=chords)
            .map(|i| on(sweep * i as f64 / chords as f64))
            .collect();
        if full {
            self.polyline(&pts[..chords], true);
        } else {
            self.polyline(&pts, false);
        }
    }

    fn text(&mut self, at: Vector3, dir: Vector3, height: f64, width_factor: f64, content: String) {
        let p = point(&self.m, at);
        let d = direction(&self.m, vec3(dir));
        let scale = similarity(&self.m).or_else(|| {
            unit(direction(&self.m, [0.0, 1.0, 0.0]))
                .map(|_| length(direction(&self.m, [0.0, 1.0, 0.0])))
        });
        let Some(scale) = scale else { return };
        if !(height.is_finite() && height > 0.0) || content.trim().is_empty() {
            return;
        }
        self.out.texts.push(Text {
            at: [p[0], p[1]],
            height: height * scale,
            rotation: d[1].atan2(d[0]),
            width_factor: if width_factor.is_finite() && width_factor > 0.0 {
                width_factor
            } else {
                1.0
            },
            content,
            paint: self.traits.paint,
            layer: self.traits.layer,
        });
    }

    fn command(&mut self, c: &C) {
        match c {
            C::Extents(_) => {}
            C::Circle {
                center,
                radius,
                normal,
            } => {
                if let Some(n) = unit(vec3(*normal)) {
                    self.arc(vec3(*center), *radius, n, [0.0; 3], std::f64::consts::TAU);
                }
            }
            C::Circle3(p) => {
                if let Some((c, r, n)) = circle_through(*p) {
                    self.arc(c, r, n, [0.0; 3], std::f64::consts::TAU);
                } else {
                    self.polyline(p, true);
                }
            }
            C::CircularArc {
                center,
                radius,
                normal,
                start_direction,
                sweep_angle,
                ..
            } => {
                if let Some(n) = unit(vec3(*normal)) {
                    self.arc(
                        vec3(*center),
                        *radius,
                        n,
                        vec3(*start_direction),
                        *sweep_angle,
                    );
                }
            }
            C::CircularArc3 { points, .. } => {
                if let Some((c, r, n)) = circle_through(*points) {
                    // The points run counter-clockwise about the normal, so the sweep is the way
                    // from the first to the last.
                    let [a, _, z] = points.map(vec3);
                    let (u, v) = (
                        unit([a[0] - c[0], a[1] - c[1], a[2] - c[2]]),
                        unit([z[0] - c[0], z[1] - c[1], z[2] - c[2]]),
                    );
                    if let (Some(u), Some(v)) = (u, v) {
                        let w = cross(n, u);
                        let sweep = (v[0] * w[0] + v[1] * w[1] + v[2] * w[2])
                            .atan2(v[0] * u[0] + v[1] * u[1] + v[2] * u[2]);
                        let sweep = if sweep <= 0.0 {
                            sweep + std::f64::consts::TAU
                        } else {
                            sweep
                        };
                        self.arc(c, r, n, u, sweep);
                    }
                } else {
                    self.polyline(points, false);
                }
            }
            C::Polyline(p) | C::PolylineWithNormal { vertices: p, .. } => self.polyline(p, false),
            C::Polygon(p) => {
                if self.traits.fill {
                    let ring: Vec<[f64; 2]> = p
                        .iter()
                        .map(|v| {
                            let q = point(&self.m, *v);
                            [q[0], q[1]]
                        })
                        .collect();
                    if ring.len() >= 3 {
                        self.out.fills.push(Fill {
                            ring,
                            paint: self.traits.paint,
                            layer: self.traits.layer,
                        });
                    }
                } else {
                    self.polyline(p, true);
                }
            }
            C::PushTransform(m) => {
                // The decoder refuses nesting past sixteen, so the stack is bounded.
                let rows = [0, 1, 2, 3].map(|r| [0, 1, 2, 3].map(|k| m[r * 4 + k]));
                self.stack.push(self.m);
                self.m = product(&self.m, &rows);
            }
            C::PopTransform => {
                if let Some(prev) = self.stack.pop() {
                    self.m = prev;
                }
            }
            C::ColorIndex(i) => {
                self.traits.paint = match *i {
                    1..=255 => Paint::Aci(*i as u8),
                    _ => Paint::Inherit,
                };
            }
            C::EncodedColor(w) => {
                let [m, r, g, b] = w.to_be_bytes();
                self.traits.paint = match m {
                    0xC2 => Paint::True([r, g, b]),
                    0xC3 if b != 0 => Paint::Aci(b),
                    _ => Paint::Inherit,
                };
            }
            C::LayerIndex(i) => self.traits.layer = Some(*i),
            C::LineWeight(w) => self.traits.lineweight = (*w >= 0).then_some(*w),
            C::Fill(on) => self.traits.fill = *on,
            // Selection markers, linetype, scale and thickness do not change what a plan shows.
            C::SelectionMarker(_)
            | C::LineTypeIndex(_)
            | C::LineTypeScale(_)
            | C::PlotStyleName(_)
            | C::Thickness(_)
            | C::Compatibility51Zero => {}
            // A grid of vertices is drawn as its rows and its columns.
            C::Mesh {
                rows,
                columns,
                vertices,
                ..
            } => {
                let (r, k) = (*rows as usize, *columns as usize);
                if r > 0 && k > 0 && r.checked_mul(k) == Some(vertices.len()) {
                    for i in 0..r {
                        self.polyline(&vertices[i * k..(i + 1) * k], false);
                    }
                    for j in 0..k {
                        let column: Vec<Vector3> = (0..r).map(|i| vertices[i * k + j]).collect();
                        self.polyline(&column, false);
                    }
                } else {
                    self.out.skipped.insert(c.record_type());
                }
            }
            // Each face is its vertex count (negative for a hole) and that many indices: a face is
            // drawn like a polygon, a hole as an outline.
            C::Shell {
                vertices,
                face_list,
                ..
            } => {
                let mut at = 0;
                while at < face_list.len() {
                    let n = face_list[at].unsigned_abs() as usize;
                    let ring: Option<Vec<Vector3>> =
                        face_list.get(at + 1..at + 1 + n).and_then(|ix| {
                            ix.iter()
                                .map(|i| vertices.get(*i as usize).copied())
                                .collect()
                        });
                    let Some(ring) = ring else {
                        self.out.skipped.insert(c.record_type());
                        break;
                    };
                    if face_list[at] < 0 {
                        self.polyline(&ring, true);
                    } else {
                        self.command(&C::Polygon(ring));
                    }
                    at += 1 + n;
                }
            }
            C::LwPolyline(p) => {
                let z = p.elevation.unwrap_or(0.0);
                // Bulges are exact only where the map keeps shapes and the sheet plane stays flat; a
                // mirror turns the arcs the other way.
                let (eu, ev) = (
                    direction(&self.m, [1.0, 0.0, 0.0]),
                    direction(&self.m, [0.0, 1.0, 0.0]),
                );
                let kept = similarity(&self.m).is_some()
                    && eu[2].abs() <= 1e-9 * length(eu)
                    && ev[2].abs() <= 1e-9 * length(ev);
                let sign = if eu[0] * ev[1] - eu[1] * ev[0] >= 0.0 {
                    1.0
                } else {
                    -1.0
                };
                let points = p
                    .points
                    .iter()
                    .enumerate()
                    .map(|(i, q)| {
                        let w = point(&self.m, Vector3::new(q[0], q[1], z));
                        let bulge = p.bulges.get(i).copied().unwrap_or(0.0);
                        [w[0], w[1], if kept { sign * bulge } else { 0.0 }]
                    })
                    .collect();
                if !kept && p.bulges.iter().any(|b| *b != 0.0) {
                    self.out.skipped.insert(c.record_type());
                }
                self.stroke(points, p.is_closed());
            }
            // An infinite line has no place on a sheet, and a clip is not applied: they are named.
            C::XLine(_) | C::Ray(_) | C::PushClip(_) | C::PopClip => {
                self.out.skipped.insert(c.record_type());
            }
            // The second form of the push nests like the first, but its matrix is not applied: it
            // keeps the stack in step with its pop and is named.
            C::PushTransform2(_) => {
                self.out.skipped.insert(c.record_type());
                self.stack.push(self.m);
            }
            C::StyledUnicodeText(t) => self.text(
                t.position,
                t.direction,
                t.height,
                t.width_factor,
                t.text.clone(),
            ),
            C::LegacyText(t) => {
                // The bytes are in the drawing's code page, which a metafile does not name: ASCII
                // draws, anything else is a question mark rather than a guess.
                let content: String = t
                    .text
                    .iter()
                    .map(|b| {
                        if (0x20..0x7F).contains(b) {
                            char::from(*b)
                        } else {
                            '?'
                        }
                    })
                    .collect();
                self.text(t.position, t.direction, t.height, t.width_factor, content);
            }
        }
    }
}

/// Plays the metafile `bytes`.
///
/// # Errors
///
/// [`Refusal::TooLarge`] over the byte cap, and [`Refusal::Unreadable`] for bytes the checked
/// decoder rejects.
pub(crate) fn draw(bytes: &[u8]) -> Result<Drawn, Refusal> {
    if bytes.len() > MAX_BYTES {
        return Err(Refusal::TooLarge);
    }
    let graphics = CheckedProxyGraphics::decode_checked(bytes).map_err(|_| Refusal::Unreadable)?;
    let mut player = Player {
        m: IDENTITY,
        stack: Vec::new(),
        traits: Traits {
            paint: Paint::Inherit,
            lineweight: None,
            layer: None,
            fill: false,
        },
        out: Drawn::default(),
    };
    let mut extents = false;
    for record in &graphics.records {
        match record {
            R::Command(C::Extents(_)) => extents = true,
            R::Command(c) => player.command(c),
            R::FillOff => player.traits.fill = false,
            R::UnicodeText(t) => player.text(
                t.position,
                t.direction,
                t.height,
                t.width_factor,
                t.text.clone(),
            ),
            R::Unknown { record_type, .. } => {
                player.out.skipped.insert(*record_type);
            }
        }
    }
    let mut out = player.out;
    out.box_only = extents
        && out.strokes.is_empty()
        && out.fills.is_empty()
        && out.texts.is_empty()
        && out.skipped.is_empty();
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::{FRAC_PI_2, TAU};

    fn bytes(commands: Vec<C>) -> Vec<u8> {
        CheckedProxyGraphics {
            records: commands.into_iter().map(R::Command).collect(),
        }
        .encode_checked()
        .unwrap()
    }

    fn v(x: f64, y: f64) -> Vector3 {
        Vector3::new(x, y, 0.0)
    }

    fn up() -> Vector3 {
        Vector3::new(0.0, 0.0, 1.0)
    }

    fn translate(x: f64, y: f64) -> C {
        let mut m = [0.0; 16];
        for i in [0, 5, 10, 15] {
            m[i] = 1.0;
        }
        m[3] = x;
        m[7] = y;
        C::PushTransform(m)
    }

    #[test]
    fn a_circle_in_the_sheets_plane_is_two_half_turn_bulges() {
        let d = draw(&bytes(vec![C::Circle {
            center: v(100.0, 100.0),
            radius: 10.0,
            normal: up(),
        }]))
        .unwrap();
        let s = &d.strokes[0];
        assert!(s.closed && s.points.len() == 2);
        assert!((s.points[0][0] - 110.0).abs() < 1e-9 && (s.points[1][0] - 90.0).abs() < 1e-9);
        assert!(s.points.iter().all(|p| (p[2] - 1.0).abs() < 1e-9));
    }

    #[test]
    fn a_quarter_arc_runs_from_east_to_north_with_a_quarter_bulge() {
        let d = draw(&bytes(vec![C::CircularArc {
            center: v(200.0, 100.0),
            radius: 20.0,
            normal: up(),
            start_direction: Vector3::new(1.0, 0.0, 0.0),
            sweep_angle: FRAC_PI_2,
            arc_type: 0,
        }]))
        .unwrap();
        let p = &d.strokes[0].points;
        assert_eq!(p.len(), 2);
        assert!((p[0][0] - 220.0).abs() < 1e-9 && (p[0][1] - 100.0).abs() < 1e-9);
        assert!((p[1][0] - 200.0).abs() < 1e-9 && (p[1][1] - 120.0).abs() < 1e-9);
        assert!((p[0][2] - (FRAC_PI_2 / 4.0).tan()).abs() < 1e-9 && p[1][2] == 0.0);
    }

    #[test]
    fn a_mirrored_map_reverses_the_bulge() {
        let mut mirror = [0.0; 16];
        mirror[0] = -1.0;
        mirror[5] = 1.0;
        mirror[10] = 1.0;
        mirror[15] = 1.0;
        let d = draw(&bytes(vec![
            C::PushTransform(mirror),
            C::CircularArc {
                center: v(0.0, 0.0),
                radius: 1.0,
                normal: up(),
                start_direction: Vector3::new(1.0, 0.0, 0.0),
                sweep_angle: FRAC_PI_2,
                arc_type: 0,
            },
        ]))
        .unwrap();
        let p = &d.strokes[0].points;
        assert!(p[0][2] < 0.0, "{p:?}");
        assert!((p[0][0] + 1.0).abs() < 1e-9 && (p[1][1] - 1.0).abs() < 1e-9);
    }

    #[test]
    fn an_edge_on_circle_is_cut_into_chords() {
        let d = draw(&bytes(vec![C::Circle {
            center: v(0.0, 0.0),
            radius: 1.0,
            normal: Vector3::new(1.0, 0.0, 0.0),
        }]))
        .unwrap();
        assert_eq!(d.strokes[0].points.len(), CIRCLE_CHORDS);
        assert!(
            d.strokes[0]
                .points
                .iter()
                .all(|p| p[2] == 0.0 && p[0].abs() < 1e-9)
        );
    }

    #[test]
    fn three_points_make_a_circle_and_an_arc_through_them() {
        let d = draw(&bytes(vec![C::CircularArc3 {
            points: [v(1.0, 0.0), v(0.0, 1.0), v(-1.0, 0.0)],
            arc_type: 0,
        }]))
        .unwrap();
        let p = &d.strokes[0].points;
        assert!(
            (p[0][0] - 1.0).abs() < 1e-9 && (p.last().unwrap()[0] + 1.0).abs() < 1e-9,
            "{p:?}"
        );
        let total: f64 = p
            .iter()
            .filter(|q| q[2] != 0.0)
            .map(|q| 4.0 * q[2].atan())
            .sum();
        assert!((total - std::f64::consts::PI).abs() < 1e-9, "{total}");
    }

    #[test]
    fn the_stack_composes_inner_first_and_pops_cleanly() {
        let mut scale = [0.0; 16];
        for i in [0, 5, 10] {
            scale[i] = 2.0;
        }
        scale[15] = 1.0;
        let d = draw(&bytes(vec![
            translate(100.0, 50.0),
            C::PushTransform(scale),
            C::Polyline(vec![v(1.0, 1.0), v(2.0, 2.0)]),
            C::PopTransform,
            C::Polyline(vec![v(1.0, 1.0), v(2.0, 2.0)]),
            C::PopTransform,
            C::PopTransform,
            C::Polyline(vec![v(1.0, 1.0), v(2.0, 2.0)]),
        ]))
        .unwrap();
        let first: Vec<_> = d
            .strokes
            .iter()
            .map(|s| (s.points[0][0], s.points[0][1]))
            .collect();
        assert_eq!(first, [(102.0, 52.0), (101.0, 51.0), (1.0, 1.0)]);
    }

    #[test]
    fn pushes_past_sixteen_are_refused_by_the_decoder() {
        // Sixteen deep draws and unwinds; one more is not a metafile acadrust will encode or decode.
        let nested = |n: usize| -> Vec<C> {
            let mut records: Vec<C> = (0..n).map(|_| translate(1.0, 0.0)).collect();
            records.push(C::Polyline(vec![v(0.0, 0.0), v(1.0, 0.0)]));
            records.extend((0..n).map(|_| C::PopTransform));
            records.push(C::Polyline(vec![v(0.0, 0.0), v(1.0, 0.0)]));
            records
        };
        let d = draw(&bytes(nested(16))).unwrap();
        assert_eq!(d.strokes[0].points[0][0], 16.0);
        assert_eq!(d.strokes[1].points[0][0], 0.0);
        let too_deep = CheckedProxyGraphics {
            records: nested(17).into_iter().map(R::Command).collect(),
        };
        assert!(too_deep.encode_checked().is_err());
    }

    #[test]
    fn traits_apply_to_what_follows() {
        let d = draw(&bytes(vec![
            C::ColorIndex(1),
            C::LineWeight(50),
            C::LayerIndex(2),
            C::Polyline(vec![v(0.0, 0.0), v(1.0, 0.0)]),
            C::EncodedColor(0xC212_3456),
            C::LineWeight(-3),
            C::Polyline(vec![v(0.0, 0.0), v(1.0, 0.0)]),
            C::EncodedColor(0xC300_0005),
            C::Polyline(vec![v(0.0, 0.0), v(1.0, 0.0)]),
            C::ColorIndex(256),
            C::Polyline(vec![v(0.0, 0.0), v(1.0, 0.0)]),
        ]))
        .unwrap();
        let s = &d.strokes;
        assert_eq!(
            (s[0].paint, s[0].lineweight, s[0].layer),
            (Paint::Aci(1), Some(50), Some(2))
        );
        assert_eq!(
            (s[1].paint, s[1].lineweight),
            (Paint::True([0x12, 0x34, 0x56]), None)
        );
        assert_eq!(s[2].paint, Paint::Aci(5));
        assert_eq!(s[3].paint, Paint::Inherit);
    }

    #[test]
    fn a_polygon_fills_only_while_fill_is_on() {
        let sq = vec![v(0.0, 0.0), v(1.0, 0.0), v(1.0, 1.0)];
        let d = draw(&bytes(vec![
            C::Fill(true),
            C::Polygon(sq.clone()),
            C::Fill(false),
            C::Polygon(sq),
        ]))
        .unwrap();
        assert_eq!((d.fills.len(), d.strokes.len()), (1, 1));
        assert!(d.strokes[0].closed);
    }

    #[test]
    fn only_extents_is_box_only_and_an_unknown_record_is_named() {
        let d = draw(&bytes(vec![C::Extents([v(0.0, 0.0), v(1.0, 1.0)])])).unwrap();
        assert!(d.box_only);
        let raw = CheckedProxyGraphics {
            records: vec![R::Unknown {
                record_type: 99,
                data: vec![0; 4],
            }],
        }
        .encode_checked()
        .unwrap();
        let d = draw(&raw).unwrap();
        assert!(!d.box_only && d.skipped.contains(&99));
    }

    #[test]
    fn hostile_bytes_are_refused() {
        assert_eq!(draw(&[1, 2, 3]).unwrap_err(), Refusal::Unreadable);
        assert_eq!(
            draw(&vec![0; MAX_BYTES + 1]).unwrap_err(),
            Refusal::TooLarge
        );
        // One record over the decoder's cap: the header's count is raised, since it will not encode it.
        let mut many = bytes(vec![C::PopTransform; 65_536]);
        many[4..8].copy_from_slice(&65_537u32.to_le_bytes());
        assert_eq!(draw(&many).unwrap_err(), Refusal::Unreadable);
        // A full turn and a zero radius are not arcs with a NaN in them.
        let d = draw(&bytes(vec![C::Circle {
            center: v(0.0, 0.0),
            radius: 0.0,
            normal: up(),
        }]))
        .unwrap();
        assert!(d.strokes.is_empty());
        let _ = TAU;
    }
}
