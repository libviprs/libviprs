//! Cutting an INSERT's block to its XCLIP boundary (#1741).
//!
//! The boundary is a polygon in the block definition's coordinates. Lines, polylines (arcs kept as
//! arcs), arcs and circles are cut exactly at the polygon's edges and the pieces inside are kept;
//! a boundary stored for an inverted clip is already the polygon to keep, with the outer box and the
//! hole in one ring, and the even-odd rule reads it the same way. Any other entity is kept whole
//! when its anchor is inside and dropped when it is not, and the caller says so. Clips of
//! nested INSERTs intersect: a point is kept when it is inside every ring.

use std::f64::consts::TAU;

use crate::pvec::{Point3, RawGeometry, RawVertex};

/// A clip polygon in one block's coordinates.
pub(super) type Ring = Vec<[f64; 2]>;

/// The most vertices a ring may have, and the most rings that apply to one entity.
pub(super) const MAX_RING_VERTICES: usize = 4096;
pub(super) const MAX_RINGS: usize = 16;

const EPS: f64 = 1e-9;

/// Even-odd crossing count of `p` against the closed polygon `ring`.
fn in_ring(ring: &[[f64; 2]], p: [f64; 2]) -> bool {
    let mut inside = false;
    for (i, a) in ring.iter().enumerate() {
        let b = &ring[(i + 1) % ring.len()];
        if (a[1] > p[1]) != (b[1] > p[1])
            && p[0] < (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]) + a[0]
        {
            inside = !inside;
        }
    }
    inside
}

/// Whether `p` is inside every ring.
pub(super) fn inside(rings: &[Ring], p: [f64; 2]) -> bool {
    rings.iter().all(|r| in_ring(r, p))
}

/// `ring` through the affine map `[m00, m01, m10, m11, tx, ty]`.
pub(super) fn mapped(ring: &[[f64; 2]], m: [f64; 6]) -> Ring {
    ring.iter()
        .map(|p| {
            [
                m[0] * p[0] + m[1] * p[1] + m[4],
                m[2] * p[0] + m[3] * p[1] + m[5],
            ]
        })
        .collect()
}

/// The inverse of an affine map, or `None` for a singular one.
pub(super) fn inverse(m: [f64; 6]) -> Option<[f64; 6]> {
    let det = m[0] * m[3] - m[1] * m[2];
    if !det.is_finite() || det.abs() < 1e-12 {
        return None;
    }
    let (a, b, c, d) = (m[3] / det, -m[1] / det, -m[2] / det, m[0] / det);
    Some([a, b, c, d, -(a * m[4] + b * m[5]), -(c * m[4] + d * m[5])])
}

/// The parameters in (0, 1) at which the segment `a`-`b` crosses an edge of any ring.
fn segment_cuts(a: [f64; 2], b: [f64; 2], rings: &[Ring]) -> Vec<f64> {
    let mut out = Vec::new();
    let r = [b[0] - a[0], b[1] - a[1]];
    for ring in rings {
        for (i, p) in ring.iter().enumerate() {
            let q = ring[(i + 1) % ring.len()];
            let s = [q[0] - p[0], q[1] - p[1]];
            let denom = r[0] * s[1] - r[1] * s[0];
            if denom.abs() < 1e-15 {
                continue;
            }
            let (pa0, pa1) = (p[0] - a[0], p[1] - a[1]);
            let t = (pa0 * s[1] - pa1 * s[0]) / denom;
            let u = (pa0 * r[1] - pa1 * r[0]) / denom;
            if t > EPS && t < 1.0 - EPS && (-EPS..=1.0 + EPS).contains(&u) {
                out.push(t);
            }
        }
    }
    out
}

/// A circular arc as `centre + radius * (cos, sin)(start + t * sweep)`, t in [0, 1].
#[derive(Clone, Copy)]
struct Arc {
    c: [f64; 2],
    r: f64,
    start: f64,
    sweep: f64,
}

impl Arc {
    fn at(&self, t: f64) -> [f64; 2] {
        let a = self.start + t * self.sweep;
        [self.c[0] + self.r * a.cos(), self.c[1] + self.r * a.sin()]
    }

    /// The parameters in (0, 1) at which the arc crosses an edge of any ring.
    fn cuts(&self, rings: &[Ring]) -> Vec<f64> {
        let mut out = Vec::new();
        for ring in rings {
            for (i, p) in ring.iter().enumerate() {
                let q = ring[(i + 1) % ring.len()];
                let d = [q[0] - p[0], q[1] - p[1]];
                let f = [p[0] - self.c[0], p[1] - self.c[1]];
                let a = d[0] * d[0] + d[1] * d[1];
                if a < 1e-18 {
                    continue;
                }
                let b = 2.0 * (f[0] * d[0] + f[1] * d[1]);
                let c = f[0] * f[0] + f[1] * f[1] - self.r * self.r;
                let disc = b * b - 4.0 * a * c;
                if disc < 0.0 {
                    continue;
                }
                let root = disc.sqrt();
                for k in [(-b - root) / (2.0 * a), (-b + root) / (2.0 * a)] {
                    if !(-EPS..=1.0 + EPS).contains(&k) {
                        continue;
                    }
                    let x = [p[0] + k * d[0] - self.c[0], p[1] + k * d[1] - self.c[1]];
                    let ang = x[1].atan2(x[0]);
                    if let Some(t) = angle_fraction(self.start, self.sweep, ang)
                        && t > EPS
                        && t < 1.0 - EPS
                    {
                        out.push(t);
                    }
                }
            }
        }
        out
    }
}

/// Where `ang` falls along the arc `start` + `sweep`, as a fraction, when it is on it.
fn angle_fraction(start: f64, sweep: f64, ang: f64) -> Option<f64> {
    let mut d = (ang - start) % TAU;
    if sweep >= 0.0 {
        if d < 0.0 {
            d += TAU;
        }
    } else if d > 0.0 {
        d -= TAU;
    }
    let t = d / sweep;
    (-EPS..=1.0 + EPS).contains(&t).then_some(t)
}

/// The sorted parameters `0, cuts..., 1` as the intervals between them that are inside the rings,
/// by the point `mid` gives for each interval's middle.
fn kept_intervals(
    mut cuts: Vec<f64>,
    mid: impl Fn(f64) -> [f64; 2],
    rings: &[Ring],
) -> Vec<(f64, f64, bool)> {
    cuts.push(0.0);
    cuts.push(1.0);
    cuts.sort_by(f64::total_cmp);
    cuts.dedup_by(|a, b| (*a - *b).abs() < EPS);
    cuts.windows(2)
        .map(|w| (w[0], w[1], inside(rings, mid((w[0] + w[1]) / 2.0))))
        .collect()
}

/// One segment of a polyline as a line or an arc.
enum Seg {
    Line([f64; 2], [f64; 2]),
    Curve(Arc, [f64; 2], [f64; 2]),
}

fn segment(a: &RawVertex, b: &RawVertex) -> Seg {
    let (p, q) = ([a.x, a.y], [b.x, b.y]);
    if a.bulge.abs() < 1e-12 {
        return Seg::Line(p, q);
    }
    let chord = [q[0] - p[0], q[1] - p[1]];
    let c = chord[0].hypot(chord[1]);
    if c < 1e-12 {
        return Seg::Line(p, q);
    }
    let n = [-chord[1] / c, chord[0] / c];
    let off = (c / 2.0) * (1.0 - a.bulge * a.bulge) / (2.0 * a.bulge);
    let centre = [
        (p[0] + q[0]) / 2.0 + n[0] * off,
        (p[1] + q[1]) / 2.0 + n[1] * off,
    ];
    let r = (p[0] - centre[0]).hypot(p[1] - centre[1]);
    let start = (p[1] - centre[1]).atan2(p[0] - centre[0]);
    Seg::Curve(
        Arc {
            c: centre,
            r,
            start,
            sweep: 4.0 * a.bulge.atan(),
        },
        p,
        q,
    )
}

/// What cutting one entity to the rings came to.
pub(super) enum Cut {
    /// The whole entity stands.
    Whole,
    /// Nothing of it is inside.
    Nothing,
    /// These pieces stand in its place.
    Pieces(Vec<RawGeometry>),
}

/// Cuts `geometry` to `rings`. The second value is true for a geometry that cannot be cut and was
/// kept or dropped whole by its anchor.
pub(super) fn cut(geometry: &RawGeometry, rings: &[Ring]) -> (Cut, bool) {
    let anchored = |p: [f64; 2]| {
        (
            if inside(rings, p) {
                Cut::Whole
            } else {
                Cut::Nothing
            },
            true,
        )
    };
    match geometry {
        RawGeometry::Line { start, end } => {
            let (a, b) = ([start[0], start[1]], [end[0], end[1]]);
            let pieces = kept_intervals(
                segment_cuts(a, b, rings),
                |t| [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])],
                rings,
            );
            let z = |t: f64| start[2] + t * (end[2] - start[2]);
            let at =
                |t: f64| -> Point3 { [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), z(t)] };
            (
                join(pieces, |t0, t1| RawGeometry::Line {
                    start: at(t0),
                    end: at(t1),
                }),
                false,
            )
        }
        RawGeometry::Polyline {
            vertices,
            closed,
            elevation,
            normal,
        } if vertices.len() >= 2 => (
            cut_polyline(vertices, *closed, *elevation, *normal, rings),
            false,
        ),
        RawGeometry::Circle {
            center,
            radius,
            normal,
        } if is_up(normal) => {
            let arc = Arc {
                c: [center[0], center[1]],
                r: *radius,
                start: 0.0,
                sweep: TAU,
            };
            let pieces = kept_intervals(arc.cuts(rings), |t| arc.at(t), rings);
            if pieces.len() == 1 {
                return (
                    if pieces[0].2 {
                        Cut::Whole
                    } else {
                        Cut::Nothing
                    },
                    false,
                );
            }
            (arcs_from(&pieces, &arc, *center, *normal, true), false)
        }
        RawGeometry::Arc {
            center,
            radius,
            start_angle,
            end_angle,
            normal,
        } if is_up(normal) => {
            let mut sweep = (end_angle - start_angle) % TAU;
            if sweep <= 0.0 {
                sweep += TAU;
            }
            let arc = Arc {
                c: [center[0], center[1]],
                r: *radius,
                start: *start_angle,
                sweep,
            };
            let pieces = kept_intervals(arc.cuts(rings), |t| arc.at(t), rings);
            (arcs_from(&pieces, &arc, *center, *normal, false), false)
        }
        RawGeometry::Circle { center, .. }
        | RawGeometry::Arc { center, .. }
        | RawGeometry::Ellipse { center, .. } => anchored([center[0], center[1]]),
        RawGeometry::Spline { control_points, .. } => match control_points.first() {
            Some(p) => anchored([p[0], p[1]]),
            None => (Cut::Nothing, true),
        },
        RawGeometry::Polyline { vertices, .. } => match vertices.first() {
            Some(v) => anchored([v.x, v.y]),
            None => (Cut::Nothing, true),
        },
        RawGeometry::Insert(_) | RawGeometry::Unmapped { .. } => (Cut::Whole, false),
    }
}

fn is_up(n: &Point3) -> bool {
    n[0].abs() < 1e-9 && n[1].abs() < 1e-9 && n[2] > 0.0
}

/// Merges consecutive kept intervals into one piece each and builds it with `make`.
fn join(intervals: Vec<(f64, f64, bool)>, make: impl Fn(f64, f64) -> RawGeometry) -> Cut {
    if intervals.iter().all(|i| i.2) {
        return Cut::Whole;
    }
    let mut out: Vec<RawGeometry> = Vec::new();
    let mut run: Option<(f64, f64)> = None;
    for (t0, t1, keep) in intervals {
        match (keep, run) {
            (true, Some((s, _))) => run = Some((s, t1)),
            (true, None) => run = Some((t0, t1)),
            (false, Some((s, e))) => {
                out.push(make(s, e));
                run = None;
            }
            (false, None) => {}
        }
    }
    if let Some((s, e)) = run {
        out.push(make(s, e));
    }
    if out.is_empty() {
        Cut::Nothing
    } else {
        Cut::Pieces(out)
    }
}

fn arcs_from(
    intervals: &[(f64, f64, bool)],
    arc: &Arc,
    center: Point3,
    normal: Point3,
    circle: bool,
) -> Cut {
    if intervals.iter().all(|i| i.2) && !circle {
        return Cut::Whole;
    }
    let mut kept: Vec<(f64, f64)> = Vec::new();
    for (t0, t1, keep) in intervals {
        if !keep {
            continue;
        }
        match kept.last_mut() {
            Some(last) if (last.1 - t0).abs() < EPS => last.1 = *t1,
            _ => kept.push((*t0, *t1)),
        }
    }
    // A circle's first and last intervals are one arc across the seam.
    if circle && kept.len() > 1 && kept[0].0 < EPS && (kept[kept.len() - 1].1 - 1.0).abs() < EPS {
        let first = kept.remove(0);
        let last = kept.len() - 1;
        kept[last].1 = 1.0 + first.1;
    }
    if kept.is_empty() {
        return Cut::Nothing;
    }
    Cut::Pieces(
        kept.into_iter()
            .map(|(t0, t1)| RawGeometry::Arc {
                center,
                radius: arc.r,
                start_angle: arc.start + t0 * arc.sweep,
                end_angle: arc.start + t1 * arc.sweep,
                normal,
            })
            .collect(),
    )
}

fn cut_polyline(
    vertices: &[RawVertex],
    closed: bool,
    elevation: f64,
    normal: Point3,
    rings: &[Ring],
) -> Cut {
    let n = vertices.len();
    let count = if closed { n } else { n - 1 };
    // Every piece of every segment, in order: start, end, bulge of the piece, kept.
    let mut pieces: Vec<([f64; 2], [f64; 2], f64, bool)> = Vec::new();
    for i in 0..count {
        let (a, b) = (&vertices[i], &vertices[(i + 1) % n]);
        match segment(a, b) {
            Seg::Line(p, q) => {
                for (t0, t1, keep) in kept_intervals(
                    segment_cuts(p, q, rings),
                    |t| [p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])],
                    rings,
                ) {
                    let at = |t: f64| [p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])];
                    pieces.push((at(t0), at(t1), 0.0, keep));
                }
            }
            Seg::Curve(arc, p, q) => {
                for (t0, t1, keep) in kept_intervals(arc.cuts(rings), |t| arc.at(t), rings) {
                    let s = if (t0 - 0.0).abs() < EPS {
                        p
                    } else {
                        arc.at(t0)
                    };
                    let e = if (t1 - 1.0).abs() < EPS {
                        q
                    } else {
                        arc.at(t1)
                    };
                    pieces.push((s, e, (arc.sweep * (t1 - t0) / 4.0).tan(), keep));
                }
            }
        }
    }
    if pieces.iter().all(|p| p.3) {
        return Cut::Whole;
    }
    let mut out: Vec<RawGeometry> = Vec::new();
    let mut run: Vec<RawVertex> = Vec::new();
    let mut end = [0.0, 0.0];
    let flush = |run: &mut Vec<RawVertex>, end: [f64; 2], out: &mut Vec<RawGeometry>| {
        if run.is_empty() {
            return;
        }
        run.push(RawVertex {
            x: end[0],
            y: end[1],
            bulge: 0.0,
        });
        out.push(RawGeometry::Polyline {
            vertices: std::mem::take(run),
            closed: false,
            elevation,
            normal,
        });
    };
    for (s, e, bulge, keep) in pieces {
        if keep {
            run.push(RawVertex {
                x: s[0],
                y: s[1],
                bulge,
            });
            end = e;
        } else {
            flush(&mut run, end, &mut out);
        }
    }
    flush(&mut run, end, &mut out);
    if out.is_empty() {
        Cut::Nothing
    } else {
        Cut::Pieces(out)
    }
}
