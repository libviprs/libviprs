use crate::cad::ItemHandle;
use crate::pvec::ProvenanceStub;

pub const SCHEME_DWG_HANDLE: u8 = 1;
pub const SCHEME_PDF_CONTENT: u8 = 2;

pub const GEN_WIDTH_OUTLINE: u16 = 1;
pub const GEN_VIEWPORT_PIECE: u16 = 2;
pub const GEN_SEGMENT_SPLIT: u16 = 4;
pub const GEN_TEXT_CARRIER: u16 = 8;
pub const GEN_HATCH_LOOP: u16 = 16;

#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct EntityKey {
    pub bytes: Vec<u8>,
    pub weak: bool,
}

pub const MAX_PATH_STEPS: usize = 64;

#[must_use]
pub fn entity_key(
    viewport: Option<ItemHandle>,
    entity: &ProvenanceStub,
    generator: u16,
    part: u32,
) -> EntityKey {
    use sha2::{Digest, Sha256};
    let mut bytes = vec![SCHEME_DWG_HANDLE];
    match viewport {
        Some(v) => {
            bytes.push(1);
            bytes.extend_from_slice(&v.get().to_le_bytes());
        }
        None => bytes.push(0),
    }
    let steps = entity.block_path.steps();
    let encode = |out: &mut Vec<u8>, step: &super::InstanceStep| {
        out.extend_from_slice(&step.insert_handle.get().to_le_bytes());
        match step.cell {
            Some((row, col)) => {
                out.push(1);
                out.extend_from_slice(&u16::try_from(row).unwrap_or(u16::MAX).to_le_bytes());
                out.extend_from_slice(&u16::try_from(col).unwrap_or(u16::MAX).to_le_bytes());
            }
            None => out.push(0),
        }
    };
    let folds = steps.len() > MAX_PATH_STEPS;
    let explicit = if folds {
        MAX_PATH_STEPS - 1
    } else {
        steps.len()
    };
    bytes.extend_from_slice(&((explicit + usize::from(folds)) as u32).to_le_bytes());
    for step in &steps[..explicit] {
        encode(&mut bytes, step);
    }
    if folds {
        let mut folded = Vec::new();
        for step in &steps[explicit..] {
            encode(&mut folded, step);
        }
        bytes.extend_from_slice(&Sha256::digest(&folded)[..8]);
        bytes.push(0);
    }
    let weak = entity.handle.is_none();
    match entity.handle {
        Some(h) => {
            bytes.push(1);
            bytes.extend_from_slice(&h.get().to_le_bytes());
        }
        None => {
            bytes.push(0);
            let mut text = Sha256::new();
            for field in [&entity.class_name, &entity.layer] {
                text.update((field.len() as u64).to_le_bytes());
                text.update(field.as_bytes());
            }
            bytes.extend_from_slice(&text.finalize()[..16]);
        }
    }
    bytes.extend_from_slice(&generator.to_le_bytes());
    bytes.extend_from_slice(&part.to_le_bytes());
    EntityKey { bytes, weak }
}

#[cfg(feature = "pvec-normalized")]
#[must_use]
pub fn pdf_entity_key(
    page: u32,
    curve: &pvec_geometry::Curve,
    paint: &[u8],
    part: u32,
    twin: u32,
) -> EntityKey {
    use sha2::{Digest, Sha256};
    let mut bytes = vec![SCHEME_PDF_CONTENT];
    bytes.extend_from_slice(&page.to_le_bytes());
    let mut canonical = Vec::new();
    write_curve(&mut canonical, curve);
    canonical.extend_from_slice(paint);
    bytes.extend_from_slice(&Sha256::digest(&canonical)[..16]);
    bytes.extend_from_slice(&part.to_le_bytes());
    bytes.extend_from_slice(&twin.to_le_bytes());
    EntityKey { bytes, weak: false }
}

#[cfg(feature = "pvec-normalized")]
fn write_curve(out: &mut Vec<u8>, curve: &pvec_geometry::Curve) {
    use pvec_geometry::Curve;
    fn float(out: &mut Vec<u8>, v: f64) {
        out.extend_from_slice(&(v + 0.0).to_bits().to_le_bytes());
    }
    fn count(out: &mut Vec<u8>, n: usize) {
        out.extend_from_slice(&(n as u64).to_le_bytes());
    }
    fn points(out: &mut Vec<u8>, ps: &[pvec_geometry::Point2]) {
        count(out, ps.len());
        for p in ps {
            float(out, p.x);
            float(out, p.y);
        }
    }
    fn floats(out: &mut Vec<u8>, vs: &[f64]) {
        count(out, vs.len());
        for v in vs {
            float(out, *v);
        }
    }
    fn placement(out: &mut Vec<u8>, p: &pvec_geometry::Placement2) {
        float(out, p.origin().x);
        float(out, p.origin().y);
        float(out, p.x_axis().x);
        float(out, p.x_axis().y);
    }
    match curve {
        Curve::Line(l) => {
            out.push(1);
            float(out, l.origin().x);
            float(out, l.origin().y);
            float(out, l.direction().x);
            float(out, l.direction().y);
        }
        Curve::Circle(c) => {
            out.push(2);
            placement(out, c.placement());
            float(out, c.radius());
        }
        Curve::Ellipse(e) => {
            out.push(3);
            placement(out, e.placement());
            float(out, e.semi_axis_1());
            float(out, e.semi_axis_2());
        }
        Curve::Polyline(p) => {
            out.push(4);
            points(out, p.vertices());
        }
        Curve::Trimmed(t) => {
            out.push(5);
            let trim = t.trim();
            float(out, trim.start);
            float(out, trim.span);
            out.push(u8::from(trim.reversed));
            write_curve(out, t.basis());
        }
        Curve::Composite(c) => {
            out.push(6);
            out.push(u8::from(c.is_declared_closed()));
            count(out, c.segments().len());
            for segment in c.segments() {
                write_curve(out, segment);
            }
        }
        Curve::Bezier(b) => {
            out.push(7);
            out.push(u8::from(b.is_declared_closed()));
            points(out, b.control_points());
        }
        Curve::BSpline(b) => {
            out.push(8);
            out.push(u8::from(b.is_declared_closed()));
            count(out, b.degree());
            points(out, b.control_points());
            floats(out, b.knots());
        }
        Curve::RationalBSpline(b) => {
            out.push(9);
            out.push(u8::from(b.is_declared_closed()));
            count(out, b.degree());
            points(out, b.control_points());
            floats(out, b.knots());
            floats(out, b.weights());
        }
        _ => out.push(255),
    }
}
