use crate::cad::ItemHandle;
use crate::pvec::ProvenanceStub;

pub const SCHEME_DWG_HANDLE: u8 = 1;
pub const SCHEME_PDF_CONTENT: u8 = 2;

#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct EntityKey {
    pub bytes: Vec<u8>,
    pub weak: bool,
}

#[must_use]
pub fn entity_key(
    viewport: Option<ItemHandle>,
    entity: &ProvenanceStub,
    generator: u8,
    part: u32,
) -> EntityKey {
    let mut bytes = vec![SCHEME_DWG_HANDLE];
    match viewport {
        Some(v) => {
            bytes.push(1);
            bytes.extend_from_slice(&v.get().to_le_bytes());
        }
        None => bytes.push(0),
    }
    let steps = entity.block_path.steps();
    bytes.extend_from_slice(&(steps.len() as u32).to_le_bytes());
    for step in steps {
        bytes.extend_from_slice(&step.insert_handle.get().to_le_bytes());
    }
    let weak = entity.handle.is_none();
    match entity.handle {
        Some(h) => {
            bytes.push(1);
            bytes.extend_from_slice(&h.get().to_le_bytes());
        }
        None => {
            bytes.push(0);
            for text in [&entity.class_name, &entity.layer] {
                bytes.extend_from_slice(&(text.len() as u32).to_le_bytes());
                bytes.extend_from_slice(text.as_bytes());
            }
        }
    }
    bytes.push(generator);
    bytes.extend_from_slice(&part.to_le_bytes());
    EntityKey { bytes, weak }
}

#[cfg(feature = "pvec-normalized")]
#[must_use]
pub fn pdf_entity_key(page: u32, curve: &pvec_geometry::Curve, duplicate: u32) -> EntityKey {
    use sha2::{Digest, Sha256};
    let mut bytes = vec![SCHEME_PDF_CONTENT];
    bytes.extend_from_slice(&page.to_le_bytes());
    bytes.extend_from_slice(&Sha256::digest(format!("{curve:?}").as_bytes())[..16]);
    bytes.extend_from_slice(&duplicate.to_le_bytes());
    EntityKey { bytes, weak: false }
}
