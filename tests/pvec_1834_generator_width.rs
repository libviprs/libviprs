use libviprs::cad::ItemHandle;
use libviprs::pvec::identity::entity_key;
use libviprs::pvec::{InstancePath, ProvenanceStub};

fn stub() -> ProvenanceStub {
    ProvenanceStub {
        handle: Some(ItemHandle::new(0x4a)),
        class_name: "LWPOLYLINE".to_string(),
        block_path: InstancePath::root(),
        layer: "0".to_string(),
    }
}

#[test]
fn issue_1834_the_generator_is_sixteen_bits_wide() {
    let low = entity_key(None, &stub(), 1, 0);
    let high = entity_key(None, &stub(), 257, 0);
    assert_ne!(low.bytes, high.bytes);
    assert_eq!(high.bytes.len(), low.bytes.len());
}
