#![cfg(feature = "pvec-write")]

use std::collections::BTreeMap;

use libviprs::CancelToken;
use libviprs::cad::ItemHandle;
use libviprs::pvec::identity::entity_key;
use libviprs::pvec::writer::{WriteConfig, write_geometry_keyed};
use libviprs::pvec::{
    EntityId, EntityStyle, FidelityClass, InstancePath, Normalized2DGeometry, OrderingPolicy,
    ProvenanceStub, RawEntity, RawGeometry, SourceUnit, order_entities,
};
use pvec_container::identity::IdMap;

const EXACT: FidelityClass = FidelityClass::SupportedExact;

struct Drawing {
    handles: Vec<u64>,
    centres: Vec<f64>,
}

fn config() -> WriteConfig {
    WriteConfig {
        unit: SourceUnit::Millimeters,
        leaves: None,
        producer_version: Some("1"),
    }
}

fn compile(
    drawing: &Drawing,
    previous: Option<(&[u8], &[u8])>,
) -> (Vec<u8>, Vec<u8>, BTreeMap<u64, Vec<u8>>) {
    let raw = drawing
        .handles
        .iter()
        .map(|h| RawEntity {
            style: EntityStyle::absent(),
            geometry: RawGeometry::Line {
                start: [*h as f64, 0.0, 0.0],
                end: [*h as f64 + 1.0, 0.0, 0.0],
            },
            provenance: ProvenanceStub {
                handle: Some(ItemHandle::new(*h)),
                class_name: "CIRCLE".into(),
                block_path: InstancePath::root(),
                layer: "0".into(),
            },
        })
        .collect();
    let ordered = order_entities("t", "1", &OrderingPolicy::new(), raw);
    let ids: Vec<EntityId> = ordered.entities.iter().map(|o| o.id).collect();
    let by_handle: BTreeMap<u64, EntityId> = ids
        .iter()
        .copied()
        .zip(drawing.handles.iter().copied())
        .map(|(id, h)| (h, id))
        .collect();
    let geometries: Vec<(u64, Normalized2DGeometry)> = drawing
        .handles
        .iter()
        .zip(&drawing.centres)
        .map(|(h, c)| {
            (
                *h,
                Normalized2DGeometry::circle([*c, 10.0], [1.0, 0.0], 5.0, EXACT).unwrap(),
            )
        })
        .collect();
    let mut keys = BTreeMap::new();
    let mut by_key = BTreeMap::new();
    for h in &drawing.handles {
        let stub = ProvenanceStub {
            handle: Some(ItemHandle::new(*h)),
            class_name: "CIRCLE".into(),
            block_path: InstancePath::root(),
            layer: "0".into(),
        };
        let key = entity_key(None, &stub, 0, 0).bytes;
        keys.insert(by_handle[h], key.clone());
        by_key.insert(*h, key);
    }
    let (artifact, map) = write_geometry_keyed(
        &config(),
        geometries.iter().map(|(h, g)| (by_handle[h], g)),
        &keys,
        b"drawing",
        previous,
        &CancelToken::new(),
        &mut |_, _| {},
    )
    .unwrap();
    (artifact.bytes, map, by_key)
}

fn base() -> Drawing {
    Drawing {
        handles: vec![1, 2, 3],
        centres: vec![10.0, 30.0, 50.0],
    }
}

#[test]
fn issue_1842_converting_twice_gives_identical_ids_and_an_identical_id_map() {
    let (bytes_a, map_a, _) = compile(&base(), None);
    let (bytes_b, map_b, _) = compile(&base(), None);
    assert!(!map_a.is_empty());
    assert_eq!(map_a, map_b);
    assert_eq!(bytes_a, bytes_b);
}

#[test]
fn issue_1842_a_moved_entity_keeps_every_id_and_reports_one_changed() {
    let (bytes_1, map_1, keys) = compile(&base(), None);
    let mut moved = base();
    moved.centres[1] = 35.0;
    let (_, map_2, _) = compile(&moved, Some((&bytes_1, &map_1)));
    let one = IdMap::decode(&map_1).unwrap();
    let two = IdMap::decode(&map_2).unwrap();
    let mut changed = 0;
    for key in keys.values() {
        let (a, b) = (one.get(key).unwrap(), two.get(key).unwrap());
        assert_eq!(a.id, b.id);
        if a.changed_at != b.changed_at {
            changed += 1;
        }
    }
    assert_eq!(changed, 1);
    assert_ne!(
        one.get(&keys[&2]).unwrap().changed_at,
        two.get(&keys[&2]).unwrap().changed_at
    );
}

#[test]
fn issue_1842_an_erased_and_redrawn_entity_retires_its_id() {
    let (bytes_1, map_1, keys) = compile(&base(), None);
    let erased = Drawing {
        handles: vec![1, 3],
        centres: vec![10.0, 50.0],
    };
    let (bytes_2, map_2, _) = compile(&erased, Some((&bytes_1, &map_1)));
    let (_, map_3, _) = compile(&base(), Some((&bytes_2, &map_2)));
    let one = IdMap::decode(&map_1).unwrap();
    let two = IdMap::decode(&map_2).unwrap();
    let three = IdMap::decode(&map_3).unwrap();
    let old = one.get(&keys[&2]).unwrap().id;
    assert!(two.get(&keys[&2]).is_none());
    let back = three.get(&keys[&2]).unwrap().id;
    assert_ne!(back, old);
    for h in [1, 3] {
        assert_eq!(
            one.get(&keys[&h]).unwrap().id,
            three.get(&keys[&h]).unwrap().id
        );
        assert!(back.get() > two.get(&keys[&h]).unwrap().id.get());
    }
}
