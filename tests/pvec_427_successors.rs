#![cfg(feature = "pvec-write")]

use std::collections::BTreeMap;

use libviprs::CancelToken;
use libviprs::cad::ItemHandle;
use libviprs::pvec::identity::entity_key;
use libviprs::pvec::writer::{WriteConfig, identity_summary, write_geometry_keyed};
use libviprs::pvec::{
    EntityId, EntityStyle, FidelityClass, InstancePath, Normalized2DGeometry, OrderingPolicy,
    ProvenanceStub, RawEntity, RawGeometry, SourceUnit, order_entities,
};
use pvec_container::identity::{IdMap, Resolution};
use pvec_facade::PvecReader;

const EXACT: FidelityClass = FidelityClass::SupportedExact;

type Compiled = (Vec<u8>, Vec<u8>, BTreeMap<(u64, u32), Vec<u8>>);

fn compile(entities: &[(u64, u32)], previous: Option<(&[u8], &[u8])>) -> Compiled {
    let parts: Vec<(u64, u32)> = entities
        .iter()
        .flat_map(|(h, n)| (0..*n).map(move |p| (*h, p)))
        .collect();
    let provenance: Vec<ProvenanceStub> = parts
        .iter()
        .map(|(h, p)| ProvenanceStub {
            handle: Some(ItemHandle::new(*h)),
            class_name: format!("PART{p}"),
            block_path: InstancePath::root(),
            layer: "0".into(),
        })
        .collect();
    let raw = parts
        .iter()
        .zip(&provenance)
        .map(|((h, p), stub)| RawEntity {
            style: EntityStyle::absent(),
            geometry: RawGeometry::Line {
                start: [(*h * 100 + u64::from(*p) * 10) as f64, 0.0, 0.0],
                end: [(*h * 100 + u64::from(*p) * 10) as f64 + 1.0, 0.0, 0.0],
            },
            provenance: stub.clone(),
        })
        .collect();
    let ordered = order_entities("t", "1", &OrderingPolicy::new(), raw);
    let ids: Vec<EntityId> = ordered.entities.iter().map(|o| o.id).collect();
    let mut keys = BTreeMap::new();
    let mut by_part = BTreeMap::new();
    let mut geometries = Vec::new();
    for (((h, p), id), stub) in parts.iter().zip(&ids).zip(&provenance) {
        let key = entity_key(None, stub, 0, *p).bytes;
        keys.insert(*id, key.clone());
        by_part.insert((*h, *p), key);
        geometries.push((
            *id,
            Normalized2DGeometry::circle(
                [(*h * 100 + u64::from(*p) * 10) as f64, 10.0],
                [1.0, 0.0],
                5.0,
                EXACT,
            )
            .unwrap(),
        ));
    }
    let (artifact, map) = write_geometry_keyed(
        &WriteConfig {
            unit: SourceUnit::Millimeters,
            leaves: None,
            producer_version: Some("1"),
        },
        geometries.iter().map(|(id, g)| (*id, g)),
        &keys,
        b"drawing",
        previous,
        &CancelToken::new(),
        &mut |_, _| {},
    )
    .unwrap();
    (artifact.bytes, map, by_part)
}

fn answer(bytes: &[u8], map_then: &[u8], key: &[u8]) -> Resolution {
    let then = IdMap::decode(map_then).unwrap();
    let id = then.get(key).unwrap().id;
    let reader = PvecReader::open(bytes.to_vec()).unwrap();
    let header = reader.identity().unwrap().unwrap();
    reader.resolve(&header.lineage, then.ordinal, id).unwrap()
}

#[test]
fn issue_427_a_polyline_that_goes_from_four_parts_to_three_answers_successor_for_the_fourth() {
    let (bytes_1, map_1, keys) = compile(&[(1, 1), (7, 4)], None);
    let (bytes_2, map_2, _) = compile(&[(1, 1), (7, 3)], Some((&bytes_1, &map_1)));
    let one = IdMap::decode(&map_1).unwrap();
    let two = IdMap::decode(&map_2).unwrap();
    assert!(two.get(&keys[&(7, 3)]).is_none());
    let first = two.get(&keys[&(7, 0)]).unwrap().id;
    match answer(&bytes_2, &map_1, &keys[&(7, 3)]) {
        Resolution::Successor(id) => assert_eq!(id, first),
        other => panic!("expected a successor, got {other:?}"),
    }
    for part in 0..3 {
        assert_eq!(
            one.get(&keys[&(7, part)]).unwrap().id,
            two.get(&keys[&(7, part)]).unwrap().id
        );
    }
}

#[test]
fn issue_427_three_parts_to_four_and_back_gives_one_successor_record() {
    let (bytes_1, map_1, _) = compile(&[(7, 3)], None);
    let (bytes_2, map_2, keys) = compile(&[(7, 4)], Some((&bytes_1, &map_1)));
    let (bytes_3, map_3, _) = compile(&[(7, 3)], Some((&bytes_2, &map_2)));
    let reader = PvecReader::open(bytes_3.clone()).unwrap();
    let header = reader.identity().unwrap().unwrap();
    let fourth = IdMap::decode(&map_2)
        .unwrap()
        .get(&keys[&(7, 3)])
        .unwrap()
        .id;
    let first = IdMap::decode(&map_3)
        .unwrap()
        .get(&keys[&(7, 0)])
        .unwrap()
        .id;
    let two = IdMap::decode(&map_2).unwrap();
    match reader
        .resolve(&header.lineage, two.ordinal, fourth)
        .unwrap()
    {
        Resolution::Successor(id) => assert_eq!(id, first),
        other => panic!("expected a successor, got {other:?}"),
    }
    let retired = (0..3)
        .filter(|p| {
            !matches!(
                reader
                    .resolve(
                        &header.lineage,
                        two.ordinal,
                        two.get(&keys[&(7, *p)]).unwrap().id
                    )
                    .unwrap(),
                Resolution::Exact(_) | Resolution::Changed(_)
            )
        })
        .count();
    assert_eq!(retired, 0);
}

#[test]
fn issue_427_growing_from_three_parts_to_four_keeps_three_ids_and_allocates_one() {
    let (bytes_1, map_1, _) = compile(&[(7, 3)], None);
    let (_, map_2, keys) = compile(&[(7, 4)], Some((&bytes_1, &map_1)));
    let one = IdMap::decode(&map_1).unwrap();
    let two = IdMap::decode(&map_2).unwrap();
    for part in 0..3 {
        assert_eq!(
            one.get(&keys[&(7, part)]).unwrap().id,
            two.get(&keys[&(7, part)]).unwrap().id
        );
    }
    assert!(two.get(&keys[&(7, 3)]).unwrap().id.get() >= one.next_id);
}

#[test]
fn issue_427_an_erased_polyline_has_no_successor_for_any_of_its_parts() {
    let (bytes_1, map_1, keys) = compile(&[(1, 1), (7, 4)], None);
    let (bytes_2, _, _) = compile(&[(1, 1)], Some((&bytes_1, &map_1)));
    for part in 0..4 {
        assert!(matches!(
            answer(&bytes_2, &map_1, &keys[&(7, part)]),
            Resolution::Gone
        ));
    }
}

#[test]
fn issue_427_two_parts_to_one_points_the_second_at_the_first() {
    let (bytes_1, map_1, keys) = compile(&[(7, 2)], None);
    let (bytes_2, _, _) = compile(&[(7, 1)], Some((&bytes_1, &map_1)));
    assert!(matches!(
        answer(&bytes_2, &map_1, &keys[&(7, 1)]),
        Resolution::Successor(_)
    ));
}

#[cfg(all(feature = "pvec-convert", feature = "dwg-acadrust"))]
use acadrust::entities::Line;
#[cfg(all(feature = "pvec-convert", feature = "dwg-acadrust"))]
use acadrust::types::Handle;
#[cfg(all(feature = "pvec-convert", feature = "dwg-acadrust"))]
use acadrust::{CadDocument, DwgWriter, EntityType};
#[cfg(all(feature = "pvec-convert", feature = "dwg-acadrust"))]
use libviprs::cad::CadSource;
#[cfg(all(feature = "pvec-convert", feature = "dwg-acadrust"))]
use libviprs::pvec::writer::SpillConfig;
#[cfg(all(feature = "pvec-convert", feature = "dwg-acadrust"))]
use libviprs::pvec_convert::PvecConversion;

#[cfg(all(feature = "pvec-convert", feature = "dwg-acadrust"))]
fn revision_two(spill: bool, previous: (&[u8], &[u8]), tag: &str) -> Vec<u8> {
    let mut doc = CadDocument::new();
    let mut line = Line::from_coords(0.0, 0.0, 0.0, 10.0, 0.0, 0.0);
    line.common.handle = Handle::new(0x30);
    doc.add_entity(EntityType::Line(line)).unwrap();
    let dwg = DwgWriter::write_to_vec(&doc).unwrap();
    let dir = std::env::temp_dir().join(format!("libviprs-427-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let out = dir.join("out.pvec");
    let mut conversion = PvecConversion::new(CadSource::Bytes(&dwg), &out)
        .unit(SourceUnit::Millimeters)
        .identity(Some((previous.0.to_vec(), previous.1.to_vec())));
    if spill {
        conversion = conversion.spill(SpillConfig {
            root: dir.clone(),
            budget: 512,
        });
    }
    let done = conversion
        .convert()
        .unwrap_or_else(|e| panic!("the second revision is refused: {e}"));
    let bytes = std::fs::read(&done.artifact).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    bytes
}

#[cfg(all(feature = "pvec-convert", feature = "dwg-acadrust"))]
#[test]
#[cfg_attr(miri, ignore)]
fn issue_427_a_spilling_writer_makes_no_link_and_the_gone_part_answers_gone() {
    let (bytes_1, map_1, keys) = compile(&[(0x30, 3)], None);
    let kept_in_memory = revision_two(false, (&bytes_1, &map_1), "memory");
    assert!(matches!(
        answer(&kept_in_memory, &map_1, &keys[&(0x30, 1)]),
        Resolution::Successor(_)
    ));
    let spilled = revision_two(true, (&bytes_1, &map_1), "spill");
    assert!(matches!(
        answer(&spilled, &map_1, &keys[&(0x30, 1)]),
        Resolution::Gone
    ));
}

#[test]
fn issue_1834_the_report_counts_the_successor_record() {
    let (bytes_1, map_1, _) = compile(&[(1, 1), (7, 4)], None);
    let (_, map_2, _) = compile(&[(1, 1), (7, 3)], Some((&bytes_1, &map_1)));
    let counted = identity_summary(Some(&map_1), &map_2, 0, true).unwrap();
    assert_eq!(
        (
            counted.carried,
            counted.retired,
            counted.allocated,
            counted.successors
        ),
        (4, 1, 0, 1)
    );
    assert_eq!(
        identity_summary(Some(&map_1), &map_2, 0, false)
            .unwrap()
            .successors,
        0
    );
}
