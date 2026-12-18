#![cfg(all(feature = "pvec-convert", feature = "dwg-acadrust"))]

use acadrust::entities::{Insert, Line};
use acadrust::tables::BlockRecord;
use acadrust::types::{Handle, Vector3};
use acadrust::{CadDocument, DwgWriter, EntityType};
use libviprs::cad::{CadSource, ItemHandle};
use libviprs::pvec::identity::entity_key;
use libviprs::pvec::publish::open_published;
use libviprs::pvec::writer::SpillConfig;
use libviprs::pvec::{InstancePath, ProvenanceStub, SourceUnit};
use libviprs::pvec_convert::PvecConversion;
use pvec_container::identity::IdMap;

fn drawing(lines: &[(u64, f64)]) -> Vec<u8> {
    let mut doc = CadDocument::new();
    for (handle, x) in lines {
        let mut l = Line::from_coords(*x, 0.0, 0.0, *x + 10.0, 0.0, 0.0);
        l.common.handle = Handle::new(*handle);
        doc.add_entity(EntityType::Line(l)).unwrap();
    }
    DwgWriter::write_to_vec(&doc).unwrap()
}

struct Revision {
    bytes: Vec<u8>,
    map: Vec<u8>,
    lineage: [u8; 16],
    ordinal: u32,
    parent: [u8; 32],
    digest: [u8; 32],
}

fn compile(dwg: &[u8], previous: Option<&Revision>, tag: &str) -> Revision {
    let dir = std::env::temp_dir().join(format!("libviprs-e39-lin-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let out = dir.join("out.pvec");
    let done = PvecConversion::new(CadSource::Bytes(dwg), &out)
        .unit(SourceUnit::Millimeters)
        .identity(previous.map(|p| (p.bytes.clone(), p.map.clone())))
        .convert()
        .unwrap_or_else(|e| panic!("a drawing is refused: {e}"));
    let reader = open_published(&done.artifact).unwrap();
    let header = reader.identity().unwrap().expect("an identity header");
    let digest = reader.descriptor().unwrap().artifact_digest.unwrap();
    let bytes = std::fs::read(&done.artifact).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    Revision {
        bytes,
        map: done
            .id_map
            .expect("an identity conversion returns its id map"),
        lineage: header.lineage,
        ordinal: header.ordinal,
        parent: header.parent,
        digest,
    }
}

fn key(handle: u64) -> Vec<u8> {
    let stub = ProvenanceStub {
        handle: Some(ItemHandle::new(handle)),
        class_name: "LINE".into(),
        block_path: InstancePath::root(),
        layer: "0".into(),
    };
    entity_key(None, &stub, 0, 0).bytes
}

fn id_of(r: &Revision, handle: u64) -> Option<u64> {
    IdMap::decode(&r.map)
        .unwrap()
        .get(&key(handle))
        .map(|m| m.id.get())
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1842_converting_a_drawing_twice_gives_identical_bytes_and_id_map() {
    let dwg = drawing(&[(0x30, 0.0), (0x31, 20.0)]);
    let (a, b) = (
        compile(&dwg, None, "twice-a"),
        compile(&dwg, None, "twice-b"),
    );
    assert_eq!(a.bytes, b.bytes);
    assert_eq!(a.map, b.map);
    assert_eq!(a.ordinal, 0);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1842_the_lineage_seed_is_the_digest_of_the_source() {
    let one = drawing(&[(0x30, 0.0), (0x31, 20.0)]);
    let other = drawing(&[(0x30, 0.0), (0x31, 25.0)]);
    let (a, b, c) = (
        compile(&one, None, "seed-a"),
        compile(&one, None, "seed-b"),
        compile(&other, None, "seed-c"),
    );
    assert_eq!(a.lineage, b.lineage);
    assert_ne!(a.lineage, c.lineage);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1842_a_second_revision_stays_in_the_lineage_and_names_its_parent() {
    let first = compile(&drawing(&[(0x30, 0.0), (0x31, 20.0)]), None, "chain-1");
    let second = compile(
        &drawing(&[(0x30, 0.0), (0x31, 25.0)]),
        Some(&first),
        "chain-2",
    );
    assert_eq!(second.lineage, first.lineage);
    assert_eq!(second.ordinal, 1);
    assert_eq!(second.parent, first.digest);
    for h in [0x30, 0x31] {
        assert_eq!(id_of(&first, h), id_of(&second, h));
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1842_an_erased_and_redrawn_entity_stays_retired_through_a_conversion() {
    let one = compile(
        &drawing(&[(0x30, 0.0), (0x31, 20.0), (0x32, 40.0)]),
        None,
        "redraw-1",
    );
    let two = compile(
        &drawing(&[(0x30, 0.0), (0x32, 40.0)]),
        Some(&one),
        "redraw-2",
    );
    let three = compile(
        &drawing(&[(0x30, 0.0), (0x31, 20.0), (0x32, 40.0)]),
        Some(&two),
        "redraw-3",
    );
    assert!(id_of(&two, 0x31).is_none());
    let old = id_of(&one, 0x31).unwrap();
    let back = id_of(&three, 0x31).unwrap();
    assert_ne!(old, back);
    assert!(back > id_of(&two, 0x30).unwrap().max(id_of(&two, 0x32).unwrap()));
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1865_two_forks_of_one_parent_give_the_same_new_id_to_different_keys() {
    let parent = compile(&drawing(&[(0x30, 0.0)]), None, "fork-0");
    let left = compile(
        &drawing(&[(0x30, 0.0), (0x40, 20.0)]),
        Some(&parent),
        "fork-l",
    );
    let right = compile(
        &drawing(&[(0x30, 0.0), (0x41, 20.0)]),
        Some(&parent),
        "fork-r",
    );
    assert_eq!(left.lineage, right.lineage);
    assert_eq!(left.ordinal, right.ordinal);
    assert_eq!(id_of(&left, 0x40), id_of(&right, 0x41));
    assert!(id_of(&right, 0x40).is_none());
    assert_eq!(left.parent, right.parent);
    assert_ne!(left.digest, right.digest);
    assert_ne!(right.parent, left.digest);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1842_a_conversion_that_spills_to_files_carries_the_identity() {
    let spilled_files_seen = std::sync::atomic::AtomicUsize::new(0);
    let compile_spilled = |dwg: &[u8], previous: Option<&Revision>, tag: &str| {
        let dir =
            std::env::temp_dir().join(format!("libviprs-e39-spill-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let out = dir.join("out.pvec");
        let stop = std::sync::atomic::AtomicBool::new(false);
        let done = std::thread::scope(|scope| {
            scope.spawn(|| {
                while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                    let mut pending = vec![dir.clone()];
                    let mut files = 0;
                    while let Some(d) = pending.pop() {
                        for entry in std::fs::read_dir(&d).into_iter().flatten().flatten() {
                            match entry.file_type() {
                                Ok(t) if t.is_dir() => pending.push(entry.path()),
                                Ok(_) if entry.path() != out => files += 1,
                                _ => {}
                            }
                        }
                    }
                    spilled_files_seen.fetch_max(files, std::sync::atomic::Ordering::Relaxed);
                }
            });
            let done = PvecConversion::new(CadSource::Bytes(dwg), &out)
                .unit(SourceUnit::Millimeters)
                .spill(SpillConfig {
                    root: dir.clone(),
                    budget: 512,
                })
                .identity(previous.map(|p| (p.bytes.clone(), p.map.clone())))
                .convert();
            stop.store(true, std::sync::atomic::Ordering::Relaxed);
            done
        })
        .unwrap_or_else(|e| panic!("a spilled identity conversion is refused: {e}"));
        let reader = open_published(&done.artifact).unwrap();
        let header = reader.identity().unwrap().expect("an identity header");
        let digest = reader.descriptor().unwrap().artifact_digest.unwrap();
        let bytes = std::fs::read(&done.artifact).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        Revision {
            bytes,
            map: done
                .id_map
                .expect("a spilled identity conversion returns its id map"),
            lineage: header.lineage,
            ordinal: header.ordinal,
            parent: header.parent,
            digest,
        }
    };
    let first_drawing = drawing(&[(0x30, 0.0), (0x31, 20.0)]);
    let second_drawing = drawing(&[(0x30, 0.0), (0x31, 25.0), (0x32, 40.0)]);
    let in_memory_first = compile(&first_drawing, None, "spill-ref-1");
    let in_memory_second = compile(&second_drawing, Some(&in_memory_first), "spill-ref-2");
    let spilled_first = compile_spilled(&first_drawing, None, "spill-1");
    let spilled_second = compile_spilled(&second_drawing, Some(&spilled_first), "spill-2");
    assert!(
        spilled_files_seen.load(std::sync::atomic::Ordering::Relaxed) > 0,
        "the spill root never held a file"
    );
    assert_eq!(spilled_first.map, in_memory_first.map);
    assert_eq!(spilled_second.map, in_memory_second.map);
    assert_eq!(spilled_second.lineage, spilled_first.lineage);
    assert_eq!(spilled_second.ordinal, 1);
    assert_eq!(spilled_second.parent, spilled_first.digest);
    for h in [0x30, 0x31] {
        assert_eq!(id_of(&spilled_first, h), id_of(&spilled_second, h));
    }
    assert!(id_of(&spilled_second, 0x32).is_some());
}

fn block_drawing(members: [u64; 2], length: f64) -> Vec<u8> {
    let mut doc = CadDocument::new();
    let mut record = BlockRecord::new("BX");
    record.handle = doc.allocate_handle();
    let owner = record.handle;
    doc.block_records.add(record).unwrap();
    for (handle, y) in members.into_iter().zip([0.0, 10.0]) {
        let mut line = Line::from_coords(0.0, y, 0.0, length, y, 0.0);
        line.common.handle = Handle::new(handle);
        line.common.owner_handle = owner;
        doc.add_entity(EntityType::Line(line)).unwrap();
    }
    for (handle, x) in [(0x500u64, 0.0), (0x501, 500.0)] {
        let mut insert = Insert::new("BX", Vector3::new(x, 0.0, 0.0));
        insert.common.handle = Handle::new(handle);
        doc.add_entity(EntityType::Insert(insert)).unwrap();
    }
    DwgWriter::write_to_vec(&doc).unwrap()
}

fn member_key(insert: u64, member: u64) -> Vec<u8> {
    let stub = ProvenanceStub {
        handle: Some(ItemHandle::new(member)),
        class_name: "LINE".into(),
        block_path: InstancePath::root().child("BX", ItemHandle::new(insert)),
        layer: "0".into(),
    };
    entity_key(None, &stub, 0, 0).bytes
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1865_a_block_placed_twice_gives_each_placement_its_own_ids() {
    let one = compile(&block_drawing([0x600, 0x601], 10.0), None, "twice-block");
    let map = IdMap::decode(&one.map).unwrap();
    let mut ids = std::collections::BTreeSet::new();
    for insert in [0x500u64, 0x501] {
        for member in [0x600u64, 0x601] {
            ids.insert(map.get(&member_key(insert, member)).unwrap().id.get());
        }
    }
    assert_eq!(ids.len(), 4);
    assert_eq!(map.len(), 4);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1865_editing_a_block_definition_marks_both_placements_changed_and_retires_none() {
    let one = compile(&block_drawing([0x600, 0x601], 10.0), None, "edit-block-1");
    let two = compile(
        &block_drawing([0x600, 0x601], 20.0),
        Some(&one),
        "edit-block-2",
    );
    let (before, after) = (
        IdMap::decode(&one.map).unwrap(),
        IdMap::decode(&two.map).unwrap(),
    );
    for insert in [0x500, 0x501] {
        for member in [0x600, 0x601] {
            let k = member_key(insert, member);
            assert_eq!(before.get(&k).unwrap().id, after.get(&k).unwrap().id);
            assert_eq!(before.get(&k).unwrap().changed_at, 0);
            assert_eq!(after.get(&k).unwrap().changed_at, 1);
        }
    }
    assert_eq!(after.len(), 4);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1865_a_regenerated_dynamic_block_keeps_its_inserts_and_retires_the_members() {
    let one = compile(&block_drawing([0x600, 0x601], 10.0), None, "dyn-1");
    let two = compile(&block_drawing([0x610, 0x611], 10.0), Some(&one), "dyn-2");
    let (before, after) = (
        IdMap::decode(&one.map).unwrap(),
        IdMap::decode(&two.map).unwrap(),
    );
    let mut top = 0;
    for insert in [0x500u64, 0x501] {
        for member in [0x600u64, 0x601] {
            top = top.max(before.get(&member_key(insert, member)).unwrap().id.get());
        }
    }
    for insert in [0x500, 0x501] {
        for (old, new) in [(0x600, 0x610), (0x601, 0x611)] {
            assert!(after.get(&member_key(insert, old)).is_none());
            assert!(after.get(&member_key(insert, new)).unwrap().id.get() > top);
        }
    }
    assert_eq!(after.len(), 4);
}
