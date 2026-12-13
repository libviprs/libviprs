#![cfg(all(feature = "pvec-convert", feature = "dwg-acadrust"))]

use acadrust::entities::Line;
use acadrust::types::Handle;
use acadrust::{CadDocument, DwgWriter, EntityType};
use libviprs::cad::{CadSource, ItemHandle};
use libviprs::pvec::identity::entity_key;
use libviprs::pvec::publish::open_published;
use libviprs::pvec::{InstancePath, ProvenanceStub, SourceUnit};
use libviprs::pvec_convert::{PvecConversion, PvecConvertError};
use libviprs::pvec::writer::SpillConfig;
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
        map: done.id_map.expect("an identity conversion returns its id map"),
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
    IdMap::decode(&r.map).unwrap().get(&key(handle)).map(|m| m.id.get())
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1842_converting_a_drawing_twice_gives_identical_bytes_and_id_map() {
    let dwg = drawing(&[(0x30, 0.0), (0x31, 20.0)]);
    let (a, b) = (compile(&dwg, None, "twice-a"), compile(&dwg, None, "twice-b"));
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
    let second = compile(&drawing(&[(0x30, 0.0), (0x31, 25.0)]), Some(&first), "chain-2");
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
    let one = compile(&drawing(&[(0x30, 0.0), (0x31, 20.0), (0x32, 40.0)]), None, "redraw-1");
    let two = compile(&drawing(&[(0x30, 0.0), (0x32, 40.0)]), Some(&one), "redraw-2");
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
    let left = compile(&drawing(&[(0x30, 0.0), (0x40, 20.0)]), Some(&parent), "fork-l");
    let right = compile(&drawing(&[(0x30, 0.0), (0x41, 20.0)]), Some(&parent), "fork-r");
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
fn issue_1842_a_conversion_that_spills_to_files_refuses_an_identity() {
    let dir = std::env::temp_dir().join(format!("libviprs-e39-lin-spill-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let out = dir.join("out.pvec");
    let dwg = drawing(&[(0x30, 0.0)]);
    let refused = PvecConversion::new(CadSource::Bytes(&dwg), &out)
        .unit(SourceUnit::Millimeters)
        .spill(SpillConfig {
            root: dir.clone(),
            budget: 1 << 20,
        })
        .identity(None)
        .convert();
    std::fs::remove_dir_all(&dir).unwrap();
    assert!(matches!(
        refused,
        Err(PvecConvertError::Write(libviprs::pvec::writer::WriteError::IdentityNeedsMemory))
    ));
}
