#![cfg(feature = "dwg-acadrust")]

use std::collections::BTreeSet;

use acadrust::entities::Line;
use acadrust::types::Handle;
use acadrust::{CadDocument, DwgWriter, EntityType};
use libviprs::cad::{CadSource, ItemHandle};
use libviprs::pvec::dwg_acadrust::AcadrustProvider;
use libviprs::pvec::identity::{EntityKey, entity_key};
use libviprs::pvec::{DwgProvider, EntityScope, LayoutKind, ProvenanceStub};

fn revision(lines: &[(u64, f64)]) -> Vec<u8> {
    let mut doc = CadDocument::new();
    for (handle, x) in lines {
        let mut l = Line::from_coords(*x, 0.0, 0.0, *x + 10.0, 0.0, 0.0);
        l.common.handle = Handle::new(*handle);
        doc.add_entity(EntityType::Line(l)).unwrap();
    }
    DwgWriter::write_to_vec(&doc).unwrap()
}

fn keys(bytes: &[u8]) -> Vec<(u64, EntityKey)> {
    let p = AcadrustProvider::open(CadSource::Bytes(bytes)).unwrap();
    let layouts = p.layouts().unwrap();
    let model = layouts
        .iter()
        .find(|l| l.kind == LayoutKind::Model)
        .unwrap();
    p.entities(&EntityScope::Layout(model.id))
        .unwrap()
        .collect_all()
        .unwrap()
        .into_iter()
        .filter(|e| e.provenance.class_name.eq_ignore_ascii_case("LINE"))
        .map(|e| {
            let handle = e.provenance.handle.unwrap().get();
            (handle, entity_key(None, &e.provenance, 0, 0))
        })
        .collect()
}

struct Counts {
    unchanged: usize,
    retired: usize,
    created: usize,
}

fn diff(before: &[(u64, EntityKey)], after: &[(u64, EntityKey)]) -> Counts {
    let b: BTreeSet<_> = before.iter().map(|k| &k.1).collect();
    let a: BTreeSet<_> = after.iter().map(|k| &k.1).collect();
    Counts {
        unchanged: b.intersection(&a).count(),
        retired: b.difference(&a).count(),
        created: a.difference(&b).count(),
    }
}

fn stub(handle: u64) -> ProvenanceStub {
    ProvenanceStub {
        handle: Some(ItemHandle::new(handle)),
        class_name: "LWPOLYLINE".to_string(),
        block_path: libviprs::pvec::InstancePath::root(),
        layer: "0".to_string(),
    }
}

#[test]
fn issue_1865_the_fixture_keeps_the_handles_it_was_given() {
    let k = keys(&revision(&[(0x100, 0.0), (0x101, 20.0), (0x102, 40.0)]));
    let handles: Vec<u64> = k.iter().map(|x| x.0).collect();
    assert_eq!(handles, vec![0x100, 0x101, 0x102]);
}

#[test]
fn issue_1865_an_edited_entity_keeps_its_key() {
    let r1 = keys(&revision(&[(0x100, 0.0), (0x101, 20.0), (0x102, 40.0)]));
    let r2 = keys(&revision(&[(0x100, 0.0), (0x101, 25.0), (0x102, 40.0)]));
    let c = diff(&r1, &r2);
    assert_eq!((c.unchanged, c.retired, c.created), (3, 0, 0));
}

#[test]
fn issue_1865_an_erased_entity_is_retired_and_a_redrawn_one_gets_a_new_key() {
    let r1 = keys(&revision(&[(0x100, 0.0), (0x101, 20.0), (0x102, 40.0)]));
    let r2 = keys(&revision(&[(0x100, 0.0), (0x101, 20.0)]));
    let r3 = keys(&revision(&[(0x100, 0.0), (0x101, 20.0), (0x103, 40.0)]));
    let c12 = diff(&r1, &r2);
    assert_eq!((c12.unchanged, c12.retired, c12.created), (2, 1, 0));
    let c23 = diff(&r2, &r3);
    assert_eq!((c23.unchanged, c23.retired, c23.created), (2, 0, 1));
    let retired = &r1.iter().find(|k| k.0 == 0x102).unwrap().1;
    assert!(r3.iter().all(|k| &k.1 != retired));
    let newest = r3.iter().map(|k| k.0).max().unwrap();
    assert!(newest > r1.iter().map(|k| k.0).max().unwrap());
}

#[test]
fn issue_1865_wblock_and_recover_renumber_every_handle_and_retire_all_of_them() {
    let r1 = keys(&revision(&[(0x100, 0.0), (0x101, 20.0), (0x102, 40.0)]));
    let r2 = keys(&revision(&[(0x2a0, 0.0), (0x2a1, 20.0), (0x2a2, 40.0)]));
    let c = diff(&r1, &r2);
    assert_eq!((c.unchanged, c.retired, c.created), (0, 3, 3));
}

#[test]
fn issue_1865_an_xref_bind_brings_new_handles_and_retires_the_old_members() {
    let before = keys(&revision(&[(0x100, 0.0), (0x300, 100.0), (0x301, 120.0)]));
    let bound = keys(&revision(&[(0x100, 0.0), (0x410, 100.0), (0x411, 120.0)]));
    let c = diff(&before, &bound);
    assert_eq!((c.unchanged, c.retired, c.created), (1, 2, 2));
}

#[test]
fn issue_1865_a_recreated_paper_space_viewport_retires_everything_seen_through_it() {
    let members = [0x100u64, 0x101, 0x102];
    let through = |viewport: u64| -> Vec<EntityKey> {
        members
            .iter()
            .map(|m| entity_key(Some(ItemHandle::new(viewport)), &stub(*m), 0, 0))
            .collect()
    };
    let before = through(0x20);
    let after = through(0x2c);
    assert!(before.iter().all(|k| !after.contains(k)));
    assert_eq!(through(0x20), before);
}

#[test]
fn issue_1865_a_hatch_whose_loops_are_reordered_follows_position_and_not_the_loop() {
    let loops = ["outer", "island-a", "island-b"];
    let before: Vec<(&str, EntityKey)> = loops
        .iter()
        .enumerate()
        .map(|(i, name)| (*name, entity_key(None, &stub(0x70), 1, i as u32)))
        .collect();
    let reordered = ["outer", "island-b", "island-a"];
    let after: Vec<(&str, EntityKey)> = reordered
        .iter()
        .enumerate()
        .map(|(i, name)| (*name, entity_key(None, &stub(0x70), 1, i as u32)))
        .collect();
    let by = |v: &[(&str, EntityKey)], n: &str| v.iter().find(|x| x.0 == n).unwrap().1.clone();
    assert_eq!(by(&before, "outer"), by(&after, "outer"));
    assert_eq!(by(&before, "island-a"), by(&after, "island-b"));
    assert_eq!(by(&before, "island-b"), by(&after, "island-a"));
}

#[test]
fn issue_1865_a_dynamic_block_parameter_change_keeps_the_insert_and_retires_its_members() {
    let insert = entity_key(None, &stub(0x500), 0, 0);
    let members_before: Vec<EntityKey> = (0x510..0x513u64)
        .map(|h| entity_key(None, &stub(h), 0, 0))
        .collect();
    let members_after: Vec<EntityKey> = (0x520..0x523u64)
        .map(|h| entity_key(None, &stub(h), 0, 0))
        .collect();
    assert_eq!(insert, entity_key(None, &stub(0x500), 0, 0));
    assert!(members_before.iter().all(|k| !members_after.contains(k)));
}

#[test]
fn issue_1865_scheme_one_key_bytes_are_the_same_on_every_architecture() {
    let k = keys(&revision(&[(0x100, 0.0)]));
    let expected: Vec<u8> = vec![
        1, 0, 0, 0, 0, 0, 1, 0x00, 0x01, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    ];
    assert_eq!(k.len(), 1);
    assert_eq!(k[0].1.bytes, expected);
    assert!(!k[0].1.weak);
}
