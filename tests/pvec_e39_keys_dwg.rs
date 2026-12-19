use libviprs::cad::ItemHandle;
use libviprs::pvec::identity::{SCHEME_DWG_HANDLE, entity_key};
use libviprs::pvec::{InstancePath, ProvenanceStub};

fn h(raw: u64) -> ItemHandle {
    ItemHandle::new(raw)
}

fn stub(handle: Option<u64>, path: &InstancePath) -> ProvenanceStub {
    ProvenanceStub {
        handle: handle.map(h),
        class_name: "LINE".to_string(),
        block_path: path.clone(),
        layer: "0".to_string(),
    }
}

#[test]
fn same_inputs_give_the_same_key() {
    let root = InstancePath::root();
    let a = entity_key(Some(h(0x20)), &stub(Some(0x4a), &root), 0, 0);
    let b = entity_key(Some(h(0x20)), &stub(Some(0x4a), &root), 0, 0);
    assert_eq!(a, b);
    assert!(!a.weak);
    assert_eq!(a.bytes[0], SCHEME_DWG_HANDLE);
}

#[test]
fn a_moved_entity_keeps_its_key_because_geometry_is_not_in_it() {
    let root = InstancePath::root();
    let before = entity_key(None, &stub(Some(0x4a), &root), 0, 0);
    let mut moved = stub(Some(0x4a), &root);
    moved.layer = "0".to_string();
    assert_eq!(before, entity_key(None, &moved, 0, 0));
}

#[test]
fn every_field_of_the_key_changes_the_bytes() {
    let root = InstancePath::root();
    let base = entity_key(None, &stub(Some(0x4a), &root), 0, 0);
    let viewport = entity_key(Some(h(0x20)), &stub(Some(0x4a), &root), 0, 0);
    let handle = entity_key(None, &stub(Some(0x4b), &root), 0, 0);
    let generator = entity_key(None, &stub(Some(0x4a), &root), 1, 0);
    let part = entity_key(None, &stub(Some(0x4a), &root), 0, 1);
    let nested = entity_key(None, &stub(Some(0x4a), &root.child("B", h(0x90))), 0, 0);
    let all = [base, viewport, handle, generator, part, nested];
    for i in 0..all.len() {
        for j in i + 1..all.len() {
            assert_ne!(all[i].bytes, all[j].bytes, "{i} vs {j}");
        }
    }
}

#[test]
fn a_block_placed_twice_gives_its_members_different_keys() {
    let root = InstancePath::root();
    let first = root.child("DOOR", h(0x100));
    let second = root.child("DOOR", h(0x101));
    let a = entity_key(None, &stub(Some(0x50), &first), 0, 0);
    let b = entity_key(None, &stub(Some(0x50), &second), 0, 0);
    assert_ne!(a, b);
}

#[test]
fn the_block_name_is_not_part_of_the_key() {
    let root = InstancePath::root();
    let a = entity_key(None, &stub(Some(0x50), &root.child("DOOR", h(0x100))), 0, 0);
    let b = entity_key(
        None,
        &stub(Some(0x50), &root.child("PORTE", h(0x100))),
        0,
        0,
    );
    assert_eq!(a, b);
}

#[test]
fn a_handle_less_entity_gets_a_weak_key_that_still_differs_by_position() {
    let root = InstancePath::root();
    let a = entity_key(None, &stub(None, &root), 0, 0);
    let b = entity_key(None, &stub(None, &root), 0, 1);
    assert!(a.weak && b.weak);
    assert_ne!(a, b);
    let strong = entity_key(None, &stub(Some(0), &root), 0, 0);
    assert!(!strong.weak);
    assert_ne!(strong.bytes, a.bytes);
}

#[test]
fn keys_do_not_collide_across_path_lengths() {
    let root = InstancePath::root();
    let one = root.child("A", h(1));
    let two = one.child("B", h(2));
    let a = entity_key(None, &stub(Some(3), &one), 0, 0);
    let b = entity_key(None, &stub(Some(3), &two), 0, 0);
    let c = entity_key(None, &stub(Some(2), &one.child("B", h(3))), 0, 0);
    assert_ne!(a.bytes, b.bytes);
    assert_ne!(b.bytes, c.bytes);
}

#[test]
fn a_permutation_of_the_traversal_order_never_changes_a_key() {
    let root = InstancePath::root();
    let inputs: Vec<(u64, u64, u32)> = (0..64u64)
        .map(|i| (0x100 + i, if i % 3 == 0 { 0x20 } else { 0 }, (i % 4) as u32))
        .collect();
    let key_of = |x: &(u64, u64, u32)| {
        let viewport = if x.1 == 0 { None } else { Some(h(x.1)) };
        entity_key(viewport, &stub(Some(x.0), &root), 0, x.2)
    };
    let reference: Vec<_> = inputs.iter().map(|x| (x.0, key_of(x))).collect();
    let mut seed: u64 = 0x9e37_79b9_7f4a_7c15;
    for _ in 0..16 {
        let mut shuffled = inputs.clone();
        for i in (1..shuffled.len()).rev() {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            shuffled.swap(i, (seed >> 33) as usize % (i + 1));
        }
        for x in &shuffled {
            let expected = &reference.iter().find(|r| r.0 == x.0).unwrap().1;
            assert_eq!(&key_of(x), expected);
        }
    }
}

#[test]
fn issue_1834_a_handle_less_key_stays_under_one_kib_whatever_the_layer_name_is() {
    let mut long = stub(None, &InstancePath::root());
    long.layer = "L".repeat(5000);
    long.class_name = "C".repeat(5000);
    assert!(entity_key(None, &long, 0, 0).bytes.len() <= 1024);
}

#[test]
fn issue_1834_two_handle_less_entities_that_differ_in_layer_keep_different_keys_when_long() {
    let mut a = stub(None, &InstancePath::root());
    let mut b = stub(None, &InstancePath::root());
    a.layer = format!("{}A", "L".repeat(5000));
    b.layer = format!("{}B", "L".repeat(5000));
    assert_ne!(
        entity_key(None, &a, 0, 0).bytes,
        entity_key(None, &b, 0, 0).bytes
    );
}

#[test]
fn issue_1834_a_path_of_two_hundred_steps_still_gives_a_key_of_at_most_one_kib() {
    let mut path = InstancePath::root();
    for n in 0..200u64 {
        path = path.child("B", h(0x1000 + n));
    }
    assert!(entity_key(None, &stub(Some(0x4a), &path), 0, 0).bytes.len() <= 1024);
}

#[test]
fn issue_1834_paths_that_differ_only_below_the_sixty_fourth_step_keep_different_keys() {
    let build = |last: u64| {
        let mut path = InstancePath::root();
        for n in 0..100u64 {
            path = path.child("B", h(if n == 99 { last } else { 0x1000 + n }));
        }
        entity_key(None, &stub(Some(0x4a), &path), 0, 0).bytes
    };
    assert_ne!(build(1), build(2));
}
