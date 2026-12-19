#![cfg(all(feature = "pvec-convert", feature = "pvec-raster"))]

#[path = "common/pdf_images.rs"]
mod fixture;

use fixture::*;
use libviprs::cad::CadSource;
use libviprs::pvec::identity::pdf_entity_key;
use libviprs::pvec::publish::open_published;
use libviprs::pvec_convert::PdfConversion;
use lopdf::Object;
use pvec_container::identity::IdMap;

struct Revision {
    bytes: Vec<u8>,
    map: Vec<u8>,
    keys: Vec<Vec<u8>>,
}

fn compile(content: &str, renumbered: bool, previous: Option<&Revision>, tag: &str) -> Revision {
    let mut d = doc();
    if renumbered {
        d.add_object(Object::Integer(7));
    }
    let pdf = pdf(d, Resources::images(Vec::new()), content.as_bytes());
    let dir = std::env::temp_dir().join(format!("libviprs-e39-pdf-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let out = dir.join("out.pvec");
    let done = PdfConversion::new(CadSource::Bytes(&pdf), &out)
        .identity(previous.map(|p| (p.bytes.clone(), p.map.clone())))
        .convert()
        .unwrap_or_else(|e| panic!("a PDF is refused: {e}"));
    let keys = open_published(&done.artifact)
        .unwrap()
        .entities()
        .unwrap()
        .iter()
        .map(|(_, curve)| pdf_entity_key(1, curve, 0).bytes)
        .collect();
    let bytes = std::fs::read(&done.artifact).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    Revision {
        bytes,
        map: done
            .id_map
            .expect("an identity conversion returns its id map"),
        keys,
    }
}

const THREE: &str = "10 10 m 100 10 l S 10 50 m 100 50 l S 10 90 m 100 90 l S";

fn ids(r: &Revision) -> Vec<u64> {
    let map = IdMap::decode(&r.map).unwrap();
    r.keys
        .iter()
        .map(|k| map.get(k).unwrap().id.get())
        .collect()
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1842_reordered_operators_and_a_renumbered_object_keep_every_id() {
    let a = compile(THREE, false, None, "a");
    let b = compile(
        "10 90 m 100 90 l S 10 10 m 100 10 l S 10 50 m 100 50 l S",
        true,
        Some(&a),
        "b",
    );
    let mut by_key_a: Vec<(Vec<u8>, u64)> = a.keys.iter().cloned().zip(ids(&a)).collect();
    let mut by_key_b: Vec<(Vec<u8>, u64)> = b.keys.iter().cloned().zip(ids(&b)).collect();
    by_key_a.sort();
    by_key_b.sort();
    assert_eq!(by_key_a.len(), 3);
    assert_eq!(by_key_a, by_key_b);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1842_one_moved_path_retires_its_id_and_allocates_one() {
    let a = compile(THREE, false, None, "moved-a");
    let b = compile(
        "10 10 m 100 10 l S 10 50 m 100 50 l S 10 95 m 100 95 l S",
        false,
        Some(&a),
        "moved-b",
    );
    let (map_a, map_b) = (
        IdMap::decode(&a.map).unwrap(),
        IdMap::decode(&b.map).unwrap(),
    );
    let kept: Vec<&Vec<u8>> = a.keys.iter().filter(|k| map_b.get(k).is_some()).collect();
    let retired: Vec<&Vec<u8>> = a.keys.iter().filter(|k| map_b.get(k).is_none()).collect();
    let created: Vec<&Vec<u8>> = b.keys.iter().filter(|k| map_a.get(k).is_none()).collect();
    assert_eq!((kept.len(), retired.len(), created.len()), (2, 1, 1));
    for k in kept {
        assert_eq!(map_a.get(k).unwrap().id, map_b.get(k).unwrap().id);
    }
    let top = a
        .keys
        .iter()
        .map(|k| map_a.get(k).unwrap().id.get())
        .max()
        .unwrap();
    assert!(map_b.get(created[0]).unwrap().id.get() > top);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1842_shifting_every_coordinate_retires_every_id() {
    let a = compile(THREE, false, None, "shift-a");
    let b = compile(
        "110 10 m 200 10 l S 110 50 m 200 50 l S 110 90 m 200 90 l S",
        false,
        Some(&a),
        "shift-b",
    );
    let (map_a, map_b) = (
        IdMap::decode(&a.map).unwrap(),
        IdMap::decode(&b.map).unwrap(),
    );
    assert_eq!(a.keys.iter().filter(|k| map_b.get(k).is_some()).count(), 0);
    assert_eq!(b.keys.iter().filter(|k| map_a.get(k).is_some()).count(), 0);
    assert_eq!(map_b.len(), 3);
    let top = ids(&a).into_iter().max().unwrap();
    assert!(ids(&b).into_iter().all(|id| id > top));
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1842_scheme_two_key_bytes_are_pinned() {
    let a = compile("10 10 m 100 10 l S", false, None, "pin");
    let hex: String = a.keys[0].iter().map(|b| format!("{b:02x}")).collect();
    assert_eq!(hex, "0201000000bab559bad684dd2c08ca94be4da8330e00000000");
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1834_a_path_painted_in_another_colour_is_a_new_entity() {
    let a = compile("1 0 0 RG 10 10 m 100 10 l S", false, None, "colour-a");
    let b = compile("0 0 1 RG 10 10 m 100 10 l S", false, Some(&a), "colour-b");
    let top = ids(&a).into_iter().max().unwrap();
    assert!(ids(&b).into_iter().all(|id| id > top));
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1834_a_path_stroked_wider_is_a_new_entity() {
    let a = compile("1 w 10 10 m 100 10 l S", false, None, "width-a");
    let b = compile("3 w 10 10 m 100 10 l S", false, Some(&a), "width-b");
    let top = ids(&a).into_iter().max().unwrap();
    assert!(ids(&b).into_iter().all(|id| id > top));
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1834_the_same_path_stroked_and_filled_keeps_a_different_key_from_the_stroke_alone() {
    let a = compile("10 10 m 100 10 l 100 50 l h S", false, None, "paint-a");
    let b = compile("10 10 m 100 10 l 100 50 l h f", false, Some(&a), "paint-b");
    let top = ids(&a).into_iter().max().unwrap();
    assert!(ids(&b).into_iter().all(|id| id > top));
}
