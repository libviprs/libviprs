#![cfg(all(feature = "pvec-convert", feature = "pvec-raster"))]

use std::collections::BTreeSet;

use libviprs::cad::CadSource;
use libviprs::pvec_convert::{PdfConversion, PdfConversionOutput};
use lopdf::{Dictionary, Document, Object, Stream, dictionary};
use pvec_container::identity::IdMap;

fn pdf(content: &str) -> Vec<u8> {
    let mut doc = Document::with_version("1.5");
    let pages = doc.new_object_id();
    let stream = doc.add_object(Stream::new(Dictionary::new(), content.as_bytes().to_vec()));
    let walls = doc.add_object(dictionary! {
        "Type" => "OCG", "Name" => Object::string_literal("Walls"),
    });
    let doors = doc.add_object(dictionary! {
        "Type" => "OCG", "Name" => Object::string_literal("Doors"),
    });
    let page = doc.add_object(dictionary! {
        "Type" => "Page", "Parent" => pages,
        "MediaBox" => vec![0.into(), 0.into(), 612.into(), 792.into()],
        "Contents" => stream,
        "Resources" => dictionary! {
            "Properties" => dictionary! { "L1" => walls, "L2" => doors },
        },
    });
    doc.objects.insert(
        pages,
        Object::Dictionary(dictionary! {
            "Type" => "Pages", "Kids" => vec![Object::from(page)], "Count" => 1,
        }),
    );
    let catalog = doc.add_object(dictionary! {
        "Type" => "Catalog", "Pages" => pages,
        "OCProperties" => dictionary! {
            "OCGs" => vec![Object::from(walls), Object::from(doors)],
            "D" => dictionary! { "Order" => vec![Object::from(walls), Object::from(doors)] },
        },
    });
    doc.trailer.set("Root", catalog);
    let mut out = Vec::new();
    doc.save_to(&mut out).unwrap();
    out
}

fn convert(bytes: &[u8], tag: &str) -> PdfConversionOutput {
    let dir = std::env::temp_dir().join(format!("libviprs-1834-pdf-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let done = PdfConversion::new(CadSource::Bytes(bytes), &dir.join("o.pvec"))
        .identity(None)
        .convert()
        .unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    done
}

fn form_pdf(name: &str, bbox: [i64; 4]) -> Vec<u8> {
    let mut doc = Document::with_version("1.5");
    let pages = doc.new_object_id();
    let form = doc.add_object(Stream::new(
        dictionary! {
            "Type" => "XObject", "Subtype" => "Form",
            "BBox" => bbox.iter().map(|v| Object::from(*v)).collect::<Vec<_>>(),
        },
        b"10 10 m 100 10 l S".to_vec(),
    ));
    let stream = doc.add_object(Stream::new(
        Dictionary::new(),
        format!("/{name} Do").into_bytes(),
    ));
    let page = doc.add_object(dictionary! {
        "Type" => "Page", "Parent" => pages,
        "MediaBox" => vec![0.into(), 0.into(), 612.into(), 792.into()],
        "Contents" => stream,
        "Resources" => dictionary! { "XObject" => dictionary! { name => form } },
    });
    doc.objects.insert(
        pages,
        Object::Dictionary(dictionary! {
            "Type" => "Pages", "Kids" => vec![Object::from(page)], "Count" => 1,
        }),
    );
    let catalog = doc.add_object(dictionary! { "Type" => "Catalog", "Pages" => pages });
    doc.trailer.set("Root", catalog);
    let mut out = Vec::new();
    doc.save_to(&mut out).unwrap();
    out
}

fn keys(done: &PdfConversionOutput) -> Vec<Vec<u8>> {
    IdMap::decode(done.id_map.as_ref().unwrap())
        .unwrap()
        .iter()
        .map(|(key, _)| key.to_vec())
        .collect()
}

fn digests(content: &str, tag: &str) -> Vec<Vec<u8>> {
    let done = convert(&pdf(content), tag);
    IdMap::decode(&done.id_map.unwrap())
        .unwrap()
        .iter()
        .map(|(key, _)| key[5..21].to_vec())
        .collect()
}

fn distinct(all: &[Vec<u8>]) -> usize {
    all.iter().collect::<BTreeSet<_>>().len()
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1834_the_same_path_in_two_optional_content_groups_has_two_keys_apart_from_the_twin() {
    let all = digests(
        "/OC /L1 BDC 10 10 m 100 10 l S EMC /OC /L2 BDC 10 10 m 100 10 l S EMC",
        "ocg",
    );
    assert_eq!(all.len(), 2);
    assert_eq!(distinct(&all), 2);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1834_the_same_path_under_two_clips_has_two_keys_apart_from_the_twin() {
    let all = digests(
        "q 0 0 50 50 re W n 10 10 m 100 10 l S Q q 0 0 60 60 re W n 10 10 m 100 10 l S Q",
        "clip",
    );
    assert_eq!(distinct(&all), all.len());
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1834_the_same_path_with_the_same_clip_stays_a_twin() {
    let all = digests(
        "q 0 0 50 50 re W n 10 10 m 100 10 l S 10 10 m 100 10 l S Q",
        "twin",
    );
    assert_eq!(distinct(&all) + 1, all.len());
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1834_identical_twins_are_weak_and_counted() {
    let done = convert(&pdf("10 10 m 100 10 l S 10 10 m 100 10 l S"), "weak");
    assert_eq!(done.report.identity.unwrap().weak, 2);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1834_paths_that_are_not_twins_are_not_weak() {
    let done = convert(&pdf("10 10 m 100 10 l S 10 20 m 100 20 l S"), "strong");
    assert_eq!(done.report.identity.unwrap().weak, 0);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1834_renaming_a_form_resource_keeps_every_key() {
    let a = convert(&form_pdf("Fm0", [0, 0, 200, 200]), "form-a");
    let b = convert(&form_pdf("Fx9", [0, 0, 200, 200]), "form-b");
    assert!(!keys(&a).is_empty());
    assert_eq!(keys(&a), keys(&b));
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1834_the_form_bounding_box_is_part_of_the_clip_chain() {
    let a = convert(&form_pdf("Fm0", [0, 0, 200, 200]), "bbox-a");
    let b = convert(&form_pdf("Fm0", [0, 0, 300, 300]), "bbox-b");
    assert_ne!(keys(&a), keys(&b));
}
