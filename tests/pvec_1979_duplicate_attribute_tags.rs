#![cfg(feature = "pvec-convert")]

#[path = "common/pvec_1500_plan.rs"]
mod plan;

use std::fs;

use acadrust::entities::{AttributeDefinition, AttributeEntity, Insert, Line};
use acadrust::tables::BlockRecord;
use acadrust::types::Vector3;
use acadrust::{CadDocument, DwgWriter, EntityType};
use libviprs::cad::CadSource;
use libviprs::pvec::SourceUnit;
use libviprs::pvec::components::StreamSelection;
use libviprs::pvec::publish::open_published;
use libviprs::pvec_convert::PvecConversion;
use plan::scratch;
use pvec_facade::components::TextStream;

fn people_block(names: &[&str]) -> Vec<u8> {
    let mut doc = CadDocument::new();
    let mut record = BlockRecord::new("PEOPLE");
    record.handle = doc.allocate_handle();
    let owner = record.handle;
    doc.block_records.add(record).unwrap();
    for (row, tag) in ["NAME", "PHONE", "NAME", "PHONE", "NAME"]
        .iter()
        .enumerate()
    {
        let mut d = AttributeDefinition::new((*tag).into(), String::new(), String::new());
        d.height = 1.0;
        d.insertion_point = Vector3::new(0.0, 10.0 * row as f64, 0.0);
        let mut e = EntityType::AttributeDefinition(d);
        e.common_mut().owner_handle = owner;
        doc.add_entity(e).unwrap();
    }
    let mut insert = Insert::new("PEOPLE", Vector3::new(100.0, 0.0, 0.0));
    let phones = ["111", "222"];
    let (mut n, mut p) = (0, 0);
    for (row, tag) in ["NAME", "PHONE", "NAME", "PHONE", "NAME"]
        .iter()
        .enumerate()
    {
        let value = if *tag == "NAME" {
            n += 1;
            names[n - 1]
        } else {
            p += 1;
            phones[p - 1]
        };
        let mut v = AttributeEntity::new((*tag).into(), value.into());
        v.height = 1.0;
        v.insertion_point = Vector3::new(100.0, 10.0 * row as f64, 0.0);
        insert.attributes.push(v);
    }
    doc.add_entity(EntityType::Insert(insert)).unwrap();
    doc.add_entity(EntityType::Line(Line::from_coords(
        0.0, 0.0, 0.0, 9.0, 0.0, 0.0,
    )))
    .unwrap();
    DwgWriter::write_to_vec(&doc).unwrap()
}

fn drawn_texts(tag: &str, bytes: &[u8]) -> Vec<String> {
    let dir = scratch(tag);
    let dest = dir.join("o.pvec");
    PvecConversion::new(CadSource::Bytes(bytes), &dest)
        .unit(SourceUnit::Meters)
        .components(StreamSelection::ALL)
        .annotations(true)
        .convert()
        .unwrap();
    let (streams, _) = open_published(&dest).unwrap().streams().unwrap();
    let _ = fs::remove_dir_all(dir);
    let t = streams
        .iter()
        .find(|s| s.capability == TextStream::CAPABILITY)
        .map(|s| TextStream::decode(&s.payload).unwrap())
        .expect("a text stream");
    let mut got: Vec<String> = t
        .records
        .iter()
        .map(|r| r.text.clone())
        .filter(|s| !s.is_empty())
        .collect();
    got.sort_unstable();
    got
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1979_each_attdef_of_a_repeated_tag_draws_its_own_attrib() {
    let got = drawn_texts("1979-names", &people_block(&["Alice", "Bob", "Carol"]));
    assert_eq!(got, ["111", "222", "Alice", "Bob", "Carol"]);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1979_an_empty_later_attrib_stays_empty_instead_of_repeating_the_first() {
    let got = drawn_texts("1979-empty", &people_block(&["Alice", "Bob", ""]));
    assert_eq!(got, ["111", "222", "Alice", "Bob"]);
}
