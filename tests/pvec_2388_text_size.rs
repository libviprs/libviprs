#![cfg(feature = "pvec-convert")]

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use acadrust::entities::{
    AttributeDefinition, AttributeEntity, HorizontalAlignment, Insert, Line, Text,
};
use acadrust::tables::{BlockRecord, TextStyle};
use acadrust::{CadDocument, DwgWriter, EntityType, Vector3};
use libviprs::cad::CadSource;
use libviprs::pvec::SourceUnit;
use libviprs::pvec::components::StreamSelection;
use libviprs::pvec::publish::open_published;
use libviprs::pvec_convert::PvecConversion;
use pvec_facade::Curve;
use pvec_facade::components::TextStream;

struct Carried {
    text: String,
    x: f64,
    y: f64,
    height: f64,
    rotation: f64,
    advance: f64,
}

fn carried(path: &Path) -> Vec<Carried> {
    let reader = open_published(path).unwrap();
    let (streams, _) = reader.streams().unwrap();
    let stream = streams
        .iter()
        .find(|s| s.capability == TextStream::CAPABILITY)
        .expect("a text stream");
    let entities = reader.entities().unwrap();
    TextStream::decode(&stream.payload)
        .unwrap()
        .records
        .into_iter()
        .map(|record| {
            let advance =
                entities
                    .iter()
                    .find(|(id, _)| *id == record.entity)
                    .map_or(0.0, |(_, curve)| match curve {
                        Curve::Polyline(p) => {
                            let v = p.vertices();
                            let (a, z) = (&v[0], &v[v.len() - 1]);
                            (z.x - a.x).hypot(z.y - a.y)
                        }
                        other => panic!("a text anchor is a polyline, not {other:?}"),
                    });
            Carried {
                text: record.text,
                x: record.x,
                y: record.y,
                height: record.height,
                rotation: record.rotation,
                advance,
            }
        })
        .collect()
}

static RUNS: AtomicUsize = AtomicUsize::new(0);

fn scratch() -> PathBuf {
    let run = RUNS.fetch_add(1, Ordering::Relaxed);
    let d = std::env::temp_dir().join(format!("libviprs-2388-{}-{run}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

fn convert(doc: &CadDocument) -> Vec<Carried> {
    let bytes = DwgWriter::write_to_vec(doc).unwrap();
    let dir = scratch();
    let dest = dir.join("o.pvec");
    PvecConversion::new(CadSource::Bytes(&bytes), &dest)
        .unit(SourceUnit::Millimeters)
        .components(StreamSelection {
            line_style: true,
            ..StreamSelection::NONE
        })
        .annotations(true)
        .convert()
        .unwrap();
    let out = carried(&dest);
    let _ = fs::remove_dir_all(dir);
    out
}

fn one<'a>(all: &'a [Carried], text: &str) -> &'a Carried {
    let found: Vec<_> = all.iter().filter(|c| c.text == text).collect();
    assert_eq!(
        found.len(),
        1,
        "one record {text:?} in {:?}",
        all.iter()
            .map(|c| (&c.text, c.x, c.y, c.height, c.advance))
            .collect::<Vec<_>>()
    );
    found[0]
}

fn block(doc: &mut CadDocument, name: &str) -> acadrust::Handle {
    let mut record = BlockRecord::new(name);
    record.handle = doc.allocate_handle();
    let owner = record.handle;
    doc.block_records.add(record).unwrap();
    owner
}

fn frame(doc: &mut CadDocument) {
    doc.add_entity(EntityType::Line(Line::from_points(
        Vector3::new(-10.0, -10.0, 0.0),
        Vector3::new(400.0, 150.0, 0.0),
    )))
    .unwrap();
}

struct Attrib {
    value: &'static str,
    height: f64,
    at: [f64; 2],
    width_factor: f64,
    rotation: f64,
    centred_on: Option<[f64; 2]>,
}

fn attrib(value: &'static str, height: f64, at: [f64; 2]) -> Attrib {
    Attrib {
        value,
        height,
        at,
        width_factor: 1.0,
        rotation: 0.0,
        centred_on: None,
    }
}

fn row(
    doc: &mut CadDocument,
    tag: &str,
    definition: (f64, [f64; 2]),
    at: [f64; 2],
    scale: f64,
    turn: f64,
    own: Attrib,
) {
    let owner = block(doc, tag);
    let mut def = AttributeDefinition::new(tag.into(), String::new(), "tag".into());
    def.height = definition.0;
    def.insertion_point = Vector3::new(definition.1[0], definition.1[1], 0.0);
    def.common.owner_handle = owner;
    doc.add_entity(EntityType::AttributeDefinition(def))
        .unwrap();
    let mut insert = Insert::new(tag, Vector3::new(at[0], at[1], 0.0))
        .with_uniform_scale(scale)
        .with_rotation(turn);
    let mut value = AttributeEntity::new(tag.into(), own.value.into());
    value.height = own.height;
    value.insertion_point = Vector3::new(own.at[0], own.at[1], 0.0);
    value.width_factor = own.width_factor;
    value.rotation = own.rotation;
    if let Some(c) = own.centred_on {
        value.horizontal_alignment = HorizontalAlignment::Center;
        value.alignment_point = Vector3::new(c[0], c[1], 0.0);
    }
    insert.attributes.push(value);
    doc.add_entity(EntityType::Insert(insert)).unwrap();
}

fn near(got: f64, want: f64) -> bool {
    (got - want).abs() < 1e-6 * want.abs().max(1.0)
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_2388_single_line_texts_keep_the_height_they_have_in_the_drawing() {
    let mut doc = CadDocument::new();
    frame(&mut doc);
    let mut fixed = TextStyle::new("FIXED0");
    fixed.height = 0.0;
    doc.text_styles.add(fixed).unwrap();
    for (value, at, height, factor, style) in [
        ("Revisions", [0.0, 100.0], 3.5, 1.0, "Standard"),
        ("No.", [5.0, 90.0], 2.5, 1.0, "FIXED0"),
        ("Date", [30.0, 90.0], 2.5, 0.8, "Standard"),
        ("Notes", [60.0, 90.0], 2.5, 1.5, "Standard"),
    ] {
        let mut t = Text::with_value(value, Vector3::new(at[0], at[1], 0.0)).with_height(height);
        t.width_factor = factor;
        t.style = style.into();
        doc.add_entity(EntityType::Text(t)).unwrap();
    }
    let all = convert(&doc);
    assert!(near(one(&all, "Revisions").height, 3.5));
    for heading in ["No.", "Date", "Notes"] {
        assert!(near(one(&all, heading).height, 2.5), "{heading}");
    }
    let narrow = one(&all, "Date").advance / 4.0;
    let wide = one(&all, "Notes").advance / 5.0;
    assert!(
        wide > narrow * 1.5,
        "{narrow} a character at 0.8, {wide} at 1.5"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_2388_a_text_in_a_scaled_block_is_drawn_at_the_scaled_height() {
    let mut doc = CadDocument::new();
    frame(&mut doc);
    let owner = block(&mut doc, "SCALED");
    let mut inner = Text::with_value("Scaled", Vector3::new(0.0, 0.0, 0.0)).with_height(0.1);
    inner.common.owner_handle = owner;
    doc.add_entity(EntityType::Text(inner)).unwrap();
    doc.add_entity(EntityType::Insert(
        Insert::new("SCALED", Vector3::new(100.0, 90.0, 0.0)).with_uniform_scale(25.0),
    ))
    .unwrap();
    let all = convert(&doc);
    let scaled = one(&all, "Scaled");
    assert!(near(scaled.height, 2.5), "{}", scaled.height);
    assert!(near(scaled.x, 100.0) && near(scaled.y, 90.0));
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_2388_an_inserted_attribute_is_drawn_at_the_height_its_attrib_has() {
    let mut doc = CadDocument::new();
    frame(&mut doc);
    row(
        &mut doc,
        "ROW",
        (10.0, [0.0, 0.0]),
        [150.0, 80.0],
        1.0,
        0.0,
        attrib("Rev", 2.5, [150.0, 80.0]),
    );
    let all = convert(&doc);
    let rev = one(&all, "Rev");
    assert!(
        near(rev.height, 2.5),
        "the ATTDEF is 10 high, the ATTRIB 2.5: {}",
        rev.height
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_2388_an_inserted_attribute_in_a_scaled_insert_is_drawn_at_its_attribs_height() {
    let mut doc = CadDocument::new();
    frame(&mut doc);
    row(
        &mut doc,
        "ROW25",
        (0.2, [0.0, 0.0]),
        [200.0, 80.0],
        25.0,
        0.0,
        attrib("Scaled attribute", 2.5, [200.0, 80.0]),
    );
    let all = convert(&doc);
    let got = one(&all, "Scaled attribute");
    assert!(
        near(got.height, 2.5),
        "the ATTDEF would give 5: {}",
        got.height
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_2388_an_inserted_attribute_is_drawn_where_its_attrib_is() {
    let mut doc = CadDocument::new();
    frame(&mut doc);
    row(
        &mut doc,
        "ROW",
        (2.5, [0.0, 0.0]),
        [150.0, 80.0],
        1.0,
        0.0,
        attrib("Rev", 2.5, [152.0, 81.0]),
    );
    row(
        &mut doc,
        "ROW25",
        (0.1, [0.0, 0.0]),
        [200.0, 80.0],
        25.0,
        0.0,
        attrib("Date", 2.5, [205.0, 82.0]),
    );
    let all = convert(&doc);
    let (rev, date) = (one(&all, "Rev"), one(&all, "Date"));
    assert!(
        near(rev.x, 152.0) && near(rev.y, 81.0),
        "({}, {})",
        rev.x,
        rev.y
    );
    assert!(
        near(date.x, 205.0) && near(date.y, 82.0),
        "({}, {})",
        date.x,
        date.y
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_2388_an_attrib_that_follows_its_attdef_is_drawn_as_before() {
    let mut doc = CadDocument::new();
    frame(&mut doc);
    row(
        &mut doc,
        "ROW25",
        (0.1, [1.0, 1.0]),
        [200.0, 80.0],
        25.0,
        0.0,
        attrib("Same", 2.5, [225.0, 105.0]),
    );
    let all = convert(&doc);
    let same = one(&all, "Same");
    assert!(near(same.height, 2.5) && near(same.x, 225.0) && near(same.y, 105.0));
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_2388_an_attribs_width_factor_is_its_own() {
    let mut doc = CadDocument::new();
    frame(&mut doc);
    let mut narrow = attrib("Narrow", 2.5, [150.0, 40.0]);
    narrow.width_factor = 0.5;
    row(
        &mut doc,
        "NARROW",
        (2.5, [0.0, 0.0]),
        [150.0, 40.0],
        1.0,
        0.0,
        narrow,
    );
    row(
        &mut doc,
        "PLAIN",
        (2.5, [0.0, 0.0]),
        [250.0, 40.0],
        1.0,
        0.0,
        attrib("Plain1", 2.5, [250.0, 40.0]),
    );
    let all = convert(&doc);
    let (narrow, plain) = (one(&all, "Narrow").advance, one(&all, "Plain1").advance);
    assert!(narrow < plain * 0.6, "{narrow} at 0.5, {plain} at 1");
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_2388_an_attribs_turn_survives_a_turned_and_scaled_insert() {
    let mut doc = CadDocument::new();
    frame(&mut doc);
    let quarter = std::f64::consts::FRAC_PI_2;
    let mut turned = attrib("Turned", 2.5, [300.0, 40.0]);
    turned.rotation = quarter;
    row(
        &mut doc,
        "TURNED",
        (0.2, [0.0, 0.0]),
        [200.0, 40.0],
        25.0,
        quarter,
        turned,
    );
    let all = convert(&doc);
    let got = one(&all, "Turned");
    assert!(near(got.height, 2.5), "{}", got.height);
    assert!(
        near(got.x, 300.0) && near(got.y, 40.0),
        "({}, {})",
        got.x,
        got.y
    );
    assert!(near(got.rotation, quarter), "{}", got.rotation);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_2388_a_centred_attrib_is_centred_on_its_own_point() {
    let mut doc = CadDocument::new();
    frame(&mut doc);
    let mut centred = attrib("Centred", 2.5, [300.0, 100.0]);
    centred.centred_on = Some([300.0, 100.0]);
    row(
        &mut doc,
        "CENTRED",
        (2.5, [0.0, 0.0]),
        [100.0, 100.0],
        1.0,
        0.0,
        centred,
    );
    let all = convert(&doc);
    let got = one(&all, "Centred");
    let middle = got.x + got.advance / 2.0;
    assert!(
        (middle - 300.0).abs() < 0.01,
        "the run is centred on {middle}"
    );
}
