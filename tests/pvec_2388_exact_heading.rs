#![cfg(feature = "pvec-convert")]

use std::fs;

use acadrust::entities::{Insert, Line, MText, Text};
use acadrust::objects::ObjectType;
use acadrust::tables::{BlockRecord, TextStyle};
use acadrust::{CadDocument, DwgWriter, EntityType, Vector3};
use libviprs::cad::CadSource;
use libviprs::pvec::components::StreamSelection;
use libviprs::pvec::publish::open_published;
use libviprs::pvec::{SourceUnit, ViewProfile};
use libviprs::pvec_convert::PvecConversion;
use pvec_facade::components::TextStream;

const HEAD_HEIGHT: f64 = 5.0;
const TITLE_HEIGHT: f64 = 3.5;
const HEADINGS: [(&str, [f64; 2]); 3] = [
    ("No.", [2.0, 30.0]),
    ("Date", [20.0, 30.0]),
    ("Notes", [50.0, 30.0]),
];

fn convert(doc: &CadDocument, sheet: bool) -> Vec<(String, f64)> {
    let bytes = DwgWriter::write_to_vec(doc).unwrap();
    let dir = std::env::temp_dir().join(format!(
        "libviprs-2388c-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let dest = dir.join("o.pvec");
    let mut job = PvecConversion::new(CadSource::Bytes(&bytes), &dest)
        .unit(SourceUnit::Millimeters)
        .components(StreamSelection {
            line_style: true,
            ..StreamSelection::NONE
        })
        .annotations(true);
    if sheet {
        job = job.view_profile(ViewProfile::print_profile("Sheet A"));
    }
    job.convert().unwrap();
    let reader = open_published(&dest).unwrap();
    let (streams, _) = reader.streams().unwrap();
    let stream = streams
        .iter()
        .find(|s| s.capability == TextStream::CAPABILITY)
        .expect("a text stream");
    let out = TextStream::decode(&stream.payload)
        .unwrap()
        .records
        .into_iter()
        .map(|record| (record.text, record.height))
        .collect();
    let _ = fs::remove_dir_all(dir);
    out
}

fn heading(text: &str, at: [f64; 2]) -> MText {
    let value = format!(r"{{\fArial|b0|i0|c0|p34;\H0.4x;\C256;\c0;{text}}}");
    let mut m = MText::with_value(&value, Vector3::new(at[0], at[1], 0.0)).with_height(HEAD_HEIGHT);
    m.style = "HeadingStyle".into();
    m
}

fn styled(doc: &mut CadDocument) {
    doc.text_styles.add(TextStyle::new("HeadingStyle")).unwrap();
    doc.add_entity(EntityType::Line(Line::from_points(
        Vector3::new(-10.0, -10.0, 0.0),
        Vector3::new(40.0, 15.0, 0.0),
    )))
    .unwrap();
}

fn assert_heads_are_smaller_than_the_title(all: &[(String, f64)]) {
    let height_of = |text: &str| {
        all.iter()
            .find(|(t, _)| t == text)
            .map_or(f64::NAN, |(_, h)| *h)
    };
    let want = HEAD_HEIGHT * 0.4;
    for (text, _) in HEADINGS {
        let got = height_of(text);
        assert!((got - want).abs() < 1e-6, "{text}: {got}");
        assert!(got < height_of("Revisions"), "{text} against the title");
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_2388_table_headings_in_model_space_are_drawn_at_the_height_their_height_code_gives() {
    let mut doc = CadDocument::new();
    styled(&mut doc);
    doc.add_entity(EntityType::Text(
        Text::with_value("Revisions", Vector3::new(0.0, 40.0, 0.0)).with_height(TITLE_HEIGHT),
    ))
    .unwrap();
    for (text, at) in HEADINGS {
        doc.add_entity(EntityType::MText(Box::new(heading(text, at))))
            .unwrap();
    }
    assert_heads_are_smaller_than_the_title(&convert(&doc, false));
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_2388_table_headings_in_an_inserted_title_block_are_drawn_at_the_height_their_height_code_gives()
 {
    let mut doc = CadDocument::new();
    styled(&mut doc);
    let mut record = BlockRecord::new("TITLE BLOCK");
    record.handle = doc.allocate_handle();
    let owner = record.handle;
    doc.block_records.add(record).unwrap();
    let mut title =
        Text::with_value("Revisions", Vector3::new(0.0, 40.0, 0.0)).with_height(TITLE_HEIGHT);
    title.common.owner_handle = owner;
    doc.add_entity(EntityType::Text(title)).unwrap();
    for (text, at) in HEADINGS {
        let mut m = heading(text, at);
        m.common.owner_handle = owner;
        doc.add_entity(EntityType::MText(Box::new(m))).unwrap();
    }
    doc.add_entity(EntityType::Insert(Insert::new(
        "TITLE BLOCK",
        Vector3::new(0.0, 0.0, 0.0),
    )))
    .unwrap();
    assert_heads_are_smaller_than_the_title(&convert(&doc, false));
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_2388_table_headings_in_a_paper_space_layout_are_drawn_at_the_height_their_height_code_gives()
 {
    let mut doc = CadDocument::new();
    styled(&mut doc);
    let layout = doc.add_layout("Sheet A").unwrap();
    let Some(ObjectType::Layout(l)) = doc.objects.get_mut(&layout) else {
        panic!("the layout object");
    };
    l.paper_size = "ISO_A3_(420.00_x_297.00_MM)".into();
    l.paper_width = 420.0;
    l.paper_height = 297.0;
    l.plot_paper_units = 1;
    l.plot_type = 5;
    l.plot_scale_numerator = 1.0;
    l.plot_scale_denominator = 1.0;
    l.plot_rotation = 0;
    l.plot_margin_left = 0.0;
    l.plot_margin_bottom = 0.0;
    l.plot_origin_x = 0.0;
    l.plot_origin_y = 0.0;
    doc.add_entity_to_layout(
        EntityType::Text(
            Text::with_value("Revisions", Vector3::new(0.0, 40.0, 0.0)).with_height(TITLE_HEIGHT),
        ),
        "Sheet A",
    )
    .unwrap();
    for (text, at) in HEADINGS {
        doc.add_entity_to_layout(EntityType::MText(Box::new(heading(text, at))), "Sheet A")
            .unwrap();
    }
    assert_heads_are_smaller_than_the_title(&convert(&doc, true));
}
