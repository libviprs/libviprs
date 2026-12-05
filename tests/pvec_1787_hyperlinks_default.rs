//! Issue #1787: hyperlinks are on by default. A conversion that never says `hyperlinks` writes each
//! linked entity's address as an `entity_link` record (capability 28), `hyperlinks(false)` is the
//! way out, and the CHANGELOG and the builder's own docs say so. Needs `--features pvec-convert`.

#![cfg(feature = "pvec-convert")]

use std::fs;
use std::path::PathBuf;

use acadrust::entities::Line;
use acadrust::objects::ObjectType;
use acadrust::tables::AppId;
use acadrust::types::{Color, LineWeight};
use acadrust::xdata::{ExtendedDataRecord, XDataValue};
use acadrust::{CadDocument, DwgWriter, EntityType};
use libviprs::cad::CadSource;
use libviprs::pvec::components::StreamSelection;
use libviprs::pvec::publish::open_published;
use libviprs::pvec::{SourceUnit, ViewProfile};
use libviprs::pvec_convert::{PvecConversion, PvecConversionOutput};
use pvec_components::EntityLinkStream;

const SHEET: &str = "Sheet A";

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("libviprs-1787-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

/// A drawing with one A3 paper layout (millimetres, 1 : 1), the application name registered and a
/// HYPERLINKBASE if one is given.
fn drawing(base: &str) -> CadDocument {
    let mut doc = CadDocument::new();
    let mut app = AppId::new("PE_URL");
    app.handle = doc.allocate_handle();
    doc.app_ids.add(app).unwrap();
    doc.header.hyperlink_base = base.to_string();
    doc.summary_info.hyperlink_base = base.to_string();
    let layout = doc.add_layout(SHEET).expect("layout");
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
    l.plot_flags.print_lineweights = true;
    doc
}

/// A line from (x0, y0) to (x1, y1) carrying the hyperlink `url` (and its description) as the
/// AutoCAD command that attaches one writes it: the URL, then the description between braces.
fn linked(x0: f64, y0: f64, x1: f64, y1: f64, url: &str, description: &str) -> EntityType {
    let mut line = Line::from_coords(x0, y0, 0.0, x1, y1, 0.0);
    line.common.color = Color::Index(7);
    line.common.line_weight = LineWeight::Value(25);
    let mut record = ExtendedDataRecord::new("PE_URL");
    record.add_value(XDataValue::String(url.into()));
    record.add_value(XDataValue::ControlString("{".into()));
    record.add_value(XDataValue::String(description.into()));
    record.add_value(XDataValue::ControlString("}".into()));
    line.common.extended_data.add_record(record);
    EntityType::Line(line)
}

fn plain(x0: f64, y0: f64, x1: f64, y1: f64) -> EntityType {
    EntityType::Line(Line::from_coords(x0, y0, 0.0, x1, y1, 0.0))
}

/// Converts the sheet to a PVEC with every component stream, asking for hyperlinks or not.
fn convert(
    doc: CadDocument,
    paper: Vec<EntityType>,
    tag: &str,
    hyperlinks: Option<bool>,
) -> (PvecConversionOutput, Option<EntityLinkStream>) {
    let mut doc = doc;
    for e in paper {
        doc.add_entity_to_layout(e, SHEET).expect("an entity");
    }
    let bytes = DwgWriter::write_to_vec(&doc).expect("write");
    let dest = scratch(tag).join("sheet.pvec");
    let mut conv = PvecConversion::new(CadSource::Bytes(&bytes), &dest)
        .unit(SourceUnit::Millimeters)
        .view_profile(ViewProfile::print_profile(SHEET))
        .components(StreamSelection::ALL)
        .fills(true);
    if let Some(on) = hyperlinks {
        conv = conv.hyperlinks(on);
    }
    let out = conv.convert().unwrap_or_else(|e| panic!("converts: {e:?}"));
    let (streams, _) = open_published(&dest).unwrap().streams().unwrap();
    let stream = streams
        .iter()
        .find(|s| s.capability == EntityLinkStream::CAPABILITY)
        .map(|s| EntityLinkStream::decode(&s.payload).expect("a stream 28 that decodes"));
    (out, stream)
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1787_a_default_conversion_writes_the_entity_link_records() {
    let (out, stream) = convert(
        drawing(""),
        vec![
            plain(10.0, 10.0, 60.0, 10.0),
            linked(
                100.0,
                100.0,
                150.0,
                100.0,
                "https://example.com/spec",
                "The spec",
            ),
            linked(200.0, 50.0, 200.0, 120.0, "mailto:plans@example.com", ""),
        ],
        "default-on",
        None,
    );
    let stream = stream.expect("stream 28 is written with no hyperlinks call");
    assert_eq!(stream.links.len(), 2, "{stream:?}");
    assert_eq!(stream.links[0].uri, "https://example.com/spec");
    assert_eq!(stream.links[1].uri, "mailto:plans@example.com");
    assert_eq!(
        out.links.len(),
        2,
        "the conversion reports the links it kept"
    );
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1787_hyperlinks_false_is_the_way_out() {
    let (out, stream) = convert(
        drawing(""),
        vec![linked(
            100.0,
            100.0,
            150.0,
            100.0,
            "https://example.com/spec",
            "",
        )],
        "opt-out",
        Some(false),
    );
    assert!(stream.is_none(), "no stream 28 when it is switched off");
    assert!(out.links.is_empty());
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1787_a_default_conversion_refuses_a_bad_scheme_and_says_so() {
    let (out, stream) = convert(
        drawing(""),
        vec![
            plain(10.0, 10.0, 60.0, 10.0),
            linked(100.0, 100.0, 150.0, 100.0, "javascript:alert(1)", ""),
        ],
        "default-refused",
        None,
    );
    assert!(stream.is_none(), "nothing safe to write: {stream:?}");
    let notes = out
        .report
        .sheet
        .as_ref()
        .map(|s| s.notes.clone())
        .unwrap_or_default();
    assert!(
        notes.iter().any(|n| n == "hyperlink-refused javascript"),
        "the refusal is a sheet note by default now: {notes:?}"
    );
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1787_a_default_conversion_of_a_sheet_with_no_links_is_unchanged() {
    let (_, with_default) = convert(
        drawing(""),
        vec![plain(0.0, 0.0, 10.0, 10.0)],
        "none-a",
        None,
    );
    assert!(with_default.is_none());
}

#[test]
#[cfg_attr(miri, ignore)] // reads files, which Miri isolation blocks
fn issue_1787_the_changelog_and_the_builder_docs_name_the_default_and_the_opt_out() {
    let changelog =
        std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/CHANGELOG.md")).unwrap();
    // The notes since 0.6.1: the 0.7.0 section, and Unreleased above it once there is one.
    let unreleased = changelog.split("## [0.6.1]").next().unwrap();
    assert!(
        unreleased.contains("#1787") && unreleased.contains("hyperlinks(false)"),
        "the notes since 0.6.1 say what changed and the opt-out"
    );
    let builder =
        std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/src/pvec_convert.rs"))
            .unwrap();
    assert!(
        builder.contains("On by default; `hyperlinks(false)` switches it off"),
        "the builder's doc says it is on by default"
    );
}
