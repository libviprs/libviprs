//! Issue #1750, the PVEC half: an entity's hyperlink (`PE_URL`) is written into a PVEC as an
//! `entity_link` record (capability 28), one per artifact entity, ascending. Only `http`, `https` and
//! `mailto` get there; a link the format would refuse (a space in the address) is left out and counted,
//! and a conversion that did not ask for hyperlinks writes no stream 28. Every drawing is written in
//! memory with acadrust. Needs `--features pvec-convert`.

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
    let d = std::env::temp_dir().join(format!("libviprs-1750-{tag}-{}", std::process::id()));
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
fn issue_1750_a_linked_line_is_an_entity_link_record() {
    let (out, stream) = convert(
        drawing(""),
        vec![
            plain(10.0, 10.0, 60.0, 10.0),
            linked(
                100.0,
                100.0,
                150.0,
                100.0,
                "https://example.com/spec?a=1",
                "The spec",
            ),
            linked(200.0, 50.0, 200.0, 120.0, "mailto:plans@example.com", ""),
        ],
        "basic",
        Some(true),
    );
    let stream = stream.expect("stream 28 is written when hyperlinks are on");
    assert_eq!(
        stream.links.len(),
        2,
        "one record a linked entity: {stream:?}"
    );
    assert_eq!(stream.links[0].uri, "https://example.com/spec?a=1");
    assert_eq!(stream.links[0].description, "The spec");
    assert_eq!(stream.links[1].uri, "mailto:plans@example.com");
    assert_eq!(stream.links[1].description, "");
    // The records sit on the artifact entities the conversion says the links were written as.
    let mut placed: Vec<u32> = out.links.iter().flat_map(|l| l.entities.clone()).collect();
    placed.sort_unstable();
    let on: Vec<u32> = stream.links.iter().map(|l| l.entity.index()).collect();
    assert_eq!(on, placed);
    assert!(
        !on.contains(&0),
        "the plain line is entity 0 and has no link: {on:?}"
    );
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1750_the_records_ascend_whatever_order_the_links_were_made_in() {
    let paper: Vec<EntityType> = (0..6)
        .map(|n| {
            let y = 20.0 * f64::from(n + 1);
            if n % 2 == 0 {
                linked(10.0, y, 90.0, y, &format!("https://example.com/{n}"), "")
            } else {
                plain(10.0, y, 90.0, y)
            }
        })
        .collect();
    let (_, stream) = convert(drawing(""), paper, "ascending", Some(true));
    let stream = stream.expect("stream 28");
    assert_eq!(stream.links.len(), 3);
    let ids: Vec<u32> = stream.links.iter().map(|l| l.entity.index()).collect();
    assert!(
        ids.windows(2).all(|w| w[0] < w[1]),
        "strictly ascending: {ids:?}"
    );
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1750_a_relative_link_is_joined_to_an_http_base_in_the_record() {
    let (_, stream) = convert(
        drawing("https://plans.example.com/set/"),
        vec![linked(10.0, 10.0, 90.0, 10.0, "sheet-3.pdf", "")],
        "base",
        Some(true),
    );
    assert_eq!(
        stream.expect("stream 28").links[0].uri,
        "https://plans.example.com/set/sheet-3.pdf"
    );
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1750_a_refused_scheme_writes_no_record_and_says_so() {
    let (out, stream) = convert(
        drawing(""),
        vec![
            linked(10.0, 10.0, 90.0, 10.0, "file:///C:/secret.txt", ""),
            linked(10.0, 20.0, 90.0, 20.0, "javascript:alert(1)", ""),
            linked(10.0, 30.0, 90.0, 30.0, "http://example.com/ok", ""),
        ],
        "refused",
        Some(true),
    );
    let stream = stream.expect("the kept link still makes a stream");
    assert_eq!(stream.links.len(), 1);
    assert_eq!(stream.links[0].uri, "http://example.com/ok");
    let notes = out
        .report
        .sheet
        .as_ref()
        .map(|s| s.notes.clone())
        .unwrap_or_default();
    assert!(
        notes.iter().any(|n| n == "hyperlink-refused file"),
        "{notes:?}"
    );
    assert!(
        notes.iter().any(|n| n == "hyperlink-refused javascript"),
        "{notes:?}"
    );
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1750_an_address_with_a_space_is_left_out_of_the_pvec_and_counted() {
    let (out, stream) = convert(
        drawing(""),
        vec![
            linked(10.0, 10.0, 90.0, 10.0, "http://example.com/a b", ""),
            linked(10.0, 20.0, 90.0, 20.0, "http://example.com/ok", ""),
        ],
        "space",
        Some(true),
    );
    let stream = stream.expect("stream 28 holds the link the format accepts");
    assert_eq!(stream.links.len(), 1);
    assert_eq!(stream.links[0].uri, "http://example.com/ok");
    let dropped = out
        .report
        .components
        .as_ref()
        .map(|c| c.dropped.get("entity_link.bad-uri").copied())
        .unwrap_or_default();
    assert_eq!(dropped, Some(1), "{:?}", out.report.components);
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1750_a_conversion_writes_stream_28_by_default_and_not_when_switched_off() {
    let paper = || vec![linked(10.0, 10.0, 90.0, 10.0, "https://example.com", "")];
    let (out, stream) = convert(drawing(""), paper(), "default", None);
    assert!(
        stream.is_some() && out.links.len() == 1,
        "on by default on the PVEC path since #1787"
    );
    let (_, stream) = convert(drawing(""), paper(), "off", Some(false));
    assert!(stream.is_none());
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1750_a_sheet_with_no_links_writes_no_stream_28_even_when_asked() {
    let (_, stream) = convert(
        drawing(""),
        vec![plain(10.0, 10.0, 90.0, 10.0)],
        "none",
        Some(true),
    );
    assert!(stream.is_none());
}
