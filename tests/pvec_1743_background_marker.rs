//! Issue #1743, the PVEC half: the solid hatch record a WIPEOUT writes is marked as "the background" in
//! a `background_fill` stream (capability 27), so a viewer can paint it in its own background. The
//! record keeps its white colour, so a reader that skips 27 draws what it draws today. An MTEXT mask in
//! the paper colour is marked the same way; a mask in a colour a plot style table asks for is not, and
//! neither is any other fill. The old `wipeout-as-paper-colour` note goes, because 27 now says it.
//! Everything is built in memory. Needs `--features pvec-convert`.

#![cfg(feature = "pvec-convert")]

use std::fs;
use std::path::PathBuf;

use acadrust::entities::{MText, Wipeout};
use acadrust::objects::ObjectType;
use acadrust::plot_style::PlotStyleTable;
use acadrust::types::{Color, Vector3};
use acadrust::{CadDocument, DwgWriter, EntityType};
use libviprs::cad::CadSource;
use libviprs::pvec::components::StreamSelection;
use libviprs::pvec::dwg_acadrust::AcadrustProvider;
use libviprs::pvec::publish::open_published;
use libviprs::pvec::{SourceUnit, ViewProfile};
use libviprs::pvec_convert::{PdfPlot, PvecConversion, PvecConversionOutput};
use pvec_components::BackgroundFillStream;
use pvec_facade::components::{Fill, HatchStream};

const SHEET: &str = "A3";

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("libviprs-1743m-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

fn new_sheet() -> CadDocument {
    let mut doc = CadDocument::new();
    doc.add_layout(SHEET).unwrap();
    let Some(ObjectType::Layout(l)) = doc
        .objects
        .values_mut()
        .find(|o| matches!(o, ObjectType::Layout(l) if l.name == SHEET))
    else {
        panic!("the layout object");
    };
    l.paper_size = "ISO_A3_(420.00_x_297.00_MM)".into();
    l.paper_width = 420.0;
    l.paper_height = 297.0;
    l.plot_paper_units = 1;
    l.plot_type = 5;
    l.plot_scale_numerator = 1.0;
    l.plot_scale_denominator = 1.0;
    l.plot_flags.print_lineweights = true;
    doc
}

fn wipeout() -> EntityType {
    EntityType::Wipeout(Wipeout::rectangular(
        Vector3::new(0.0, 100.0, 0.0),
        100.0,
        100.0,
    ))
}

fn masked(y: f64, flags: i32, colour: Color) -> EntityType {
    let mut m = MText::with_value("HELLO", Vector3::new(20.0, y, 0.0)).with_height(5.0);
    m.background_fill_flags = flags;
    m.background_color = colour;
    EntityType::MText(Box::new(m))
}

/// Converts the sheet to a PVEC, and returns the hatch records and the marker, when there is one.
fn convert(
    entities: Vec<EntityType>,
    table: Option<PlotStyleTable>,
    tag: &str,
) -> (
    PvecConversionOutput,
    Option<HatchStream>,
    Option<BackgroundFillStream>,
) {
    let mut doc = new_sheet();
    for e in entities {
        doc.add_entity_to_layout(e, SHEET).unwrap();
    }
    let bytes = DwgWriter::write_to_vec(&doc).unwrap();
    let dest = scratch(tag).join("sheet.pvec");
    let mut conv = PvecConversion::new(CadSource::Bytes(&bytes), &dest)
        .unit(SourceUnit::Millimeters)
        .view_profile(ViewProfile::print_profile(SHEET))
        .components(StreamSelection::ALL)
        .texts(true)
        .fills(true);
    if let Some(t) = table {
        conv = conv.plot_style_table(t);
    }
    let out = conv.convert().unwrap();
    let (streams, _) = open_published(&dest).unwrap().streams().unwrap();
    let hatch = streams
        .iter()
        .find(|s| s.capability == HatchStream::CAPABILITY)
        .map(|s| HatchStream::decode(&s.payload).unwrap());
    let marker = streams
        .iter()
        .find(|s| s.capability == BackgroundFillStream::CAPABILITY)
        .map(|s| BackgroundFillStream::decode(&s.payload).expect("a stream 27 that decodes"));
    (out, hatch, marker)
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1743_a_wipeouts_hatch_record_is_marked_as_the_background() {
    let (_, hatch, marker) = convert(vec![wipeout()], None, "wipeout");
    let hatch = hatch.expect("a hatch stream");
    assert_eq!(hatch.records.len(), 1);
    assert!(matches!(
        hatch.records[0].fill,
        Fill::Solid { rgba: 0xFFFF_FFFF }
    ));
    assert_eq!(marker.expect("stream 27").hatches, vec![0]);
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1743_the_marker_names_hatch_records_by_place_and_ascends() {
    let (_, hatch, marker) = convert(
        vec![
            masked(20.0, 2, Color::ByLayer),
            wipeout(),
            masked(200.0, 2, Color::ByLayer),
        ],
        None,
        "ascending",
    );
    assert_eq!(hatch.expect("a hatch stream").records.len(), 3);
    let marked = marker.expect("stream 27").hatches;
    assert!(marked.windows(2).all(|w| w[0] < w[1]), "{marked:?}");
    assert_eq!(marked, vec![0, 1, 2]);
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1743_a_colour_mask_a_table_asks_for_is_not_the_background() {
    let (_, hatch, marker) = convert(
        vec![
            wipeout(),
            masked(20.0, 1, Color::Index(1)),
            masked(200.0, 2, Color::ByLayer),
        ],
        Some(PlotStyleTable::identity("colour.ctb")),
        "colour-mask",
    );
    assert_eq!(hatch.expect("a hatch stream").records.len(), 3);
    assert_eq!(marker.expect("stream 27").hatches, vec![0, 2]);
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1743_an_mtext_without_a_background_writes_no_marker() {
    let (_, _hatch, marker) = convert(
        vec![masked(20.0, 0, Color::ByLayer), wipeout_none()],
        None,
        "none",
    );
    assert!(marker.is_none(), "{marker:?}");
}

fn wipeout_none() -> EntityType {
    EntityType::Line(acadrust::entities::Line::from_coords(
        10.0, 10.0, 0.0, 60.0, 10.0, 0.0,
    ))
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1743_the_paper_colour_note_goes_now_that_the_marker_says_it() {
    let (out, _, _) = convert(vec![wipeout()], None, "note");
    let notes = out
        .report
        .sheet
        .as_ref()
        .map(|s| s.notes.clone())
        .unwrap_or_default();
    assert!(
        !notes.iter().any(|n| n == "wipeout-as-paper-colour"),
        "{notes:?}"
    );
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1743_the_pdf_plot_still_fills_the_wipeout_white() {
    let mut doc = new_sheet();
    doc.add_entity_to_layout(wipeout(), SHEET).unwrap();
    let bytes = DwgWriter::write_to_vec(&doc).unwrap();
    let dest = scratch("pdf").join("out.pdf");
    PdfPlot::new(CadSource::Bytes(&bytes), &dest)
        .unit(SourceUnit::Millimeters)
        .view_profile(ViewProfile::print_profile(SHEET))
        .layouts([SHEET])
        .fills(true)
        .convert_with::<AcadrustProvider>()
        .unwrap();
    let pdf = lopdf::Document::load(&dest).unwrap();
    let ops = pdf
        .get_and_decode_page_content(pdf.get_pages()[&1])
        .unwrap()
        .operations;
    assert!(ops.iter().any(|o| o.operator == "f*"), "a fill is painted");
}
