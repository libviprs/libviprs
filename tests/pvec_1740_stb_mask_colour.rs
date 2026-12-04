//! Issue #1740 (D2.3, the masks of #1743 and #1763): an STB plot is not a monochrome plot, so a
//! coloured MTEXT background mask and a pattern hatch's background colour keep their colours on it.
//! A plot with no plot style table is monochrome and still gets paper white. Everything is built in
//! memory. Needs `--features pvec-convert`.

#![cfg(feature = "pvec-convert")]

use std::fs;
use std::path::PathBuf;

use acadrust::entities::{
    BoundaryEdge, BoundaryPath, Hatch, HatchPattern, HatchPatternLine, MText, PolylineEdge,
};
use acadrust::objects::ObjectType;
use acadrust::plot_style::PlotStyleTable;
use acadrust::types::{Color, Vector2, Vector3};
use acadrust::xdata::{ExtendedDataRecord, XDataValue};
use acadrust::{CadDocument, DwgWriter, EntityType};
use libviprs::cad::CadSource;
use libviprs::pvec::components::StreamSelection;
use libviprs::pvec::dwg_acadrust::AcadrustProvider;
use libviprs::pvec::publish::open_published;
use libviprs::pvec::{SourceUnit, ViewProfile};
use libviprs::pvec_convert::{PdfPlot, PvecConversion};
use lopdf::Document;
use pvec_components::BackgroundFillStream;
use pvec_facade::components::{Fill, HatchStream};

const SHEET: &str = "A3";

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("libviprs-1740-stb-{tag}-{}", std::process::id()));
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

fn plot(doc: &CadDocument, tag: &str, table: Option<PlotStyleTable>) -> Vec<u8> {
    let bytes = DwgWriter::write_to_vec(doc).expect("write");
    let dest = scratch(tag).join("out.pdf");
    let mut plot = PdfPlot::new(CadSource::Bytes(&bytes), &dest)
        .unit(SourceUnit::Millimeters)
        .view_profile(ViewProfile::print_profile(SHEET))
        .layouts([SHEET])
        .texts(true)
        .fills(true);
    if let Some(t) = table {
        plot = plot.plot_style_table(t);
    }
    plot.convert_with::<AcadrustProvider>()
        .unwrap_or_else(|e| panic!("the sheet plots: {e:?}"));
    fs::read(&dest).unwrap()
}

fn stb() -> PlotStyleTable {
    let mut t = PlotStyleTable::identity("named.stb");
    t.is_stb = true;
    t
}

fn masked_text(flags: i32, colour: Color) -> CadDocument {
    let mut doc = new_sheet();
    let mut m = MText::with_value("HELLO", Vector3::new(20.0, 100.0, 0.0)).with_height(5.0);
    m.background_fill_flags = flags;
    m.background_color = colour;
    doc.add_entity_to_layout(EntityType::MText(Box::new(m)), SHEET)
        .unwrap();
    doc
}

/// A pattern hatch with an orange background colour.
fn pattern_hatch() -> CadDocument {
    let mut doc = new_sheet();
    let mut p = HatchPattern::new("CUSTOM");
    p.add_line(HatchPatternLine {
        angle: 0.0,
        base_point: Vector2::new(0.0, 0.0),
        offset: Vector2::new(0.0, 25.0),
        dash_lengths: vec![],
    });
    let mut h = Hatch::with_pattern(p);
    let mut path = BoundaryPath::external();
    path.add_edge(BoundaryEdge::Polyline(PolylineEdge::new(
        vec![
            Vector2::new(0.0, 100.0),
            Vector2::new(100.0, 100.0),
            Vector2::new(100.0, 200.0),
            Vector2::new(0.0, 200.0),
        ],
        true,
    )));
    h.add_path(path);
    // A DWG keeps XDATA against a registered application.
    doc.app_ids
        .add_or_replace(acadrust::tables::AppId::new("HATCHBACKGROUNDCOLOR"));
    let mut r = ExtendedDataRecord::new("HATCHBACKGROUNDCOLOR");
    r.add_value(XDataValue::Integer32(0xC2FF_8000u32 as i32));
    h.common.extended_data.add_record(r);
    doc.add_entity_to_layout(EntityType::Hatch(Box::new(h)), SHEET)
        .unwrap();
    doc
}

/// The colours the page fills with, in paint order.
fn fills(pdf: &[u8]) -> Vec<String> {
    let doc = Document::load_mem(pdf).unwrap();
    let ops = doc
        .get_and_decode_page_content(doc.get_pages()[&1])
        .unwrap()
        .operations;
    let real = |o: &lopdf::Object| {
        o.as_float()
            .map(f64::from)
            .unwrap_or_else(|_| o.as_i64().unwrap() as f64)
    };
    let (mut now, mut out) = (String::new(), Vec::new());
    for o in &ops {
        match o.operator.as_str() {
            "rg" => {
                now = o
                    .operands
                    .iter()
                    .map(|c| format!("{:02x}", (real(c) * 255.0).round() as u8))
                    .collect()
            }
            "f*" => out.push(now.clone()),
            _ => {}
        }
    }
    out
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1740_an_stb_plot_keeps_a_coloured_mtext_mask() {
    let doc = masked_text(1, Color::Index(1));
    assert_eq!(fills(&plot(&doc, "mask", Some(stb()))), ["ff0000"]);
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1740_an_stb_plot_keeps_a_hatch_background_colour() {
    assert_eq!(
        fills(&plot(&pattern_hatch(), "hatch", Some(stb()))),
        ["ff8000"]
    );
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1740_an_stb_plot_keeps_a_paper_mask_paper() {
    let doc = masked_text(2, Color::ByLayer);
    assert_eq!(fills(&plot(&doc, "paper", Some(stb()))), ["ffffff"]);
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1740_a_monochrome_plot_still_whitens_a_coloured_mtext_mask() {
    let doc = masked_text(1, Color::Index(1));
    assert_eq!(fills(&plot(&doc, "mono-mask", None)), ["ffffff"]);
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1740_a_monochrome_plot_still_whitens_a_hatch_background() {
    assert_eq!(
        fills(&plot(&pattern_hatch(), "mono-hatch", None)),
        ["ffffff"]
    );
}

/// A PVEC with no table keeps its strokes' colours, so it is not monochrome either.
#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1740_a_pvec_with_no_table_keeps_mask_and_hatch_background_colours() {
    let mut doc = pattern_hatch();
    let mut m = MText::with_value("HELLO", Vector3::new(20.0, 20.0, 0.0)).with_height(5.0);
    m.background_fill_flags = 1;
    m.background_color = Color::Index(1);
    doc.add_entity_to_layout(EntityType::MText(Box::new(m)), SHEET)
        .unwrap();
    let bytes = DwgWriter::write_to_vec(&doc).unwrap();
    let dest = scratch("pvec").join("sheet.pvec");
    PvecConversion::new(CadSource::Bytes(&bytes), &dest)
        .unit(SourceUnit::Millimeters)
        .view_profile(ViewProfile::print_profile(SHEET))
        .components(StreamSelection::ALL)
        .texts(true)
        .fills(true)
        .convert()
        .unwrap();
    let (streams, _) = open_published(&dest).unwrap().streams().unwrap();
    let hatch = streams
        .iter()
        .find(|s| s.capability == HatchStream::CAPABILITY)
        .expect("a hatch stream");
    let solid: Vec<u32> = HatchStream::decode(&hatch.payload)
        .unwrap()
        .records
        .iter()
        .filter_map(|r| match r.fill {
            Fill::Solid { rgba } => Some(rgba),
            _ => None,
        })
        .collect();
    assert_eq!(solid, [0xFF80_00FF, 0xFF00_00FF]);
    // Neither is in the paper colour, so the marker names no record.
    let marked = streams
        .iter()
        .find(|s| s.capability == BackgroundFillStream::CAPABILITY)
        .map(|s| BackgroundFillStream::decode(&s.payload).unwrap().hatches);
    let paper = marked.unwrap_or_default();
    assert!(paper.is_empty(), "{paper:?}");
}
