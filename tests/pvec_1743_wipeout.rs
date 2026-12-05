//! Issue #1743: a WIPEOUT covers what is drawn before it, in the drawing's draw order, in the paper
//! colour and never through the plot style table, and its frame is a stroke. Everything is built in
//! memory. Needs `--features pvec-convert`.

#![cfg(feature = "pvec-convert")]

use std::fs;
use std::path::PathBuf;

use acadrust::entities::{Line, MText, Wipeout};
use acadrust::objects::ObjectType;
use acadrust::plot_style::PlotStyleTable;
use acadrust::types::{Color, Vector3};
use acadrust::{CadDocument, DwgWriter, EntityType};
use libviprs::cad::CadSource;
use libviprs::pvec::components::StreamSelection;
use libviprs::pvec::dwg_acadrust::AcadrustProvider;
use libviprs::pvec::publish::open_published;
use libviprs::pvec::{SourceUnit, ViewProfile};
use libviprs::pvec_convert::{PdfPlot, PvecConversion};
use lopdf::Document;
use pvec_facade::components::{Fill, HatchStream, ItemKind, PaintOrderStream};

const SHEET: &str = "A3";

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("libviprs-1743-{tag}-{}", std::process::id()));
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

fn line(y: f64) -> EntityType {
    EntityType::Line(Line::from_coords(10.0, y, 0.0, 60.0, y, 0.0))
}

/// A wipeout over the box (0, 100) to (100, 200).
fn wipeout() -> Wipeout {
    Wipeout::rectangular(Vector3::new(0.0, 100.0, 0.0), 100.0, 100.0)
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

/// What the page draws, in order: `L0`, `L1`... for a straight stroke by height (lowest first),
/// `R` for a stroked ring (a frame) and `F:rrggbb` for a fill with its colour.
fn drawn(pdf: &[u8]) -> Vec<String> {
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
    let mut events: Vec<(String, f64)> = Vec::new();
    let (mut points, mut y, mut fill) = (0, 0.0, String::new());
    for o in &ops {
        match o.operator.as_str() {
            "rg" => {
                fill = o
                    .operands
                    .iter()
                    .map(|c| format!("{:02x}", (real(c) * 255.0).round() as u8))
                    .collect()
            }
            "m" => (points, y) = (1, real(&o.operands[1])),
            "l" => points += 1,
            "S" => {
                events.push((if points == 2 { "L" } else { "R" }.into(), y));
                points = 0;
            }
            "f*" => events.push((format!("F:{fill}"), 0.0)),
            "ET" => events.push(("T".into(), 0.0)),
            _ => {}
        }
    }
    let mut heights: Vec<f64> = events.iter().filter(|e| e.0 == "L").map(|e| e.1).collect();
    heights.sort_by(f64::total_cmp);
    heights.dedup();
    events
        .into_iter()
        .map(|(kind, y)| match kind.as_str() {
            "L" => format!("L{}", heights.iter().position(|h| *h == y).unwrap()),
            _ => kind,
        })
        .collect()
}

fn without_frame(events: Vec<String>) -> Vec<String> {
    events.into_iter().filter(|e| e != "R").collect()
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1743_a_wipeout_hides_what_is_under_it() {
    let mut doc = new_sheet();
    doc.add_entity_to_layout(line(150.0), SHEET).unwrap();
    doc.add_entity_to_layout(EntityType::Wipeout(wipeout()), SHEET)
        .unwrap();
    doc.add_entity_to_layout(line(250.0), SHEET).unwrap();
    assert_eq!(
        without_frame(drawn(&plot(&doc, "under", None))),
        ["L0", "F:ffffff", "L1"],
        "the line first, then the paper-coloured fill, then the later line"
    );
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1743_a_wipeout_does_not_hide_what_is_after_it() {
    let mut doc = new_sheet();
    doc.add_entity_to_layout(EntityType::Wipeout(wipeout()), SHEET)
        .unwrap();
    doc.add_entity_to_layout(line(150.0), SHEET).unwrap();
    assert_eq!(
        without_frame(drawn(&plot(&doc, "after", None))),
        ["F:ffffff", "L0"]
    );
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1743_a_wipeout_is_never_mapped_through_the_plot_style_table() {
    // Its colour is ACI 7 by layer and the table plots ACI 7 black, as a table that maps white to
    // black does; the paper does not turn black with it.
    let mut doc = new_sheet();
    doc.add_entity_to_layout(line(150.0), SHEET).unwrap();
    let mut w = wipeout();
    w.common.color = Color::Index(1);
    doc.add_entity_to_layout(EntityType::Wipeout(w), SHEET)
        .unwrap();
    let mut table = PlotStyleTable::identity("white-to-black.ctb");
    for aci in [1, 7] {
        table.aci_entries[aci].color = Some([0, 0, 0]);
    }
    assert_eq!(
        without_frame(drawn(&plot(&doc, "ctb", Some(table)))),
        ["L0", "F:ffffff"]
    );
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1743_the_frame_is_an_ordinary_stroke_after_the_fill() {
    // WIPEOUTFRAME is 1 in a new drawing: the frame is shown and plotted.
    let mut doc = new_sheet();
    doc.add_entity_to_layout(EntityType::Wipeout(wipeout()), SHEET)
        .unwrap();
    assert_eq!(drawn(&plot(&doc, "frame", None)), ["F:ffffff", "R"]);
}

/// The lowest and highest y, in millimetres, of the path the first fill paints.
fn fill_y_range(pdf: &[u8]) -> (f64, f64) {
    let doc = Document::load_mem(pdf).unwrap();
    let ops = doc
        .get_and_decode_page_content(doc.get_pages()[&1])
        .unwrap()
        .operations;
    let mut ys: Vec<f64> = Vec::new();
    for o in &ops {
        match o.operator.as_str() {
            "m" => ys = vec![o.operands[1].as_float().map(f64::from).unwrap()],
            "l" => ys.push(o.operands[1].as_float().map(f64::from).unwrap()),
            "f*" => {
                let mm = |v: f64| v * 25.4 / 72.0;
                return (
                    mm(ys.iter().copied().fold(f64::MAX, f64::min)),
                    mm(ys.iter().copied().fold(f64::MIN, f64::max)),
                );
            }
            _ => {}
        }
    }
    panic!("no fill on the page");
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1743_a_polygon_clip_is_read_top_left_origin_y_down_as_an_image_clip_is() {
    // Three corners: top left, top right, and the middle of the left edge. The wipeout is the box
    // (0, 100) to (100, 200), so a triangle in its upper half stays above y = 150.
    let mut doc = new_sheet();
    let mut w = wipeout();
    w.clip_type = acadrust::entities::WipeoutClipType::Polygonal;
    w.clip_boundary_vertices = vec![
        acadrust::types::Vector2::new(-0.5, -0.5),
        acadrust::types::Vector2::new(0.5, -0.5),
        acadrust::types::Vector2::new(-0.5, 0.0),
    ];
    doc.add_entity_to_layout(EntityType::Wipeout(w), SHEET)
        .unwrap();
    let (low, high) = fill_y_range(&plot(&doc, "polygon", None));
    assert!(
        (low - 150.0).abs() < 0.01 && (high - 200.0).abs() < 0.01,
        "{low} {high}"
    );
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1743_a_pvec_sheet_has_a_white_fill_in_the_paint_order() {
    let mut doc = new_sheet();
    doc.add_entity_to_layout(line(150.0), SHEET).unwrap();
    doc.add_entity_to_layout(EntityType::Wipeout(wipeout()), SHEET)
        .unwrap();
    doc.add_entity_to_layout(line(250.0), SHEET).unwrap();
    let bytes = DwgWriter::write_to_vec(&doc).unwrap();
    let dest = scratch("pvec").join("sheet.pvec");
    PvecConversion::new(CadSource::Bytes(&bytes), &dest)
        .unit(SourceUnit::Millimeters)
        .view_profile(ViewProfile::print_profile(SHEET))
        .components(StreamSelection::ALL)
        .fills(true)
        .convert()
        .unwrap();
    let (streams, _) = open_published(&dest).unwrap().streams().unwrap();
    let hatch = streams
        .iter()
        .find(|s| s.capability == HatchStream::CAPABILITY)
        .expect("a hatch stream holds the wipeout");
    let hatch = HatchStream::decode(&hatch.payload).unwrap();
    assert_eq!(hatch.records.len(), 1);
    assert!(
        matches!(hatch.records[0].fill, Fill::Solid { rgba: 0xFFFF_FFFF }),
        "{:?}",
        hatch.records[0].fill
    );
    let order = streams
        .iter()
        .find(|s| s.capability == PaintOrderStream::CAPABILITY)
        .expect("stream 23");
    let kinds: Vec<_> = PaintOrderStream::decode(&order.payload)
        .unwrap()
        .items()
        .map(|(k, _)| k)
        .collect();
    use ItemKind::{Fill as F, Stroke};
    assert_eq!(kinds[..3], [Stroke, F, Stroke]);
}

fn masked_text(flags: i32, colour: Color) -> CadDocument {
    let mut doc = new_sheet();
    doc.add_entity_to_layout(line(10.0), SHEET).unwrap();
    let mut m = MText::with_value("HELLO", Vector3::new(20.0, 100.0, 0.0)).with_height(5.0);
    m.background_fill_flags = flags;
    m.background_color = colour;
    doc.add_entity_to_layout(EntityType::MText(Box::new(m)), SHEET)
        .unwrap();
    doc.add_entity_to_layout(line(250.0), SHEET).unwrap();
    doc
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1743_an_mtext_background_blanks_a_paper_coloured_box_before_its_text() {
    let doc = masked_text(2, Color::ByLayer);
    assert_eq!(
        drawn(&plot(&doc, "mask-paper", None)),
        ["L0", "F:ffffff", "T", "L1"]
    );
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1743_an_mtext_colour_mask_is_its_colour_when_a_table_plots_in_colour() {
    let doc = masked_text(1, Color::Index(1));
    let table = PlotStyleTable::identity("colour.ctb");
    assert_eq!(
        drawn(&plot(&doc, "mask-colour", Some(table))),
        ["L0", "F:ff0000", "T", "L1"]
    );
    // And white in a monochrome plot, where a black box would hide its own text.
    let doc = masked_text(1, Color::Index(1));
    assert_eq!(
        drawn(&plot(&doc, "mask-mono", None)),
        ["L0", "F:ffffff", "T", "L1"]
    );
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1743_an_mtext_with_no_background_draws_no_box() {
    let doc = masked_text(0, Color::ByLayer);
    assert_eq!(drawn(&plot(&doc, "mask-none", None)), ["L0", "T", "L1"]);
}
