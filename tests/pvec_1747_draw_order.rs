//! Issue #1747: a plot paints in the drawing's draw order. A later solid fill covers an earlier line, the
//! block's ACAD_SORTENTS table moves an entity, an INSERT is drawn where it sits in its block, what a
//! viewport shows is drawn where the viewport is, and a text is drawn with the entity it hangs on. The
//! DWG sheet also writes the paint order stream (capability 23). Everything is built in memory.
//! Needs `--features pvec-convert`.

#![cfg(feature = "pvec-convert")]

use std::fs;
use std::path::PathBuf;

use acadrust::entities::{
    BoundaryEdge, BoundaryPath, Hatch, Insert, Line, PolylineEdge, Text, Viewport,
};
use acadrust::objects::{ObjectType, SortEntitiesTable};
use acadrust::tables::BlockRecord;
use acadrust::types::{Handle, Vector2, Vector3};
use acadrust::{CadDocument, DwgWriter, EntityType};
use libviprs::cad::CadSource;
use libviprs::pvec::dwg_acadrust::AcadrustProvider;
use libviprs::pvec::publish::open_published;
use libviprs::pvec::{SourceUnit, ViewProfile};
use libviprs::pvec_convert::{PdfPlot, PvecConversion};
use lopdf::Document;
use pvec_facade::components::{ItemKind, PaintOrderStream};

const SHEET: &str = "A3";

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("libviprs-1747-{tag}-{}", std::process::id()));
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

/// A solid fill over the box from (0, 0) to (100, 100).
fn cover() -> EntityType {
    let mut hatch = Hatch::solid();
    let mut path = BoundaryPath::external();
    path.add_edge(BoundaryEdge::Polyline(PolylineEdge::new(
        vec![
            Vector2::new(0.0, 0.0),
            Vector2::new(100.0, 0.0),
            Vector2::new(100.0, 100.0),
            Vector2::new(0.0, 100.0),
        ],
        true,
    )));
    hatch.add_path(path);
    EntityType::Hatch(Box::new(hatch))
}

fn sheet_block(doc: &CadDocument) -> Handle {
    doc.objects
        .values()
        .find_map(|o| match o {
            ObjectType::Layout(l) if l.name == SHEET => Some(l.block_record),
            _ => None,
        })
        .expect("the layout's block record")
}

fn plot(
    doc: &CadDocument,
    tag: &str,
    configure: impl FnOnce(PdfPlot<'_>) -> PdfPlot<'_>,
) -> Vec<u8> {
    let bytes = DwgWriter::write_to_vec(doc).expect("write");
    let dest = scratch(tag).join("out.pdf");
    configure(
        PdfPlot::new(CadSource::Bytes(&bytes), &dest)
            .unit(SourceUnit::Millimeters)
            .view_profile(ViewProfile::print_profile(SHEET))
            .layouts([SHEET])
            .texts(true)
            .fills(true),
    )
    .convert_with::<AcadrustProvider>()
    .unwrap_or_else(|e| panic!("the sheet plots: {e:?}"));
    fs::read(&dest).unwrap()
}

/// What the page draws, in the order it draws it: `L0`, `L1`... for the lines by height (lowest
/// first), `F` for a fill and `T` for a text.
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
    let (mut points, mut y) = (0, 0.0);
    for o in &ops {
        match o.operator.as_str() {
            "m" => (points, y) = (1, real(&o.operands[1])),
            "l" => points += 1,
            "S" => {
                if points == 2 {
                    events.push(("L".into(), y));
                }
                points = 0;
            }
            "f*" => events.push(("F".into(), 0.0)),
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

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1747_a_later_hatch_covers_an_earlier_line() {
    let mut doc = new_sheet();
    doc.add_entity_to_layout(line(10.0), SHEET).unwrap();
    doc.add_entity_to_layout(cover(), SHEET).unwrap();
    doc.add_entity_to_layout(line(250.0), SHEET).unwrap();
    assert_eq!(drawn(&plot(&doc, "later", |p| p)), ["L0", "F", "L1"]);
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1747_sortents_moves_an_entity_within_its_block() {
    let mut doc = new_sheet();
    let first = doc.add_entity_to_layout(line(10.0), SHEET).unwrap();
    doc.add_entity_to_layout(cover(), SHEET).unwrap();
    doc.add_entity_to_layout(line(250.0), SHEET).unwrap();
    // The first line goes to the top of the block: its sort handle is past every other handle.
    let mut table = SortEntitiesTable::for_block(sheet_block(&doc));
    table.handle = doc.allocate_handle();
    table.add_entry(first, Handle::new(0xFF_FFFF));
    doc.objects
        .insert(table.handle, ObjectType::SortEntitiesTable(table));
    assert_eq!(drawn(&plot(&doc, "sortents", |p| p)), ["F", "L1", "L0"]);
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1747_an_insert_is_drawn_where_it_sits_in_its_block() {
    let mut doc = new_sheet();
    let mut record = BlockRecord::new("COVER");
    record.handle = doc.allocate_handle();
    let owner = record.handle;
    doc.block_records.add(record).unwrap();
    let mut inside = cover();
    inside.common_mut().owner_handle = owner;
    doc.add_entity(inside).unwrap();
    doc.add_entity_to_layout(line(10.0), SHEET).unwrap();
    doc.add_entity_to_layout(
        EntityType::Insert(Insert::new("COVER", Vector3::new(0.0, 0.0, 0.0))),
        SHEET,
    )
    .unwrap();
    doc.add_entity_to_layout(line(250.0), SHEET).unwrap();
    assert_eq!(drawn(&plot(&doc, "insert", |p| p)), ["L0", "F", "L1"]);
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1747_what_a_viewport_shows_is_drawn_where_the_viewport_is() {
    let mut doc = new_sheet();
    doc.add_entity(EntityType::Line(Line::from_coords(
        -20.0, 0.0, 0.0, 20.0, 0.0, 0.0,
    )))
    .unwrap();
    doc.add_entity_to_layout(line(10.0), SHEET).unwrap();
    let mut vp = Viewport::with_size(Vector3::new(200.0, 200.0, 0.0), 120.0, 80.0);
    vp.id = 2;
    doc.add_entity_to_layout(EntityType::Viewport(Box::new(vp)), SHEET)
        .unwrap();
    doc.add_entity_to_layout(line(280.0), SHEET).unwrap();
    assert_eq!(drawn(&plot(&doc, "viewport", |p| p)), ["L0", "L1", "L2"]);
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1747_a_text_is_drawn_with_the_entity_it_hangs_on() {
    let mut doc = new_sheet();
    doc.add_entity_to_layout(line(10.0), SHEET).unwrap();
    doc.add_entity_to_layout(
        EntityType::Text(Text::with_value("A", Vector3::new(20.0, 100.0, 0.0)).with_height(5.0)),
        SHEET,
    )
    .unwrap();
    doc.add_entity_to_layout(line(250.0), SHEET).unwrap();
    assert_eq!(drawn(&plot(&doc, "text", |p| p)), ["L0", "T", "L1"]);
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1747_a_dwg_sheet_writes_the_paint_order_stream() {
    let mut doc = new_sheet();
    doc.add_entity_to_layout(line(10.0), SHEET).unwrap();
    doc.add_entity_to_layout(cover(), SHEET).unwrap();
    doc.add_entity_to_layout(line(250.0), SHEET).unwrap();
    let bytes = DwgWriter::write_to_vec(&doc).unwrap();
    let dest = scratch("stream").join("sheet.pvec");
    PvecConversion::new(CadSource::Bytes(&bytes), &dest)
        .unit(SourceUnit::Millimeters)
        .view_profile(ViewProfile::print_profile(SHEET))
        .components(libviprs::pvec::components::StreamSelection::ALL)
        .fills(true)
        .convert()
        .unwrap();
    let (streams, _) = open_published(&dest).unwrap().streams().unwrap();
    let order = streams
        .iter()
        .find(|s| s.capability == PaintOrderStream::CAPABILITY)
        .expect("stream 23 is there");
    let order = PaintOrderStream::decode(&order.payload).unwrap();
    use ItemKind::{Fill, Stroke};
    let kinds: Vec<_> = order.items().map(|(k, _)| k).collect();
    // The line, the fill, the line. The fill's boundary is not a stroke of its own.
    assert_eq!(kinds, [Stroke, Fill, Stroke]);
}

/// FNV-1a over the bytes, for a golden that needs no hashing crate.
fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, b| {
        (h ^ u64::from(*b)).wrapping_mul(0x100_0000_01b3)
    })
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1747_an_artifact_without_the_stream_plots_as_before() {
    let mut doc = new_sheet();
    doc.add_entity_to_layout(line(10.0), SHEET).unwrap();
    doc.add_entity_to_layout(cover(), SHEET).unwrap();
    doc.add_entity_to_layout(line(250.0), SHEET).unwrap();
    doc.add_entity_to_layout(
        EntityType::Text(Text::with_value("A", Vector3::new(20.0, 100.0, 0.0)).with_height(5.0)),
        SHEET,
    )
    .unwrap();
    let pdf = plot(&doc, "before", |p| p.without_paint_order());
    // Fills, then strokes, then texts, as the plot did before the stream existed.
    assert_eq!(drawn(&pdf), ["F", "L0", "L1", "T"]);
    assert_eq!(fnv(&pdf), GOLDEN_BEFORE, "the bytes of the pre-1747 plot");
}

/// The FNV-1a of the PDF this drawing plotted to before #1747 (taken on main, arm64).
const GOLDEN_BEFORE: u64 = 17_879_093_110_509_204_625;
