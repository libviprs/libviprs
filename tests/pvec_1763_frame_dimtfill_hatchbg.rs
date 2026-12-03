//! Issue #1763 (follow-up to #1743): the wipeout frame follows WIPEOUTFRAME, a dimension's text fill
//! (DIMTFILL, DIMTFILLCLR) blanks a box behind its text, and a hatch's HATCHBACKGROUNDCOLOR is a solid
//! fill under its pattern. Everything is built in memory. Needs `--features pvec-convert`.

#![cfg(feature = "pvec-convert")]

use std::fs;
use std::path::PathBuf;

use acadrust::entities::{
    BoundaryEdge, BoundaryPath, Dimension, DimensionLinear, Hatch, HatchPattern, HatchPatternLine,
    PolylineEdge, Wipeout,
};
use acadrust::objects::{ObjectType, WipeoutVariables};
use acadrust::plot_style::PlotStyleTable;
use acadrust::types::{Vector2, Vector3};
use acadrust::xdata::{ExtendedDataRecord, XDataValue};
use acadrust::{CadDocument, DwgWriter, EntityType};
use libviprs::cad::CadSource;
use libviprs::pvec::SourceUnit;
use libviprs::pvec::ViewProfile;
use libviprs::pvec::dwg_acadrust::AcadrustProvider;
use libviprs::pvec_convert::PdfPlot;
use lopdf::Document;

const SHEET: &str = "A3";

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("libviprs-1763-{tag}-{}", std::process::id()));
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

fn wipeout() -> Wipeout {
    Wipeout::rectangular(Vector3::new(0.0, 100.0, 0.0), 100.0, 100.0)
}

fn set_frame(doc: &mut CadDocument, mode: i16) {
    for o in doc.objects.values_mut() {
        if let ObjectType::WipeoutVariables(v) = o {
            v.display_frame = mode;
            return;
        }
    }
    let h = doc.allocate_handle();
    let mut v = WipeoutVariables::new();
    v.handle = h;
    v.display_frame = mode;
    doc.objects.insert(h, ObjectType::WipeoutVariables(v));
}

fn framed(mode: i16) -> Vec<String> {
    let mut doc = new_sheet();
    set_frame(&mut doc, mode);
    doc.add_entity_to_layout(EntityType::Wipeout(wipeout()), SHEET)
        .unwrap();
    drawn(&plot(&doc, &format!("frame{mode}"), None))
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1763_wipeoutframe_1_draws_the_frame() {
    assert_eq!(framed(1), ["F:ffffff", "R"]);
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1763_wipeoutframe_0_draws_no_frame() {
    assert_eq!(framed(0), ["F:ffffff"]);
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1763_wipeoutframe_2_is_not_plotted() {
    assert_eq!(framed(2), ["F:ffffff"]);
}

fn dimension(fill: i16, colour: i16) -> CadDocument {
    let mut doc = new_sheet();
    let s = doc.dim_styles.get_mut("Standard").expect("Standard");
    s.dimlunit = 2;
    s.dimtxt = 5.0;
    s.dimtfill = fill;
    s.dimtfillclr = colour;
    let mut d = DimensionLinear::horizontal(
        Vector3::new(20.0, 100.0, 0.0),
        Vector3::new(120.0, 100.0, 0.0),
    );
    d.base.actual_measurement = 100.0;
    d.base.text_middle_point = Vector3::new(70.0, 110.0, 0.0);
    doc.add_entity_to_layout(EntityType::Dimension(Box::new(Dimension::Linear(d))), SHEET)
        .unwrap();
    doc
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1763_dimtfill_1_blanks_a_paper_box_before_the_text() {
    assert_eq!(
        drawn(&plot(&dimension(1, 0), "tfill1", None)),
        ["F:ffffff", "T"]
    );
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1763_dimtfill_2_blanks_in_dimtfillclr() {
    let table = PlotStyleTable::identity("colour.ctb");
    assert_eq!(
        drawn(&plot(&dimension(2, 1), "tfill2", Some(table))),
        ["F:ff0000", "T"]
    );
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1763_dimtfill_0_draws_no_box() {
    assert_eq!(drawn(&plot(&dimension(0, 0), "tfill0", None)), ["T"]);
}

fn pattern_hatch(background: Option<u32>) -> CadDocument {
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
    if let Some(rgb) = background {
        // A DWG keeps XDATA against a registered application.
        doc.app_ids
            .add_or_replace(acadrust::tables::AppId::new("HATCHBACKGROUNDCOLOR"));
        let mut r = ExtendedDataRecord::new("HATCHBACKGROUNDCOLOR");
        r.add_value(XDataValue::Integer32((0xC200_0000u32 | rgb) as i32));
        h.common.extended_data.add_record(r);
    }
    doc.add_entity_to_layout(EntityType::Hatch(Box::new(h)), SHEET)
        .unwrap();
    doc
}

fn fills(events: &[String]) -> Vec<&String> {
    events.iter().filter(|e| e.starts_with('F')).collect()
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1763_a_pattern_hatch_without_a_background_has_no_fill() {
    let e = drawn(&plot(&pattern_hatch(None), "hb-none", None));
    assert!(fills(&e).is_empty(), "{e:?}");
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1763_a_hatch_background_colour_is_a_fill_under_the_pattern() {
    let table = PlotStyleTable::identity("colour.ctb");
    let e = drawn(&plot(
        &pattern_hatch(Some(0xFF8000)),
        "hb-colour",
        Some(table),
    ));
    assert_eq!(e.first().map(String::as_str), Some("F:ff8000"), "{e:?}");
    assert_eq!(fills(&e).len(), 1, "{e:?}");
    assert!(
        e.iter().any(|x| x.starts_with('L')),
        "the pattern still draws: {e:?}"
    );
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1763_a_hatch_background_is_white_in_a_monochrome_plot() {
    let e = drawn(&plot(&pattern_hatch(Some(0xFF8000)), "hb-mono", None));
    assert_eq!(e.first().map(String::as_str), Some("F:ffffff"), "{e:?}");
}
