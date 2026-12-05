//! Issue #1791: a complex linetype's shape elements are walked along an ELLIPSE and a SPLINE as they
//! are along lines, arcs and polylines (#1751). The box shape of `tests/pvec_1751_shapes.rs` is
//! two units a side. What the shapes drew is the segments the plot has with the fonts directory and
//! not without it, since the host curve is the same either way. Needs `--features pvec-convert`.

#![cfg(feature = "pvec-convert")]

use std::fs;
use std::path::{Path, PathBuf};

use acadrust::entities::{Arc, Ellipse, Spline};
use acadrust::objects::ObjectType;
use acadrust::tables::{
    LineType, LineTypeComplexContent, LineTypeComplexData, LineTypeElement, TextStyle,
};
use acadrust::types::{Handle, Vector3};
use acadrust::{CadDocument, DwgWriter, EntityType};
use libviprs::cad::CadSource;
use libviprs::pvec::dwg_acadrust::AcadrustProvider;
use libviprs::pvec::{SourceUnit, ViewProfile};
use libviprs::pvec_convert::PdfPlot;
use lopdf::Document;

const SHEET: &str = "Sheet A";
/// Points to a millimetre.
const PT: f64 = 72.0 / 25.4;

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("libviprs-1791-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

/// A compiled shapes 1.0 file with one shape, number 1 named BOX: a square two units on a side.
fn box_shx() -> Vec<u8> {
    let mut glyph = b"BOX\0".to_vec();
    glyph.extend_from_slice(&[0x20, 0x24, 0x28, 0x2C, 0]);
    let mut v = b"AutoCAD-86 shapes 1.0\r\n\x1a".to_vec();
    for n in [1u16, 1, 1] {
        v.extend_from_slice(&n.to_le_bytes());
    }
    v.extend_from_slice(&1u16.to_le_bytes());
    v.extend_from_slice(&(glyph.len() as u16).to_le_bytes());
    v.extend_from_slice(&glyph);
    v
}

/// A drawing on a 1:1 A3 sheet. `build` adds what the test is about.
fn drawing(build: impl FnOnce(&mut CadDocument)) -> Vec<u8> {
    let mut doc = CadDocument::new();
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
    build(&mut doc);
    DwgWriter::write_to_vec(&doc).expect("write")
}

/// The STYLE record that names `ltypeshp.shx` as a shape file.
fn shape_style(doc: &mut CadDocument) -> Handle {
    let mut s = TextStyle::new("LTSHAPES");
    s.is_shape_file = true;
    s.font_file = "ltypeshp.shx".into();
    s.handle = doc.allocate_handle();
    let h = s.handle;
    doc.text_styles.add(s).unwrap();
    h
}

fn on_sheet(doc: &mut CadDocument, e: EntityType) {
    doc.add_entity_to_layout(e, SHEET).unwrap();
}

struct Plotted {
    notes: Vec<String>,
    ops: Vec<lopdf::content::Operation>,
}

fn plot(tag: &str, bytes: &[u8], fonts: Option<&Path>) -> Plotted {
    let dir = scratch(tag);
    let dest = dir.join("o.pdf");
    let mut p = PdfPlot::new(CadSource::Bytes(bytes), &dest)
        .unit(SourceUnit::Millimeters)
        .view_profile(ViewProfile::print_profile(SHEET))
        .layouts([SHEET])
        .texts(true);
    if let Some(f) = fonts {
        p = p.fonts(f);
    }
    let out = p
        .convert_with::<AcadrustProvider>()
        .unwrap_or_else(|e| panic!("the sheet plots: {e:?}"));
    let doc = Document::load(&dest).unwrap();
    let ops = doc
        .get_and_decode_page_content(doc.get_pages()[&1])
        .unwrap()
        .operations;
    Plotted {
        notes: out.notes,
        ops,
    }
}

fn num(o: &lopdf::Object) -> f64 {
    match o {
        lopdf::Object::Integer(i) => *i as f64,
        lopdf::Object::Real(r) => f64::from(*r),
        other => panic!("not a number: {other:?}"),
    }
}

/// Every straight segment the content draws, in millimetres, `m` then `l`.
fn segments(ops: &[lopdf::content::Operation]) -> Vec<[[f64; 2]; 2]> {
    let (mut out, mut at) = (Vec::new(), None);
    for o in ops {
        let p = |i: usize| num(&o.operands[i]) / PT;
        match o.operator.as_str() {
            "m" => at = Some([p(0), p(1)]),
            "l" => {
                let to = [p(0), p(1)];
                if let Some(from) = at {
                    out.push([from, to]);
                }
                at = Some(to);
            }
            _ => {}
        }
    }
    out
}

fn fonts_dir(tag: &str) -> PathBuf {
    let d = scratch(&format!("{tag}-fonts"));
    fs::write(d.join("ltypeshp.shx"), box_shx()).unwrap();
    d
}

/// The shape linetype of period 20: a 10 dash, the box, a 10 gap.
fn shape_linetype(doc: &mut CadDocument) -> LineType {
    let style = shape_style(doc);
    let mut lt = LineType::new("FENCELINE1");
    lt.elements = vec![
        LineTypeElement::dash(10.0),
        LineTypeElement {
            length: 0.0,
            complex: Some(LineTypeComplexData {
                content: LineTypeComplexContent::Shape { shape_number: 1 },
                style_handle: style,
                scale: 1.0,
                ..LineTypeComplexData::default()
            }),
        },
        LineTypeElement::space(10.0),
    ];
    lt
}

fn ellipse_drawing(normal: Vector3) -> Vec<u8> {
    drawing(|doc| {
        let lt = shape_linetype(doc);
        doc.line_types.add(lt).unwrap();
        // A full ellipse, 50 by 25, about (150, 150).
        let mut e = Ellipse::from_center_axes(
            Vector3::new(150.0, 150.0, 0.0),
            Vector3::new(50.0, 0.0, 0.0),
            0.5,
        );
        e.normal = normal;
        e.common.linetype = "FENCELINE1".into();
        on_sheet(doc, EntityType::Ellipse(e));
    })
}

fn spline_drawing(rational: bool) -> Vec<u8> {
    drawing(|doc| {
        let lt = shape_linetype(doc);
        doc.line_types.add(lt).unwrap();
        let points = vec![
            Vector3::new(20.0, 100.0, 0.0),
            Vector3::new(50.0, 140.0, 0.0),
            Vector3::new(80.0, 60.0, 0.0),
            Vector3::new(110.0, 140.0, 0.0),
            Vector3::new(140.0, 100.0, 0.0),
        ];
        let mut s = Spline::from_control_points(3, points);
        s.knots = Spline::generate_clamped_knots(3, 5);
        if rational {
            s.flags.rational = true;
            s.weights = vec![1.0; 5];
        }
        s.common.linetype = "FENCELINE1".into();
        on_sheet(doc, EntityType::Spline(s));
    })
}

type Seg = [[i64; 2]; 2];

fn key(s: &[[f64; 2]; 2]) -> Seg {
    let r = |v: f64| (v * 1000.0).round() as i64;
    [[r(s[0][0]), r(s[0][1])], [r(s[1][0]), r(s[1][1])]]
}

/// The segments the shapes drew: those of the plot with the fonts directory that the plot without
/// it does not have.
fn shapes_drawn(bytes: &[u8], tag: &str) -> (Vec<[[f64; 2]; 2]>, Vec<String>) {
    let fonts = fonts_dir(tag);
    let with = plot(tag, bytes, Some(&fonts));
    let without = plot(&format!("{tag}-bare"), bytes, None);
    let host: Vec<Seg> = segments(&without.ops).iter().map(key).collect();
    let drawn = segments(&with.ops)
        .into_iter()
        .filter(|s| !host.contains(&key(s)))
        .collect();
    (drawn, with.notes)
}

/// How far a point is from the ellipse, as the ellipse's own measure of it.
fn off_ellipse(p: [f64; 2]) -> f64 {
    (((p[0] - 150.0) / 50.0).powi(2) + ((p[1] - 150.0) / 25.0).powi(2)).sqrt() - 1.0
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1791_boxes_stand_along_an_ellipse() {
    let (drawn, notes) = shapes_drawn(&ellipse_drawing(Vector3::new(0.0, 0.0, 1.0)), "ell");
    assert!(
        !notes
            .iter()
            .any(|n| n.starts_with("linetype-shape-not-drawn")),
        "{notes:?}"
    );
    // Perimeter of a 50 by 25 ellipse is about 242.2; a box every 20 starting 10 along: 12 boxes
    // (the last at 230), four sides each.
    assert_eq!(drawn.len(), 12 * 4, "{drawn:?}");
    for b in drawn.chunks(4) {
        let nearest = b
            .iter()
            .flatten()
            .map(|p| off_ellipse(*p).abs())
            .fold(f64::MAX, f64::min);
        assert!(nearest < 0.02, "a box corner sits on the curve: {b:?}");
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1791_an_ellipse_in_a_tilted_plane_still_says_it_was_not_drawn() {
    let (drawn, notes) = shapes_drawn(&ellipse_drawing(Vector3::new(0.0, 1.0, 0.0)), "tilt");
    assert!(drawn.is_empty(), "{drawn:?}");
    assert!(
        notes.contains(&"linetype-shape-not-drawn FENCELINE1".to_string()),
        "{notes:?}"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1791_boxes_stand_along_a_spline_from_its_start() {
    let (drawn, notes) = shapes_drawn(&spline_drawing(false), "spl");
    assert!(
        !notes
            .iter()
            .any(|n| n.starts_with("linetype-shape-not-drawn")),
        "{notes:?}"
    );
    // The curve is longer than its 120 chord, so at least five boxes; the first is 10 along it from
    // (20, 100), up the tangent (30, 40) / 50.
    assert!(
        drawn.len() >= 5 * 4 && drawn.len() % 4 == 0,
        "{}",
        drawn.len()
    );
    // A box is drawn from its origin, so the first point of its first side is the place on the curve.
    let first = drawn[0][0];
    assert!(
        (first[0] - 26.0).abs() < 0.6 && (first[1] - 108.0).abs() < 0.6,
        "{first:?}"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1791_a_rational_spline_with_unit_weights_draws_the_same_boxes() {
    let (plain, _) = shapes_drawn(&spline_drawing(false), "spl-plain");
    let (rational, _) = shapes_drawn(&spline_drawing(true), "spl-rat");
    assert!(!plain.is_empty());
    assert_eq!(plain.len(), rational.len());
}

/// Plots `bytes` with the fonts on a thread of its own, and says whether it came back within a
/// minute. A plot that spins forever would otherwise hang the whole test binary.
fn plots_in_time(bytes: Vec<u8>, tag: &'static str) -> bool {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let fonts = fonts_dir(tag);
        let _ = tx.send(plot(tag, &bytes, Some(&fonts)).notes);
    });
    rx.recv_timeout(std::time::Duration::from_secs(60)).is_ok()
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1791_an_ellipse_with_a_runaway_end_parameter_still_plots() {
    // An end parameter of -1e18 is finite, and adding a turn to it changes nothing, so a loop that
    // adds turns until the sweep is positive never ends.
    let bytes = drawing(|doc| {
        let lt = shape_linetype(doc);
        doc.line_types.add(lt).unwrap();
        let mut e = Ellipse::from_center_axes(
            Vector3::new(150.0, 150.0, 0.0),
            Vector3::new(50.0, 0.0, 0.0),
            0.5,
        );
        e.start_parameter = 0.0;
        e.end_parameter = -1.0e18;
        e.common.linetype = "FENCELINE1".into();
        on_sheet(doc, EntityType::Ellipse(e));
    });
    assert!(
        plots_in_time(bytes, "runaway-ellipse"),
        "the plot did not come back within a minute"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1791_an_arc_with_a_runaway_end_angle_still_plots() {
    // The same shape on an ARC, whose walk (#1751) used the same loop.
    let bytes = drawing(|doc| {
        let lt = shape_linetype(doc);
        doc.line_types.add(lt).unwrap();
        let mut a = Arc::new();
        a.center = Vector3::new(150.0, 150.0, 0.0);
        a.radius = 40.0;
        a.start_angle = 0.0;
        a.end_angle = -1.0e18;
        a.common.linetype = "FENCELINE1".into();
        on_sheet(doc, EntityType::Arc(a));
    });
    assert!(
        plots_in_time(bytes, "runaway-arc"),
        "the plot did not come back within a minute"
    );
}
