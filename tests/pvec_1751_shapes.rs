//! Issue #1751: SHAPE entities and the shape and text elements of complex linetypes are plotted.
//!
//! A SHAPE is stroked from the compiled shape file its style names, found in the fonts directory
//! (#1744's lookup). A complex linetype puts its text and shape elements along the pattern at the
//! element's offset, scale and rotation, with the pattern's period as the dashes have it. A shape
//! file that is not in the directory is a note and the dashes only. The drawings are written with
//! acadrust and the shape file by the encoder below (no Autodesk file is used). The box shape is two
//! units on a side, drawn from its origin. Needs `--features pvec-convert`.

#![cfg(feature = "pvec-convert")]

use std::fs;
use std::path::{Path, PathBuf};

use acadrust::entities::{Line, LwPolyline, Shape, Text};
use acadrust::objects::ObjectType;
use acadrust::tables::{
    LineType, LineTypeComplexContent, LineTypeComplexData, LineTypeElement, TextStyle,
};
use acadrust::types::{Handle, Vector2, Vector3};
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
    let d = std::env::temp_dir().join(format!("libviprs-1751-{tag}-{}", std::process::id()));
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

/// The segments that run straight up or down, which are the sides of the box shapes and not the
/// horizontal host line.
fn verticals(ops: &[lopdf::content::Operation]) -> Vec<[[f64; 2]; 2]> {
    segments(ops)
        .into_iter()
        .filter(|s| (s[0][0] - s[1][0]).abs() < 1e-3 && (s[0][1] - s[1][1]).abs() > 1e-3)
        .collect()
}

fn extent(segs: &[[[f64; 2]; 2]]) -> [f64; 4] {
    let mut e = [f64::MAX, f64::MAX, f64::MIN, f64::MIN];
    for p in segs.iter().flatten() {
        e = [
            e[0].min(p[0]),
            e[1].min(p[1]),
            e[2].max(p[0]),
            e[3].max(p[1]),
        ];
    }
    e
}

fn fonts_dir(tag: &str, with_shape_file: bool) -> PathBuf {
    let d = scratch(tag);
    if with_shape_file {
        fs::write(d.join("ltypeshp.shx"), box_shx()).unwrap();
    }
    d
}

fn shape_drawing(size: f64, rotation: f64, x_scale: f64) -> Vec<u8> {
    drawing(|doc| {
        let style = shape_style(doc);
        let mut s = Shape::new();
        s.insertion_point = Vector3::new(50.0, 100.0, 0.0);
        s.size = size;
        s.shape_number = 1;
        s.shape_name = "BOX".into();
        s.style_name = "LTSHAPES".into();
        s.style_handle = Some(style);
        s.rotation = rotation;
        s.relative_x_scale = x_scale;
        on_sheet(doc, EntityType::Shape(s));
    })
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn shape_entity_stroked() {
    let fonts = fonts_dir("shape-fonts", true);
    let p = plot("shape", &shape_drawing(5.0, 0.0, 1.0), Some(&fonts));
    let segs = segments(&p.ops);
    assert_eq!(segs.len(), 4, "the four sides of the box: {segs:?}");
    // Two units a side at size 5, from the insertion point.
    let e = extent(&segs);
    for (got, want) in e.iter().zip([50.0, 100.0, 60.0, 110.0]) {
        assert!((got - want).abs() < 0.01, "{e:?}");
    }
    assert!(
        p.notes
            .iter()
            .all(|n| !n.starts_with("shape-file-not-found")),
        "{:?}",
        p.notes
    );
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn shape_entity_takes_its_width_factor_and_rotation() {
    let fonts = fonts_dir("shape-xscale-fonts", true);
    let wide = extent(&segments(
        &plot("xscale", &shape_drawing(5.0, 0.0, 2.0), Some(&fonts)).ops,
    ));
    assert!(
        ((wide[2] - wide[0]) - 20.0).abs() < 0.01 && ((wide[3] - wide[1]) - 10.0).abs() < 0.01,
        "{wide:?}"
    );
    let turned = extent(&segments(
        &plot(
            "rot",
            &shape_drawing(5.0, std::f64::consts::FRAC_PI_2, 2.0),
            Some(&fonts),
        )
        .ops,
    ));
    // Turned a quarter: the 20 wide box stands 20 high.
    assert!(
        ((turned[2] - turned[0]) - 10.0).abs() < 0.01
            && ((turned[3] - turned[1]) - 20.0).abs() < 0.01,
        "{turned:?}"
    );
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn shape_file_missing_noted() {
    let empty = fonts_dir("shape-empty-fonts", false);
    let bytes = shape_drawing(5.0, 0.0, 1.0);
    for (tag, fonts) in [("nofile", Some(empty.as_path())), ("nodir", None)] {
        let p = plot(tag, &bytes, fonts);
        assert!(segments(&p.ops).is_empty(), "nothing is drawn for {tag}");
        assert!(
            p.notes
                .iter()
                .any(|n| n == "shape-file-not-found ltypeshp.shx"),
            "{tag}: {:?}",
            p.notes
        );
    }
}

/// A 100 mm line from x = 20 with a linetype made of `elements`.
fn fence(elements: impl FnOnce(&mut CadDocument) -> Vec<LineTypeElement>) -> Vec<u8> {
    drawing(|doc| {
        let mut lt = LineType::new("FENCELINE1");
        lt.elements = elements(doc);
        doc.line_types.add(lt).unwrap();
        let mut line = Line::from_coords(20.0, 100.0, 0.0, 120.0, 100.0, 0.0);
        line.common.linetype = "FENCELINE1".into();
        on_sheet(doc, EntityType::Line(line));
    })
}

fn complex(
    content: LineTypeComplexContent,
    style: Handle,
    scale: f64,
    rotation: f64,
    offset: [f64; 2],
) -> LineTypeElement {
    LineTypeElement {
        length: 0.0,
        complex: Some(LineTypeComplexData {
            content,
            style_handle: style,
            scale,
            rotation,
            offset,
            ..LineTypeComplexData::default()
        }),
    }
}

/// A 10 dash, the element, a 10 gap: a period of 20, the element at 10 along it.
fn shape_fence() -> Vec<u8> {
    fence(|doc| {
        let style = shape_style(doc);
        vec![
            LineTypeElement::dash(10.0),
            complex(
                LineTypeComplexContent::Shape { shape_number: 1 },
                style,
                1.0,
                0.0,
                [0.0, 0.0],
            ),
            LineTypeElement::space(10.0),
        ]
    })
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn complex_linetype_shape_along_pattern() {
    let fonts = fonts_dir("lt-shape-fonts", true);
    let p = plot("lt-shape", &shape_fence(), Some(&fonts));
    let v = verticals(&p.ops);
    // A box at 30, 50, 70, 90 and 110 on a line from 20 to 120, two sides each, two units apart.
    let mut xs: Vec<f64> = v.iter().map(|s| (s[0][0] * 10.0).round() / 10.0).collect();
    xs.sort_by(f64::total_cmp);
    let want = [30.0, 32.0, 50.0, 52.0, 70.0, 72.0, 90.0, 92.0, 110.0, 112.0];
    assert_eq!(xs.len(), want.len(), "{xs:?}");
    for (g, w) in xs.iter().zip(want) {
        assert!((g - w).abs() < 0.05, "{xs:?}");
    }
    assert!(
        p.notes
            .iter()
            .all(|n| !n.starts_with("linetype-shape-not-drawn")),
        "{:?}",
        p.notes
    );
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn complex_linetype_shape_missing_dashes_only() {
    let empty = fonts_dir("lt-empty-fonts", false);
    let p = plot("lt-missing", &shape_fence(), Some(&empty));
    assert!(verticals(&p.ops).is_empty());
    assert!(
        p.notes
            .iter()
            .any(|n| n == "linetype-shape-not-drawn FENCELINE1"),
        "{:?}",
        p.notes
    );
    // The dashes are still the host line's dash array.
    assert!(
        p.ops
            .iter()
            .any(|o| o.operator == "d" && o.operands[0].as_array().is_ok_and(|a| !a.is_empty()))
    );
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn complex_linetype_shape_is_scaled_and_turned_and_offset() {
    let fonts = fonts_dir("lt-shape-turn-fonts", true);
    // Scale 2 (a box 4 on a side), turned 90 degrees from the line, 1 along and 3 across.
    let bytes = fence(|doc| {
        let style = shape_style(doc);
        vec![
            LineTypeElement::dash(10.0),
            complex(
                LineTypeComplexContent::Shape { shape_number: 1 },
                style,
                2.0,
                std::f64::consts::FRAC_PI_2,
                [1.0, 3.0],
            ),
            LineTypeElement::space(10.0),
        ]
    });
    let p = plot("lt-shape-turn", &bytes, Some(&fonts));
    let segs = segments(&p.ops);
    // The first box: its origin at (20 + 10 + 1, 100 + 3) and turned a quarter, so it spans
    // x from 31 - 4 to 31 and y from 103 to 107.
    let first: Vec<_> = segs
        .iter()
        .filter(|s| s[0][0] < 40.0 && s[0][1] > 101.0)
        .cloned()
        .collect();
    let e = extent(&first);
    for (got, want) in e.iter().zip([27.0, 103.0, 31.0, 107.0]) {
        assert!((got - want).abs() < 0.01, "{e:?}");
    }
}

/// The 20 period shape linetype on a polyline through `points`, with PLINEGEN as given.
fn polyline_fence(points: &[[f64; 2]], plinegen: bool) -> Vec<u8> {
    drawing(|doc| {
        let style = shape_style(doc);
        let mut lt = LineType::new("FENCELINE1");
        lt.elements = vec![
            LineTypeElement::dash(10.0),
            complex(
                LineTypeComplexContent::Shape { shape_number: 1 },
                style,
                1.0,
                0.0,
                [0.0, 0.0],
            ),
            LineTypeElement::space(10.0),
        ];
        doc.line_types.add(lt).unwrap();
        let mut p = LwPolyline::new();
        for q in points {
            p.add_point_with_bulge(Vector2::new(q[0], q[1]), 0.0);
        }
        p.plinegen = plinegen;
        p.common.linetype = "FENCELINE1".into();
        on_sheet(doc, EntityType::LwPolyline(p));
    })
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn complex_linetype_runs_on_round_a_polyline_corner_with_plinegen_on() {
    let fonts = fonts_dir("lt-corner-fonts", true);
    let bytes = polyline_fence(&[[20.0, 100.0], [80.0, 100.0], [80.0, 160.0]], true);
    let p = plot("lt-corner", &bytes, Some(&fonts));
    // Boxes at 10, 30 and 50 along the first side, and the next at 70, which is 10 up the second
    // side: turned a quarter, from (80, 110), so x from 78 to 80 and y from 110 to 112.
    let past: Vec<_> = segments(&p.ops)
        .into_iter()
        .filter(|s| s[0][0] > 77.0 && s[0][0] < 81.0 && s[0][1] > 105.0 && s[1][1] < 115.0)
        .collect();
    let e = extent(&past);
    for (got, want) in e.iter().zip([78.0, 110.0, 80.0, 112.0]) {
        assert!((got - want).abs() < 0.01, "{e:?}");
    }
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn complex_linetype_is_centred_on_a_plinegen_off_side_like_its_dashes() {
    let fonts = fonts_dir("lt-centred-fonts", true);
    let bytes = polyline_fence(&[[20.0, 100.0], [120.0, 100.0]], false);
    let p = plot("lt-centred", &bytes, Some(&fonts));
    // A side of 100 fits the 20 period five times with a last gap of 10, so 5 is left over at each
    // end and the elements sit 5 later than on a line: 15, 35, 55, 75 and 95 along.
    let mut xs: Vec<f64> = verticals(&p.ops)
        .iter()
        .map(|s| (s[0][0] * 10.0).round() / 10.0)
        .collect();
    xs.sort_by(f64::total_cmp);
    let want = [35.0, 37.0, 55.0, 57.0, 75.0, 77.0, 95.0, 97.0, 115.0, 117.0];
    assert_eq!(xs.len(), want.len(), "{xs:?}");
    for (g, w) in xs.iter().zip(want) {
        assert!((g - w).abs() < 0.05, "{xs:?}");
    }
}

fn text_fence() -> Vec<u8> {
    fence(|doc| {
        let style = doc
            .text_styles
            .get("Standard")
            .map_or(Handle::NULL, |s| s.handle);
        vec![
            LineTypeElement::dash(10.0),
            complex(
                LineTypeComplexContent::Text { text: "GAS".into() },
                style,
                2.0,
                std::f64::consts::FRAC_PI_2,
                [1.5, -1.0],
            ),
            LineTypeElement::space(10.0),
        ]
    })
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn complex_linetype_text_along_pattern() {
    let p = plot("lt-text", &text_fence(), None);
    // One `Tm` for each "GAS": at 10, 30, 50, 70 and 90 along the line, 1.5 further on, 1 below it.
    let tms: Vec<Vec<f64>> = p
        .ops
        .iter()
        .filter(|o| o.operator == "Tm")
        .map(|o| o.operands.iter().map(num).collect())
        .collect();
    assert_eq!(tms.len(), 5, "{tms:?}");
    for (m, x) in tms.iter().zip([31.5, 51.5, 71.5, 91.5, 111.5]) {
        assert!((m[4] / PT - x).abs() < 0.05, "x {} wanted {x}", m[4] / PT);
        assert!((m[5] / PT - 99.0).abs() < 0.05, "y {}", m[5] / PT);
        // Turned a quarter from the line's direction: a = 0, b = 1.
        assert!(m[0].abs() < 1e-3 && (m[1] - 1.0).abs() < 1e-3, "{m:?}");
    }
    assert_eq!(p.ops.iter().filter(|o| o.operator == "Tj").count(), 5);
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn a_plain_text_is_unaffected_by_the_shape_rules() {
    // The control: a TEXT entity still draws once, and the sheet notes nothing about shapes.
    let bytes = drawing(|doc| {
        let mut t = Text::with_value("Plan", Vector3::new(20.0, 20.0, 0.0));
        t.height = 5.0;
        on_sheet(doc, EntityType::Text(t));
    });
    let p = plot("control", &bytes, None);
    assert_eq!(p.ops.iter().filter(|o| o.operator == "Tj").count(), 1);
    assert!(
        p.notes.iter().all(|n| !n.contains("shape")),
        "{:?}",
        p.notes
    );
}
