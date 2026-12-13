#![cfg(feature = "pvec-convert")]

use std::fs;
use std::path::PathBuf;

use acadrust::entities::{Line, Viewport};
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
const PT: f64 = 72.0 / 25.4;

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("libviprs-1751-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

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

fn shape_style(doc: &mut CadDocument) -> Handle {
    let mut s = TextStyle::new("LTSHAPES");
    s.is_shape_file = true;
    s.font_file = "ltypeshp.shx".into();
    s.handle = doc.allocate_handle();
    let h = s.handle;
    doc.text_styles.add(s).unwrap();
    h
}

fn num(o: &lopdf::Object) -> f64 {
    match o {
        lopdf::Object::Integer(i) => *i as f64,
        lopdf::Object::Real(r) => f64::from(*r),
        other => panic!("not a number: {other:?}"),
    }
}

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

fn fonts_dir(tag: &str, with_shape_file: bool) -> PathBuf {
    let d = scratch(tag);
    if with_shape_file {
        fs::write(d.join("ltypeshp.shx"), box_shx()).unwrap();
    }
    d
}

fn drawing(view_height: f64, psltscale: bool) -> Vec<u8> {
    drawing_with(view_height, psltscale, false)
}

fn drawing_with(view_height: f64, psltscale: bool, text: bool) -> Vec<u8> {
    let mut doc = CadDocument::new();
    doc.header.paper_space_linetype_scaling = psltscale;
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
    let style = if text {
        doc.text_styles
            .get("Standard")
            .map_or(Handle::NULL, |s| s.handle)
    } else {
        shape_style(&mut doc)
    };
    let mut lt = LineType::new("FENCELINE1");
    lt.elements = vec![
        LineTypeElement::dash(5.0),
        LineTypeElement {
            length: 0.0,
            complex: Some(LineTypeComplexData {
                content: if text {
                    LineTypeComplexContent::Text { text: "GAS".into() }
                } else {
                    LineTypeComplexContent::Shape { shape_number: 1 }
                },
                style_handle: style,
                scale: 1.0,
                rotation: 0.0,
                offset: [0.0, 0.0],
                ..LineTypeComplexData::default()
            }),
        },
        LineTypeElement::space(5.0),
    ];
    doc.line_types.add(lt).unwrap();
    let mut window = Viewport::with_size(Vector3::new(200.0, 150.0, 0.0), 80.0, 100.0);
    window.id = 2;
    window.view_height = view_height;
    window.view_center = Vector3::new(0.0, 0.0, 0.0);
    doc.add_entity_to_layout(EntityType::Viewport(Box::new(window)), SHEET)
        .unwrap();
    let mut line = Line::from_coords(-30.0, 0.0, 0.0, 30.0, 0.0, 0.0);
    line.common.linetype = "FENCELINE1".into();
    doc.add_entity(EntityType::Line(line)).unwrap();
    DwgWriter::write_to_vec(&doc).expect("write")
}

fn box_sides_mm(tag: &str, view_height: f64, psltscale: bool) -> Vec<f64> {
    let fonts = fonts_dir(tag, true);
    let dest = fonts.join("o.pdf");
    PdfPlot::new(CadSource::Bytes(&drawing(view_height, psltscale)), &dest)
        .unit(SourceUnit::Millimeters)
        .view_profile(ViewProfile::print_profile(SHEET))
        .layouts([SHEET])
        .fonts(&fonts)
        .convert_with::<AcadrustProvider>()
        .unwrap_or_else(|e| panic!("the sheet plots: {e:?}"));
    let doc = Document::load(&dest).unwrap();
    let ops = doc
        .get_and_decode_page_content(doc.get_pages()[&1])
        .unwrap()
        .operations;
    let sides: Vec<f64> = segments(&ops)
        .iter()
        .filter(|s| (s[0][0] - s[1][0]).abs() < 1e-3 && (s[0][1] - s[1][1]).abs() > 1e-3)
        .map(|s| (s[0][1] - s[1][1]).abs())
        .collect();
    assert!(!sides.is_empty(), "no box sides drawn");
    sides
}

fn all_near(sides: &[f64], want: f64) {
    for s in sides {
        assert!(
            (s - want).abs() < 0.02,
            "sides {sides:?}, expected {want} mm"
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1848_with_psltscale_set_a_shape_element_is_paper_size_at_1_to_2() {
    all_near(&box_sides_mm("e1", 200.0, true), 2.0);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1848_with_psltscale_set_a_shape_element_is_paper_size_at_1_to_4() {
    all_near(&box_sides_mm("e2", 400.0, true), 2.0);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1848_with_psltscale_clear_a_shape_element_follows_the_window_at_1_to_2() {
    all_near(&box_sides_mm("e3", 200.0, false), 1.0);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1848_with_psltscale_clear_a_shape_element_follows_the_window_at_1_to_4() {
    all_near(&box_sides_mm("e4", 400.0, false), 0.5);
}

fn text_size(tag: &str, view_height: f64, psltscale: bool) -> f64 {
    let fonts = fonts_dir(tag, false);
    let dest = fonts.join("o.pdf");
    PdfPlot::new(
        CadSource::Bytes(&drawing_with(view_height, psltscale, true)),
        &dest,
    )
    .unit(SourceUnit::Millimeters)
    .view_profile(ViewProfile::print_profile(SHEET))
    .layouts([SHEET])
    .fonts(&fonts)
    .texts(true)
    .convert_with::<AcadrustProvider>()
    .unwrap_or_else(|e| panic!("the sheet plots: {e:?}"));
    let doc = Document::load(&dest).unwrap();
    let ops = doc
        .get_and_decode_page_content(doc.get_pages()[&1])
        .unwrap()
        .operations;
    let sizes: Vec<f64> = ops
        .iter()
        .filter(|o| o.operator == "Tf")
        .map(|o| num(&o.operands[1]))
        .collect();
    assert!(!sizes.is_empty(), "no text element drawn");
    sizes[0]
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1848_with_psltscale_set_a_text_element_keeps_its_paper_size_at_any_scale() {
    let at_2 = text_size("t1", 200.0, true);
    let at_4 = text_size("t2", 400.0, true);
    assert!((at_2 - at_4).abs() < 1e-3 * at_2, "{at_2} against {at_4}");
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1848_with_psltscale_clear_a_text_element_follows_the_window() {
    let at_2 = text_size("t3", 200.0, false);
    let at_4 = text_size("t4", 400.0, false);
    assert!((at_2 / at_4 - 2.0).abs() < 1e-3, "{at_2} against {at_4}");
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1848_a_text_element_with_psltscale_set_is_twice_the_clear_one_at_1_to_2() {
    let set = text_size("t5", 200.0, true);
    let clear = text_size("t6", 200.0, false);
    assert!((set / clear - 2.0).abs() < 1e-3, "{set} against {clear}");
}
