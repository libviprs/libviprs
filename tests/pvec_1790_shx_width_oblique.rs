//! Issue #1790: SHX text takes the TEXT's width factor and oblique angle.
//!
//! The drawings are written by acadrust's `DwgWriter` and plotted through the real pipeline. The
//! fonts are built here: a compiled SHX with one glyph ('L', 10 up and 5 across, advance 5, capital
//! height 10) so a stroke's place in the page says which font drew it. Needs `--features pvec-convert`.

#![cfg(feature = "pvec-convert")]

use std::fs;
use std::path::{Path, PathBuf};

use acadrust::entities::Text;
use acadrust::objects::ObjectType;
use acadrust::tables::TextStyle;
use acadrust::types::Vector3;
use acadrust::{CadDocument, DwgWriter, EntityType};
use libviprs::cad::CadSource;
use libviprs::pvec::dwg_acadrust::AcadrustProvider;
use libviprs::pvec::{SourceUnit, ViewProfile};
use libviprs::pvec_convert::{PdfPlot, PdfPlotOutput, PvecConvertError};
use lopdf::Document;
use lopdf::content::Operation;

const PT_PER_MM: f64 = 72.0 / 25.4;

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("libviprs-1790-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

/// A shapes 1.0 font: info glyph 0 (above 10, below 3) and 'L' (76): up 10, across 5, pen up, back
/// down to the baseline, so the pen ends at (5, 0).
fn shx() -> Vec<u8> {
    let mut v = b"AutoCAD-86 shapes 1.0\r\n\x1a".to_vec();
    let info: Vec<u8> = [b"TINY\0".as_slice(), &[10, 3, 0, 0]].concat();
    let l: Vec<u8> = [b"L\0".as_slice(), &[0xA4, 0x50, 2, 8, 0, 0xF6, 0]].concat();
    for n in [0u16, 76, 2] {
        v.extend_from_slice(&n.to_le_bytes());
    }
    for (n, d) in [(0u16, &info), (76, &l)] {
        v.extend_from_slice(&n.to_le_bytes());
        v.extend_from_slice(&(d.len() as u16).to_le_bytes());
    }
    v.extend_from_slice(&info);
    v.extend_from_slice(&l);
    v
}

fn style(name: &str, font: &str, big: &str) -> TextStyle {
    let mut s = TextStyle::new(name);
    s.font_file = font.into();
    s.big_font_file = big.into();
    s
}

/// An A3 paper layout "A3" with a TEXT "LL" of height 10 at (20, 20) in each of the styles given.
fn drawing(styles: &[TextStyle], width: f64, oblique: f64) -> Vec<u8> {
    let mut doc = CadDocument::new();
    doc.add_layout("A3").unwrap();
    let layout = doc
        .objects
        .values_mut()
        .find_map(|o| match o {
            ObjectType::Layout(l) if l.name == "A3" => Some(l),
            _ => None,
        })
        .unwrap();
    layout.paper_width = 420.0;
    layout.paper_height = 297.0;
    layout.plot_rotation = 0;
    layout.plot_flags.print_lineweights = true;
    layout.plot_paper_units = 1;
    layout.plot_type = 5;
    layout.plot_scale_numerator = 1.0;
    layout.plot_scale_denominator = 1.0;
    layout.paper_size = "USER_(420.00_x_297.00_MM)".into();
    for (n, s) in styles.iter().enumerate() {
        doc.text_styles.add(s.clone()).unwrap();
        let mut t = Text::with_value("LL", Vector3::new(20.0, 20.0 + 40.0 * n as f64, 0.0))
            .with_height(10.0);
        t.style = s.name.clone();
        t.width_factor = width;
        t.oblique_angle = oblique;
        doc.add_entity_to_layout(EntityType::Text(t), "A3").unwrap();
    }
    DwgWriter::write_to_vec(&doc).unwrap()
}

fn plot(
    tag: &str,
    bytes: &[u8],
    fonts: Option<&Path>,
) -> (Result<PdfPlotOutput, PvecConvertError>, PathBuf) {
    let dir = scratch(&format!("out-{tag}"));
    let dest = dir.join("out.pdf");
    let mut p = PdfPlot::new(CadSource::Bytes(bytes), &dest)
        .unit(SourceUnit::Millimeters)
        .view_profile(ViewProfile::print_profile("A3"))
        .layouts(["A3"])
        .texts(true);
    if let Some(f) = fonts {
        p = p.fonts(f);
    }
    (p.convert_with::<AcadrustProvider>(), dest)
}

fn ops(pdf: &Path) -> Vec<Operation> {
    let doc = Document::load(pdf).unwrap();
    let id = doc.get_pages()[&1];
    doc.get_and_decode_page_content(id).unwrap().operations
}

fn real(o: &lopdf::Object) -> f64 {
    o.as_float()
        .map(f64::from)
        .unwrap_or_else(|_| o.as_i64().unwrap() as f64)
}

/// The paths of the page as lists of points (moves start one, lines extend it).
fn paths(o: &[Operation]) -> Vec<Vec<[f64; 2]>> {
    let mut out: Vec<Vec<[f64; 2]>> = Vec::new();
    for op in o {
        match op.operator.as_str() {
            "m" => out.push(vec![[real(&op.operands[0]), real(&op.operands[1])]]),
            "l" => {
                if let Some(p) = out.last_mut() {
                    p.push([real(&op.operands[0]), real(&op.operands[1])]);
                }
            }
            _ => {}
        }
    }
    out
}

fn count(o: &[Operation], name: &str) -> usize {
    o.iter().filter(|x| x.operator == name).count()
}

fn near(a: f64, b: f64) -> bool {
    (a - b).abs() < 0.02
}

fn fonts_dir(tag: &str) -> PathBuf {
    let d = scratch(tag);
    fs::write(d.join("tiny.shx"), shx()).unwrap();
    d
}

/// The first path of the page that is an up stroke then an across stroke: the corner of an L.
fn corners(o: &[Operation]) -> Vec<Vec<[f64; 2]>> {
    paths(o).into_iter().filter(|p| p.len() == 3).collect()
}

fn run(tag: &str, width: f64, oblique: f64) -> Vec<Vec<[f64; 2]>> {
    let bytes = drawing(&[style("S1", "tiny.shx", "")], width, oblique);
    let dir = fonts_dir(tag);
    let (out, pdf) = plot(tag, &bytes, Some(&dir));
    out.unwrap();
    corners(&ops(&pdf))
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1790_a_width_factor_of_two_doubles_the_glyphs_and_their_advance() {
    let c = run("w2", 2.0, 0.0);
    assert_eq!(c.len(), 2, "{c:?}");
    // The up stroke stays 10 mm, the stroke across doubles to 10 mm.
    assert!(near(c[0][1][1] - c[0][0][1], 10.0 * PT_PER_MM), "{c:?}");
    assert!(near(c[0][2][0] - c[0][1][0], 10.0 * PT_PER_MM), "{c:?}");
    // The second letter starts one doubled advance (10 mm) after the first.
    assert!(near(c[1][0][0] - c[0][0][0], 10.0 * PT_PER_MM), "{c:?}");
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1790_a_width_factor_of_a_half_halves_them() {
    let c = run("w05", 0.5, 0.0);
    assert_eq!(c.len(), 2, "{c:?}");
    assert!(near(c[0][2][0] - c[0][1][0], 2.5 * PT_PER_MM), "{c:?}");
    assert!(near(c[1][0][0] - c[0][0][0], 2.5 * PT_PER_MM), "{c:?}");
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1790_an_oblique_angle_slants_the_up_stroke_about_the_baseline() {
    let c = run("obl", 1.0, 0.3);
    assert_eq!(c.len(), 2, "{c:?}");
    // The top of the up stroke leans right by 10 mm * tan(0.3); its foot stays on the baseline.
    let lean = 10.0 * 0.3_f64.tan() * PT_PER_MM;
    assert!(near(c[0][1][0] - c[0][0][0], lean), "{c:?}");
    assert!(near(c[0][1][1] - c[0][0][1], 10.0 * PT_PER_MM), "{c:?}");
    // The stroke across is still horizontal and 5 mm long, and the advance is unchanged.
    assert!(near(c[0][2][0] - c[0][1][0], 5.0 * PT_PER_MM), "{c:?}");
    assert!(near(c[1][0][0] - c[0][0][0], 5.0 * PT_PER_MM), "{c:?}");
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1790_width_factor_and_oblique_together_widen_the_slant() {
    let c = run("both", 2.0, 0.3);
    assert_eq!(c.len(), 2, "{c:?}");
    let lean = 2.0 * 10.0 * 0.3_f64.tan() * PT_PER_MM;
    assert!(near(c[0][1][0] - c[0][0][0], lean), "{c:?}");
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1790_a_factor_of_one_and_no_slant_draw_what_they_always_did() {
    let c = run("plain", 1.0, 0.0);
    assert_eq!(c.len(), 2, "{c:?}");
    assert!(near(c[0][1][0], c[0][0][0]), "{c:?}");
    assert!(near(c[0][2][0] - c[0][1][0], 5.0 * PT_PER_MM), "{c:?}");
    assert!(near(c[1][0][0] - c[0][0][0], 5.0 * PT_PER_MM), "{c:?}");
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1790_an_oblique_angle_past_85_degrees_is_clamped() {
    // 89.9 degrees would shoot the strokes off the page; AutoCAD stops at 85.
    let c = run("clamp", 1.0, 1.569);
    assert_eq!(c.len(), 2, "{c:?}");
    let lean = 10.0 * 85.0_f64.to_radians().tan() * PT_PER_MM;
    assert!(near(c[0][1][0] - c[0][0][0], lean), "{c:?}");
}
