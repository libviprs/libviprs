#![cfg(feature = "pvec-convert")]

use std::fs;
use std::path::{Path, PathBuf};

use acadrust::entities::{
    AttributeDefinition, AttributeEntity, Insert, Text, TextHorizontalAlignment,
};
use acadrust::objects::ObjectType;
use acadrust::tables::{BlockRecord, TextStyle};
use acadrust::types::Vector3;
use acadrust::{CadDocument, DwgWriter, EntityType};
use libviprs::cad::CadSource;
use libviprs::pvec::dwg_acadrust::AcadrustProvider;
use libviprs::pvec::{SourceUnit, ViewProfile};
use libviprs::pvec_convert::PdfPlot;
use lopdf::Document;

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("libviprs-1985-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

fn style(name: &str, file: &str, family: &str) -> TextStyle {
    let mut s = TextStyle::new(name);
    s.font_file = file.into();
    s.true_type_font = family.into();
    s
}

fn sheet(styles: &[TextStyle]) -> CadDocument {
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
    layout.plot_paper_units = 1;
    layout.plot_type = 5;
    layout.plot_scale_numerator = 1.0;
    layout.plot_scale_denominator = 1.0;
    layout.paper_size = "USER_(420.00_x_297.00_MM)".into();
    for s in styles {
        doc.text_styles.add(s.clone()).unwrap();
    }
    doc
}

fn text(doc: &mut CadDocument, style: &str, at: [f64; 2], width_factor: f64, right: bool) {
    let mut t = Text::with_value("LL", Vector3::new(at[0], at[1], 0.0)).with_height(10.0);
    t.style = style.into();
    t.width_factor = width_factor;
    if right {
        t.horizontal_alignment = TextHorizontalAlignment::Right;
        t.alignment_point = Some(Vector3::new(at[0], at[1], 0.0));
    }
    doc.add_entity_to_layout(EntityType::Text(t), "A3").unwrap();
}

fn plot(tag: &str, doc: &CadDocument, fonts: Option<&Path>) -> (Vec<String>, Vec<[f64; 6]>) {
    let bytes = DwgWriter::write_to_vec(doc).unwrap();
    let dir = scratch(&format!("out-{tag}"));
    let dest = dir.join("out.pdf");
    let mut p = PdfPlot::new(CadSource::Bytes(&bytes), &dest)
        .unit(SourceUnit::Millimeters)
        .view_profile(ViewProfile::print_profile("A3"))
        .layouts(["A3"])
        .texts(true);
    if let Some(f) = fonts {
        p = p.fonts(f);
    }
    let out = p.convert_with::<AcadrustProvider>().unwrap();
    let pdf = Document::load(&dest).unwrap();
    let page = pdf.get_pages()[&1];
    let mut matrices: Vec<[f64; 6]> = pdf
        .get_and_decode_page_content(page)
        .unwrap()
        .operations
        .iter()
        .filter(|op| op.operator == "Tm")
        .map(|op| {
            let mut m = [0.0; 6];
            for (slot, o) in m.iter_mut().zip(&op.operands) {
                *slot = o
                    .as_float()
                    .map(f64::from)
                    .unwrap_or_else(|_| o.as_i64().unwrap() as f64);
            }
            m
        })
        .collect();
    matrices.sort_by(|a, b| a[5].total_cmp(&b[5]));
    let _ = fs::remove_dir_all(dir);
    (out.notes, matrices)
}

fn squeeze(m: &[f64; 6]) -> f64 {
    m[0] / m[3]
}

fn near(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-3
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1985_arial_narrow_without_a_fonts_directory_is_set_at_arial_narrow_width() {
    let mut doc = sheet(&[
        style("Plain", "arial.ttf", "Arial"),
        style("Narrow", "ARIALN.TTF", "Arial Narrow"),
    ]);
    text(&mut doc, "Plain", [20.0, 20.0], 1.0, false);
    text(&mut doc, "Narrow", [20.0, 60.0], 1.0, false);
    let (_, m) = plot("nodir", &doc, None);
    assert_eq!(m.len(), 2, "{m:?}");
    assert!(near(squeeze(&m[0]), 1.0), "Arial keeps its width: {m:?}");
    assert!(
        near(squeeze(&m[1]), 0.82),
        "Arial Narrow is 82% of Arial: {m:?}"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1985_arial_narrow_missing_from_the_fonts_directory_is_noted_and_set_narrow() {
    let mut doc = sheet(&[style("Narrow", "ARIALN.TTF", "Arial Narrow")]);
    text(&mut doc, "Narrow", [20.0, 20.0], 1.0, false);
    let dir = scratch("emptydir");
    let (notes, m) = plot("emptydir", &doc, Some(&dir));
    assert!(
        notes.contains(&"font-substituted ARIALN.TTF".to_string()),
        "{notes:?}"
    );
    assert_eq!(m.len(), 1, "{m:?}");
    assert!(near(squeeze(&m[0]), 0.82), "{m:?}");
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1985_a_style_naming_only_the_narrow_bold_file_is_set_narrow() {
    let mut doc = sheet(&[style("NarrowBold", "ARIALNB.TTF", "")]);
    text(&mut doc, "NarrowBold", [20.0, 20.0], 1.0, false);
    let (_, m) = plot("boldfile", &doc, None);
    assert_eq!(m.len(), 1, "{m:?}");
    assert!(near(squeeze(&m[0]), 0.82), "{m:?}");
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1985_the_width_factor_scales_built_in_text() {
    let mut doc = sheet(&[
        style("Plain", "arial.ttf", "Arial"),
        style("Narrow", "ARIALN.TTF", "Arial Narrow"),
    ]);
    text(&mut doc, "Plain", [20.0, 20.0], 0.75, false);
    text(&mut doc, "Narrow", [20.0, 60.0], 0.9, false);
    let (_, m) = plot("factor", &doc, None);
    assert_eq!(m.len(), 2, "{m:?}");
    assert!(near(squeeze(&m[0]), 0.75), "{m:?}");
    assert!(near(squeeze(&m[1]), 0.9 * 0.82), "{m:?}");
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1985_the_width_factor_scales_a_truetype_face_from_the_fonts_directory() {
    let mut doc = sheet(&[style("Plain", "arial.ttf", "Arial")]);
    text(&mut doc, "Plain", [20.0, 20.0], 0.8, false);
    let dir = scratch("ttf");
    fs::copy("fonts/LibviprsLatin-Regular.ttf", dir.join("arial.ttf")).unwrap();
    let (notes, m) = plot("ttf", &doc, Some(&dir));
    assert!(
        !notes.iter().any(|n| n.starts_with("font-substituted")),
        "{notes:?}"
    );
    assert_eq!(m.len(), 1, "{m:?}");
    assert!(near(squeeze(&m[0]), 0.8), "{m:?}");
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1985_a_right_aligned_narrow_run_keeps_its_right_edge() {
    let mut doc = sheet(&[
        style("Plain", "arial.ttf", "Arial"),
        style("Narrow", "ARIALN.TTF", "Arial Narrow"),
    ]);
    text(&mut doc, "Plain", [200.0, 20.0], 1.0, false);
    text(&mut doc, "Plain", [200.0, 60.0], 1.0, true);
    text(&mut doc, "Narrow", [200.0, 100.0], 1.0, true);
    let (_, m) = plot("right", &doc, None);
    assert_eq!(m.len(), 3, "{m:?}");
    let right = m[0][4];
    let plain_width = right - m[1][4];
    assert!(plain_width > 1.0, "{m:?}");
    assert!(
        (m[2][4] - (right - 0.82 * plain_width)).abs() < 0.01,
        "the narrow run ends where the plain one does: {m:?}"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1985_an_attribute_is_set_in_the_style_of_its_definition() {
    let mut doc = sheet(&[style("Narrow", "ARIALN.TTF", "Arial Narrow")]);
    let mut record = BlockRecord::new("TITLE");
    record.handle = doc.allocate_handle();
    let owner = record.handle;
    doc.block_records.add(record).unwrap();
    let mut d = AttributeDefinition::new("SHEET_TITLE".into(), String::new(), String::new());
    d.height = 10.0;
    d.text_style = "Narrow".into();
    let mut e = EntityType::AttributeDefinition(d);
    e.common_mut().owner_handle = owner;
    doc.add_entity(e).unwrap();
    let mut insert = Insert::new("TITLE", Vector3::new(20.0, 20.0, 0.0));
    let mut v = AttributeEntity::new("SHEET_TITLE".into(), "Main Campus".into());
    v.height = 10.0;
    v.text_style = "Narrow".into();
    v.insertion_point = Vector3::new(20.0, 20.0, 0.0);
    insert.attributes.push(v);
    doc.add_entity_to_layout(EntityType::Insert(insert), "A3")
        .unwrap();
    let (_, m) = plot("attrib", &doc, None);
    assert_eq!(m.len(), 1, "{m:?}");
    assert!(near(squeeze(&m[0]), 0.82), "{m:?}");
}
