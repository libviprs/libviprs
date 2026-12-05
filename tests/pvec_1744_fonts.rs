//! Issue #1744: text set in the font its style names, from a directory the caller supplies.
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
use libviprs::pvec_convert::{PdfPlot, PdfPlotOutput, PvecConvertError, SupportKind};
use lopdf::Document;
use lopdf::content::Operation;

const PT_PER_MM: f64 = 72.0 / 25.4;

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("libviprs-1744-{tag}-{}", std::process::id()));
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
fn drawing(styles: &[TextStyle]) -> Vec<u8> {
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

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1744_shx_text_is_drawn_as_strokes_from_the_fonts_directory() {
    let bytes = drawing(&[style("S1", "tiny.shx", "")]);
    let dir = fonts_dir("strokes");
    let (out, pdf) = plot("strokes", &bytes, Some(&dir));
    let out = out.unwrap();
    let o = ops(&pdf);
    assert_eq!(
        count(&o, "BT"),
        0,
        "no text is shown, the glyphs are strokes"
    );
    assert_eq!(count(&o, "Tj"), 0);
    // A capital 10 mm high: the up stroke is 10 mm and the stroke across 5 mm, for each of the two letters.
    let up_across: Vec<_> = paths(&o)
        .into_iter()
        .filter(|p| {
            p.len() == 3
                && near(p[1][0], p[0][0])
                && near(p[1][1] - p[0][1], 10.0 * PT_PER_MM)
                && near(p[2][0] - p[1][0], 5.0 * PT_PER_MM)
                && near(p[2][1], p[1][1])
        })
        .collect();
    assert_eq!(up_across.len(), 2, "two letters: {:?}", paths(&o));
    // The second letter starts one advance (5 mm) after the first.
    assert!(near(
        up_across[1][0][0] - up_across[0][0][0],
        5.0 * PT_PER_MM
    ));
    assert!(
        !out.notes.iter().any(|n| n.starts_with("font-substituted")),
        "{:?}",
        out.notes
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1744_a_missing_shx_is_set_in_the_built_in_face_and_noted() {
    let bytes = drawing(&[style("S1", "gone.shx", "")]);
    let dir = fonts_dir("missing");
    let (out, pdf) = plot("missing", &bytes, Some(&dir));
    let out = out.unwrap();
    assert!(
        out.notes.contains(&"font-substituted gone.shx".to_string()),
        "{:?}",
        out.notes
    );
    let o = ops(&pdf);
    assert_eq!(
        count(&o, "Tj"),
        1,
        "the text is still there, in the built-in face"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1744_without_a_fonts_directory_nothing_changes() {
    let bytes = drawing(&[style("S1", "tiny.shx", "")]);
    let (out, pdf) = plot("nodir", &bytes, None);
    let out = out.unwrap();
    assert!(
        !out.notes.iter().any(|n| n.starts_with("font-substituted")),
        "{:?}",
        out.notes
    );
    assert_eq!(count(&ops(&pdf), "Tj"), 1);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1744_a_missing_big_font_is_noted_and_the_primary_font_still_draws() {
    let bytes = drawing(&[style("S1", "tiny.shx", "bigf.shx")]);
    let dir = fonts_dir("bigmissing");
    let (out, pdf) = plot("bigmissing", &bytes, Some(&dir));
    let out = out.unwrap();
    assert!(
        out.notes
            .contains(&"big-font-not-found bigf.shx".to_string()),
        "{:?}",
        out.notes
    );
    assert_eq!(count(&ops(&pdf), "Tj"), 0);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1744_a_font_that_is_there_and_bad_stops_the_plot_before_anything_is_written() {
    let bytes = drawing(&[style("S1", "tiny.shx", "")]);
    let dir = scratch("bad");
    fs::write(dir.join("tiny.shx"), b"definitely not a compiled font file").unwrap();
    let (out, pdf) = plot("bad", &bytes, Some(&dir));
    match out {
        Err(PvecConvertError::PlotFile(e)) => assert_eq!(e.code(), "plot-file-unreadable"),
        other => panic!("{other:?}"),
    }
    assert!(!pdf.exists());
}

#[cfg(unix)]
#[test]
#[cfg_attr(miri, ignore)]
fn issue_1744_a_font_that_is_a_link_out_of_the_directory_is_unsafe() {
    let bytes = drawing(&[style("S1", "tiny.shx", "")]);
    let outside = scratch("outside");
    fs::write(outside.join("real.shx"), shx()).unwrap();
    let dir = scratch("link");
    std::os::unix::fs::symlink(outside.join("real.shx"), dir.join("tiny.shx")).unwrap();
    let (out, _) = plot("link", &bytes, Some(&dir));
    match out {
        Err(PvecConvertError::PlotFile(e)) => assert_eq!(e.code(), "plot-file-unsafe"),
        other => panic!("{other:?}"),
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1744_a_truetype_style_embeds_the_face_from_the_directory() {
    let bytes = drawing(&[style("S1", "arial.ttf", "")]);
    let dir = scratch("ttf");
    fs::copy("fonts/LibviprsLatin-Regular.ttf", dir.join("arial.ttf")).unwrap();
    let (out, pdf) = plot("ttf", &bytes, Some(&dir));
    let out = out.unwrap();
    assert!(
        !out.notes.iter().any(|n| n.starts_with("font-substituted")),
        "{:?}",
        out.notes
    );
    let o = ops(&pdf);
    assert_eq!(count(&o, "Tj"), 1);
    let doc = Document::load(&pdf).unwrap();
    let id = doc.get_pages()[&1];
    let fonts = doc.get_page_fonts(id).unwrap();
    assert_eq!(fonts.len(), 1);
    let font = fonts.values().next().unwrap();
    let base =
        String::from_utf8_lossy(font.get(b"BaseFont").unwrap().as_name().unwrap()).into_owned();
    assert!(base.ends_with("arial"), "{base}");
    let descriptor = doc
        .get_dictionary(font.get(b"FontDescriptor").unwrap().as_reference().unwrap())
        .unwrap();
    assert!(descriptor.has(b"FontFile2"), "the face is embedded");
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1744_a_missing_truetype_face_is_noted() {
    let bytes = drawing(&[style("S1", "arial.ttf", "")]);
    let dir = scratch("ttfgone");
    let (out, pdf) = plot("ttfgone", &bytes, Some(&dir));
    let out = out.unwrap();
    assert!(
        out.notes
            .contains(&"font-substituted arial.ttf".to_string()),
        "{:?}",
        out.notes
    );
    assert_eq!(count(&ops(&pdf), "Tj"), 1);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1744_references_lists_the_fonts_and_where_each_was_found() {
    let bytes = drawing(&[
        style("S1", "tiny.shx", "bigf.shx"),
        style("S2", "gone.shx", ""),
    ]);
    let dir = fonts_dir("refs");
    let dest = dir.join("x.pdf");
    let p = PdfPlot::new(CadSource::Bytes(&bytes), &dest).fonts(&dir);
    let r = p.references().unwrap();
    let font = |name: &str| {
        r.files
            .iter()
            .find(|f| f.stored == name)
            .unwrap_or_else(|| panic!("{name}: {:?}", r.files))
    };
    assert_eq!(font("tiny.shx").kind, SupportKind::Font);
    assert!(font("tiny.shx").resolved.is_some());
    assert_eq!(font("bigf.shx").kind, SupportKind::BigFont);
    assert!(font("bigf.shx").resolved.is_none());
    assert!(font("gone.shx").resolved.is_none());
    assert!(
        r.notes.contains(&"font-substituted gone.shx".to_string()),
        "{:?}",
        r.notes
    );
    assert!(
        r.notes.contains(&"big-font-not-found bigf.shx".to_string()),
        "{:?}",
        r.notes
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1744_references_refuses_more_font_files_than_a_plot_takes() {
    let styles: Vec<TextStyle> = (0..70)
        .map(|n| style(&format!("S{n}"), &format!("f{n}.shx"), ""))
        .collect();
    let bytes = drawing(&styles);
    let dir = scratch("many");
    let dest = dir.join("x.pdf");
    let p = PdfPlot::new(CadSource::Bytes(&bytes), &dest).fonts(&dir);
    let r = p.references().unwrap();
    assert_eq!(
        r.first_error().map(|e| e.code()),
        Some("plot-file-too-many")
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1744_a_pmp_named_by_the_pc3_is_a_note() {
    use libviprs::cad::plot_files::{Pc3File, PlotDevice, load_pc3};
    use libviprs::pvec_convert::PlotSettings;
    let text = String::from_utf8(include_bytes!("../src/cad/default-pdf.pc3").to_vec()).unwrap();
    let text = text.replacen(
        "\"custom\" :",
        "\"pmp_file_name\" : \"HP-DesignJet.pmp\",\n  \"custom\" :",
        1,
    );
    let Pc3File::Json(pc3) = load_pc3(text.as_bytes()).unwrap() else {
        panic!()
    };
    let settings = PlotSettings {
        device: Some(PlotDevice::from_pc3(&pc3).unwrap()),
        ..PlotSettings::default()
    };
    let bytes = drawing(&[style("S1", "tiny.shx", "")]);
    let dir = scratch("pmp");
    let dest = dir.join("out.pdf");
    let out = PdfPlot::new(CadSource::Bytes(&bytes), &dest)
        .unit(SourceUnit::Millimeters)
        .view_profile(ViewProfile::print_profile("A3"))
        .layouts(["A3"])
        .plot_settings(settings)
        .convert_with::<AcadrustProvider>()
        .unwrap();
    assert!(
        out.notes
            .contains(&"pmp-not-read HP-DesignJet.pmp".to_string()),
        "{:?}",
        out.notes
    );
}
