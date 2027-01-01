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
    let d = std::env::temp_dir().join(format!("libviprs-1987-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

fn tiny_shx() -> Vec<u8> {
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

fn style(name: &str, font: &str) -> TextStyle {
    let mut s = TextStyle::new(name);
    s.font_file = font.into();
    s
}

fn drawing(runs: &[(TextStyle, &str)]) -> Vec<u8> {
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
    for (n, (s, value)) in runs.iter().enumerate() {
        let _ = doc.text_styles.add(s.clone());
        let mut t = Text::with_value(*value, Vector3::new(20.0, 20.0 + 40.0 * n as f64, 0.0))
            .with_height(21.0);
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

fn letter_origins(o: &[Operation], long: f64) -> Vec<Vec<f64>> {
    let mut rows: Vec<(f64, Vec<f64>)> = Vec::new();
    for p in paths(o) {
        let (x0, x1) = p.iter().fold((f64::MAX, f64::MIN), |(lo, hi), q| {
            (lo.min(q[0]), hi.max(q[0]))
        });
        let (y0, y1) = p.iter().fold((f64::MAX, f64::MIN), |(lo, hi), q| {
            (lo.min(q[1]), hi.max(q[1]))
        });
        if !near(y1 - y0, long) || x1 - x0 > 1.5 * PT_PER_MM {
            continue;
        }
        match rows.iter_mut().find(|r| near(r.0, y0)) {
            Some(r) => {
                if !r.1.iter().any(|x| near(*x, x0)) {
                    r.1.push(x0);
                }
            }
            None => rows.push((y0, vec![x0])),
        }
    }
    rows.into_iter()
        .map(|(_, mut xs)| {
            xs.sort_by(f64::total_cmp);
            xs
        })
        .collect()
}

fn roman_runs(tag: &str, font: &str, fonts: Option<&Path>) -> (PdfPlotOutput, Vec<Operation>) {
    let bytes = drawing(&[(style("S1", font), "II"), (style("S1", font), "I I")]);
    let (out, pdf) = plot(tag, &bytes, fonts);
    (out.unwrap(), ops(&pdf))
}

fn assert_hershey_run(o: &[Operation], advance_of_i: f64) {
    assert_eq!(count(o, "Tj"), 0, "the text is strokes, not shown text");
    let rows = letter_origins(o, 21.0 * PT_PER_MM);
    assert_eq!(rows.len(), 2, "two runs of two letters I: {rows:?}");
    assert!(rows.iter().all(|r| r.len() == 2), "{rows:?}");
    let mut gaps: Vec<f64> = rows.iter().map(|r| r[1] - r[0]).collect();
    gaps.sort_by(f64::total_cmp);
    assert!(
        near(gaps[0], advance_of_i * PT_PER_MM),
        "II advances {advance_of_i} units: {gaps:?}"
    );
    assert!(
        near(gaps[1], (advance_of_i + 21.0) * PT_PER_MM),
        "I I advances an I and a 21 unit space: {gaps:?}"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1987_romans_without_a_font_file_is_set_in_the_built_in_hershey_face() {
    let dir = scratch("romans-empty");
    let (out, o) = roman_runs("romans-empty", "romans.shx", Some(&dir));
    assert_hershey_run(&o, 8.0);
    assert!(
        !out.notes.iter().any(|n| n.starts_with("font-substituted")),
        "{:?}",
        out.notes
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1987_romand_without_a_font_file_is_set_in_the_built_in_hershey_face() {
    let dir = scratch("romand-empty");
    let (out, o) = roman_runs("romand-empty", "ROMAND.SHX", Some(&dir));
    assert_hershey_run(&o, 9.0);
    assert!(
        !out.notes.iter().any(|n| n.starts_with("font-substituted")),
        "{:?}",
        out.notes
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1987_romans_without_any_fonts_directory_is_still_set_in_hershey() {
    let (_, o) = roman_runs("romans-nodir", "romans", None);
    assert_hershey_run(&o, 8.0);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1987_the_plot_notes_no_longer_report_romans_or_romand_as_substituted() {
    let dir = scratch("notes");
    let simplex = style("S1", "romans.shx");
    let duplex = style("S2", "ROMAND.SHX");
    let bytes = drawing(&[(simplex, "II"), (duplex, "II")]);
    let (out, _) = plot("notes", &bytes, Some(&dir));
    let out = out.unwrap();
    let lowered: Vec<String> = out.notes.iter().map(|n| n.to_ascii_lowercase()).collect();
    assert!(
        !lowered
            .iter()
            .any(|n| n.contains("romans.shx") || n.contains("romand.shx")),
        "{:?}",
        out.notes
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1987_a_real_romans_file_in_the_fonts_directory_wins() {
    let dir = scratch("real");
    fs::write(dir.join("ROMANS.SHX"), tiny_shx()).unwrap();
    let bytes = drawing(&[(style("S1", "romans.shx"), "LL")]);
    let (out, pdf) = plot("real", &bytes, Some(&dir));
    let out = out.unwrap();
    let o = ops(&pdf);
    assert_eq!(count(&o, "Tj"), 0);
    let tiny_strokes: Vec<_> = paths(&o)
        .into_iter()
        .filter(|p| p.len() == 3 && near(p[2][0] - p[1][0], 5.0 * PT_PER_MM * 2.1))
        .collect();
    assert_eq!(
        tiny_strokes.len(),
        2,
        "the file given drew both letters: {:?}",
        paths(&o)
    );
    assert!(
        !out.notes.iter().any(|n| n.starts_with("font-substituted")),
        "{:?}",
        out.notes
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1987_a_style_that_is_not_romans_or_romand_is_unaffected() {
    let dir = scratch("other");
    for (n, font) in ["romanc.shx", "gone.shx", "romans2.shx"]
        .into_iter()
        .enumerate()
    {
        let bytes = drawing(&[(style("S1", font), "II")]);
        let (out, pdf) = plot(&format!("other{n}"), &bytes, Some(&dir));
        let out = out.unwrap();
        assert!(
            out.notes.contains(&format!("font-substituted {font}")),
            "{font}: {:?}",
            out.notes
        );
        assert_eq!(
            count(&ops(&pdf), "Tj"),
            1,
            "{font} is still set in the built-in face"
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1987_the_acknowledgement_and_notice_are_beside_the_font_data() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/hershey");
    let ack = fs::read_to_string(root.join("HERSHEY-ACKNOWLEDGEMENT.txt")).unwrap();
    assert!(ack.contains("A. V. Hershey"));
    assert!(ack.contains("James Hurt"));
    let notice = fs::read_to_string(root.join("NOTICE")).unwrap();
    assert!(notice.contains(
        "Hershey Roman Simplex and Duplex, SHX-compatible stand-ins for ROMANS and ROMAND"
    ));
    for shx in ["romans.shx", "romand.shx"] {
        let bytes = fs::read(root.join(shx)).unwrap();
        assert!(bytes.starts_with(b"AutoCAD-86 shapes 1.0"), "{shx}");
        assert!(bytes.len() < 10_000, "{shx} is {} bytes", bytes.len());
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1987_the_readme_names_the_hershey_data_and_where_its_notice_lives() {
    let readme =
        fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("README.md")).unwrap();
    assert!(readme.contains("Hershey"));
    assert!(readme.contains("data/hershey/HERSHEY-ACKNOWLEDGEMENT.txt"));
}
