//! Issue #1742: a PDFUNDERLAY draws the page it names, from the directory the caller gives, placed by
//! its insertion point, scale and rotation. One that is switched off draws nothing and says nothing; a
//! file or page that is not there, and a DWF or DGN underlay, are notes. The PDF the drawing names is
//! written by the test, and so is the drawing. Needs `--features pvec-convert`.

#![cfg(feature = "pvec-convert")]

use std::fs;
use std::path::{Path, PathBuf};

use acadrust::entities::{Underlay, UnderlayDefinition, UnderlayType};
use acadrust::objects::ObjectType;
use acadrust::types::Vector3;
use acadrust::{CadDocument, DwgWriter, EntityType};
use libviprs::cad::CadSource;
use libviprs::pvec::dwg_acadrust::AcadrustProvider;
use libviprs::pvec::{SourceUnit, ViewProfile};
use libviprs::pvec_convert::PdfPlot;
use lopdf::content::{Content, Operation};
use lopdf::{Document, Object, Stream, dictionary};

const SHEET: &str = "Sheet A";
const PT_PER_MM: f64 = 72.0 / 25.4;

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("libviprs-1742u-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

/// A one-page PDF, 200 by 200 points, with one stroked line from (0, 0) to (100, 0).
fn write_pdf(dir: &Path) {
    let mut doc = Document::with_version("1.5");
    let pages = doc.new_object_id();
    let content = Content {
        operations: vec![
            Operation::new("m", vec![0.into(), 0.into()]),
            Operation::new("l", vec![100.into(), 0.into()]),
            Operation::new("S", vec![]),
        ],
    };
    let content = doc.add_object(Stream::new(dictionary! {}, content.encode().unwrap()));
    let page = doc.add_object(dictionary! {
        "Type" => "Page",
        "Parent" => pages,
        "Contents" => content,
        "MediaBox" => vec![0.into(), 0.into(), 200.into(), 200.into()],
    });
    doc.objects.insert(
        pages,
        Object::Dictionary(dictionary! {
            "Type" => "Pages", "Kids" => vec![page.into()], "Count" => 1,
        }),
    );
    let root = doc.add_object(dictionary! { "Type" => "Catalog", "Pages" => pages });
    doc.trailer.set("Root", root);
    doc.save(dir.join("under.pdf")).unwrap();
}

struct Under {
    kind: UnderlayType,
    file: &'static str,
    page: &'static str,
    on: bool,
    /// A rectangular clip of the page, opposite corners in page units, and whether it keeps the outside.
    clip: Option<([f64; 2], [f64; 2], bool)>,
}

fn drawing(u: &Under) -> Vec<u8> {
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
    l.plot_flags.print_lineweights = true;
    let mut def = match u.kind {
        UnderlayType::Pdf => UnderlayDefinition::pdf(u.file, u.page),
        UnderlayType::Dwf => UnderlayDefinition::dwf(u.file, u.page),
        UnderlayType::Dgn => UnderlayDefinition::dgn(u.file, u.page),
    };
    def.handle = doc.allocate_handle();
    let handle = def.handle;
    doc.objects
        .insert(handle, ObjectType::UnderlayDefinition(def));
    let mut e = Underlay::new(u.kind);
    e.definition_handle = handle;
    e.insertion_point = Vector3::new(50.0, 50.0, 0.0);
    e.set_scale(0.5);
    e.set_rotation_degrees(90.0);
    e.set_on(u.on);
    if let Some((lo, hi, inside_out)) = u.clip {
        e.set_rectangular_clip(
            acadrust::types::Vector2::new(lo[0], lo[1]),
            acadrust::types::Vector2::new(hi[0], hi[1]),
        );
        e.clip_inverted = inside_out;
    }
    doc.add_entity_to_layout(EntityType::Underlay(e), SHEET)
        .expect("underlay");
    DwgWriter::write_to_vec(&doc).expect("write")
}

/// The notes of the plot and the strokes it drew, as (x0, y0, x1, y1) in millimetres.
fn plot(tag: &str, u: &Under, files: bool) -> (Vec<String>, Vec<[f64; 4]>) {
    let dir = scratch(tag);
    if files {
        write_pdf(&dir);
    }
    let bytes = drawing(u);
    let dest = dir.join("out.pdf");
    let out = PdfPlot::new(CadSource::Bytes(&bytes), &dest)
        .unit(SourceUnit::Millimeters)
        .view_profile(ViewProfile::print_profile(SHEET))
        .layouts([SHEET])
        .underlays(&dir)
        .convert_with::<AcadrustProvider>()
        .unwrap_or_else(|e| panic!("the sheet plots: {e:?}"));
    let pdf = Document::load(&dest).unwrap();
    let ops = pdf
        .get_and_decode_page_content(pdf.get_pages()[&1])
        .unwrap()
        .operations;
    let real = |o: &Object| {
        o.as_float()
            .map(f64::from)
            .unwrap_or_else(|_| o.as_i64().unwrap() as f64)
    };
    let (mut strokes, mut at) = (Vec::new(), Vec::new());
    for o in &ops {
        match o.operator.as_str() {
            "m" => {
                at = vec![[
                    real(&o.operands[0]) / PT_PER_MM,
                    real(&o.operands[1]) / PT_PER_MM,
                ]]
            }
            "l" => at.push([
                real(&o.operands[0]) / PT_PER_MM,
                real(&o.operands[1]) / PT_PER_MM,
            ]),
            "S" => {
                if at.len() == 2 {
                    strokes.push([at[0][0], at[0][1], at[1][0], at[1][1]]);
                }
                at.clear();
            }
            _ => {}
        }
    }
    (out.notes, strokes)
}

fn pdf_under(page: &'static str, on: bool) -> Under {
    Under {
        kind: UnderlayType::Pdf,
        file: "C:\\Plans\\under.pdf",
        page,
        on,
        clip: None,
    }
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1742_a_pdf_underlay_page_is_placed_scaled_and_rotated() {
    // The page line (0, 0) to (100, 0) at scale 0.5, turned 90 degrees, from (50, 50): it runs
    // straight up from (50, 50) to (50, 100).
    let (notes, strokes) = plot("placed", &pdf_under("1", true), true);
    assert!(
        notes.iter().all(|n| !n.starts_with("underlay")),
        "{notes:?}"
    );
    assert_eq!(strokes.len(), 1, "{strokes:?}");
    let [x0, y0, x1, y1] = strokes[0];
    let near = |a: f64, b: f64| (a - b).abs() < 0.05;
    assert!(
        near(x0, 50.0) && near(y0, 50.0) && near(x1, 50.0) && near(y1, 100.0),
        "{:?}",
        strokes[0]
    );
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1742_an_underlay_that_is_off_draws_nothing_and_says_nothing() {
    let (notes, strokes) = plot("off", &pdf_under("1", false), true);
    assert!(strokes.is_empty(), "{strokes:?}");
    assert!(
        notes.iter().all(|n| !n.starts_with("underlay")),
        "{notes:?}"
    );
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1742_a_missing_file_is_a_note_with_the_stored_name() {
    let (notes, strokes) = plot("nofile", &pdf_under("1", true), false);
    assert!(strokes.is_empty());
    assert!(
        notes.iter().any(|n| n == "underlay-not-found under.pdf"),
        "{notes:?}"
    );
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1742_a_missing_page_is_a_note_with_the_page() {
    let (notes, strokes) = plot("nopage", &pdf_under("7", true), true);
    assert!(strokes.is_empty());
    assert!(
        notes
            .iter()
            .any(|n| n == "underlay-page-not-found under.pdf 7"),
        "{notes:?}"
    );
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1742_a_dwf_or_dgn_underlay_is_a_note_with_its_file() {
    let dwf = Under {
        kind: UnderlayType::Dwf,
        file: "plan.dwf",
        page: "Sheet1",
        on: true,
        clip: None,
    };
    let (notes, _) = plot("dwf", &dwf, true);
    assert!(
        notes.iter().any(|n| n == "underlay-dwf-not-drawn plan.dwf"),
        "{notes:?}"
    );
    let dgn = Under {
        kind: UnderlayType::Dgn,
        file: "plan.dgn",
        page: "Default",
        on: true,
        clip: None,
    };
    let (notes, _) = plot("dgn", &dgn, true);
    assert!(
        notes.iter().any(|n| n == "underlay-dgn-not-drawn plan.dgn"),
        "{notes:?}"
    );
}

fn clipped(tag: &str, inverted: bool) -> Vec<[f64; 4]> {
    let u = Under {
        clip: Some(([-10.0, -10.0], [50.0, 10.0], inverted)),
        ..pdf_under("1", true)
    };
    plot(tag, &u, true).1
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1742_a_clip_keeps_what_is_inside_it() {
    // The page line runs (0, 0) to (100, 0); the clip keeps x up to 50. At scale 0.5 turned 90 degrees
    // from (50, 50) that is the line from (50, 50) to (50, 75).
    let strokes = clipped("clip-in", false);
    assert_eq!(strokes.len(), 1, "{strokes:?}");
    let [x0, y0, x1, y1] = strokes[0];
    let near = |a: f64, b: f64| (a - b).abs() < 0.05;
    assert!(
        near(x0, 50.0) && near(y0, 50.0) && near(x1, 50.0) && near(y1, 75.0),
        "{:?}",
        strokes[0]
    );
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1742_an_inverted_clip_keeps_what_is_outside_it() {
    let strokes = clipped("clip-out", true);
    assert_eq!(strokes.len(), 1, "{strokes:?}");
    let [x0, y0, x1, y1] = strokes[0];
    let near = |a: f64, b: f64| (a - b).abs() < 0.05;
    assert!(
        near(x0, 50.0) && near(y0, 75.0) && near(x1, 50.0) && near(y1, 100.0),
        "{:?}",
        strokes[0]
    );
}
