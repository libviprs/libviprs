//! Issue #1793: a compiled SHX has one size cap whether it is read as a font or as a shape file.
//!
//! The SHX reader of acadrust refuses a file over 8 MiB, while the font cap here was 16 MiB and the
//! shape cap 8 MiB, so a 9 MiB file was `plot-file-unreadable` as a font and `plot-file-unrecognised`
//! as a shape file, and neither said it was too large. The cap is now one named constant for both,
//! and a TrueType face keeps its 16 MiB. Needs `--features pvec-convert`.

#![cfg(feature = "pvec-convert")]

use std::fs;
use std::path::{Path, PathBuf};

use acadrust::entities::Shape;
use acadrust::objects::ObjectType;
use acadrust::tables::TextStyle;
use acadrust::types::{Handle, Vector3};
use acadrust::{CadDocument, DwgWriter, EntityType};
use libviprs::cad::CadSource;
use libviprs::cad::plot_files::{
    MAX_PLOT_FONT_BYTES, MAX_PLOT_FONTS, MAX_PLOT_SHX_BYTES, load_shx_font,
};
use libviprs::pvec::dwg_acadrust::AcadrustProvider;
use libviprs::pvec::{SourceUnit, ViewProfile};
use libviprs::pvec_convert::PdfPlot;
use lopdf::Document;

const SHEET: &str = "Sheet A";
/// Points to a millimetre.
const PT: f64 = 72.0 / 25.4;

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("libviprs-1793-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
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

const MIB: usize = 1 << 20;

/// A shapes 1.0 file with the box as shape 1 and `fillers` more shapes of 4000 bytes each, which the
/// reader accepts (a shape may hold 4096) and which make the file as large as a real one.
fn shx_with_fillers(fillers: usize) -> Vec<u8> {
    let count = u16::try_from(fillers + 1).unwrap();
    let mut v = b"AutoCAD-86 shapes 1.0\r\n\x1a".to_vec();
    for n in [1u16, count, count] {
        v.extend_from_slice(&n.to_le_bytes());
    }
    let mut glyphs: Vec<Vec<u8>> =
        vec![[b"BOX\0".as_slice(), &[0x20, 0x24, 0x28, 0x2C, 0]].concat()];
    for _ in 0..fillers {
        let mut g = b"F\0".to_vec();
        g.resize(4000, 0);
        glyphs.push(g);
    }
    for (n, g) in glyphs.iter().enumerate() {
        v.extend_from_slice(&(n as u16 + 1).to_le_bytes());
        v.extend_from_slice(&(g.len() as u16).to_le_bytes());
    }
    for g in &glyphs {
        v.extend_from_slice(g);
    }
    v
}

fn fonts_dir(tag: &str, file: &[u8]) -> PathBuf {
    let d = scratch(&format!("{tag}-fonts"));
    fs::write(d.join("ltypeshp.shx"), file).unwrap();
    d
}

fn shape_drawing() -> Vec<u8> {
    drawing(|doc| {
        let style = shape_style(doc);
        let mut s = Shape::new();
        s.insertion_point = Vector3::new(50.0, 100.0, 0.0);
        s.size = 5.0;
        s.shape_number = 1;
        s.shape_name = "BOX".into();
        s.style_name = "LTSHAPES".into();
        s.style_handle = Some(style);
        s.relative_x_scale = 1.0;
        on_sheet(doc, EntityType::Shape(s));
    })
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1793_a_9_mib_shx_is_too_large_as_a_shape_file_and_says_so() {
    let big = shx_with_fillers(2300);
    assert!(big.len() > 8 * MIB && big.len() < 16 * MIB, "{}", big.len());
    let fonts = fonts_dir("nine", &big);
    let p = plot("nine", &shape_drawing(), Some(&fonts));
    assert!(segments(&p.ops).is_empty());
    assert!(
        p.notes
            .iter()
            .any(|n| n == "plot-file-too-large ltypeshp.shx"),
        "{:?}",
        p.notes
    );
}

#[test]
fn issue_1793_a_9_mib_shx_is_too_large_as_a_font_and_says_so() {
    let err = load_shx_font(&shx_with_fillers(2300)).unwrap_err();
    assert_eq!(err.code(), "plot-file-too-large");
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1793_a_7_mib_shx_still_draws_as_a_shape_and_loads_as_a_font() {
    let ok = shx_with_fillers(1900);
    assert!(ok.len() > 7 * MIB && ok.len() < 8 * MIB, "{}", ok.len());
    assert!(load_shx_font(&ok).is_ok());
    let fonts = fonts_dir("seven", &ok);
    let p = plot("seven", &shape_drawing(), Some(&fonts));
    assert_eq!(segments(&p.ops).len(), 4, "{:?}", p.notes);
}

#[test]
#[cfg_attr(miri, ignore)] // reads src/cad/plot_files.rs, which Miri isolation blocks
fn issue_1793_the_caps_are_named_once_and_documented() {
    assert_eq!(MAX_PLOT_SHX_BYTES, 8 * MIB);
    assert_eq!(MAX_PLOT_SHX_BYTES, acadrust::shx::MAX_FILE_BYTES);
    assert_eq!(MAX_PLOT_FONT_BYTES, 16 * MIB);
    assert_eq!(MAX_PLOT_FONTS, 64);
    let src = fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/cad/plot_files.rs"
    ))
    .unwrap();
    for needle in ["MAX_PLOT_SHX_BYTES", "shape file", "128 MiB"] {
        assert!(src.contains(needle), "plot_files.rs documents {needle}");
    }
}
