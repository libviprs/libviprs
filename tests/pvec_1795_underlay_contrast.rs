//! Issue #1795: underlay contrast (group 281, 20 to 100, 100 leaves the page alone), and what the
//! committed fixture page holds. The curve is a pin until an AutoCAD plot of an adjusted underlay
//! arrives (Q3 of the EPIC D spec): lowering contrast moves each colour toward the paper's white by
//! `(100 - c) / 100`, before the fade. Needs `--features pvec-convert`.

#![cfg(feature = "pvec-convert")]

use std::fs;
use std::path::{Path, PathBuf};

use acadrust::entities::{Underlay, UnderlayDefinition, UnderlayType};
use acadrust::objects::ObjectType;
use acadrust::plot_style::PlotStyleTable;
use acadrust::types::Vector3;
use acadrust::{CadDocument, DwgWriter, EntityType};
use libviprs::cad::CadSource;
use libviprs::pvec::dwg_acadrust::AcadrustProvider;
use libviprs::pvec::{SourceUnit, ViewProfile};
use libviprs::pvec_convert::PdfPlot;
use lopdf::content::{Content, Operation};
use lopdf::{Document, Object, Stream, dictionary};

const SHEET: &str = "Sheet A";

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("libviprs-1795-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

fn rg(r: f64, g: f64, b: f64) -> Operation {
    Operation::new("RG", vec![r.into(), g.into(), b.into()])
}

fn stroke(from: [i64; 2], to: [i64; 2]) -> Vec<Operation> {
    vec![
        Operation::new("m", vec![from[0].into(), from[1].into()]),
        Operation::new("l", vec![to[0].into(), to[1].into()]),
        Operation::new("S", vec![]),
    ]
}

/// A one-page PDF, 200 by 200 points, with the operations given, and optional content when asked.
fn write_pdf(dir: &Path, name: &str, operations: Vec<Operation>, layers: bool) {
    let mut doc = Document::with_version("1.5");
    let pages = doc.new_object_id();
    let content = Content { operations };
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
    let mut catalog = dictionary! { "Type" => "Catalog", "Pages" => pages };
    if layers {
        let layer = doc
            .add_object(dictionary! { "Type" => "OCG", "Name" => Object::string_literal("Walls") });
        catalog.set(
            "OCProperties",
            dictionary! {
                "OCGs" => vec![layer.into()],
                "D" => dictionary! { "ON" => vec![layer.into()] },
            },
        );
    }
    let root = doc.add_object(catalog);
    doc.trailer.set("Root", root);
    doc.save(dir.join(name)).unwrap();
}

/// A drawing with an A3 sheet and whatever `fill` puts on it.
fn drawing(fill: impl FnOnce(&mut CadDocument)) -> Vec<u8> {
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
    fill(&mut doc);
    DwgWriter::write_to_vec(&doc).expect("write")
}

/// A PDF underlay of page 1 of `file` at (50, 50), scale 1, put on the sheet.
fn add_underlay(doc: &mut CadDocument, file: &str, set: impl FnOnce(&mut Underlay)) {
    let mut def = UnderlayDefinition::pdf(file, "1");
    def.handle = doc.allocate_handle();
    let handle = def.handle;
    doc.objects
        .insert(handle, ObjectType::UnderlayDefinition(def));
    let mut e = Underlay::new(UnderlayType::Pdf);
    e.definition_handle = handle;
    e.insertion_point = Vector3::new(50.0, 50.0, 0.0);
    e.set_scale(1.0);
    set(&mut e);
    doc.add_entity_to_layout(EntityType::Underlay(e), SHEET)
        .expect("underlay");
}

/// The notes of the plot, the stroke colours it drew (each as 0 to 1 red, green and blue) and the
/// number of strokes.
fn plot(tag: &str, dir: &Path, bytes: &[u8]) -> (Vec<String>, Vec<[f64; 3]>, usize) {
    let dest = dir.join(format!("{tag}.pdf"));
    let out = PdfPlot::new(CadSource::Bytes(bytes), &dest)
        .unit(SourceUnit::Millimeters)
        .view_profile(ViewProfile::print_profile(SHEET))
        .layouts([SHEET])
        .underlays(dir)
        .plot_style_table(PlotStyleTable::identity("own.ctb"))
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
    let (mut colours, mut strokes) = (Vec::new(), 0);
    for o in &ops {
        match o.operator.as_str() {
            "RG" => colours.push([
                real(&o.operands[0]),
                real(&o.operands[1]),
                real(&o.operands[2]),
            ]),
            "G" => {
                let g = real(&o.operands[0]);
                colours.push([g, g, g]);
            }
            "S" | "s" => strokes += 1,
            _ => {}
        }
    }
    (out.notes, colours, strokes)
}

fn near(c: [f64; 3], want: [f64; 3]) -> bool {
    c.iter().zip(want).all(|(a, b)| (a - b).abs() < 0.02)
}

fn has(colours: &[[f64; 3]], want: [f64; 3]) -> bool {
    colours.iter().any(|c| near(*c, want))
}

fn mid_page(dir: &Path) {
    let mut ops = vec![rg(0.75, 0.25, 0.5)];
    ops.extend(stroke([0, 0], [100, 0]));
    write_pdf(dir, "under.pdf", ops, false);
}

fn colour_with(tag: &str, set: impl FnOnce(&mut Underlay)) -> Vec<[f64; 3]> {
    let dir = scratch(tag);
    mid_page(&dir);
    let bytes = drawing(|d| add_underlay(d, "under.pdf", set));
    plot(tag, &dir, &bytes).1
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1795_contrast_100_leaves_the_page_colours_alone() {
    let c = colour_with("c100", |e| e.contrast = 100);
    assert!(has(&c, [0.75, 0.25, 0.5]), "{c:?}");
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1795_contrast_50_moves_each_colour_half_way_to_white() {
    let c = colour_with("c50", |e| e.contrast = 50);
    assert!(has(&c, [0.875, 0.625, 0.75]), "{c:?}");
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1795_contrast_goes_before_the_fade() {
    // 0.75 -> 0.875 by contrast, then 50 percent of the way to white: 0.9375.
    let c = colour_with("c50f50", |e| {
        e.contrast = 50;
        e.set_fade(50);
    });
    assert!(has(&c, [0.9375, 0.8125, 0.875]), "{c:?}");
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1795_contrast_below_20_is_taken_as_20() {
    let c = colour_with("c0", |e| e.contrast = 0);
    assert!(has(&c, [0.95, 0.85, 0.9]), "{c:?}");
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1795_contrast_is_applied_after_monochrome() {
    // Red is 0.299 by luminance; contrast 50 puts the grey half way to white.
    let dir = scratch("cmono");
    red_page_mono(&dir);
    let bytes = drawing(|d| {
        add_underlay(d, "under.pdf", |e| {
            e.set_monochrome(true);
            e.contrast = 50;
        });
    });
    let c = plot("cmono", &dir, &bytes).1;
    assert!(has(&c, [0.6495, 0.6495, 0.6495]), "{c:?}");
}

fn red_page_mono(dir: &Path) {
    let mut ops = vec![rg(1.0, 0.0, 0.0)];
    ops.extend(stroke([0, 0], [100, 0]));
    write_pdf(dir, "under.pdf", ops, false);
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1795_the_fixture_dxf_files_carry_contrast_and_fade() {
    let dir =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/attachments/underlays");
    let read = |name: &str| {
        let doc = acadrust::DxfReader::from_file(dir.join(name))
            .and_then(acadrust::DxfReader::read)
            .expect("the fixture reads");
        doc.entities()
            .find_map(|e| match e {
                EntityType::Underlay(u) => Some((u.contrast, u.fade, u.is_monochrome())),
                _ => None,
            })
            .expect("an underlay")
    };
    assert_eq!(read("underlay-pdf-contrast-001.dxf"), (80, 30, false));
    assert_eq!(read("underlay-pdf-content-001.dxf"), (100, 0, false));
    assert_eq!(read("underlay-pdf-mono-001.dxf"), (100, 0, true));
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1795_the_fixture_page_draws_its_strokes_and_says_what_it_leaves_out() {
    // underlay-page-002.pdf: a red box (4 sides as one closed path), a blue filled square, text, a
    // 2 x 2 image and a green stroke in the optional content layer Notes. This plot has texts and
    // fills off, so the note stays for them (#1806 draws them when they are on), and the layers are
    // not applied: the plot says both.
    let dir = scratch("fixture-page");
    let fixtures =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/attachments/underlays");
    fs::copy(
        fixtures.join("underlay-page-002.pdf"),
        dir.join("underlay-page-002.pdf"),
    )
    .unwrap();
    let bytes = drawing(|d| add_underlay(d, "underlay-page-002.pdf", |_| {}));
    let (notes, colours, strokes) = plot("fixture-page", &dir, &bytes);
    assert_eq!(strokes, 2, "the red box and the green line: {colours:?}");
    assert!(
        has(&colours, [1.0, 0.0, 0.0]) && has(&colours, [0.0, 0.6, 0.0]),
        "{colours:?}"
    );
    assert!(
        notes
            .iter()
            .any(|n| n == "underlay-content-not-drawn underlay-page-002.pdf"),
        "{notes:?}"
    );
    assert!(
        notes
            .iter()
            .any(|n| n == "underlay-layers-not-applied underlay-page-002.pdf"),
        "{notes:?}"
    );
}
