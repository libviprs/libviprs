#![cfg(feature = "pvec-convert")]

use std::fs;

use acadrust::entities::{Underlay, UnderlayDefinition, UnderlayType};
use acadrust::objects::ObjectType;
use acadrust::plot_style::PlotStyleTable;
use acadrust::types::Vector3;
use acadrust::{CadDocument, DwgWriter, EntityType};
use libviprs::cad::CadSource;
use libviprs::pvec::dwg_acadrust::AcadrustProvider;
use libviprs::pvec::{SourceUnit, ViewProfile};
use libviprs::pvec_convert::PdfPlot;
use lopdf::content::Operation;
use lopdf::{Dictionary, Document, Object, Stream, dictionary};

const SHEET: &str = "Sheet A";

struct Plotted {
    notes: Vec<String>,
    ops: Vec<Operation>,
}

impl Plotted {
    fn noted(&self) -> bool {
        self.notes
            .iter()
            .any(|n| n == "underlay-content-not-drawn page.pdf")
    }

    fn count(&self, operators: &[&str]) -> usize {
        self.ops
            .iter()
            .filter(|o| operators.contains(&o.operator.as_str()))
            .count()
    }
}

fn plot_page(
    tag: &str,
    content: &str,
    resources: impl FnOnce(&mut Document) -> Dictionary,
) -> Plotted {
    let mut doc = Document::with_version("1.5");
    let pages = doc.new_object_id();
    let resources = resources(&mut doc);
    let contents = doc.add_object(Stream::new(dictionary! {}, content.as_bytes().to_vec()));
    let page = doc.add_object(dictionary! {
        "Type" => "Page",
        "Parent" => pages,
        "MediaBox" => vec![0.into(), 0.into(), 100.into(), 100.into()],
        "Contents" => contents,
        "Resources" => resources,
    });
    doc.objects.insert(
        pages,
        Object::Dictionary(
            dictionary! {"Type" => "Pages", "Kids" => vec![page.into()], "Count" => 1},
        ),
    );
    let catalog = doc.add_object(dictionary! {"Type" => "Catalog", "Pages" => pages});
    doc.trailer.set("Root", catalog);
    let dir = std::env::temp_dir().join(format!("libviprs-1844-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    doc.save(dir.join("page.pdf")).unwrap();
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
    let mut def = UnderlayDefinition::pdf("page.pdf", "1");
    def.handle = doc.allocate_handle();
    let handle = def.handle;
    doc.objects
        .insert(handle, ObjectType::UnderlayDefinition(def));
    let mut e = Underlay::new(UnderlayType::Pdf);
    e.definition_handle = handle;
    e.insertion_point = Vector3::new(50.0, 50.0, 0.0);
    e.set_scale(1.0);
    doc.add_entity_to_layout(EntityType::Underlay(e), SHEET)
        .expect("underlay");
    let bytes = DwgWriter::write_to_vec(&doc).expect("write");
    let dest = dir.join("out.pdf");
    let out = PdfPlot::new(CadSource::Bytes(&bytes), &dest)
        .unit(SourceUnit::Millimeters)
        .view_profile(ViewProfile::print_profile(SHEET))
        .layouts([SHEET])
        .underlays(dir)
        .texts(true)
        .fills(true)
        .plot_style_table(PlotStyleTable::identity("own.ctb"))
        .convert_with::<AcadrustProvider>()
        .unwrap_or_else(|e| panic!("the sheet plots: {e:?}"));
    let pdf = Document::load(&dest).unwrap();
    let ops = pdf
        .get_and_decode_page_content(pdf.get_pages()[&1])
        .unwrap()
        .operations;
    Plotted {
        notes: out.notes,
        ops,
    }
}

fn type1(doc: &mut Document) -> Object {
    doc.add_object(dictionary! {"Type" => "Font", "Subtype" => "Type1", "BaseFont" => "Helvetica"})
        .into()
}

fn shading_pattern(doc: &mut Document, shading: Object) -> Object {
    doc.add_object(dictionary! {"PatternType" => 2, "Shading" => shading})
        .into()
}

const FILLS: [&str; 3] = ["f", "f*", "B"];

#[test]
#[cfg_attr(miri, ignore)]
fn i1844_a_soft_masked_fill_is_left_out_with_its_note() {
    let p = plot_page("smask", "/GS1 gs 1 0 0 rg 10 10 60 60 re f", |doc| {
        let mask = doc.add_object(Stream::new(
            dictionary! {"Type" => "XObject", "Subtype" => "Form",
            "BBox" => vec![0.into(), 0.into(), 100.into(), 100.into()],
            "Group" => dictionary! {"S" => "Transparency", "CS" => "DeviceGray"}},
            b"0.5 g 0 0 100 100 re f".to_vec(),
        ));
        let state = doc.add_object(dictionary! {
            "Type" => "ExtGState",
            "SMask" => dictionary! {"Type" => "Mask", "S" => "Luminosity", "G" => mask},
        });
        dictionary! {"ExtGState" => dictionary! {"GS1" => state}}
    });
    assert!(p.noted(), "{:?}", p.notes);
    assert_eq!(p.count(&FILLS), 0, "{:?}", p.ops);
}

#[test]
#[cfg_attr(miri, ignore)]
fn i1844_text_in_a_font_with_no_unicode_map_is_left_out_with_its_note() {
    let p = plot_page("fonts", "BT /F1 12 Tf 10 10 Td <00410042> Tj ET", |doc| {
        let cid = doc.add_object(dictionary! {
            "Type" => "Font", "Subtype" => "CIDFontType2", "BaseFont" => "ABCDEF+Body",
            "CIDSystemInfo" => dictionary! {
                "Registry" => Object::string_literal("Adobe"),
                "Ordering" => Object::string_literal("Identity"),
                "Supplement" => 0,
            },
        });
        let font = doc.add_object(dictionary! {
            "Type" => "Font", "Subtype" => "Type0", "BaseFont" => "ABCDEF+Body",
            "Encoding" => "Identity-H", "DescendantFonts" => vec![cid.into()],
        });
        dictionary! {"Font" => dictionary! {"F1" => font}}
    });
    assert!(p.noted(), "{:?}", p.notes);
    assert_eq!(p.count(&["Tj", "TJ"]), 0, "{:?}", p.ops);
}

#[test]
#[cfg_attr(miri, ignore)]
fn i1844_text_in_a_type3_font_is_left_out_with_its_note() {
    let p = plot_page("type3", "BT /F1 12 Tf 10 10 Td (A) Tj ET", |doc| {
        let font = doc.add_object(dictionary! {
            "Type" => "Font", "Subtype" => "Type3",
            "FontBBox" => vec![0.into(), 0.into(), 1.into(), 1.into()],
            "FontMatrix" => vec![1.into(), 0.into(), 0.into(), 1.into(), 0.into(), 0.into()],
            "CharProcs" => dictionary! {},
            "Encoding" => dictionary! {"Type" => "Encoding", "Differences" => vec![65.into(), "a".into()]},
            "FirstChar" => 65, "LastChar" => 65, "Widths" => vec![1.into()],
        });
        dictionary! {"Font" => dictionary! {"F1" => font}}
    });
    assert!(p.noted(), "{:?}", p.notes);
    assert_eq!(p.count(&["Tj", "TJ"]), 0, "{:?}", p.ops);
}

#[test]
#[cfg_attr(miri, ignore)]
fn i1844_text_shown_with_no_font_selected_is_left_out_with_its_note() {
    let p = plot_page("no-tf", "BT 10 10 Td (A) Tj ET", |_| dictionary! {});
    assert!(p.noted(), "{:?}", p.notes);
    assert_eq!(p.count(&["Tj", "TJ"]), 0, "{:?}", p.ops);
}

#[test]
#[cfg_attr(miri, ignore)]
fn i1844_a_fill_under_a_glyph_clip_says_so() {
    let p = plot_page(
        "glyph-clip",
        "q BT 7 Tr /F1 40 Tf 10 10 Td (A) Tj ET 1 0 0 rg 0 0 100 100 re f Q",
        |doc| {
            let font = type1(doc);
            dictionary! {"Font" => dictionary! {"F1" => font}}
        },
    );
    assert!(p.noted(), "{:?}", p.notes);
}

#[test]
#[cfg_attr(miri, ignore)]
fn i1844_a_mesh_shading_fill_is_left_out_with_its_note() {
    let p = plot_page("mesh", "/Pattern cs /P1 scn 0 0 100 100 re f", |doc| {
        let mesh = doc.add_object(Stream::new(
            dictionary! {"ShadingType" => 4, "ColorSpace" => "DeviceRGB",
            "BitsPerCoordinate" => 8, "BitsPerComponent" => 8, "BitsPerFlag" => 8,
            "Decode" => vec![0.into(), 100.into(), 0.into(), 100.into(),
                0.into(), 1.into(), 0.into(), 1.into(), 0.into(), 1.into()]},
            vec![
                0, 0, 0, 255, 0, 0, 0, 255, 0, 255, 0, 0, 0, 128, 255, 0, 0, 255,
            ],
        ));
        let pattern = shading_pattern(doc, mesh.into());
        dictionary! {"Pattern" => dictionary! {"P1" => pattern}}
    });
    assert!(p.noted(), "{:?}", p.notes);
    assert_eq!(p.count(&FILLS), 0, "{:?}", p.ops);
}

#[test]
#[cfg_attr(miri, ignore)]
fn i1844_a_function_shading_fill_is_left_out_with_its_note() {
    let p = plot_page("function", "/Pattern cs /P1 scn 0 0 100 100 re f", |doc| {
        let shading = dictionary! {
            "ShadingType" => 1, "ColorSpace" => "DeviceRGB",
            "Domain" => vec![0.into(), 1.into(), 0.into(), 1.into()],
            "Function" => dictionary! {
                "FunctionType" => 2, "Domain" => vec![0.into(), 1.into()],
                "C0" => vec![1.into(), 0.into(), 0.into()],
                "C1" => vec![0.into(), 0.into(), 1.into()], "N" => 1,
            },
        };
        let pattern = shading_pattern(doc, shading.into());
        dictionary! {"Pattern" => dictionary! {"P1" => pattern}}
    });
    assert!(p.noted(), "{:?}", p.notes);
    assert_eq!(p.count(&FILLS), 0, "{:?}", p.ops);
}

#[test]
#[cfg_attr(miri, ignore)]
fn i1844_a_plain_fill_and_plain_text_need_no_note() {
    let p = plot_page(
        "control",
        "1 0 0 rg 10 10 60 60 re f BT /F1 12 Tf 10 80 Td (hello) Tj ET",
        |doc| {
            let font = type1(doc);
            dictionary! {"Font" => dictionary! {"F1" => font}}
        },
    );
    assert!(!p.noted(), "{:?}", p.notes);
    assert!(p.count(&FILLS) > 0, "{:?}", p.ops);
}
