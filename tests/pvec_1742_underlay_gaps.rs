//! Issue #1742, the gaps after the first underlay commit: the page's own stroke colours, fade and
//! monochrome, the notes for point clouds and coordination models, the PDF's optional content (the
//! layers an underlay's ULAYERS would set), and the limits an underlay is read under. The PDFs the
//! drawings name are written by the test, and so are the drawings. Needs `--features pvec-convert`.

#![cfg(feature = "pvec-convert")]

use std::fs;
use std::path::{Path, PathBuf};

use acadrust::entities::extended_entity::{
    CoordinationModelData, ExtendedEntity, ExtendedEntityData, PointCloudData, PointCloudExData,
};
use acadrust::entities::{EntityCommon, Underlay, UnderlayDefinition, UnderlayType};
use acadrust::objects::{
    ClassObject, ClassObjectData, NavisworksModelDefinition, ObjectType, PointCloudDefinition,
};
use acadrust::plot_style::PlotStyleTable;
use acadrust::types::Vector3;
use acadrust::{CadDocument, DwgWriter, EntityType, Handle};
use libviprs::cad::CadSource;
use libviprs::pvec::dwg_acadrust::AcadrustProvider;
use libviprs::pvec::{SourceUnit, ViewProfile};
use libviprs::pvec_convert::PdfPlot;
use lopdf::content::{Content, Operation};
use lopdf::{Document, Object, Stream, dictionary};

const SHEET: &str = "Sheet A";

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("libviprs-1742g-{tag}-{}", std::process::id()));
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

fn red_page(dir: &Path) {
    let mut ops = vec![rg(1.0, 0.0, 0.0)];
    ops.extend(stroke([0, 0], [100, 0]));
    write_pdf(dir, "under.pdf", ops, false);
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1742_a_page_stroke_keeps_its_own_colour() {
    let dir = scratch("colour");
    let mut ops = vec![rg(1.0, 0.0, 0.0)];
    ops.extend(stroke([0, 0], [100, 0]));
    ops.push(rg(0.0, 0.0, 1.0));
    ops.extend(stroke([0, 20], [100, 20]));
    write_pdf(&dir, "under.pdf", ops, false);
    let bytes = drawing(|d| add_underlay(d, "C:\\Plans\\under.pdf", |_| {}));
    let (_, colours, strokes) = plot("colour", &dir, &bytes);
    assert_eq!(strokes, 2, "{colours:?}");
    assert!(
        has(&colours, [1.0, 0.0, 0.0]),
        "red is missing: {colours:?}"
    );
    assert!(
        has(&colours, [0.0, 0.0, 1.0]),
        "blue is missing: {colours:?}"
    );
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1742_fade_moves_a_colour_toward_white() {
    // Fade 50 puts a red stroke half way to white: 255, 128, 128.
    let dir = scratch("fade");
    red_page(&dir);
    let bytes = drawing(|d| add_underlay(d, "under.pdf", |e| e.set_fade(50)));
    let (_, colours, _) = plot("fade", &dir, &bytes);
    assert!(has(&colours, [1.0, 0.5, 0.5]), "{colours:?}");
    assert!(!has(&colours, [1.0, 0.0, 0.0]), "{colours:?}");
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1742_a_fade_of_zero_leaves_the_colour_alone() {
    let dir = scratch("nofade");
    red_page(&dir);
    let bytes = drawing(|d| add_underlay(d, "under.pdf", |e| e.set_fade(0)));
    let (_, colours, _) = plot("nofade", &dir, &bytes);
    assert!(has(&colours, [1.0, 0.0, 0.0]), "{colours:?}");
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1742_monochrome_turns_a_colour_into_its_luminance() {
    // Red is 0.299 of white by luminance (Rec. 601): a grey of 76.
    let dir = scratch("mono");
    red_page(&dir);
    let bytes = drawing(|d| add_underlay(d, "under.pdf", |e| e.set_monochrome(true)));
    let (_, colours, _) = plot("mono", &dir, &bytes);
    assert!(has(&colours, [0.299, 0.299, 0.299]), "{colours:?}");
    assert!(!has(&colours, [1.0, 0.0, 0.0]), "{colours:?}");
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1742_a_pdf_with_layers_says_its_layer_overrides_are_not_applied() {
    let dir = scratch("layers");
    let mut ops = vec![rg(0.0, 0.0, 0.0)];
    ops.extend(stroke([0, 0], [100, 0]));
    write_pdf(&dir, "under.pdf", ops, true);
    let bytes = drawing(|d| add_underlay(d, "under.pdf", |_| {}));
    let (notes, _, strokes) = plot("layers", &dir, &bytes);
    assert_eq!(strokes, 1, "the page is still drawn, every layer on");
    assert!(
        notes
            .iter()
            .any(|n| n == "underlay-layers-not-applied under.pdf"),
        "{notes:?}"
    );
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1742_a_pdf_without_layers_has_nothing_to_say_about_them() {
    let dir = scratch("nolayers");
    red_page(&dir);
    let bytes = drawing(|d| add_underlay(d, "under.pdf", |_| {}));
    let (notes, _, _) = plot("nolayers", &dir, &bytes);
    assert!(
        notes.iter().all(|n| !n.starts_with("underlay-layers")),
        "{notes:?}"
    );
}

fn extended(doc: &mut CadDocument, data: ExtendedEntityData) {
    let e = ExtendedEntity {
        common: EntityCommon::new(),
        data,
    };
    doc.add_entity_to_layout(EntityType::Extended(Box::new(e)), SHEET)
        .expect("entity");
}

fn point_cloud(files: Vec<String>) -> PointCloudData {
    let o = Vector3::new(0.0, 0.0, 0.0);
    PointCloudData {
        class_version: 2,
        origin: o,
        saved_filename: String::new(),
        source_files: files,
        extents_min: o,
        extents_max: Vector3::new(10.0, 10.0, 10.0),
        point_count: 1,
        ucs_name: String::new(),
        ucs_origin: o,
        ucs_x_direction: Vector3::new(1.0, 0.0, 0.0),
        ucs_y_direction: Vector3::new(0.0, 1.0, 0.0),
        ucs_z_direction: Vector3::new(0.0, 0.0, 1.0),
        definition_handle: Handle::NULL,
        reactor_handle: Handle::NULL,
        show_intensity: false,
        intensity_scheme: 0,
        minimum_intensity: 0.0,
        maximum_intensity: 0.0,
        low_intensity_threshold: 0.0,
        high_intensity_threshold: 0.0,
        show_clipping: false,
        clippings: Vec::new(),
    }
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1742_a_point_cloud_is_a_note_with_its_file() {
    let dir = scratch("cloud");
    let bytes = drawing(|d| {
        extended(
            d,
            ExtendedEntityData::PointCloud(point_cloud(vec!["C:\\Scans\\site.rcp".into()])),
        );
    });
    let (notes, _, strokes) = plot("cloud", &dir, &bytes);
    assert_eq!(strokes, 0);
    assert!(
        notes.iter().any(|n| n == "pointcloud-not-drawn site.rcp"),
        "{notes:?}"
    );
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1742_a_point_cloud_ex_names_the_file_of_its_definition() {
    let dir = scratch("cloudex");
    let bytes = drawing(|d| {
        let mut def = ClassObject::new(ClassObjectData::PointCloudDefinitionEx(
            PointCloudDefinition {
                source_filename: "D:\\Scans\\hall.rcs".into(),
                is_loaded: true,
                ..PointCloudDefinition::default()
            },
        ));
        def.handle = d.allocate_handle();
        let handle = def.handle;
        d.objects.insert(handle, ObjectType::ClassObject(def));
        let mut data: PointCloudExData = ex_data();
        data.definition_handle = handle;
        extended(d, ExtendedEntityData::PointCloudEx(data));
    });
    let (notes, _, _) = plot("cloudex", &dir, &bytes);
    assert!(
        notes.iter().any(|n| n == "pointcloud-not-drawn hall.rcs"),
        "{notes:?}"
    );
}

fn ex_data() -> PointCloudExData {
    let o = Vector3::new(0.0, 0.0, 0.0);
    PointCloudExData {
        class_version: 1,
        extents_min: o,
        extents_max: Vector3::new(10.0, 10.0, 10.0),
        ucs_origin: o,
        ucs_x_direction: Vector3::new(1.0, 0.0, 0.0),
        ucs_y_direction: Vector3::new(0.0, 1.0, 0.0),
        ucs_z_direction: Vector3::new(0.0, 0.0, 1.0),
        locked: false,
        definition_handle: Handle::NULL,
        reactor_handle: Handle::NULL,
        name: String::new(),
        show_intensity: false,
        show_cropping: false,
        hidden_scans: Vec::new(),
        hidden_regions: Vec::new(),
        stylization_type: 0,
        intensity_color_scheme: String::new(),
        current_color_scheme: String::new(),
        classification_color_scheme: String::new(),
        elevation_min: 0.0,
        elevation_max: 0.0,
        intensity_min: 0,
        intensity_max: 0,
        intensity_out_of_range_behavior: 0,
        elevation_out_of_range_behavior: 0,
        elevation_apply_to_fixed_range: false,
        intensity_as_gradient: false,
        elevation_as_gradient: false,
        croppings: Vec::new(),
    }
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1742_a_coordination_model_is_a_note_with_its_file() {
    let dir = scratch("nwd");
    let bytes = drawing(|d| {
        let mut def = ClassObject::new(ClassObjectData::NavisworksModelDefinition(
            NavisworksModelDefinition {
                path: "\\\\srv\\bim\\building.nwd".into(),
                status: true,
                ..NavisworksModelDefinition::default()
            },
        ));
        def.handle = d.allocate_handle();
        let handle = def.handle;
        d.objects.insert(handle, ObjectType::ClassObject(def));
        extended(
            d,
            ExtendedEntityData::CoordinationModel(CoordinationModelData {
                flags: 0,
                definition_handle: handle,
                transform: [
                    1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
                ],
                unit_factor: 1.0,
            }),
        );
    });
    let (notes, _, strokes) = plot("nwd", &dir, &bytes);
    assert_eq!(strokes, 0);
    assert!(
        notes
            .iter()
            .any(|n| n == "coordination-model-not-drawn building.nwd"),
        "{notes:?}"
    );
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1742_a_file_over_256_mib_is_refused_not_read() {
    // A sparse file: the size is what the limit looks at.
    let dir = scratch("huge");
    let f = fs::File::create(dir.join("under.pdf")).unwrap();
    f.set_len((256 << 20) + 1).unwrap();
    let bytes = drawing(|d| add_underlay(d, "under.pdf", |_| {}));
    let (notes, _, strokes) = plot("huge", &dir, &bytes);
    assert_eq!(strokes, 0);
    assert!(
        notes.iter().any(|n| n == "underlay-over-limits under.pdf"),
        "{notes:?}"
    );
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1742_a_drawing_reads_at_most_64_underlays() {
    let dir = scratch("many");
    red_page(&dir);
    let bytes = drawing(|d| {
        for _ in 0..65 {
            add_underlay(d, "under.pdf", |_| {});
        }
    });
    let (notes, _, strokes) = plot("many", &dir, &bytes);
    assert_eq!(strokes, 64, "{notes:?}");
    assert!(
        notes.iter().any(|n| n == "underlay-over-limits under.pdf"),
        "{notes:?}"
    );
}
