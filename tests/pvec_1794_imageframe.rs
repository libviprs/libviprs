//! Issue #1794: the frame IMAGEFRAME asks for. At 1 the picture's outline is stroked on the plot,
//! at 0 nothing is added and at 2 the frame is for the screen only. The variable lives on the
//! RASTERVARIABLES object, not in the header. The DXF files under
//! tests/fixtures/attachments/images/image-frame-N-001.dxf are the reference for what each value
//! looks like in a file; the plots are made from in-test drawings, like the other image tests.
//! Needs `--features pvec-convert`.

#![cfg(feature = "pvec-convert")]

use std::fs;
use std::path::PathBuf;

use acadrust::entities::{Line, RasterImage};
use acadrust::objects::{ImageDefinition, ObjectType, RasterVariables};
use acadrust::plot_style::PlotStyleTable;
use acadrust::types::Vector3;
use acadrust::{CadDocument, DwgWriter, DxfReader, EntityType};
use libviprs::cad::CadSource;
use libviprs::pvec::dwg_acadrust::AcadrustProvider;
use libviprs::pvec::{SourceUnit, ViewProfile};
use libviprs::pvec_convert::PdfPlot;
use lopdf::Document;

const SHEET: &str = "Sheet A";

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("libviprs-1794-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    image::RgbImage::from_fn(4, 4, |x, y| image::Rgb([x as u8 * 60, y as u8 * 60, 90]))
        .save(d.join("logo.png"))
        .unwrap();
    d
}

/// A sheet with a picture of 40 by 40 at (50, 40) and a line along its bottom, with one
/// RASTERVARIABLES object per entry of `modes`, their handles going up in that order.
fn sheet(modes: &[i16], clip: bool) -> Vec<u8> {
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
    let mut def = ImageDefinition::new("logo.png");
    def.handle = doc.allocate_handle();
    def.size_in_pixels = (4, 4);
    def.pixel_size = (1.0, 1.0);
    def.is_loaded = true;
    let handle = def.handle;
    doc.objects.insert(handle, ObjectType::ImageDefinition(def));
    for &m in modes {
        let mut v = RasterVariables::new();
        v.handle = doc.allocate_handle();
        v.display_image_frame = m;
        doc.objects.insert(v.handle, ObjectType::RasterVariables(v));
    }
    doc.add_entity_to_layout(
        EntityType::Line(Line::from_points(
            Vector3::new(50.0, 30.0, 0.0),
            Vector3::new(90.0, 30.0, 0.0),
        )),
        SHEET,
    )
    .expect("line");
    let mut image = RasterImage::new("logo.png", Vector3::new(50.0, 40.0, 0.0), 4.0, 4.0);
    image.u_vector = Vector3::new(10.0, 0.0, 0.0);
    image.v_vector = Vector3::new(0.0, 10.0, 0.0);
    image.definition_handle = Some(handle);
    if clip {
        image.clipping_enabled = true;
        image.clip_boundary.vertices = vec![
            acadrust::types::Vector2::new(0.5, 0.5),
            acadrust::types::Vector2::new(3.5, 0.5),
            acadrust::types::Vector2::new(2.0, 3.5),
        ];
    }
    doc.add_entity_to_layout(EntityType::RasterImage(image), SHEET)
        .expect("image");
    DwgWriter::write_to_vec(&doc).expect("write")
}

/// The strokes of the plot and the vertices of each, by the path operators.
fn strokes(tag: &str, bytes: &[u8]) -> (Vec<usize>, Vec<String>) {
    let dir = scratch(tag);
    let dest = dir.join("out.pdf");
    let out = PdfPlot::new(CadSource::Bytes(bytes), &dest)
        .unit(SourceUnit::Millimeters)
        .view_profile(ViewProfile::print_profile(SHEET))
        .layouts([SHEET])
        .images(&dir)
        .plot_style_table(PlotStyleTable::identity("own.ctb"))
        .convert_with::<AcadrustProvider>()
        .unwrap_or_else(|e| panic!("the sheet plots: {e:?}"));
    let pdf = Document::load(&dest).unwrap();
    let ops = pdf
        .get_and_decode_page_content(pdf.get_pages()[&1])
        .unwrap()
        .operations;
    let (mut all, mut points) = (Vec::new(), 0usize);
    for o in &ops {
        match o.operator.as_str() {
            "m" => points = 1,
            "l" => points += 1,
            "S" | "s" => all.push(points),
            _ => {}
        }
    }
    (all, out.notes)
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1794_frame_1_strokes_the_picture_outline() {
    let (with, _) = strokes("one", &sheet(&[1], false));
    let (without, _) = strokes("zero-ref", &sheet(&[0], false));
    assert_eq!(without, vec![2], "the line alone: {without:?}");
    assert_eq!(with.len(), 2, "the line and the frame: {with:?}");
    assert!(
        with.contains(&4) || with.contains(&5),
        "the frame has four corners (five with the closing point): {with:?}"
    );
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1794_frame_0_and_2_add_no_ink() {
    for mode in [0, 2] {
        let (s, _) = strokes(&format!("m{mode}"), &sheet(&[mode], false));
        assert_eq!(s, vec![2], "IMAGEFRAME {mode} draws no frame: {s:?}");
    }
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1794_a_drawing_with_no_raster_variables_draws_no_frame() {
    let (s, _) = strokes("none", &sheet(&[], false));
    assert_eq!(s, vec![2], "{s:?}");
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1794_a_clipped_picture_gets_its_clip_boundary_as_the_frame() {
    let (s, _) = strokes("clip", &sheet(&[1], true));
    assert_eq!(s.len(), 2, "{s:?}");
    assert!(
        s.contains(&3) || s.contains(&4),
        "a triangle (four with the closing point): {s:?}"
    );
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1794_the_fixture_files_carry_the_variable_in_raster_variables() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/attachments/images");
    for mode in 0..=2i16 {
        let doc = DxfReader::from_file(dir.join(format!("image-frame-{mode}-001.dxf")))
            .and_then(DxfReader::read)
            .expect("the fixture reads");
        let found: Vec<i16> = doc
            .objects
            .values()
            .filter_map(|o| match o {
                ObjectType::RasterVariables(v) => Some(v.display_image_frame),
                _ => None,
            })
            .collect();
        assert_eq!(found, vec![mode], "image-frame-{mode}-001.dxf");
    }
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1794_two_raster_variables_objects_resolve_to_the_lowest_handle_every_run() {
    // The objects table is a hash map, so a scan that takes the first one it meets picks by hash
    // order, which changes from one document to the next. The lowest handle decides.
    for run in 0..12 {
        let (s, _) = strokes(&format!("low0-{run}"), &sheet(&[0, 1], false));
        assert_eq!(s, vec![2], "run {run}: the lowest handle says 0: {s:?}");
        let (s, _) = strokes(&format!("low1-{run}"), &sheet(&[1, 0], false));
        assert_eq!(s.len(), 2, "run {run}: the lowest handle says 1: {s:?}");
    }
}
