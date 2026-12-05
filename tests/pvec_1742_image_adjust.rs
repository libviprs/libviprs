//! Issue #1742: the adjustments an IMAGE carries (brightness, contrast, fade) are baked into the
//! pixels, 50 / 50 / 0 changes no byte, a bitonal image with the transparency flag has transparent
//! white, and an image whose definition is unloaded is not drawn and says so. The drawings are
//! written by acadrust's `DwgWriter` and converted through the real pipeline, as #1667 does.
//! Needs `--features pvec-convert`.

#![cfg(feature = "pvec-convert")]

use std::fs;
use std::path::{Path, PathBuf};

use acadrust::entities::{ImageDisplayFlags, Line, RasterImage};
use acadrust::objects::{ImageDefinition, ObjectType};
use acadrust::types::Vector3;
use acadrust::{CadDocument, DwgWriter, EntityType};
use libviprs::cad::CadSource;
use libviprs::pvec::dwg_acadrust::AcadrustProvider;
use libviprs::pvec::publish::open_published;
use libviprs::pvec::{SourceUnit, ViewProfile};
use libviprs::pvec_convert::{PdfPlot, PvecConversion};
use pvec_facade::unstable::RasterId;

const SHEET: &str = "Sheet A";

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("libviprs-1742i-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

/// Pixel (x, y) of the logo, every one told apart by its red and green.
fn logo_pixel(x: u32, y: u32) -> [u8; 3] {
    [(60 * x + 30) as u8, (60 * y + 30) as u8, 128]
}

fn write_logo(dir: &Path) {
    image::RgbaImage::from_fn(4, 4, |x, y| {
        let [r, g, b] = logo_pixel(x, y);
        image::Rgba([r, g, b, 255])
    })
    .save(dir.join("logo.png"))
    .unwrap();
}

/// A black and white picture: the left half black, the right half white.
fn write_bitonal(dir: &Path) {
    image::GrayImage::from_fn(4, 4, |x, _| image::Luma([if x < 2 { 0 } else { 255 }]))
        .save(dir.join("logo.png"))
        .unwrap();
}

fn sheet(set: impl FnOnce(&mut RasterImage), loaded: bool) -> Vec<u8> {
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
    def.is_loaded = loaded;
    let handle = def.handle;
    doc.objects.insert(handle, ObjectType::ImageDefinition(def));
    // A sheet with nothing to stroke does not convert, so a line runs along the bottom of the logo.
    doc.add_entity_to_layout(
        EntityType::Line(Line::from_points(
            Vector3::new(50.0, 40.0, 0.0),
            Vector3::new(90.0, 40.0, 0.0),
        )),
        SHEET,
    )
    .expect("line");
    let mut image = RasterImage::new("logo.png", Vector3::new(50.0, 40.0, 0.0), 4.0, 4.0);
    image.u_vector = Vector3::new(10.0, 0.0, 0.0);
    image.v_vector = Vector3::new(0.0, 10.0, 0.0);
    image.definition_handle = Some(handle);
    set(&mut image);
    doc.add_entity_to_layout(EntityType::RasterImage(image), SHEET)
        .expect("image");
    DwgWriter::write_to_vec(&doc).expect("write")
}

/// The full-resolution tile of the one raster, as the artifact stores it.
fn tile(bytes: &[u8], dir: &Path) -> image::RgbaImage {
    let dest = dir.join("sheet.pvec");
    PvecConversion::new(CadSource::Bytes(bytes), &dest)
        .view_profile(ViewProfile::print_profile(SHEET))
        .images(dir)
        .convert()
        .expect("the sheet converts");
    let reader = open_published(&dest).unwrap();
    let placements = reader.raster_placements().unwrap();
    assert_eq!(placements.len(), 1, "one picture is placed");
    let top = u32::from(placements[0].levels) - 1;
    let bytes = reader
        .raster_tile(RasterId::new(0).unwrap(), top, 0, 0)
        .unwrap()
        .expect("the tile is stored");
    image::load_from_memory(&bytes).unwrap().to_rgba8()
}

fn adjusted(tag: &str, b: u8, c: u8, f: u8) -> image::RgbaImage {
    let dir = scratch(tag);
    write_logo(&dir);
    tile(
        &sheet(
            |i| {
                i.brightness = b;
                i.contrast = c;
                i.fade = f;
            },
            true,
        ),
        &dir,
    )
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1742_50_50_0_changes_no_byte() {
    let t = adjusted("identity", 50, 50, 0);
    for y in 0..4 {
        for x in 0..4 {
            let [r, g, b] = logo_pixel(x, y);
            assert_eq!(t.get_pixel(x, y).0, [r, g, b, 255], "pixel {x},{y}");
        }
    }
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1742_fade_goes_toward_white_by_the_percent() {
    let t = adjusted("fade", 50, 50, 50);
    for (x, y) in [(0, 0), (3, 3), (1, 2)] {
        let [r, g, b] = logo_pixel(x, y);
        let want = |v: u8| (f64::from(v) + (255.0 - f64::from(v)) * 0.5).round() as i32;
        let got = t.get_pixel(x, y).0;
        for (g, w) in got.iter().zip([want(r), want(g), want(b)]) {
            assert!((i32::from(*g) - w).abs() <= 1, "{got:?} at {x},{y}");
        }
    }
    let full = adjusted("fade-full", 50, 50, 100);
    assert!(full.pixels().all(|p| p.0 == [255, 255, 255, 255]));
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1742_brightness_and_contrast_are_monotonic() {
    let value = |t: &image::RgbaImage| t.get_pixel(2, 1).0[0];
    let (dark, mid, bright) = (
        adjusted("b30", 30, 50, 0),
        adjusted("b50", 50, 50, 0),
        adjusted("b70", 70, 50, 0),
    );
    assert!(value(&dark) < value(&mid) && value(&mid) < value(&bright));
    // Contrast pushes a value away from the middle: pixel (3, 0) has red 210, above the middle.
    let flat = adjusted("c20", 50, 20, 0).get_pixel(3, 0).0[0];
    let hard = adjusted("c80", 50, 80, 0).get_pixel(3, 0).0[0];
    assert!(flat < 210 && 210 < hard, "{flat} {hard}");
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1742_a_bitonal_image_with_the_transparency_flag_has_transparent_white() {
    let dir = scratch("bitonal");
    write_bitonal(&dir);
    let t = tile(
        &sheet(|i| i.flags |= ImageDisplayFlags::TRANSPARENCY_ON, true),
        &dir,
    );
    assert_eq!(t.get_pixel(0, 0).0[3], 255, "black stays");
    assert_eq!(t.get_pixel(3, 0).0[3], 0, "white is transparent");
    let dir = scratch("bitonal-off");
    write_bitonal(&dir);
    let t = tile(&sheet(|_| {}, true), &dir);
    assert_eq!(t.get_pixel(3, 0).0[3], 255, "no flag, no transparency");
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1742_an_unloaded_image_definition_is_not_drawn_and_noted() {
    let dir = scratch("unloaded");
    write_logo(&dir);
    let bytes = sheet(|_| {}, false);
    let dest = dir.join("out.pdf");
    let out = PdfPlot::new(CadSource::Bytes(&bytes), &dest)
        .unit(SourceUnit::Millimeters)
        .view_profile(ViewProfile::print_profile(SHEET))
        .layouts([SHEET])
        .images(&dir)
        .convert_with::<AcadrustProvider>()
        .unwrap();
    assert!(
        out.notes.iter().any(|n| n == "image-unloaded logo.png"),
        "{:?}",
        out.notes
    );
    assert!(
        !out.notes.iter().any(|n| n.starts_with("image-not-placed")),
        "{:?}",
        out.notes
    );
}
