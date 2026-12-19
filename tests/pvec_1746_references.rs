//! references(): what a drawing names on disk, and what the lookup makes of each (#1746, EPIC D).
//!
//! The drawings are written by acadrust's DwgWriter. `references()` opens the drawing, lists every
//! file it names with its stored path, where the lookup resolved it and the loader's verdict, and
//! writes nothing. A missing file is a note, a bad file is an error before any write.
//! Needs `--features pvec-convert`.

#![cfg(feature = "pvec-convert")]

use std::fs;
use std::path::{Path, PathBuf};

use acadrust::compound_file::BinaryRecord;
use acadrust::entities::{Insert, Line, Ole2Frame, OleFrameEnvelope, OleObjectType};
use acadrust::objects::{ImageDefinition, ObjectType};
use acadrust::tables::BlockRecord;
use acadrust::types::Vector3;
use acadrust::{CadDocument, DwgWriter, EntityType};
use libviprs::cad::CadSource;
use libviprs::pvec::ViewProfile;
use libviprs::pvec_convert::{
    MAX_NOTES, PdfPlot, PvecConversion, PvecConvertError, PvecLayoutSet, SupportKind,
};

const SHEET: &str = "Sheet A";

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("libviprs-1746-ref-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

/// A drawing with one image definition for each of `images`, one xref block for each of `xrefs`
/// (name, path) and `ole` OLE2FRAMEs on the sheet, and a line.
fn drawing(images: &[&str], xrefs: &[(&str, &str)], ole: usize) -> Vec<u8> {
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
    doc.add_entity_to_layout(
        EntityType::Line(Line::from_points(
            Vector3::new(0.0, 0.0, 0.0),
            Vector3::new(10.0, 0.0, 0.0),
        )),
        SHEET,
    )
    .expect("line");
    for path in images {
        let mut def = ImageDefinition::new(*path);
        def.handle = doc.allocate_handle();
        def.size_in_pixels = (4, 4);
        def.is_loaded = true;
        let h = def.handle;
        doc.objects.insert(h, ObjectType::ImageDefinition(def));
    }
    for (name, path) in xrefs {
        let mut r = BlockRecord::new(*name);
        r.flags.is_xref = true;
        r.xref_path = (*path).to_string();
        doc.block_records.add(r).unwrap();
        doc.add_entity(EntityType::Insert(Insert::new(
            *name,
            Vector3::new(10.0, 20.0, 0.0),
        )))
        .unwrap();
    }
    for _ in 0..ole {
        let mut o = Ole2Frame::new();
        o.upper_left_corner = Vector3::new(10.0, 50.0, 0.0);
        o.lower_right_corner = Vector3::new(60.0, 10.0, 0.0);
        o.ole_object_type = OleObjectType::Embedded;
        o.is_paper_space = true;
        // acadrust 0.6.9 (#1820) reads the 128-byte frame header only with a real kind, 0x5580 or
        // 0x5581, keeps the other two corners and expects the 26 bytes after them.
        // The 26 header bytes after the corners; the u32 at 16 is the item type, 1 for embedded.
        let mut header = [0u8; 26];
        header[16..20].copy_from_slice(&1u32.to_le_bytes());
        o.envelope = OleFrameEnvelope::Geometry {
            marker: 0x5580,
            upper_right: Vector3::new(60.0, 50.0, 0.0),
            lower_left: Vector3::new(10.0, 10.0, 0.0),
            extension_records: BinaryRecord::split(&header, 4096),
        };
        doc.add_entity_to_layout(EntityType::Ole2Frame(Box::new(o)), SHEET)
            .expect("ole");
    }
    let mut bytes = Vec::new();
    DwgWriter::write_to_writer(std::io::Cursor::new(&mut bytes), &doc).expect("write");
    bytes
}

fn png(dir: &Path, name: &str) {
    let img = image::RgbaImage::from_fn(4, 4, |x, y| {
        image::Rgba([x as u8 * 60, y as u8 * 60, 9, 255])
    });
    let p = dir.join(name);
    fs::create_dir_all(p.parent().unwrap()).unwrap();
    img.save(p).unwrap();
}

fn conversion<'a>(bytes: &'a [u8], dest: &'a Path) -> PvecConversion<'a> {
    PvecConversion::new(CadSource::Bytes(bytes), dest)
        .view_profile(ViewProfile::print_profile(SHEET))
}

#[test]
#[cfg_attr(miri, ignore)]
fn references_lists_every_named_file_and_writes_nothing() {
    let dir = scratch("list");
    let imgs = dir.join("imgs");
    png(&imgs, "Logo.PNG");
    png(&imgs, "sub/stamp.png");
    let bytes = drawing(
        &[
            "C:\\office\\logos\\logo.png",
            "..\\sub\\stamp.png",
            "gone.png",
        ],
        &[("CORE", "..\\xrefs\\core.dwg")],
        0,
    );
    let dest = dir.join("out.pvec");
    let refs = conversion(&bytes, &dest)
        .images(&imgs)
        .references()
        .unwrap();
    assert!(!dest.exists(), "references() writes nothing");
    let image = |s: &str| {
        refs.files
            .iter()
            .find(|f| f.kind == SupportKind::Image && f.stored == s)
            .unwrap()
    };
    assert!(
        image("C:\\office\\logos\\logo.png")
            .resolved
            .as_ref()
            .unwrap()
            .ends_with("Logo.PNG")
    );
    assert!(
        image("..\\sub\\stamp.png")
            .resolved
            .as_ref()
            .unwrap()
            .ends_with("sub/stamp.png")
    );
    assert_eq!(image("gone.png").resolved, None);
    assert!(refs.files.iter().all(|f| f.error.is_none()), "{refs:#?}");
    // The xref is listed with its stored path, and nothing looks it up yet.
    let x: Vec<_> = refs
        .files
        .iter()
        .filter(|f| f.kind == SupportKind::Xref)
        .collect();
    assert_eq!(x.len(), 1);
    assert_eq!(x[0].stored, "..\\xrefs\\core.dwg");
    assert_eq!(x[0].resolved, None);
    // The same list from the plot types.
    let pdf_dest = dir.join("o.pdf");
    let p = PdfPlot::new(CadSource::Bytes(&bytes), &pdf_dest).images(&imgs);
    assert_eq!(p.references().unwrap(), refs);
    let dest_dir = dir.join("set");
    fs::create_dir(&dest_dir).unwrap();
    let set = PvecLayoutSet::new(CadSource::Bytes(&bytes), &dest_dir)
        .references()
        .unwrap();
    assert_eq!(set.files.len(), refs.files.len());
}

#[test]
#[cfg_attr(miri, ignore)]
fn missing_file_is_a_note_not_an_error() {
    let dir = scratch("missing");
    let imgs = dir.join("imgs");
    fs::create_dir_all(&imgs).unwrap();
    let bytes = drawing(&["..\\x\\gone.png"], &[], 0);
    let dest = dir.join("out.pvec");
    let refs = conversion(&bytes, &dest)
        .images(&imgs)
        .references()
        .unwrap();
    assert_eq!(refs.first_error(), None);
    assert_eq!(refs.notes, ["image-not-placed gone.png"]);
    // The plot goes on.
    conversion(&bytes, &dest)
        .images(&imgs)
        .convert()
        .expect("a missing file does not stop it");
    assert!(dest.exists());
}

#[test]
#[cfg_attr(miri, ignore)]
fn bad_file_is_an_error_before_any_write() {
    let dir = scratch("bad");
    let imgs = dir.join("imgs");
    fs::create_dir_all(&imgs).unwrap();
    fs::write(imgs.join("logo.png"), b"this is not a picture").unwrap();
    let bytes = drawing(&["logo.png"], &[], 0);
    let dest = dir.join("out.pvec");
    let refs = conversion(&bytes, &dest)
        .images(&imgs)
        .references()
        .unwrap();
    assert_eq!(
        refs.first_error().map(|e| e.code()),
        Some("plot-file-unrecognised")
    );
    assert!(
        refs.files[0].resolved.is_some(),
        "it was found, then refused"
    );
    let err = conversion(&bytes, &dest)
        .images(&imgs)
        .convert()
        .unwrap_err();
    assert!(
        matches!(&err, PvecConvertError::PlotFile(e) if e.code() == "plot-file-unrecognised"),
        "{err:?}"
    );
    assert!(!dest.exists(), "nothing is written");
    // A directory that is not one is refused the same way.
    let refs = conversion(&bytes, &dest)
        .images(imgs.join("logo.png"))
        .references()
        .unwrap();
    assert_eq!(
        refs.first_error().map(|e| e.code()),
        Some("plot-file-unreadable")
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn image_without_dir_is_noted() {
    let dir = scratch("nodir");
    let bytes = drawing(&["C:\\logos\\logo.png"], &[], 0);
    let refs = conversion(&bytes, &dir.join("out.pvec"))
        .references()
        .unwrap();
    assert_eq!(refs.notes, ["image-not-placed logo.png"]);
    assert_eq!(refs.files[0].resolved, None);
    assert_eq!(refs.first_error(), None);
}

#[test]
#[cfg_attr(miri, ignore)]
fn ole_previews_off_is_noted() {
    let dir = scratch("ole");
    let bytes = drawing(&[], &[], 3);
    let off = conversion(&bytes, &dir.join("a.pvec"))
        .references()
        .unwrap();
    assert_eq!(off.notes, ["ole-previews-off 3"]);
    let on = conversion(&bytes, &dir.join("b.pvec"))
        .ole_previews(true)
        .references()
        .unwrap();
    assert!(on.notes.is_empty(), "{:?}", on.notes);
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_plot_counts_the_ole_frames_it_leaves_out() {
    let dir = scratch("ole-plot");
    let bytes = drawing(&[], &[], 3);
    let dest = dir.join("o.pdf");
    let plot = |on: bool| {
        PdfPlot::new(CadSource::Bytes(&bytes), &dest)
            .unit(libviprs::pvec::SourceUnit::Millimeters)
            .view_profile(ViewProfile::print_profile(SHEET))
            .layouts([SHEET])
            .ole_previews(on)
            .convert()
            .expect("the plot")
    };
    assert!(
        plot(false).notes.iter().any(|n| n == "ole-previews-off 3"),
        "off"
    );
    assert!(
        plot(true)
            .notes
            .iter()
            .all(|n| !n.starts_with("ole-previews-off")),
        "on"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn notes_are_unique_ordered_and_capped() {
    let dir = scratch("notes");
    // The same file name under two directories is one note, in the order the stored paths sort.
    let bytes = drawing(&["b\\same.png", "a\\same.png", "a\\first.png"], &[], 0);
    let refs = conversion(&bytes, &dir.join("o.pvec"))
        .references()
        .unwrap();
    assert_eq!(
        refs.notes,
        ["image-not-placed first.png", "image-not-placed same.png"]
    );
    // Past the cap the last note counts what was dropped.
    let names: Vec<String> = (0..600).map(|i| format!("img{i:04}.png")).collect();
    let many: Vec<&str> = names.iter().map(String::as_str).collect();
    let bytes = drawing(&many, &[], 0);
    let refs = conversion(&bytes, &dir.join("o.pvec"))
        .references()
        .unwrap();
    assert_eq!(refs.notes.len(), MAX_NOTES);
    assert_eq!(refs.notes[0], "image-not-placed img0000.png");
    assert_eq!(refs.notes[MAX_NOTES - 2], "image-not-placed img0510.png");
    assert_eq!(refs.notes[MAX_NOTES - 1], "notes-capped 89");
}

#[test]
#[cfg_attr(miri, ignore)]
fn more_image_files_than_the_cap_are_refused_when_a_directory_is_given() {
    let dir = scratch("toomany");
    let imgs = dir.join("imgs");
    fs::create_dir_all(&imgs).unwrap();
    let names: Vec<String> = (0..257).map(|i| format!("img{i:04}.png")).collect();
    let many: Vec<&str> = names.iter().map(String::as_str).collect();
    let bytes = drawing(&many, &[], 0);
    let refs = conversion(&bytes, &dir.join("o.pvec"))
        .images(&imgs)
        .references()
        .unwrap();
    assert_eq!(
        refs.first_error().map(|e| e.code()),
        Some("plot-file-too-many")
    );
}
