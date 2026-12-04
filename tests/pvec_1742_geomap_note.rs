//! Issue #1742 (the GEOMAPIMAGE line, libviprs/acadrust#79): a map picture is not drawn, and the
//! sheet says so with `geomap-image-not-drawn`.
//!
//! The drawings are written in memory with acadrust: the class object the pinned reader hands over,
//! and the entity a real drawing declares, which that reader keeps as an unknown one. Needs
//! `--features pvec-convert`.

#![cfg(feature = "pvec-convert")]

use std::fs;
use std::path::PathBuf;

use acadrust::entities::{Line, UnknownEntity};
use acadrust::objects::{ClassObject, ClassObjectData, GeoMapImage, ObjectType};
use acadrust::{CadDocument, DwgWriter, DxfWriter, EntityType};
use libviprs::cad::CadSource;
use libviprs::pvec::components::StreamSelection;
use libviprs::pvec::dwg_acadrust::AcadrustProvider;
use libviprs::pvec::{SourceUnit, ViewProfile};
use libviprs::pvec_convert::{PdfPlot, PvecConversion};

const SHEET: &str = "Sheet A";
const NOTE: &str = "geomap-image-not-drawn";

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("libviprs-1742-geomap-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

/// A drawing with one A3 paper layout (millimetres, 1 : 1) and a rule on it.
fn drawing() -> CadDocument {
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
        EntityType::Line(Line::from_coords(10.0, 10.0, 0.0, 60.0, 10.0, 0.0)),
        SHEET,
    )
    .expect("a line");
    doc
}

fn add_map_object(doc: &mut CadDocument) {
    let handle = doc.allocate_handle();
    let mut object = ClassObject::new(ClassObjectData::GeoMapImage(GeoMapImage {
        class_version: 1,
        ..GeoMapImage::default()
    }));
    object.handle = handle;
    object.owner = doc.header.named_objects_dict_handle;
    doc.objects.insert(handle, ObjectType::ClassObject(object));
}

/// The notes of the sheet on the PVEC path.
fn converted(bytes: &[u8], tag: &str) -> Vec<String> {
    let dir = scratch(tag);
    let out = PvecConversion::new(CadSource::Bytes(bytes), &dir.join("sheet.pvec"))
        .view_profile(ViewProfile::print_profile(SHEET))
        .components(StreamSelection {
            line_style: true,
            ..StreamSelection::NONE
        })
        .convert()
        .unwrap_or_else(|e| panic!("the sheet converts: {e:?}"));
    let _ = fs::remove_dir_all(dir);
    out.report
        .sheet
        .as_ref()
        .expect("a sheet section")
        .notes
        .clone()
}

/// The notes of the sheet on the PDF path.
fn plotted(bytes: &[u8], tag: &str) -> Vec<String> {
    let dir = scratch(tag);
    let out = PdfPlot::new(CadSource::Bytes(bytes), &dir.join("out.pdf"))
        .unit(SourceUnit::Millimeters)
        .view_profile(ViewProfile::print_profile(SHEET))
        .layouts([SHEET])
        .convert_with::<AcadrustProvider>()
        .unwrap_or_else(|e| panic!("the sheet plots: {e:?}"));
    let _ = fs::remove_dir_all(dir);
    out.notes
}

/// An entity of a class the reader has no type for, written as DXF with its subclass marker.
fn unknown(name: &str) -> EntityType {
    let mut e = UnknownEntity::new(name);
    e.raw_dxf_codes = Some(vec![(100, "AcDbGeomapImage".to_owned())]);
    EntityType::Unknown(e)
}

fn geomap(notes: &[String]) -> Vec<&str> {
    notes
        .iter()
        .map(String::as_str)
        .filter(|n| n.starts_with("geomap"))
        .collect()
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1742_a_map_class_object_is_noted() {
    let mut doc = drawing();
    add_map_object(&mut doc);
    add_map_object(&mut doc);
    let bytes = DwgWriter::write_to_vec(&doc).expect("write");
    let notes = converted(&bytes, "object");
    assert_eq!(geomap(&notes), [NOTE], "once, however many: {notes:?}");
    let notes = plotted(&bytes, "object-pdf");
    assert_eq!(geomap(&notes), [NOTE], "{notes:?}");
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1742_a_map_entity_is_noted() {
    let mut doc = drawing();
    doc.add_entity(unknown("GEOMAPIMAGE"))
        .expect("a map entity");
    let bytes = DxfWriter::new(&doc).write_to_vec().expect("write");
    let notes = converted(&bytes, "entity");
    assert_eq!(geomap(&notes), [NOTE], "{notes:?}");
    let notes = plotted(&bytes, "entity-pdf");
    assert_eq!(geomap(&notes), [NOTE], "{notes:?}");
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1742_a_drawing_without_a_map_has_no_map_note() {
    let mut doc = drawing();
    doc.add_entity(unknown("SOMETHING_ELSE"))
        .expect("another unknown entity");
    let bytes = DxfWriter::new(&doc).write_to_vec().expect("write");
    let notes = converted(&bytes, "none");
    assert!(geomap(&notes).is_empty(), "{notes:?}");
}
