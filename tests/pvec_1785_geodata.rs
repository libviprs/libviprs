//! Issue #1785 (the GEODATA line of #1742): a DWG's GEODATA becomes the PVEC georeference.
//!
//! The drawings are written by acadrust's `DwgWriter` and converted through the real pipeline; each
//! test reads the calibration block back out of the artifact. The owner's own drawing (a local grid
//! on NAD83(CSRS) / UTM 10N, in inches) is read from `LIBVIPRS_GEOMAP_DWG` and the test says it
//! skipped when the variable is not set; the file is never committed. Needs `--features pvec-convert`.

#![cfg(feature = "pvec-convert")]

use std::fs;
use std::path::{Path, PathBuf};

use acadrust::entities::Line;
use acadrust::objects::{GeoData, ObjectType};
use acadrust::types::{Vector2, Vector3};
use acadrust::{CadDocument, DwgWriter, EntityType};
use libviprs::cad::CadSource;
use libviprs::pvec::publish::open_published;
use libviprs::pvec::{SourceUnit, ViewProfile};
use libviprs::pvec_convert::{
    Calibration, ControlPoint, CrsKind, Georeference, GeoreferenceMethod, PvecConversion,
    PvecConversionOutput, ScaleClaim, ScaleProvenance,
};
use pvec_facade::unstable::{Calibration as Stored, FitMethod, Provenance};

const SHEET: &str = "Sheet A";

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("libviprs-1785-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

/// MapGuide coordinate system XML as AutoCAD saves it: an EPSG alias and the axis unit.
fn crs_xml(epsg: u32, uom: &str) -> String {
    format!(
        "<?xml version=\"1.0\" encoding=\"UTF-16\" standalone=\"no\" ?>\n<Dictionary version=\"1.0\" \
         xmlns=\"http://www.osgeo.org/mapguide/coordinatesystem\">\n  <ProjectedCoordinateSystem id=\"X.UTM\">\n    \
         <Name>X.UTM</Name>\n    <Axis uom=\"{uom}\">\n    </Axis>\n  </ProjectedCoordinateSystem>\n  \
         <Alias id=\"{epsg}\" type=\"CoordinateSystem\">\n    <ObjectId>X.UTM</ObjectId>\n    \
         <Namespace>EPSG Code</Namespace>\n  </Alias>\n</Dictionary>\n"
    )
}

/// A GEODATA, version 3, local grid on EPSG:32610 in metres: drawing (100, 200) is (500000, 5000000)
/// and grid north is along +Y.
fn utm() -> GeoData {
    let mut g = GeoData::new();
    g.version = 3;
    g.coordinate_type = 1;
    g.design_point = Vector3::new(100.0, 200.0, 0.0);
    g.reference_point = Vector3::new(500_000.0, 5_000_000.0, 0.0);
    g.north_direction = Vector2::new(0.0, 1.0);
    g.up_direction = Vector3::new(0.0, 0.0, 1.0);
    g.horizontal_unit_scale = 1.0;
    g.vertical_unit_scale = 1.0;
    g.horizontal_units = 6;
    g.vertical_units = 6;
    g.scale_estimation_method = 1;
    g.user_scale_factor = 1.0;
    g.coordinate_system_definition = crs_xml(32610, "Meter");
    g
}

fn line(doc: &mut CadDocument, to_sheet: bool) {
    let e = EntityType::Line(Line::from_points(
        Vector3::new(0.0, 0.0, 0.0),
        Vector3::new(300.0, 100.0, 0.0),
    ));
    if to_sheet {
        doc.add_entity_to_layout(e, SHEET).expect("line");
    } else {
        doc.add_entity(e).expect("line");
    }
}

fn put(doc: &mut CadDocument, mut g: GeoData) {
    g.handle = doc.allocate_handle();
    g.owner = doc.allocate_handle();
    g.host_block = doc
        .block_records
        .get("*Model_Space")
        .map(|b| b.handle)
        .unwrap_or_default();
    let h = g.handle;
    doc.objects.insert(h, ObjectType::GeoData(Box::new(g)));
}

/// A model-space drawing with a line and the GEODATA given, if any.
fn model(geo: Option<GeoData>) -> Vec<u8> {
    let mut doc = CadDocument::new();
    doc.header.insertion_units = 6;
    line(&mut doc, false);
    if let Some(g) = geo {
        put(&mut doc, g);
    }
    DwgWriter::write_to_vec(&doc).expect("write")
}

fn convert(bytes: &[u8], dir: &Path, calibration: Option<Calibration>) -> PvecConversionOutput {
    let dest = dir.join("out.pvec");
    let mut c = PvecConversion::new(CadSource::Bytes(bytes), &dest).unit(SourceUnit::Meters);
    if let Some(cal) = calibration {
        c = c.calibration(cal);
    }
    c.convert()
        .unwrap_or_else(|e| panic!("converts: {e:?} / {:?}", std::error::Error::source(&e)))
}

fn stored(dir: &Path) -> Option<Stored> {
    open_published(&dir.join("out.pvec"))
        .unwrap()
        .calibration()
        .unwrap()
}

fn at(m: [f64; 6], x: f64, y: f64) -> [f64; 2] {
    [m[0] * x + m[1] * y + m[4], m[2] * x + m[3] * y + m[5]]
}

fn near(a: [f64; 2], b: [f64; 2], tol: f64) {
    assert!(
        (a[0] - b[0]).abs() <= tol && (a[1] - b[1]).abs() <= tol,
        "{a:?} is not {b:?}"
    );
}

fn said(out: &PvecConversionOutput, note: &str) -> bool {
    out.notes.iter().any(|n| n == note)
}

#[test]
#[cfg_attr(miri, ignore)]
fn the_design_point_lands_on_the_reference_point() {
    let dir = scratch("design");
    let out = convert(&model(Some(utm())), &dir, None);
    let c = stored(&dir).expect("the GEODATA is the calibration");
    let g = c.georeference.expect("a georeference");
    assert_eq!(g.crs_id, "EPSG:32610");
    assert_eq!(g.method, FitMethod::Declared);
    assert!(g.control_points.is_empty());
    near(
        at(g.source_to_crs, 100.0, 200.0),
        [500_000.0, 5_000_000.0],
        1e-6,
    );
    // Grid north is +Y and east is +X, a metre to a unit.
    near(
        at(g.source_to_crs, 100.0, 210.0),
        [500_000.0, 5_000_010.0],
        1e-6,
    );
    near(
        at(g.source_to_crs, 110.0, 200.0),
        [500_010.0, 5_000_000.0],
        1e-6,
    );
    let s = c.scale.expect("a scale");
    assert_eq!(s.provenance, Provenance::Georeference);
    assert!((s.metres_per_source_unit - 1.0).abs() < 1e-12);
    assert!(
        out.notes
            .iter()
            .all(|n| !n.starts_with("geodata-not-applied"))
    );
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
#[cfg_attr(miri, ignore)]
fn grid_north_along_x_turns_the_axes() {
    let dir = scratch("rotated");
    let mut g = utm();
    g.north_direction = Vector2::new(1.0, 0.0);
    convert(&model(Some(g)), &dir, None);
    let m = stored(&dir).unwrap().georeference.unwrap().source_to_crs;
    near(at(m, 100.0, 200.0), [500_000.0, 5_000_000.0], 1e-6);
    // North is +X, so east is -Y.
    near(at(m, 110.0, 200.0), [500_000.0, 5_000_010.0], 1e-6);
    near(at(m, 100.0, 190.0), [500_010.0, 5_000_000.0], 1e-6);
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
#[cfg_attr(miri, ignore)]
fn the_unit_scale_carries_inches_to_metres() {
    let dir = scratch("inches");
    let mut g = utm();
    g.horizontal_unit_scale = 0.0254;
    g.horizontal_units = 1;
    convert(&model(Some(g)), &dir, None);
    let c = stored(&dir).unwrap();
    let m = c.georeference.unwrap().source_to_crs;
    near(at(m, 100.0, 200.0), [500_000.0, 5_000_000.0], 1e-6);
    near(at(m, 200.0, 200.0), [500_002.54, 5_000_000.0], 1e-6);
    assert!((c.scale.unwrap().metres_per_source_unit - 0.0254).abs() < 1e-12);
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_user_scale_factor_applies_when_the_method_is_user_specified() {
    let dir = scratch("userscale");
    let mut g = utm();
    g.scale_estimation_method = 2;
    g.user_scale_factor = 2.0;
    convert(&model(Some(g)), &dir, None);
    let m = stored(&dir).unwrap().georeference.unwrap().source_to_crs;
    near(at(m, 110.0, 200.0), [500_020.0, 5_000_000.0], 1e-6);
    fs::remove_dir_all(&dir).unwrap();
}

/// What a GEODATA that cannot be placed does: nothing is written and the note says why.
fn refused(tag: &str, edit: impl FnOnce(&mut GeoData), note: &str) {
    let dir = scratch(tag);
    let mut g = utm();
    edit(&mut g);
    let out = convert(&model(Some(g)), &dir, None);
    assert!(stored(&dir).is_none(), "{tag}: no calibration is written");
    assert!(
        said(&out, note),
        "{tag}: wanted {note:?} in {:?}",
        out.notes
    );
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
#[cfg_attr(miri, ignore)]
fn geographic_coordinates_are_refused() {
    refused(
        "geo",
        |g| g.coordinate_type = 3,
        "geodata-not-applied geographic-coordinates",
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn an_unknown_coordinate_type_is_refused() {
    refused(
        "unknown",
        |g| g.coordinate_type = 0,
        "geodata-not-applied coordinate-type-unknown",
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_crs_in_feet_is_refused() {
    refused(
        "feet",
        |g| g.coordinate_system_definition = crs_xml(2926, "Foot"),
        "geodata-not-applied crs-unit-not-metre",
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn sea_level_correction_is_refused() {
    refused(
        "sea",
        |g| g.sea_level_correction = true,
        "geodata-not-applied sea-level-correction",
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_scale_method_that_needs_the_grid_is_refused() {
    refused(
        "method",
        |g| g.scale_estimation_method = 3,
        "geodata-not-applied scale-method-not-supported",
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_definition_with_no_crs_id_is_refused() {
    refused(
        "nocrs",
        |g| g.coordinate_system_definition = String::new(),
        "geodata-not-applied no-crs",
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_zero_north_direction_is_refused() {
    refused(
        "north",
        |g| g.north_direction = Vector2::new(0.0, 0.0),
        "geodata-not-applied north-direction",
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_drawing_without_geodata_writes_no_calibration_and_says_nothing() {
    let dir = scratch("none");
    let out = convert(&model(None), &dir, None);
    assert!(stored(&dir).is_none());
    assert!(out.notes.is_empty(), "{:?}", out.notes);
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
#[cfg_attr(miri, ignore)]
fn the_callers_calibration_wins() {
    let dir = scratch("caller");
    let mine = Calibration::new(
        Some(ScaleClaim {
            metres_per_source_unit: 0.5,
            provenance: ScaleProvenance::Manual,
            uncertainty: None,
            note: String::new(),
        }),
        Some(Georeference {
            affine: [1.0, 0.0, 0.0, 1.0, 10.0, 20.0],
            crs_kind: CrsKind::Projected,
            method: GeoreferenceMethod::Manual,
            crs_id: Some("EPSG:3857".into()),
            definition: None,
            control_points: Vec::<ControlPoint>::new(),
            residual_max: 0.0,
        }),
        None,
    )
    .unwrap();
    let out = convert(&model(Some(utm())), &dir, Some(mine));
    let g = stored(&dir).unwrap().georeference.unwrap();
    assert_eq!(g.crs_id, "EPSG:3857");
    assert!(
        out.notes
            .iter()
            .all(|n| !n.starts_with("geodata-not-applied"))
    );
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_paper_sheet_says_the_geodata_is_for_model_space() {
    let dir = scratch("sheet");
    let mut doc = CadDocument::new();
    doc.header.insertion_units = 4;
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
    line(&mut doc, true);
    put(&mut doc, utm());
    let bytes = DwgWriter::write_to_vec(&doc).expect("write");
    let out = PvecConversion::new(CadSource::Bytes(&bytes), &dir.join("out.pvec"))
        .view_profile(ViewProfile::print_profile(SHEET))
        .convert()
        .expect("converts");
    let notes = &out.report.sheet.as_ref().expect("a sheet").notes;
    assert!(
        notes.iter().any(|n| n == "geodata-not-applied paper-sheet"),
        "{notes:?}"
    );
    let georeferenced = stored(&dir).is_some_and(|c| c.georeference.is_some());
    assert!(
        !georeferenced,
        "the sheet is in paper units, not the model's"
    );
    fs::remove_dir_all(&dir).unwrap();
}

/// The owner's drawing. Set `LIBVIPRS_GEOMAP_DWG` to its path; without it the test says so and passes.
#[test]
#[cfg_attr(miri, ignore)]
fn geomap_dwg_is_georeferenced_to_utm_10n() {
    let Some(path) = std::env::var_os("LIBVIPRS_GEOMAP_DWG") else {
        eprintln!(
            "skipped: LIBVIPRS_GEOMAP_DWG is not set (the owner's geomap.dwg is never committed)"
        );
        return;
    };
    let dir = scratch("geomap");
    let out = PvecConversion::new(CadSource::Path(Path::new(&path)), &dir.join("out.pvec"))
        .convert()
        .unwrap_or_else(|e| panic!("converts: {e:?} / {:?}", std::error::Error::source(&e)));
    let c = stored(&dir).expect("geomap.dwg has a GEODATA");
    let g = c.georeference.expect("a georeference");
    assert_eq!(g.crs_id, "EPSG:3157");
    assert_eq!(g.method, FitMethod::Declared);
    near(
        at(g.source_to_crs, 5947.450780145971, -5060.533021019415),
        [492_010.393_206_279_55, 5_452_435.282_205_931],
        1e-6,
    );
    // 1000 inches east of the design point is 25.4 m east: the drawing is in inches.
    let east = at(
        g.source_to_crs,
        5947.450780145971 + 1000.0,
        -5060.533021019415,
    );
    near(
        east,
        [492_010.393_206_279_55 + 25.4, 5_452_435.282_205_931],
        1e-6,
    );
    assert!((c.scale.unwrap().metres_per_source_unit - 0.0254).abs() < 1e-12);
    assert!(
        out.notes
            .iter()
            .all(|n| !n.starts_with("geodata-not-applied")),
        "{:?}",
        out.notes
    );
    fs::remove_dir_all(&dir).unwrap();
}
