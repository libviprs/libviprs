//! XCLIP on an INSERT (#1741, EPIC D): the block's entities are cut to the clip boundary, on any
//! block and on an xref alike, and the boundary is drawn only when XCLIPFRAME says so.
//!
//! The drawings are written by acadrust's DwgWriter with a SPATIAL_FILTER under the INSERT's
//! ACAD_FILTER dictionary, as AutoCAD stores it, and converted through the real provider. An
//! inverted clip is stored as the polygon to keep (the outer box with the hole bridged in), which is
//! what ezdxf and AutoCAD put in the SPATIAL_FILTER. Needs `--features pvec-convert`.

#![cfg(feature = "pvec-convert")]

use std::fs;
use std::path::{Path, PathBuf};

use acadrust::entities::{Circle, Insert, Line};
use acadrust::objects::{Dictionary, ObjectType, SpatialFilter};
use acadrust::tables::BlockRecord;
use acadrust::types::{Vector2, Vector3};
use acadrust::{CadDocument, DwgWriter, EntityType};
use libviprs::cad::CadSource;
use libviprs::pvec::SourceUnit;
use libviprs::pvec::publish::open_published;
use libviprs::pvec_convert::{PvecConversion, PvecConversionOutput};
use pvec_geometry::Curve2d;

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("libviprs-1741-xclip-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

/// Adds the block `name` with a horizontal line through y = 50, a vertical one through x = 50 and a
/// circle of 30 about (50, 50), each from 0 to 100.
fn add_block(doc: &mut CadDocument, name: &str) {
    let mut record = BlockRecord::new(name);
    record.handle = doc.allocate_handle();
    let owner = record.handle;
    doc.block_records.add(record).unwrap();
    for e in [
        EntityType::Line(Line::from_coords(0.0, 50.0, 0.0, 100.0, 50.0, 0.0)),
        EntityType::Line(Line::from_coords(50.0, 0.0, 0.0, 50.0, 100.0, 0.0)),
        EntityType::Circle(Circle::from_center_radius(
            Vector3::new(50.0, 50.0, 0.0),
            30.0,
        )),
    ] {
        let mut e = e;
        e.common_mut().owner_handle = owner;
        doc.add_entity(e).unwrap();
    }
}

/// An INSERT of `block` at `at` with the SPATIAL_FILTER `boundary` under its extension dictionary.
fn clipped_insert(
    doc: &mut CadDocument,
    block: &str,
    at: [f64; 2],
    boundary: &[(f64, f64)],
    planes: bool,
) -> Insert {
    let mut filter = SpatialFilter::new();
    filter.handle = doc.allocate_handle();
    filter.boundary_points = boundary.iter().map(|p| Vector2::new(p.0, p.1)).collect();
    filter.display_enabled = true;
    if planes {
        filter.front_clip = Some(1.0);
    }
    let mut inner = Dictionary::new();
    inner.handle = doc.allocate_handle();
    inner.add_entry("SPATIAL", filter.handle);
    filter.owner = inner.handle;
    let mut outer = Dictionary::new();
    outer.handle = doc.allocate_handle();
    outer.add_entry("ACAD_FILTER", inner.handle);
    inner.owner = outer.handle;
    let mut insert = Insert::new(block, Vector3::new(at[0], at[1], 0.0));
    insert.common.xdictionary_handle = Some(outer.handle);
    doc.objects
        .insert(filter.handle, ObjectType::SpatialFilter(Box::new(filter)));
    doc.objects
        .insert(inner.handle, ObjectType::Dictionary(inner));
    doc.objects
        .insert(outer.handle, ObjectType::Dictionary(outer));
    insert
}

fn host(boundary: &[(f64, f64)], frame: i16, planes: bool) -> Vec<u8> {
    let mut doc = CadDocument::new();
    doc.header.xclip_frame = frame;
    add_block(&mut doc, "BX");
    let insert = clipped_insert(&mut doc, "BX", [0.0, 0.0], boundary, planes);
    doc.add_entity(EntityType::Insert(insert)).unwrap();
    DwgWriter::write_to_vec(&doc).expect("write")
}

fn convert(bytes: &[u8], dest: &Path) -> PvecConversionOutput {
    PvecConversion::new(CadSource::Bytes(bytes), dest)
        .unit(SourceUnit::Meters)
        .convert()
        .expect("converts")
}

/// Every curve of the artifact sampled along its domain.
fn samples(dest: &Path) -> Vec<Vec<[f64; 2]>> {
    open_published(dest)
        .unwrap()
        .entities()
        .unwrap()
        .into_iter()
        .map(|(_, c)| {
            let d = c.domain();
            (0..=64)
                .map(|i| {
                    let t = d.lo() + (d.hi() - d.lo()) * f64::from(i) / 64.0;
                    let p = c.eval(t).unwrap();
                    [p.x, p.y]
                })
                .collect()
        })
        .collect()
}

fn all_points(dest: &Path) -> Vec<[f64; 2]> {
    samples(dest).into_iter().flatten().collect()
}

fn inside_polygon(poly: &[(f64, f64)], p: [f64; 2]) -> bool {
    let mut inside = false;
    for i in 0..poly.len() {
        let (a, b) = (poly[i], poly[(i + 1) % poly.len()]);
        if (a.1 > p[1]) != (b.1 > p[1]) && p[0] < (b.0 - a.0) * (p[1] - a.1) / (b.1 - a.1) + a.0 {
            inside = !inside;
        }
    }
    inside
}

const SLACK: f64 = 1e-6;

#[test]
#[cfg_attr(miri, ignore)]
fn rectangular_clip() {
    let dir = scratch("rect");
    let bytes = host(&[(40.0, 0.0), (100.0, 100.0)], 0, false);
    let dest = dir.join("o.pvec");
    let out = convert(&bytes, &dest);
    // The horizontal line from x = 40, the vertical line whole, and the circle's arc beyond x = 40.
    assert_eq!(out.written, 3, "{:#?}", out.report.entities);
    let pts = all_points(&dest);
    assert!(
        pts.iter().all(|p| p[0] >= 40.0 - SLACK),
        "nothing left of the boundary"
    );
    let hmin = samples(&dest)
        .iter()
        .filter(|s| s.iter().all(|p| (p[1] - 50.0).abs() < SLACK))
        .flatten()
        .map(|p| p[0])
        .fold(f64::MAX, f64::min);
    assert!(
        (hmin - 40.0).abs() < SLACK,
        "the line is cut at the boundary: {hmin}"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn polygonal_clip() {
    let dir = scratch("poly");
    let tri = [(0.0, 0.0), (100.0, 0.0), (50.0, 100.0)];
    let bytes = host(&tri, 0, false);
    let dest = dir.join("o.pvec");
    let out = convert(&bytes, &dest);
    assert!(out.written >= 3, "{:#?}", out.report.entities);
    for p in all_points(&dest) {
        // On the triangle, with room for the cut's own rounding.
        let near = |dx: f64, dy: f64| inside_polygon(&tri, [p[0] + dx, p[1] + dy]);
        assert!(
            near(0.0, 0.0)
                || near(1e-4, 0.0)
                || near(-1e-4, 0.0)
                || near(0.0, 1e-4)
                || near(0.0, -1e-4),
            "{p:?} is outside the triangle"
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn inverted_clip() {
    let dir = scratch("inverted");
    // The outer box with the hole (40 to 60) bridged in: what an inverted clip stores.
    let ring = [
        (-10.0, -10.0),
        (110.0, -10.0),
        (110.0, 110.0),
        (-10.0, 110.0),
        (-10.0, -10.0),
        (40.0, 40.0),
        (40.0, 60.0),
        (60.0, 60.0),
        (60.0, 40.0),
        (40.0, 40.0),
    ];
    let bytes = host(&ring, 0, false);
    let dest = dir.join("o.pvec");
    let out = convert(&bytes, &dest);
    // Each line is cut in two by the hole, and the circle stays whole.
    assert_eq!(out.written, 5, "{:#?}", out.report.entities);
    for p in all_points(&dest) {
        assert!(
            !(p[0] > 40.0 + SLACK
                && p[0] < 60.0 - SLACK
                && p[1] > 40.0 + SLACK
                && p[1] < 60.0 - SLACK),
            "{p:?} is in the hole"
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn clip_on_ordinary_block() {
    // The same clip with no xref anywhere: a clip belongs to the INSERT, not to xrefs.
    let dir = scratch("ordinary");
    let bytes = host(&[(0.0, 0.0), (50.0, 100.0)], 0, false);
    let dest = dir.join("o.pvec");
    let out = convert(&bytes, &dest);
    assert!(out.report.xrefs.resolved.is_empty());
    assert!(all_points(&dest).iter().all(|p| p[0] <= 50.0 + SLACK));
    // Without the clip the lines reach 100.
    let mut doc = CadDocument::new();
    add_block(&mut doc, "BX");
    doc.add_entity(EntityType::Insert(Insert::new(
        "BX",
        Vector3::new(0.0, 0.0, 0.0),
    )))
    .unwrap();
    let plain = dir.join("plain.pvec");
    convert(&DwgWriter::write_to_vec(&doc).unwrap(), &plain);
    assert!(all_points(&plain).iter().any(|p| p[0] > 90.0));
}

#[test]
#[cfg_attr(miri, ignore)]
fn nested_clips_intersect() {
    let dir = scratch("nested");
    // BX is clipped to x >= 40 inside OUTER, whose own INSERT is clipped to x <= 60.
    let mut doc = CadDocument::new();
    add_block(&mut doc, "BX");
    let mut outer = BlockRecord::new("OUTER");
    outer.handle = doc.allocate_handle();
    let owner = outer.handle;
    doc.block_records.add(outer).unwrap();
    let inner = clipped_insert(
        &mut doc,
        "BX",
        [0.0, 0.0],
        &[(40.0, 0.0), (100.0, 100.0)],
        false,
    );
    let mut e = EntityType::Insert(inner);
    e.common_mut().owner_handle = owner;
    doc.add_entity(e).unwrap();
    let top = clipped_insert(
        &mut doc,
        "OUTER",
        [0.0, 0.0],
        &[(0.0, 0.0), (60.0, 100.0)],
        false,
    );
    doc.add_entity(EntityType::Insert(top)).unwrap();
    let dest = dir.join("o.pvec");
    convert(&DwgWriter::write_to_vec(&doc).unwrap(), &dest);
    let pts = all_points(&dest);
    assert!(!pts.is_empty());
    assert!(
        pts.iter()
            .all(|p| p[0] >= 40.0 - SLACK && p[0] <= 60.0 + SLACK),
        "only 40 to 60 is left"
    );
    assert!(
        pts.iter().any(|p| (p[0] - 40.0).abs() < SLACK)
            && pts.iter().any(|p| (p[0] - 60.0).abs() < SLACK)
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn clip_on_xref_insert() {
    let dir = scratch("xref");
    let mut child = CadDocument::new();
    child
        .add_entity(EntityType::Line(Line::from_coords(
            0.0, 50.0, 0.0, 100.0, 50.0, 0.0,
        )))
        .unwrap();
    fs::write(
        dir.join("child.dwg"),
        DwgWriter::write_to_vec(&child).unwrap(),
    )
    .unwrap();
    let mut doc = CadDocument::new();
    let mut r = BlockRecord::new("CHILD");
    r.flags.is_xref = true;
    r.xref_path = "child.dwg".to_owned();
    doc.block_records.add(r).unwrap();
    let insert = clipped_insert(
        &mut doc,
        "CHILD",
        [0.0, 0.0],
        &[(40.0, 0.0), (100.0, 100.0)],
        false,
    );
    doc.add_entity(EntityType::Insert(insert)).unwrap();
    let dest = dir.join("o.pvec");
    let bytes = DwgWriter::write_to_vec(&doc).unwrap();
    let out = PvecConversion::new(CadSource::Bytes(&bytes), &dest)
        .unit(SourceUnit::Meters)
        .xrefs(&dir)
        .convert()
        .unwrap();
    assert_eq!(out.written, 1);
    let pts = all_points(&dest);
    assert!(pts.iter().all(|p| p[0] >= 40.0 - SLACK) && pts.iter().any(|p| p[0] > 99.0));
}

#[test]
#[cfg_attr(miri, ignore)]
fn xclipframe_0_1_2() {
    let dir = scratch("frame");
    let boundary = [(40.0, 10.0), (90.0, 90.0)];
    let count = |frame: i16| {
        let dest = dir.join(format!("f{frame}.pvec"));
        convert(&host(&boundary, frame, false), &dest);
        samples(&dest)
    };
    let (f0, f1, f2) = (count(0), count(1), count(2));
    assert!(
        f1.len() > f0.len(),
        "the frame is drawn at 1: {} against {}",
        f1.len(),
        f0.len()
    );
    assert_eq!(
        f2.len(),
        f0.len(),
        "2 shows it on screen and does not plot it"
    );
    // The frame is the boundary: some of its points sit on x = 40 away from the block's own lines.
    assert!(
        f1.iter()
            .flatten()
            .any(|p| (p[0] - 40.0).abs() < SLACK && (p[1] - 10.0).abs() < SLACK)
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn front_back_planes_noted() {
    let dir = scratch("planes");
    let dest = dir.join("o.pvec");
    let out = convert(&host(&[(40.0, 0.0), (100.0, 100.0)], 0, true), &dest);
    assert_eq!(out.report.xrefs.notes, ["xclip-planes-ignored"]);
    let none = convert(
        &host(&[(40.0, 0.0), (100.0, 100.0)], 0, false),
        &dir.join("n.pvec"),
    );
    assert!(none.report.xrefs.notes.is_empty());
}
