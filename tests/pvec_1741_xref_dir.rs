//! Xrefs found from a directory (#1741, EPIC D): `PvecConversion::xrefs(dir)` and `PdfPlot::xrefs(dir)`.
//!
//! The host and its xref drawings are written by acadrust's DwgWriter into a temp directory and
//! converted through the real provider. Each test reads what drew from the artifact. The overlay,
//! unloaded, cycle and depth rules come with a note each; a file that is not there is
//! `xref-not-found` with its stored path; a file that is there and bad stops the plot.
//! Needs `--features pvec-convert`.

#![cfg(feature = "pvec-convert")]

use std::fs;
use std::path::{Path, PathBuf};

use acadrust::entities::{Insert, Line};
use acadrust::objects::ObjectType;
use acadrust::tables::{BlockRecord, Layer};
use acadrust::types::Vector3;
use acadrust::{CadDocument, DwgWriter, EntityType};
use libviprs::cad::CadSource;
use libviprs::pvec::ViewProfile;
use libviprs::pvec::publish::open_published;
use libviprs::pvec::{SourceLimits, SourceUnit};
use libviprs::pvec_convert::{PdfPlot, PvecConversion, PvecConversionOutput, PvecConvertError};

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Attach,
    Overlay,
    Unloaded,
}

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("libviprs-1741-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

/// A drawing with a line of `len` on `layer`, and an xref block record and an INSERT of it for each of
/// `xrefs` (block name, stored path, kind). `inserted` says whether the INSERTs are there.
fn drawing(len: f64, layer: &str, xrefs: &[(&str, &str, Kind)], inserted: bool) -> CadDocument {
    let mut doc = CadDocument::new();
    if layer != "0" {
        doc.layers.add(Layer::new(layer)).unwrap();
    }
    let mut l = Line::from_coords(0.0, 0.0, 0.0, len, 0.0, 0.0);
    l.common.layer = layer.to_string();
    doc.add_entity(EntityType::Line(l)).unwrap();
    for (name, path, kind) in xrefs {
        let mut r = BlockRecord::new(*name);
        r.flags.is_xref = *kind != Kind::Overlay;
        r.flags.is_xref_overlay = *kind == Kind::Overlay;
        r.flags.is_xref_unloaded = *kind == Kind::Unloaded;
        r.xref_path = (*path).to_string();
        doc.block_records.add(r).unwrap();
        if inserted {
            doc.add_entity(EntityType::Insert(Insert::new(
                *name,
                Vector3::new(0.0, 10.0, 0.0),
            )))
            .unwrap();
        }
    }
    doc
}

fn bytes(doc: &CadDocument) -> Vec<u8> {
    DwgWriter::write_to_vec(doc).expect("write")
}

fn put(root: &Path, rel: &str, doc: &CadDocument) {
    let p = root.join(rel);
    fs::create_dir_all(p.parent().unwrap()).unwrap();
    fs::write(p, bytes(doc)).unwrap();
}

fn convert<'a>(
    host: &'a [u8],
    dest: &'a Path,
    configure: impl FnOnce(PvecConversion<'a>) -> PvecConversion<'a>,
) -> Result<PvecConversionOutput, PvecConvertError> {
    configure(PvecConversion::new(CadSource::Bytes(host), dest).unit(SourceUnit::Meters)).convert()
}

fn drawn(dest: &Path) -> usize {
    open_published(dest).unwrap().entities().unwrap().len()
}

fn notes(out: &PvecConversionOutput) -> &[String] {
    &out.report.xrefs.notes
}

#[test]
#[cfg_attr(miri, ignore)]
fn attached_xref_found_by_stored_relative_path() {
    let dir = scratch("attach");
    put(&dir, "xrefs/wing.dwg", &drawing(7.0, "0", &[], false));
    let host = bytes(&drawing(
        5.0,
        "0",
        &[("WING", "..\\xrefs\\wing.dwg", Kind::Attach)],
        true,
    ));
    let dest = dir.join("o.pvec");
    // Without a directory only the host's own line draws.
    let none = convert(&host, &dest, |c| c).unwrap();
    assert_eq!(none.written, 1, "{:#?}", none.report.entities);
    let out = convert(&host, &dest, |c| c.xrefs(&dir)).unwrap();
    assert_eq!(out.written, 2, "{:#?}", out.report.entities);
    assert_eq!(drawn(&dest), 2);
    assert_eq!(out.report.xrefs.resolved, ["WING"]);
    assert!(notes(&out).is_empty(), "{:?}", notes(&out));
}

#[test]
#[cfg_attr(miri, ignore)]
fn found_by_file_name_when_path_is_absolute() {
    let dir = scratch("absolute");
    put(&dir, "WING.DWG", &drawing(7.0, "0", &[], false));
    let host = bytes(&drawing(
        5.0,
        "0",
        &[("WING", "C:\\Projects\\X\\xrefs\\wing.dwg", Kind::Attach)],
        true,
    ));
    let out = convert(&host, &dir.join("o.pvec"), |c| c.xrefs(&dir)).unwrap();
    assert_eq!(out.written, 2, "the tail is the file name, case ignored");
}

#[test]
#[cfg_attr(miri, ignore)]
fn missing_xref_noted_with_stored_path() {
    let dir = scratch("missing");
    let host = bytes(&drawing(
        5.0,
        "0",
        &[("WING", "..\\x\\gone.dwg", Kind::Attach)],
        true,
    ));
    let out =
        convert(&host, &dir.join("o.pvec"), |c| c.xrefs(&dir)).expect("a missing file is a note");
    assert_eq!(out.written, 1);
    assert_eq!(notes(&out), ["xref-not-found ..\\x\\gone.dwg"]);
}

#[test]
#[cfg_attr(miri, ignore)]
fn first_level_overlay_drawn() {
    let dir = scratch("overlay");
    put(&dir, "ov.dwg", &drawing(7.0, "0", &[], false));
    let host = bytes(&drawing(5.0, "0", &[("OV", "ov.dwg", Kind::Overlay)], true));
    let out = convert(&host, &dir.join("o.pvec"), |c| c.xrefs(&dir)).unwrap();
    assert_eq!(out.written, 2, "{:#?}", out.report.entities);
    assert!(notes(&out).is_empty());
}

#[test]
#[cfg_attr(miri, ignore)]
fn nested_overlay_skipped_and_noted() {
    let dir = scratch("nested-overlay");
    // A is attached by the host and itself overlays B, which is not drawn.
    put(&dir, "b.dwg", &drawing(9.0, "0", &[], false));
    put(
        &dir,
        "a.dwg",
        &drawing(7.0, "0", &[("B", "b.dwg", Kind::Overlay)], true),
    );
    let host = bytes(&drawing(5.0, "0", &[("A", "a.dwg", Kind::Attach)], true));
    let out = convert(&host, &dir.join("o.pvec"), |c| c.xrefs(&dir)).unwrap();
    assert_eq!(
        out.written, 2,
        "host and A, not B: {:#?}",
        out.report.entities
    );
    assert_eq!(notes(&out), ["xref-overlay-skipped B"]);
}

#[test]
#[cfg_attr(miri, ignore)]
fn unloaded_skipped_even_when_present() {
    let dir = scratch("unloaded");
    put(&dir, "wing.dwg", &drawing(7.0, "0", &[], false));
    let host = bytes(&drawing(
        5.0,
        "0",
        &[("WING", "wing.dwg", Kind::Unloaded)],
        true,
    ));
    let out = convert(&host, &dir.join("o.pvec"), |c| c.xrefs(&dir)).unwrap();
    assert_eq!(out.written, 1);
    assert_eq!(notes(&out), ["xref-unloaded WING"]);
    // The same holds for a drawing the caller mapped by hand.
    let wing = bytes(&drawing(7.0, "0", &[], false));
    let hand = convert(&host, &dir.join("h.pvec"), |c| {
        c.xref("WING", CadSource::Bytes(&wing))
    })
    .unwrap();
    assert_eq!(hand.written, 1);
}

#[test]
#[cfg_attr(miri, ignore)]
fn cycle_noted_not_looped() {
    let dir = scratch("cycle");
    // a.dwg attaches itself.
    put(
        &dir,
        "a.dwg",
        &drawing(7.0, "0", &[("SELF", "a.dwg", Kind::Attach)], false),
    );
    let host = bytes(&drawing(5.0, "0", &[("A", "a.dwg", Kind::Attach)], true));
    let out = convert(&host, &dir.join("o.pvec"), |c| c.xrefs(&dir)).unwrap();
    assert_eq!(out.written, 2);
    assert_eq!(notes(&out), ["xref-cycle SELF"]);
}

#[test]
#[cfg_attr(miri, ignore)]
fn depth_limit_noted() {
    let dir = scratch("depth");
    // host -> A -> B -> C, declared and not inserted, with a depth limit of one: C is below it.
    put(&dir, "c.dwg", &drawing(3.0, "0", &[], false));
    put(
        &dir,
        "b.dwg",
        &drawing(4.0, "0", &[("C", "c.dwg", Kind::Attach)], false),
    );
    put(
        &dir,
        "a.dwg",
        &drawing(7.0, "0", &[("B", "b.dwg", Kind::Attach)], false),
    );
    let host = bytes(&drawing(5.0, "0", &[("A", "a.dwg", Kind::Attach)], true));
    let mut limits = SourceLimits::default();
    limits.max_block_depth = 1;
    let out = convert(&host, &dir.join("o.pvec"), |c| c.xrefs(&dir).limits(limits)).unwrap();
    assert_eq!(notes(&out), ["xref-too-deep C"]);
}

#[test]
#[cfg_attr(miri, ignore)]
fn visretain_1_keeps_host_row() {
    let dir = scratch("visretain1");
    // The host's CHILD|WALLS row is off; the xref file's own WALLS row is on.
    put(&dir, "child.dwg", &drawing(7.0, "WALLS", &[], false));
    let mut host = drawing(5.0, "0", &[("CHILD", "child.dwg", Kind::Attach)], true);
    let mut row = Layer::new("CHILD|WALLS");
    row.turn_off();
    host.layers.add(row).unwrap();
    host.header.retain_xref_visibility = true;
    let host = bytes(&host);
    let out = convert(&host, &dir.join("o.pvec"), |c| c.xrefs(&dir)).unwrap();
    assert_eq!(
        out.written, 1,
        "the host's row hides it: {:#?}",
        out.report.entities
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn visretain_0_takes_xref_layer_row() {
    let dir = scratch("visretain0");
    put(&dir, "child.dwg", &drawing(7.0, "WALLS", &[], false));
    let mut host = drawing(5.0, "0", &[("CHILD", "child.dwg", Kind::Attach)], true);
    let mut row = Layer::new("CHILD|WALLS");
    row.turn_off();
    host.layers.add(row).unwrap();
    host.header.retain_xref_visibility = false;
    let host = bytes(&host);
    let out = convert(&host, &dir.join("o.pvec"), |c| c.xrefs(&dir)).unwrap();
    assert_eq!(
        out.written, 2,
        "the xref file's own row shows it: {:#?}",
        out.report.entities
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn xref_charged_to_allocation_budget() {
    let dir = scratch("budget");
    put(&dir, "wing.dwg", &drawing(7.0, "0", &[], false));
    let host = bytes(&drawing(
        5.0,
        "0",
        &[("WING", "wing.dwg", Kind::Attach)],
        true,
    ));
    let mut limits = SourceLimits::default();
    // Room for the host, none for opening the xref.
    limits.max_allocation_bytes = 1_000;
    let err = convert(&host, &dir.join("o.pvec"), |c| c.xrefs(&dir).limits(limits)).unwrap_err();
    assert!(
        matches!(
            &err,
            PvecConvertError::AllocationBudget { stage: "xref", .. }
        ),
        "{err:?}"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn more_than_256_xrefs_refused() {
    let dir = scratch("many");
    put(&dir, "w.dwg", &drawing(7.0, "0", &[], false));
    let names: Vec<String> = (0..257).map(|i| format!("X{i}")).collect();
    let refs: Vec<(&str, &str, Kind)> = names
        .iter()
        .map(|n| (n.as_str(), "w.dwg", Kind::Attach))
        .collect();
    let host = bytes(&drawing(5.0, "0", &refs, false));
    let err = convert(&host, &dir.join("o.pvec"), |c| c.xrefs(&dir)).unwrap_err();
    assert!(
        matches!(&err, PvecConvertError::PlotFile(e) if e.code() == "plot-file-too-many"),
        "{err:?}"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn by_name_mapping_wins_over_directory() {
    let dir = scratch("by-name");
    put(&dir, "wing.dwg", &drawing(7.0, "0", &[], false));
    // The mapped drawing has three lines' worth of nothing: an empty one, so only the host draws.
    let empty = bytes(&CadDocument::new());
    let host = bytes(&drawing(
        5.0,
        "0",
        &[("WING", "wing.dwg", Kind::Attach)],
        true,
    ));
    let out = convert(&host, &dir.join("o.pvec"), |c| {
        c.xrefs(&dir).xref("WING", CadSource::Bytes(&empty))
    })
    .unwrap();
    assert_eq!(
        out.written, 1,
        "the mapped drawing is the one used: {:#?}",
        out.report.entities
    );
}

#[cfg(unix)]
#[test]
#[cfg_attr(miri, ignore)]
fn an_xref_that_leaves_the_directory_stops_the_plot() {
    let base = scratch("link");
    let (root, outside) = (base.join("root"), base.join("outside"));
    fs::create_dir_all(&root).unwrap();
    put(&outside, "wing.dwg", &drawing(7.0, "0", &[], false));
    std::os::unix::fs::symlink(outside.join("wing.dwg"), root.join("wing.dwg")).unwrap();
    let host = bytes(&drawing(
        5.0,
        "0",
        &[("WING", "wing.dwg", Kind::Attach)],
        true,
    ));
    let dest = base.join("o.pvec");
    let err = convert(&host, &dest, |c| c.xrefs(&root)).unwrap_err();
    assert!(
        matches!(&err, PvecConvertError::PlotFile(e) if e.code() == "plot-file-unsafe"),
        "{err:?}"
    );
    assert!(!dest.exists(), "nothing is written");
}

#[test]
#[cfg_attr(miri, ignore)]
fn references_resolves_the_hosts_xrefs() {
    let dir = scratch("refs");
    put(&dir, "xrefs/wing.dwg", &drawing(7.0, "0", &[], false));
    let host = bytes(&drawing(
        5.0,
        "0",
        &[
            ("WING", "..\\xrefs\\wing.dwg", Kind::Attach),
            ("GONE", "gone.dwg", Kind::Attach),
            ("OFF", "off.dwg", Kind::Unloaded),
        ],
        true,
    ));
    let dest = dir.join("o.pvec");
    let refs = PvecConversion::new(CadSource::Bytes(&host), &dest)
        .xrefs(&dir)
        .references()
        .unwrap();
    let by = |s: &str| refs.files.iter().find(|f| f.stored == s).unwrap();
    assert!(
        by("..\\xrefs\\wing.dwg")
            .resolved
            .as_ref()
            .unwrap()
            .ends_with("xrefs/wing.dwg")
    );
    assert_eq!(by("gone.dwg").resolved, None);
    assert_eq!(refs.notes, ["xref-not-found gone.dwg", "xref-unloaded OFF"]);
    assert!(!dest.exists());
}

/// A sheet `Sheet A` that holds a line and an INSERT of the xref block `WING` stored as `path`.
fn sheet_host(path: &str) -> Vec<u8> {
    let mut doc = CadDocument::new();
    let layout = doc.add_layout("Sheet A").expect("layout");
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
    let mut r = BlockRecord::new("WING");
    r.flags.is_xref = true;
    r.xref_path = path.to_owned();
    doc.block_records.add(r).unwrap();
    doc.add_entity_to_layout(
        EntityType::Line(Line::from_coords(10.0, 10.0, 0.0, 60.0, 10.0, 0.0)),
        "Sheet A",
    )
    .unwrap();
    doc.add_entity_to_layout(
        EntityType::Insert(Insert::new("WING", Vector3::new(0.0, 50.0, 0.0))),
        "Sheet A",
    )
    .unwrap();
    bytes(&doc)
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_pdf_plot_takes_xrefs_from_a_directory() {
    let dir = scratch("pdf");
    put(&dir, "xrefs/wing.dwg", &drawing(100.0, "0", &[], false));
    let host = sheet_host("..\\xrefs\\wing.dwg");
    let plot = |dest: &Path, xrefs: Option<&Path>| {
        let mut p = PdfPlot::new(CadSource::Bytes(&host), dest)
            .unit(SourceUnit::Millimeters)
            .view_profile(ViewProfile::print_profile("Sheet A"))
            .layouts(["Sheet A"]);
        if let Some(d) = xrefs {
            p = p.xrefs(d);
        }
        p.convert().expect("the plot")
    };
    let (with, without) = (dir.join("with.pdf"), dir.join("without.pdf"));
    let found = plot(&with, Some(&dir));
    assert!(
        found.notes.iter().all(|n| !n.starts_with("xref-")),
        "{:?}",
        found.notes
    );
    plot(&without, None);
    assert!(
        fs::read(&with).unwrap().len() > fs::read(&without).unwrap().len(),
        "the xref's line is on the page: {} against {} bytes, notes {:?} and {:?}",
        fs::read(&with).unwrap().len(),
        fs::read(&without).unwrap().len(),
        found.notes,
        found.pages
    );
    let empty = scratch("pdf-empty");
    let missing = plot(&dir.join("missing.pdf"), Some(&empty));
    assert!(
        missing
            .notes
            .iter()
            .any(|n| n == "xref-not-found ..\\xrefs\\wing.dwg"),
        "{:?}",
        missing.notes
    );
}
