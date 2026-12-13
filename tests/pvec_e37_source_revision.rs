//! Issue #1833 (E3.7): the artifact says which bytes it was compiled from and with which settings.
//!
//! The record (libviprs/pvec#346, capability 29) is written only when the caller asks for it with
//! `source_revision`. The digest is SHA-256 over the source exactly as the provider read it, and
//! `producer_params` is SHA-256 over the canonical conversion parameters, so one byte of the source, one
//! setting or one xref moves the record, and two machines that convert the same thing write the same
//! record. Needs `--features pvec-convert,pvec-raster`.

#![cfg(all(feature = "pvec-convert", feature = "pvec-raster"))]

#[path = "common/pdf_images.rs"]
mod fixture;

use std::cell::RefCell;
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use acadrust::entities::Line;
use acadrust::{CadDocument, DxfWriter, EntityType};
use libviprs::cad::{CadSource, ItemHandle};
use libviprs::pvec::pdf_image::PdfImageOptions;
use libviprs::pvec::publish::open_published;
use libviprs::pvec::{
    ArrayGrid, Availability, BlockRef, DwgProvider, EntityCursor, EntityScope, EntityStyle, Facet,
    FacetSource, InstancePath, LayerState, LayoutId, LayoutKind, LayoutState, ProvenanceStub,
    ProviderCaps, ProviderError, RawEntity, RawGeometry, SourceTransform, SourceUnit,
    XrefAttachment,
};
use libviprs::pvec_convert::{PdfConversion, PvecConversion, PvecLayoutSet};
use pvec_facade::unstable::SourceRevision;
use sha2::{Digest, Sha256};

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("libviprs-1833-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

fn sha(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

/// The record of the artifact at `dest`, or none when it carries no record.
fn record(dest: &Path) -> Option<SourceRevision> {
    open_published(dest).unwrap().descriptor().unwrap().source
}

/// A DXF with one line from the origin to (10, `y`): two of them differ in one digit.
fn dxf(y: f64) -> Vec<u8> {
    let mut doc = CadDocument::new();
    doc.add_entity(EntityType::Line(Line::from_coords(
        0.0, 0.0, 0.0, 10.0, y, 0.0,
    )))
    .unwrap();
    DxfWriter::new(&doc).write_to_vec().unwrap()
}

fn dwg_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/pvec/provider/vc_nested.dwg")
}

fn convert<'a>(
    source: CadSource<'a>,
    dest: &'a Path,
    configure: impl FnOnce(PvecConversion<'a>) -> PvecConversion<'a>,
) -> PvecConversion<'a> {
    configure(
        PvecConversion::new(source, dest)
            .unit(SourceUnit::Meters)
            .producer_version("e37"),
    )
}

// ---- DWG through acadrust ----

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1833_a_dwg_conversion_names_the_bytes_it_read_and_the_same_on_a_second_run() {
    let dir = scratch("dwg-same");
    let path = dwg_path();
    let bytes = fs::read(&path).unwrap();
    let (a, b, c) = (dir.join("a.pvec"), dir.join("b.pvec"), dir.join("c.pvec"));
    convert(CadSource::Path(&path), &a, |c| c.source_revision(""))
        .convert()
        .unwrap();
    convert(CadSource::Path(&path), &b, |c| c.source_revision(""))
        .convert()
        .unwrap();
    convert(CadSource::Bytes(&bytes), &c, |c| c.source_revision(""))
        .convert()
        .unwrap();

    let r = record(&a).expect("the artifact carries the record");
    assert_eq!(r.source_digest, sha(&bytes), "SHA-256 of the file as read");
    assert_eq!(r.source_length, bytes.len() as u64);
    assert_eq!(r.source_kind, 1, "a DWG, as in the provenance stream");
    assert_eq!(r.label, "", "no path leaks into the record");
    assert_ne!(r.producer_params, [0u8; 32]);
    assert_eq!(
        record(&b),
        Some(r.clone()),
        "the same source and settings, the same record"
    );
    assert_eq!(
        record(&c),
        Some(r),
        "a path and the same bytes give one record"
    );
    assert_eq!(
        fs::read(&a).unwrap(),
        fs::read(&b).unwrap(),
        "and the same artifact"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1833_the_label_is_the_callers_and_nothing_else_moves() {
    let dir = scratch("label");
    let path = dwg_path();
    let (a, b) = (dir.join("a.pvec"), dir.join("b.pvec"));
    convert(CadSource::Path(&path), &a, |c| c.source_revision(""))
        .convert()
        .unwrap();
    convert(CadSource::Path(&path), &b, |c| c.source_revision("plan-17"))
        .convert()
        .unwrap();
    let (ra, rb) = (record(&a).unwrap(), record(&b).unwrap());
    assert_eq!(rb.label, "plan-17");
    assert_eq!(
        (ra.source_digest, ra.producer_params),
        (rb.source_digest, rb.producer_params)
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1833_one_byte_of_the_source_or_one_setting_changes_the_record() {
    let dir = scratch("change");
    let (one, two) = (dxf(10.0), dxf(11.0));
    assert_eq!(one.len(), two.len());
    let diff = one.iter().zip(&two).filter(|(a, b)| a != b).count();
    assert!(diff >= 1, "the two drawings differ");
    let p = |n: &str| dir.join(format!("{n}.pvec"));
    convert(CadSource::Bytes(&one), &p("base"), |c| {
        c.source_revision("")
    })
    .convert()
    .unwrap();
    convert(CadSource::Bytes(&two), &p("bytes"), |c| {
        c.source_revision("")
    })
    .convert()
    .unwrap();
    convert(CadSource::Bytes(&one), &p("unit"), |c| {
        c.unit(SourceUnit::Millimeters).source_revision("")
    })
    .convert()
    .unwrap();
    let (base, bytes, unit) = (
        record(&p("base")).unwrap(),
        record(&p("bytes")).unwrap(),
        record(&p("unit")).unwrap(),
    );
    assert_ne!(base.source_digest, bytes.source_digest);
    assert_eq!(
        base.producer_params, bytes.producer_params,
        "the settings did not change"
    );
    assert_eq!(
        base.source_digest, unit.source_digest,
        "the source did not change"
    );
    assert_ne!(base.producer_params, unit.producer_params);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1833_a_changed_xref_is_a_changed_artifact_identity() {
    register(b"host", host());
    register(b"wing-a", wing());
    register(b"wing-b", wing());
    let dir = scratch("xref");
    let run = |n: &str, xref: Option<&'static [u8]>| {
        let dest = dir.join(format!("{n}.pvec"));
        let mut c = PvecConversion::new(CadSource::Bytes(b"host"), &dest)
            .unit(SourceUnit::Meters)
            .producer_version("e37")
            .source_revision("");
        if let Some(x) = xref {
            c = c.xref("WING", CadSource::Bytes(x));
        }
        c.convert_with::<Mock>().unwrap();
        record(&dest).unwrap()
    };
    let (none, a, a2, b) = (
        run("none", None),
        run("a", Some(b"wing-a")),
        run("a2", Some(b"wing-a")),
        run("b", Some(b"wing-b")),
    );
    assert_eq!(a, a2);
    assert_eq!(
        a.source_digest, b.source_digest,
        "the host is the same revision"
    );
    assert_ne!(
        a.producer_params, b.producer_params,
        "the xref moved the parameters"
    );
    assert_ne!(none.producer_params, a.producer_params);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1833_without_the_option_the_artifact_is_what_it_was() {
    let dir = scratch("off");
    let path = dwg_path();
    let (plain, with) = (dir.join("plain.pvec"), dir.join("with.pvec"));
    convert(CadSource::Path(&path), &plain, |c| c)
        .convert()
        .unwrap();
    convert(CadSource::Path(&path), &with, |c| c.source_revision(""))
        .convert()
        .unwrap();
    assert!(record(&plain).is_none(), "no record unless asked for");
    let (p, w) = (
        open_published(&plain).unwrap(),
        open_published(&with).unwrap(),
    );
    assert_eq!(
        p.entities().unwrap(),
        w.entities().unwrap(),
        "the geometry is the same"
    );
    assert!(
        !p.descriptor()
            .unwrap()
            .capabilities
            .iter()
            .any(|c| c.get() == 29)
    );
    assert!(
        w.descriptor()
            .unwrap()
            .capabilities
            .iter()
            .any(|c| c.get() == 29)
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1833_each_paper_layout_has_the_same_digest_and_its_own_parameters() {
    let dir = scratch("layouts");
    let mut doc = CadDocument::new();
    for name in ["SHEET_A", "SHEET_B"] {
        doc.add_layout(name).unwrap();
        doc.add_entity_to_layout(
            EntityType::Line(Line::from_coords(0.0, 0.0, 0.0, 5.0, 5.0, 0.0)),
            name,
        )
        .unwrap();
    }
    let bytes = DxfWriter::new(&doc).write_to_vec().unwrap();
    let out = PvecLayoutSet::new(CadSource::Bytes(&bytes), &dir)
        .stem("plan")
        .source_revision("")
        .sheets(|c| c.unit(SourceUnit::Millimeters).producer_version("e37"))
        .convert()
        .unwrap();
    let records: Vec<SourceRevision> = out
        .written()
        .map(|s| record(&s.file).expect("each sheet carries the record"))
        .collect();
    assert!(records.len() >= 2, "two sheets were written");
    assert!(records.iter().all(|r| r.source_digest == sha(&bytes)));
    assert_ne!(records[0].producer_params, records[1].producer_params);
    let _ = fs::remove_dir_all(&dir);
}

// ---- PDF ----

fn pdf() -> Vec<u8> {
    use fixture::*;
    one(
        rgb8(2, 2, &[9u8; 12]),
        "10 10 m 600 10 l 600 780 l 10 780 l h S 0.5 g 100 100 200 150 re f q 200 0 0 100 300 400 cm /Im1 Do Q",
    )
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1833_a_pdf_page_names_its_bytes_and_a_changed_setting_moves_only_the_parameters() {
    let dir = scratch("pdf");
    let bytes = pdf();
    let p = |n: &str| dir.join(format!("{n}.pvec"));
    PdfConversion::new(CadSource::Bytes(&bytes), &p("a"))
        .source_revision("")
        .convert()
        .unwrap();
    PdfConversion::new(CadSource::Bytes(&bytes), &p("b"))
        .source_revision("")
        .convert()
        .unwrap();
    let mut options = PdfImageOptions::default();
    options.tile_edge = 512;
    PdfConversion::new(CadSource::Bytes(&bytes), &p("c"))
        .image_options(options)
        .source_revision("")
        .convert()
        .unwrap();
    let (a, b, c) = (
        record(&p("a")).unwrap(),
        record(&p("b")).unwrap(),
        record(&p("c")).unwrap(),
    );
    assert_eq!(a.source_digest, sha(&bytes));
    assert_eq!(a.source_length, bytes.len() as u64);
    assert_eq!(a.source_kind, 3, "a PDF");
    assert_eq!(a, b);
    assert_eq!(a.source_digest, c.source_digest);
    assert_ne!(a.producer_params, c.producer_params);
    let mut changed = bytes.clone();
    *changed.last_mut().unwrap() ^= 1;
    let mut other = bytes.clone();
    other.push(b'\n');
    PdfConversion::new(CadSource::Bytes(&other), &p("d"))
        .source_revision("")
        .convert()
        .unwrap();
    let d = record(&p("d")).unwrap();
    assert_ne!(
        a.source_digest, d.source_digest,
        "a byte after the end is still a different revision"
    );
    assert_eq!(a.producer_params, d.producer_params);
    let _ = changed;
    let _ = fs::remove_dir_all(&dir);
}

// ---- the xref mock, as in tests/pvec_1631_xref.rs ----

#[derive(Clone, Default)]
struct Drawing {
    model: Vec<RawEntity>,
    layers: Vec<LayerState>,
    xrefs: Vec<XrefAttachment>,
}

thread_local! {
    static DRAWINGS: RefCell<HashMap<Vec<u8>, Drawing>> = RefCell::new(HashMap::new());
}

struct Mock(Drawing);

struct Cursor1(std::vec::IntoIter<RawEntity>);

impl EntityCursor for Cursor1 {
    fn next_entity(&mut self) -> Result<Option<RawEntity>, ProviderError> {
        Ok(self.0.next())
    }
}

impl DwgProvider for Mock {
    fn probe(_: CadSource<'_>) -> Result<bool, ProviderError> {
        Ok(true)
    }
    fn open(source: CadSource<'_>) -> Result<Self, ProviderError> {
        let CadSource::Bytes(b) = source else {
            panic!("the mock is only handed bytes");
        };
        DRAWINGS
            .with(|d| d.borrow().get(b).cloned())
            .map(Mock)
            .ok_or_else(|| ProviderError::Open {
                provider: "mock-1833",
                detail: "no drawing".into(),
            })
    }
    fn name(&self) -> &'static str {
        "mock-1833"
    }
    fn caps(&self) -> &ProviderCaps {
        static CAPS: std::sync::OnceLock<ProviderCaps> = std::sync::OnceLock::new();
        CAPS.get_or_init(|| {
            Facet::ALL.iter().fold(ProviderCaps::new(), |c, f| {
                c.with(*f, Availability::Reported, FacetSource::DecoderAdapter)
            })
        })
    }
    fn layouts(&self) -> Result<Vec<LayoutState>, ProviderError> {
        Ok(vec![LayoutState {
            id: LayoutId(0),
            name: "Model".into(),
            kind: LayoutKind::Model,
            block_name: "*Model_Space".into(),
        }])
    }
    fn layers(&self) -> Result<Vec<LayerState>, ProviderError> {
        Ok(self.0.layers.clone())
    }
    fn declared_unit(&self) -> Option<SourceUnit> {
        Some(SourceUnit::Meters)
    }
    fn xref_blocks(&self) -> Result<Vec<XrefAttachment>, ProviderError> {
        Ok(self.0.xrefs.clone())
    }
    fn entities<'a>(
        &'a self,
        scope: &EntityScope,
    ) -> Result<Box<dyn EntityCursor + 'a>, ProviderError> {
        match scope {
            EntityScope::Layout(_) => Ok(Box::new(Cursor1(self.0.model.clone().into_iter()))),
            other => Err(ProviderError::NoSuchScope(format!("{other:?}"))),
        }
    }
}

fn layer(name: &str) -> LayerState {
    LayerState {
        name: name.into(),
        plottable: true,
        ..LayerState::default()
    }
}

fn stub(handle: u64, class: &str, layer: &str) -> ProvenanceStub {
    ProvenanceStub {
        handle: Some(ItemHandle::new(handle)),
        class_name: class.into(),
        block_path: InstancePath::root(),
        layer: layer.into(),
    }
}

fn line(handle: u64, layer: &str, a: [f64; 2], b: [f64; 2]) -> RawEntity {
    RawEntity {
        style: EntityStyle::absent(),
        geometry: RawGeometry::Line {
            start: [a[0], a[1], 0.0],
            end: [b[0], b[1], 0.0],
        },
        provenance: stub(handle, "LINE", layer),
    }
}

fn host() -> Drawing {
    let insert = RawEntity {
        style: EntityStyle::absent(),
        geometry: RawGeometry::Insert(BlockRef {
            block_name: "WING".into(),
            transform: SourceTransform::new([0.001, 0.0, 0.0, 0.001, 10.0, 20.0]).unwrap(),
            normal: [0.0, 0.0, 1.0],
            grid: ArrayGrid::SINGLE,
            elevation: 0.0,
            z_scale: 1.0,
        }),
        provenance: stub(2, "INSERT", "0"),
    };
    Drawing {
        model: vec![line(1, "0", [1.0, 1.0], [2.0, 1.0]), insert],
        layers: vec![layer("0"), layer("WING|A-WALL")],
        xrefs: vec![XrefAttachment {
            block_name: "WING".into(),
            path: "/nonexistent-1833/WING.dwg".into(),
            overlay: false,
            unloaded: false,
        }],
    }
}

fn wing() -> Drawing {
    Drawing {
        model: vec![line(100, "A-WALL", [0.0, 0.0], [1000.0, 0.0])],
        layers: vec![layer("0"), layer("A-WALL")],
        xrefs: vec![],
    }
}

fn register(bytes: &[u8], d: Drawing) {
    DRAWINGS.with(|m| m.borrow_mut().insert(bytes.to_vec(), d));
}
