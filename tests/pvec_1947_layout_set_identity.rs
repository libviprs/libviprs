#![cfg(all(feature = "pvec-convert", feature = "dwg-acadrust"))]

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use acadrust::entities::Line;
use acadrust::{CadDocument, DxfWriter, EntityType};
use libviprs::cad::CadSource;
use libviprs::pvec::SourceUnit;
use libviprs::pvec::publish::open_published;
use libviprs::pvec_convert::PvecLayoutSet;

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("libviprs-1947-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

fn drawing(ends: &[(&str, f64)]) -> Vec<u8> {
    let mut doc = CadDocument::new();
    for (name, x) in ends {
        doc.add_layout(name).unwrap();
        doc.add_entity_to_layout(
            EntityType::Line(Line::from_coords(0.0, 0.0, 0.0, *x, 5.0, 0.0)),
            name,
        )
        .unwrap();
    }
    DxfWriter::new(&doc).write_to_vec().unwrap()
}

struct Sheet {
    bytes: Vec<u8>,
    map: Vec<u8>,
    lineage: [u8; 16],
    ordinal: u32,
    parent: [u8; 32],
    digest: [u8; 32],
}

type Sheets = BTreeMap<String, Sheet>;

fn name(s: &libviprs::pvec_convert::SheetOutcome) -> String {
    s.file.file_name().unwrap().to_string_lossy().into_owned()
}

fn compile(dxf: &[u8], previous: Option<&Sheets>, tag: &str) -> Sheets {
    let dir = scratch(tag);
    let out = PvecLayoutSet::new(CadSource::Bytes(dxf), &dir)
        .stem("plan")
        .sheets(|c| c.unit(SourceUnit::Millimeters).producer_version("1947"))
        .identity(move |sheet: &str| {
            previous
                .and_then(|p| p.get(sheet))
                .map(|s| (s.bytes.clone(), s.map.clone()))
        })
        .convert()
        .unwrap();
    let sheets = out
        .written()
        .map(|s| {
            let done = s.outcome.as_ref().unwrap();
            let reader = open_published(&s.file).unwrap();
            let header = reader.identity().unwrap().expect("an identity header");
            let digest = reader.descriptor().unwrap().artifact_digest.unwrap();
            (
                name(s),
                Sheet {
                    bytes: fs::read(&s.file).unwrap(),
                    map: done
                        .id_map
                        .clone()
                        .expect("an identity sheet returns its id map"),
                    lineage: header.lineage,
                    ordinal: header.ordinal,
                    parent: header.parent,
                    digest,
                },
            )
        })
        .collect();
    let _ = fs::remove_dir_all(&dir);
    sheets
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1947_each_sheet_of_a_first_revision_has_its_own_lineage() {
    let first = compile(
        &drawing(&[("SHEET_A", 10.0), ("SHEET_B", 20.0)]),
        None,
        "own",
    );
    assert_eq!(first.len(), 2);
    let lineages: Vec<_> = first.values().map(|s| s.lineage).collect();
    assert_ne!(lineages[0], lineages[1], "two sheets never share a lineage");
    assert!(first.values().all(|s| s.ordinal == 0));
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1947_a_second_revision_keeps_each_sheets_lineage_and_parent_apart() {
    let first = compile(
        &drawing(&[("SHEET_A", 10.0), ("SHEET_B", 20.0)]),
        None,
        "chain-1",
    );
    let second = compile(
        &drawing(&[("SHEET_A", 10.0), ("SHEET_B", 25.0)]),
        Some(&first),
        "chain-2",
    );
    assert_eq!(
        first.keys().collect::<Vec<_>>(),
        second.keys().collect::<Vec<_>>()
    );
    for (file, old) in &first {
        let new = &second[file];
        assert_eq!(new.lineage, old.lineage, "{file} stays in its lineage");
        assert_eq!(new.ordinal, 1, "{file} is the next revision");
        assert_eq!(new.parent, old.digest, "{file} names its own parent");
    }
    let parents: Vec<_> = second.values().map(|s| s.parent).collect();
    assert_ne!(parents[0], parents[1]);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1947_a_sheet_without_a_parent_starts_a_new_lineage() {
    let first = compile(&drawing(&[("SHEET_A", 10.0)]), None, "new-1");
    let second = compile(
        &drawing(&[("SHEET_A", 10.0), ("SHEET_B", 20.0)]),
        Some(&first),
        "new-2",
    );
    let (a, b) = (
        second.iter().find(|(f, _)| f.contains("SHEET_A")).unwrap(),
        second.iter().find(|(f, _)| f.contains("SHEET_B")).unwrap(),
    );
    let old = first.iter().find(|(f, _)| f.contains("SHEET_A")).unwrap().1;
    assert_eq!(a.1.lineage, old.lineage);
    assert_eq!(a.1.ordinal, 1);
    assert_eq!(b.1.ordinal, 0, "the new sheet is a first revision");
    assert_ne!(b.1.lineage, a.1.lineage);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1947_converting_twice_gives_identical_sheets_and_id_maps() {
    let dxf = drawing(&[("SHEET_A", 10.0), ("SHEET_B", 20.0)]);
    let (a, b) = (
        compile(&dxf, None, "twice-a"),
        compile(&dxf, None, "twice-b"),
    );
    for (file, x) in &a {
        assert_eq!(x.bytes, b[file].bytes);
        assert_eq!(x.map, b[file].map);
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1947_the_lookup_is_asked_for_each_sheet_by_file_name() {
    let dir = scratch("asked");
    let asked = std::cell::RefCell::new(Vec::new());
    let out = PvecLayoutSet::new(
        CadSource::Bytes(&drawing(&[("SHEET_A", 10.0), ("SHEET_B", 20.0)])),
        &dir,
    )
    .stem("plan")
    .sheets(|c| c.unit(SourceUnit::Millimeters))
    .identity(|sheet: &str| {
        asked.borrow_mut().push(sheet.to_owned());
        None
    })
    .convert()
    .unwrap();
    let attempted: Vec<_> = out.sheets.iter().map(name).collect();
    assert_eq!(asked.into_inner(), attempted);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1947_without_identity_no_sheet_has_a_map_or_a_header() {
    let dir = scratch("plain");
    let out = PvecLayoutSet::new(CadSource::Bytes(&drawing(&[("SHEET_A", 10.0)])), &dir)
        .stem("plan")
        .sheets(|c| c.unit(SourceUnit::Millimeters))
        .convert()
        .unwrap();
    for s in out.written() {
        assert!(s.outcome.as_ref().unwrap().id_map.is_none());
        assert!(
            open_published(&s.file)
                .unwrap()
                .identity()
                .unwrap()
                .is_none()
        );
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1947_no_sheet_seeds_its_lineage_from_zero_bytes() {
    let one = compile(
        &drawing(&[("SHEET_A", 10.0), ("SHEET_B", 20.0)]),
        None,
        "zero-a",
    );
    let other = compile(
        &drawing(&[("SHEET_A", 11.0), ("SHEET_B", 21.0)]),
        None,
        "zero-b",
    );
    assert_eq!(
        one.keys().collect::<Vec<_>>(),
        other.keys().collect::<Vec<_>>()
    );
    for (file, sheet) in &one {
        assert_ne!(
            sheet.lineage, other[file].lineage,
            "{file} was seeded from the source digest"
        );
    }
}
