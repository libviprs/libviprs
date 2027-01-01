//! Issue #1988: a layout set that drops rows writes a report file without them. A plot sheet of a
//! real drawing met a million entities and its report file ran to 0.79 GB beside a 3 MB artifact.
//! Needs `--features pvec-convert`.

#![cfg(feature = "pvec-convert")]

use std::fs;
use std::path::{Path, PathBuf};

use libviprs::cad::CadSource;
use libviprs::pvec::SourceUnit;
use libviprs::pvec::diagnostics::DiagnosticCode;
use libviprs::pvec::publish::report_path;
use libviprs::pvec::report::ConversionReport;
use libviprs::pvec_convert::{LayoutSetOutput, PvecLayoutSet};
use serde_json::Value;

#[path = "pvec_1704_support/mod.rs"]
mod support;

const SHEETS: u32 = 2;
const LINES: u32 = 400;
const UNMAPPED_EVERY: u32 = 2;
const UNMAPPED: u64 = (LINES / UNMAPPED_EVERY) as u64;

fn run(tag: &str, keep: bool) -> (PathBuf, LayoutSetOutput) {
    let dir = std::env::temp_dir().join(format!("libviprs-1988{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let bytes = support::drawing_with_unmapped(SHEETS, LINES, UNMAPPED_EVERY);
    let out = PvecLayoutSet::new(CadSource::Bytes(&bytes), &dir)
        .stem("plan")
        .sheets(|c| c.unit(SourceUnit::Millimeters))
        .keep_rows(keep)
        .convert_with::<support::Synthetic>()
        .unwrap();
    (dir, out)
}

fn on_disk(artifact: &Path) -> Value {
    serde_json::from_slice(&fs::read(report_path(artifact)).unwrap()).unwrap()
}

fn per_entity_codes() -> Vec<Value> {
    [
        DiagnosticCode::EntityRequiresCapability,
        DiagnosticCode::EntityUnsupported,
        DiagnosticCode::EntityIgnoredByPolicy,
        DiagnosticCode::InsertNotExpanded,
    ]
    .iter()
    .map(|c| serde_json::to_value(c).unwrap())
    .collect()
}

fn is_per_entity(d: &Value) -> bool {
    d["handle"].is_number() || per_entity_codes().contains(&d["code"])
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1988_the_report_file_of_a_set_that_drops_rows_has_no_entity_rows() {
    let (dir, out) = run("rows", false);
    assert_eq!(out.written().count(), SHEETS as usize);
    for sheet in out.written() {
        let file = on_disk(&sheet.file);
        assert!(
            file["entities"].as_array().unwrap().is_empty(),
            "{} entity rows are in the report file",
            file["entities"].as_array().unwrap().len()
        );
        let read = ConversionReport::from_json_slice(&fs::read(report_path(&sheet.file)).unwrap())
            .unwrap();
        assert!(read.entities.is_empty());
        assert_eq!(read.totals.encountered, u64::from(LINES));
    }
    let _ = fs::remove_dir_all(dir);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1988_the_report_file_of_a_set_that_drops_rows_has_no_per_entity_diagnostics() {
    let (dir, out) = run("diag", false);
    for sheet in out.written() {
        let file = on_disk(&sheet.file);
        let kept = file["diagnostics"]
            .as_array()
            .map_or(0, |d| d.iter().filter(|d| is_per_entity(d)).count());
        assert_eq!(
            kept, 0,
            "{kept} per entity diagnostics are in the report file"
        );
    }
    let _ = fs::remove_dir_all(dir);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1988_the_report_file_of_a_set_that_drops_rows_keeps_its_counts() {
    let (dir, out) = run("counts", false);
    for sheet in out.written() {
        let file = on_disk(&sheet.file);
        assert_eq!(file["totals"]["encountered"], u64::from(LINES));
        let by_fidelity: u64 = file["totals"]["by_fidelity"]
            .as_object()
            .unwrap()
            .values()
            .map(|v| v.as_u64().unwrap())
            .sum();
        assert_eq!(by_fidelity, u64::from(LINES), "the counts still add up");
        assert!(file["sheet"].is_object(), "the sheet summary stays");
        assert!(file["view"].is_object());
    }
    let _ = fs::remove_dir_all(dir);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1988_the_report_file_says_how_many_rows_it_dropped() {
    let (dir, out) = run("note", false);
    for sheet in out.written() {
        let file = on_disk(&sheet.file);
        assert_eq!(file["rows_dropped"]["entities"], u64::from(LINES));
        assert_eq!(file["rows_dropped"]["diagnostics"], UNMAPPED);
    }
    let _ = fs::remove_dir_all(dir);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1988_the_report_file_of_a_set_that_drops_rows_is_a_fraction_of_the_whole_one() {
    let (kept_dir, kept) = run("size-k", true);
    let (dropped_dir, dropped) = run("size-d", false);
    for (a, b) in kept.written().zip(dropped.written()) {
        let whole = fs::metadata(report_path(&a.file)).unwrap().len();
        let slim = fs::metadata(report_path(&b.file)).unwrap().len();
        assert!(slim * 10 < whole, "{slim} bytes against {whole}");
    }
    let _ = fs::remove_dir_all(kept_dir);
    let _ = fs::remove_dir_all(dropped_dir);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1988_the_other_diagnostics_stay_in_the_report_file() {
    let (kept_dir, kept) = run("other-k", true);
    let (dropped_dir, dropped) = run("other-d", false);
    for (a, b) in kept.written().zip(dropped.written()) {
        let whole = on_disk(&a.file);
        let expected: Vec<&Value> = whole["diagnostics"]
            .as_array()
            .map(|d| d.iter().filter(|d| !is_per_entity(d)).collect())
            .unwrap_or_default();
        let slim = on_disk(&b.file);
        let got: Vec<&Value> = slim["diagnostics"]
            .as_array()
            .map(|d| d.iter().collect())
            .unwrap_or_default();
        assert_eq!(got, expected);
    }
    let _ = fs::remove_dir_all(kept_dir);
    let _ = fs::remove_dir_all(dropped_dir);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1988_a_set_that_keeps_rows_writes_the_whole_report_file() {
    let (dir, out) = run("whole", true);
    for sheet in out.written() {
        let file = on_disk(&sheet.file);
        assert_eq!(file["entities"].as_array().unwrap().len(), LINES as usize);
        let per_entity = file["diagnostics"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|d| is_per_entity(d))
            .count() as u64;
        assert_eq!(per_entity, UNMAPPED);
        assert!(file.get("rows_dropped").is_none(), "nothing was dropped");
    }
    let _ = fs::remove_dir_all(dir);
}
