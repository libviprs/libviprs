//! Issue #1704: a layout set that has written a sheet does not keep the sheet's per entity rows.
//! They are in the report file beside the artifact, and a set of sixty four sheets that kept them
//! in its output would hold every sheet's report at once. Needs `--features pvec-convert`.

#![cfg(feature = "pvec-convert")]

use std::fs;

use libviprs::cad::CadSource;
use libviprs::pvec::SourceUnit;
use libviprs::pvec::diagnostics::DiagnosticCode;
use libviprs::pvec::publish::report_path;
use libviprs::pvec_convert::PvecLayoutSet;

#[path = "pvec_1704_support/mod.rs"]
mod support;

fn set<'a>(bytes: &'a [u8], dir: &'a std::path::Path) -> PvecLayoutSet<'a> {
    PvecLayoutSet::new(CadSource::Bytes(bytes), dir)
        .stem("plan")
        .sheets(|c| c.unit(SourceUnit::Millimeters))
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1704_a_set_that_drops_rows_keeps_them_in_the_report_file_only() {
    let dir = std::env::temp_dir().join(format!("libviprs-1704l-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let bytes = support::drawing(3, 40);
    let out = set(&bytes, &dir)
        .keep_rows(false)
        .convert_with::<support::Synthetic>()
        .unwrap();
    assert_eq!(out.written().count(), 3);
    for sheet in out.written() {
        let done = sheet.outcome.as_ref().unwrap();
        assert!(done.report.entities.is_empty(), "rows were kept in memory");
        assert_eq!(
            done.report.totals.encountered, 40,
            "the totals still say what it met"
        );
        assert!(done.report.sheet.is_some(), "the sheet summary stays");
        let on_disk: serde_json::Value =
            serde_json::from_slice(&fs::read(report_path(&sheet.file)).unwrap()).unwrap();
        assert_eq!(
            on_disk["entities"].as_array().unwrap().len(),
            40,
            "the report file is whole"
        );
    }
    let _ = fs::remove_dir_all(dir);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1704_a_set_keeps_its_rows_by_default() {
    let dir = std::env::temp_dir().join(format!("libviprs-1704k-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let bytes = support::drawing(2, 40);
    let out = set(&bytes, &dir)
        .convert_with::<support::Synthetic>()
        .unwrap();
    for sheet in out.written() {
        assert_eq!(sheet.outcome.as_ref().unwrap().report.entities.len(), 40);
    }
    let _ = fs::remove_dir_all(dir);
}

const LINES: u32 = 40;
const UNMAPPED_EVERY: u32 = 4;
const UNMAPPED: u64 = LINES as u64 / UNMAPPED_EVERY as u64;

fn run_with_unmapped(
    tag: &str,
    keep: bool,
) -> (std::path::PathBuf, libviprs::pvec_convert::LayoutSetOutput) {
    let dir = std::env::temp_dir().join(format!("libviprs-1973{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let bytes = support::drawing_with_unmapped(3, LINES, UNMAPPED_EVERY);
    let out = PvecLayoutSet::new(CadSource::Bytes(&bytes), &dir)
        .stem("plan")
        .sheets(|c| c.unit(SourceUnit::Millimeters))
        .keep_rows(keep)
        .convert_with::<support::Synthetic>()
        .unwrap();
    (dir, out)
}

fn is_per_entity(d: &libviprs::pvec::diagnostics::Diagnostic) -> bool {
    d.handle.is_some()
        || matches!(
            d.code,
            DiagnosticCode::EntityRequiresCapability
                | DiagnosticCode::EntityUnsupported
                | DiagnosticCode::EntityIgnoredByPolicy
                | DiagnosticCode::InsertNotExpanded
        )
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1973_a_set_that_drops_rows_drops_the_per_entity_diagnostics_too() {
    let (dir, out) = run_with_unmapped("drop", false);
    assert_eq!(out.written().count(), 3);
    for sheet in out.written() {
        let done = sheet.outcome.as_ref().unwrap();
        let kept = &done.report.diagnostics;
        assert!(
            !kept.iter().any(is_per_entity),
            "{} per entity diagnostics stayed on a finished sheet",
            kept.iter().filter(|d| is_per_entity(d)).count()
        );
        assert_eq!(done.report.totals.encountered, u64::from(LINES));
        assert_eq!(
            done.report.totals.by_fidelity.values().sum::<u64>(),
            u64::from(LINES),
            "the counts still add up"
        );
        assert!(done.report.sheet.is_some(), "the sheet summary stays");
    }
    let _ = fs::remove_dir_all(dir);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1973_dropping_diagnostics_changes_no_count_summary_or_report_file() {
    let (kept_dir, kept) = run_with_unmapped("whole-k", true);
    let (dropped_dir, dropped) = run_with_unmapped("whole-d", false);
    for (a, b) in kept.written().zip(dropped.written()) {
        let (a_done, b_done) = (a.outcome.as_ref().unwrap(), b.outcome.as_ref().unwrap());
        assert_eq!(a_done.report.totals, b_done.report.totals);
        assert_eq!(a_done.report.sheet, b_done.report.sheet);
        assert_eq!(a_done.report.view, b_done.report.view);
        assert_eq!(a_done.report.xrefs, b_done.report.xrefs);
        assert_eq!(a_done.written, b_done.written);
        let on_disk = |sheet: &libviprs::pvec_convert::SheetOutcome| -> serde_json::Value {
            serde_json::from_slice(&fs::read(report_path(&sheet.file)).unwrap()).unwrap()
        };
        let (a_disk, b_disk) = (on_disk(a), on_disk(b));
        assert_eq!(a_disk, b_disk, "the report file is the same either way");
        let in_file = a_disk["diagnostics"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|d| d["handle"].is_number())
            .count() as u64;
        assert_eq!(
            in_file, UNMAPPED,
            "the file has every per entity diagnostic"
        );
    }
    let _ = fs::remove_dir_all(kept_dir);
    let _ = fs::remove_dir_all(dropped_dir);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1973_a_set_that_keeps_rows_keeps_the_diagnostics() {
    let (dir, out) = run_with_unmapped("keep", true);
    for sheet in out.written() {
        let kept = &sheet.outcome.as_ref().unwrap().report.diagnostics;
        assert_eq!(
            kept.iter().filter(|d| is_per_entity(d)).count() as u64,
            UNMAPPED
        );
    }
    let _ = fs::remove_dir_all(dir);
}
