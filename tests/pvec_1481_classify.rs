#![cfg(all(feature = "pvec-convert", feature = "dwg-acadrust"))]

#[path = "common/pvec_alloc.rs"]
mod pvec_alloc;
#[path = "common/pvec_bench.rs"]
mod pvec_bench;
#[path = "common/pvec_stages.rs"]
mod pvec_stages;

use std::sync::{Arc, Mutex};

use libviprs::cad::CadSource;
use libviprs::pvec::SourceUnit;
use libviprs::pvec::publish::report_path;
use libviprs::pvec::writer::{LeafConfig, SpillConfig};
use libviprs::pvec_convert::{PvecConversion, PvecConvertError};
use libviprs::{CancelToken, EngineEvent, EngineObserver};
use pvec_bench::{CELLS, cells, generate, manifest, sha256_hex};
use serde_json::{Value, json};

#[global_allocator]
static ALLOC: pvec_alloc::Counting = pvec_alloc::Counting;

static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

const PIN: &str = "tests/fixtures/pvec_1481_output_pin.json";

const PINNED_VERSION: &str = "determinism-gate";

const BUDGET_BYTES_PER_ENTITY: u64 = 1_450;

fn params(cell: &str) -> Value {
    let m = manifest();
    let mut p = cells(&m)[cell]["params"].clone();
    if cell == "large_industrial" {
        p["entities"] = json!(p["entities"].as_u64().unwrap() / 20);
    }
    p
}

fn drawing(cell: &str) -> Vec<u8> {
    let m = manifest();
    let g = cells(&m)[cell]["generator"].as_str().unwrap().to_owned();
    generate(&g, &params(cell))
}

fn converted(bytes: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let dir = tempfile::tempdir().unwrap();
    let dest = dir.path().join("cell.pvec");
    PvecConversion::new(CadSource::Bytes(bytes), &dest)
        .unit(SourceUnit::Meters)
        .producer_version(PINNED_VERSION)
        .convert()
        .expect("converts");
    (
        std::fs::read(&dest).unwrap(),
        std::fs::read(report_path(&dest)).unwrap(),
    )
}

#[test]
#[cfg_attr(miri, ignore)]
fn the_pinned_cells_are_written_with_the_pinned_producer_version_1805() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let (artifact, _) = converted(&drawing("simple"));
    let reader = pvec_facade::PvecReader::open(artifact).unwrap();
    assert_eq!(reader.manifest().producer_version, PINNED_VERSION);
}

#[test]
#[cfg_attr(miri, ignore)]
fn classify_peak_above_the_opened_provider_stays_under_budget_1518() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let bytes = drawing("large_industrial");
    let (opened, _) = pvec_stages::open_only(&bytes);
    let dir = tempfile::tempdir().unwrap();
    let dest = dir.path().join("out.pvec");
    let mark = pvec_alloc::mark();
    let out = PvecConversion::new(CadSource::Bytes(&bytes), &dest)
        .unit(SourceUnit::Meters)
        .convert()
        .expect("converts");
    let peak = pvec_alloc::since(mark).0;
    let entities = out.report.totals.encountered;
    let per_entity = peak.saturating_sub(opened) / entities;
    println!("1518 peak {peak} opened {opened} entities {entities} per_entity {per_entity}");
    assert!(
        per_entity <= BUDGET_BYTES_PER_ENTITY,
        "{per_entity} bytes an entity above the opened provider, budget {BUDGET_BYTES_PER_ENTITY}"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn classify_is_byte_identical_on_the_cells_1518() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let mut now = serde_json::Map::new();
    for cell in CELLS.iter().filter(|c| **c != "malformed") {
        let (artifact, report) = converted(&drawing(cell));
        now.insert(
            (*cell).to_owned(),
            json!({"artifact": sha256_hex(&artifact), "report": sha256_hex(&report)}),
        );
    }
    if let Ok(out) = std::env::var("LIBVIPRS_1518_PIN_OUT") {
        std::fs::write(
            out,
            serde_json::to_string_pretty(&Value::Object(now)).unwrap(),
        )
        .unwrap();
        return;
    }
    let text = std::fs::read_to_string(pvec_bench::root().join(PIN))
        .unwrap_or_else(|e| panic!("{PIN}: {e}"));
    let pinned: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(Value::Object(now), pinned, "the output moved against {PIN}");
}

const REPORT_BYTES_PER_ENTITY: u64 = 250;

fn pinned_cell_hashes_1906() -> (serde_json::Map<String, Value>, Value) {
    let mut now = serde_json::Map::new();
    for cell in CELLS.iter().filter(|c| **c != "malformed") {
        let (artifact, report) = converted(&drawing(cell));
        now.insert(
            (*cell).to_owned(),
            json!({"artifact": sha256_hex(&artifact), "report": sha256_hex(&report)}),
        );
    }
    let text = std::fs::read_to_string(pvec_bench::root().join(PIN))
        .unwrap_or_else(|e| panic!("{PIN}: {e}"));
    (now, serde_json::from_str(&text).unwrap())
}

fn only_1906(field: &str, hashes: &Value) -> Value {
    Value::Object(
        hashes
            .as_object()
            .unwrap()
            .iter()
            .map(|(cell, v)| (cell.clone(), v[field].clone()))
            .collect(),
    )
}

#[test]
#[cfg_attr(miri, ignore)]
fn the_artifacts_of_the_cells_match_the_pin_1906() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let (now, pinned) = pinned_cell_hashes_1906();
    assert_eq!(
        only_1906("artifact", &Value::Object(now)),
        only_1906("artifact", &pinned)
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn the_reports_of_the_cells_match_the_pin_1906() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let (now, pinned) = pinned_cell_hashes_1906();
    assert_eq!(
        only_1906("report", &Value::Object(now)),
        only_1906("report", &pinned)
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn the_report_stage_adds_no_whole_report_string_1520() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let bytes = drawing("large_industrial");
    let dir = tempfile::tempdir().unwrap();
    let v = pvec_stages::measure(&bytes, &dir.path().join("out.pvec"), SourceUnit::Meters);
    let entities = v["entities"].as_u64().unwrap();
    let added = v["stages"]["report"]["peak"].as_u64().unwrap()
        - v["stages"]["write"]["held"].as_u64().unwrap();
    println!(
        "1520 added {added} entities {entities} per_entity {}",
        added / entities
    );
    assert!(
        added / entities <= REPORT_BYTES_PER_ENTITY,
        "the report stage adds {} bytes an entity, budget {REPORT_BYTES_PER_ENTITY}",
        added / entities
    );
}

struct CancelOnChunk(CancelToken);

impl EngineObserver for CancelOnChunk {
    fn on_event(&self, event: EngineEvent) {
        if event.name() == "conversion_chunk_written" {
            self.0.cancel();
        }
    }
}

fn a_cancel_mid_write_leaves_the_previous_pair(spilled: bool) {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let bytes = drawing("simple");
    let dir = tempfile::tempdir().unwrap();
    let dest = dir.path().join("cell.pvec");
    let spill_root = tempfile::tempdir().unwrap();
    let conversion = || {
        let c = PvecConversion::new(CadSource::Bytes(&bytes), &dest).unit(SourceUnit::Meters);
        if spilled {
            c.leaves(LeafConfig {
                cell_capacity: 256,
                tier0_max_error: None,
            })
            .spill(SpillConfig {
                root: spill_root.path().to_path_buf(),
                budget: 1 << 20,
            })
        } else {
            c
        }
    };
    let listing = || {
        let mut v: Vec<_> = std::fs::read_dir(dir.path())
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        v.sort();
        v
    };
    let first = conversion().convert().expect("converts");
    drop(first);
    let (artifact, report, names) = (
        std::fs::read(&dest).unwrap(),
        std::fs::read(report_path(&dest)).unwrap(),
        listing(),
    );
    let token = CancelToken::new();
    let err = conversion()
        .cancel(token.clone())
        .observer(Arc::new(CancelOnChunk(token)))
        .convert()
        .expect_err("the cancel stops the write");
    assert!(matches!(err, PvecConvertError::Cancelled), "{err:?}");
    assert_eq!(std::fs::read(&dest).unwrap(), artifact);
    assert_eq!(std::fs::read(report_path(&dest)).unwrap(), report);
    assert_eq!(listing(), names, "no partial file is left");
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_cancel_mid_write_leaves_the_previous_pair_and_no_partial_1519() {
    a_cancel_mid_write_leaves_the_previous_pair(false);
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_cancel_mid_spilled_write_leaves_the_previous_pair_and_no_partial_1519() {
    a_cancel_mid_write_leaves_the_previous_pair(true);
}
