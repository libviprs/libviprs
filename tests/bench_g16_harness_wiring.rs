#![cfg(all(feature = "pvec-convert", feature = "dwg-acadrust"))]

#[path = "common/pvec_bench.rs"]
mod pvec_bench;

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use serde_json::{Value, json};

static ENV: Mutex<()> = Mutex::new(());

const HARNESSES: [&str; 5] = [
    "pvec_provider_bench",
    "pvec_generation_bench",
    "pvec_bounded_memory_bench",
    "pvec_normalization_bench",
    "pvec_queue_sweep",
];

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("g16-wiring-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("scratch directory");
    dir
}

fn with_bench_env<T>(out: Option<&Path>, run: impl FnOnce() -> T) -> T {
    let _guard = ENV.lock().unwrap_or_else(|e| e.into_inner());
    unsafe {
        match out {
            Some(dir) => std::env::set_var("LIBVIPRS_BENCH_OUT", dir),
            None => std::env::remove_var("LIBVIPRS_BENCH_OUT"),
        }
        std::env::set_var("LIBVIPRS_BENCH_HOST", "MERCURY");
        std::env::set_var("LIBVIPRS_BENCH_QUEUE_JOB", "libviprs-g16-wiring");
        std::env::set_var(
            "LIBVIPRS_BENCH_COMMIT",
            "69949e6d0f1e2d3c4b5a69788796a5b4c3d2e1f0",
        );
        std::env::set_var("LIBVIPRS_BENCH_DIRTY", "false");
    }
    let result = run();
    unsafe {
        std::env::remove_var("LIBVIPRS_BENCH_OUT");
    }
    result
}

fn only_document(dir: &Path) -> Value {
    let files: Vec<PathBuf> = std::fs::read_dir(dir)
        .expect("the output directory exists")
        .map(|e| e.expect("entry").path())
        .collect();
    assert_eq!(files.len(), 1, "exactly one document in {dir:?}: {files:?}");
    let text = std::fs::read_to_string(&files[0]).expect("the document reads");
    serde_json::from_str(&text).expect("the document is JSON")
}

fn harness_row() -> Value {
    json!({
        "bench": "provider",
        "cell": "simple",
        "entities": 1200,
        "wall_secs": {"median": 0.5, "min": 0.4, "max": 0.6},
        "entities_per_s": {"median": 2400.0, "min": 2000.0, "max": 3000.0},
        "allocated_bytes": 4096,
        "tracked_peak": 2048,
        "peak_rss_bytes": null,
        "unstable": false,
        "platform": "linux-x86_64"
    })
}

fn row_named<'a>(doc: &'a Value, metric: &str) -> &'a Value {
    doc["rows"]
        .as_array()
        .expect("rows")
        .iter()
        .find(|r| r["metric"] == metric)
        .unwrap_or_else(|| panic!("no {metric} row in {:?}", doc["rows"]))
}

#[test]
#[cfg_attr(miri, ignore)]
fn every_ignored_pvec_harness_calls_the_run_document_writer() {
    let mut missing = Vec::new();
    for name in HARNESSES {
        let path = pvec_bench::root().join(format!("tests/{name}.rs"));
        let text = std::fs::read_to_string(&path).expect("the harness source reads");
        if !text.contains("archive_json_rows(") {
            missing.push(format!("{name} never calls archive_json_rows"));
        }
        if !text.contains(&format!("\"tests/{name}.rs\"")) {
            missing.push(format!("{name} does not name itself as the driver"));
        }
    }
    assert_eq!(missing, Vec::<String>::new());
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_harness_row_becomes_one_row_per_figure_with_its_cell_and_kind() {
    let dir = scratch("rows");
    let written = with_bench_env(Some(&dir), || {
        pvec_bench::archive_json_rows("tests/pvec_provider_bench.rs", &[harness_row()])
    });
    assert!(written.is_some(), "nothing was written");
    let doc = only_document(&dir);
    assert_eq!(doc["suite"], "libviprs.pvec-convert");
    let wall = row_named(&doc, "wall_secs");
    assert_eq!(wall["kind"], "time");
    assert_eq!(wall["unit"], "s");
    assert_eq!(wall["value"], 0.5);
    assert_eq!(wall["min"], 0.4);
    assert_eq!(wall["max"], 0.6);
    assert_eq!(wall["samples"], json!([0.4, 0.5, 0.6]));
    assert_eq!(wall["cell"], json!({"bench": "provider", "cell": "simple"}));
    assert_eq!(row_named(&doc, "tracked_peak")["kind"], "peak");
    assert_eq!(row_named(&doc, "allocated_bytes")["kind"], "bytes");
    assert_eq!(row_named(&doc, "entities")["kind"], "count");
    assert_eq!(row_named(&doc, "entities")["value"], 1200.0);
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_figure_the_run_could_not_read_is_left_out_instead_of_written_blank() {
    let dir = scratch("blank");
    with_bench_env(Some(&dir), || {
        pvec_bench::archive_json_rows("tests/pvec_provider_bench.rs", &[harness_row()])
    });
    let doc = only_document(&dir);
    let metrics: Vec<&str> = doc["rows"]
        .as_array()
        .expect("rows")
        .iter()
        .filter_map(|r| r["metric"].as_str())
        .collect();
    assert!(!metrics.contains(&"peak_rss_bytes"), "{metrics:?}");
    assert!(!metrics.contains(&"platform"), "{metrics:?}");
    assert!(!metrics.contains(&"unstable"), "{metrics:?}");
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_placeholder_row_with_a_status_is_not_archived() {
    let dir = scratch("status");
    let placeholder =
        json!({"bench": "bounded_memory", "strategy": "two_pass", "status": "no code"});
    let written = with_bench_env(Some(&dir), || {
        pvec_bench::archive_json_rows(
            "tests/pvec_bounded_memory_bench.rs",
            &[placeholder, harness_row()],
        )
    });
    assert!(written.is_some());
    let doc = only_document(&dir);
    assert!(
        doc["rows"]
            .as_array()
            .expect("rows")
            .iter()
            .all(|r| r["cell"]["strategy"] != "two_pass")
    );
}

#[test]
fn with_the_variable_unset_the_json_rows_write_nothing() {
    let written = with_bench_env(None, || {
        pvec_bench::archive_json_rows("tests/pvec_provider_bench.rs", &[harness_row()])
    });
    assert!(written.is_none());
}
