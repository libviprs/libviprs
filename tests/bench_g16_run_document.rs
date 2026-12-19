#![cfg(all(feature = "pvec-convert", feature = "dwg-acadrust"))]

#[path = "common/pmtiles_bench.rs"]
mod bench;
#[allow(dead_code)]
#[path = "../examples/conv_fixed_row.rs"]
mod conv_fixed_row;
#[path = "common/pvec_bench.rs"]
mod pvec_bench;

use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Duration;

use serde_json::{Value, json};

static ENV: Mutex<()> = Mutex::new(());

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("g16-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("scratch directory");
    dir
}

const OBSERVED: [&str; 3] = [
    "LIBVIPRS_BENCH_EMULATED",
    "LIBVIPRS_BENCH_CPUS",
    "LIBVIPRS_BENCH_MEMORY",
];

fn with_bench_env<T>(out: Option<&Path>, run: impl FnOnce() -> T) -> T {
    with_observed_env(
        out,
        &[
            ("LIBVIPRS_BENCH_EMULATED", Some("false")),
            ("LIBVIPRS_BENCH_CPUS", Some("2")),
            ("LIBVIPRS_BENCH_MEMORY", Some("3g")),
        ],
        run,
    )
}

fn with_observed_env<T>(
    out: Option<&Path>,
    env: &[(&str, Option<&str>)],
    run: impl FnOnce() -> T,
) -> T {
    let _guard = ENV.lock().unwrap_or_else(|e| e.into_inner());
    unsafe {
        match out {
            Some(dir) => std::env::set_var("LIBVIPRS_BENCH_OUT", dir),
            None => std::env::remove_var("LIBVIPRS_BENCH_OUT"),
        }
        std::env::set_var("LIBVIPRS_BENCH_HOST", "MERCURY");
        std::env::set_var("LIBVIPRS_BENCH_QUEUE_JOB", "libviprs-g16-red-green");
        std::env::set_var(
            "LIBVIPRS_BENCH_COMMIT",
            "69949e6d0f1e2d3c4b5a69788796a5b4c3d2e1f0",
        );
        std::env::set_var("LIBVIPRS_BENCH_DIRTY", "false");
        for (name, value) in env {
            match value {
                Some(value) => std::env::set_var(name, value),
                None => std::env::remove_var(name),
            }
        }
    }
    let result = run();
    unsafe {
        std::env::remove_var("LIBVIPRS_BENCH_OUT");
        for name in OBSERVED {
            std::env::remove_var(name);
        }
    }
    result
}

fn read_only_document(dir: &Path) -> Value {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .expect("the output directory exists")
        .map(|e| e.expect("entry").path())
        .collect();
    assert_eq!(files.len(), 1, "exactly one document in {dir:?}: {files:?}");
    let text = std::fs::read_to_string(files.remove(0)).expect("the document reads");
    serde_json::from_str(&text).expect("the document is JSON")
}

fn at<'a>(doc: &'a Value, path: &str) -> Option<&'a Value> {
    path.split('.').try_fold(doc, |cursor, key| cursor.get(key))
}

fn non_empty_str<'a>(doc: &'a Value, path: &str) -> Option<&'a str> {
    at(doc, path)
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
}

fn refusals_of_165(doc: &Value) -> Vec<String> {
    let mut out = Vec::new();
    for path in [
        "suite",
        "startedAt",
        "provenance.hostName",
        "provenance.kernel",
        "provenance.node.rustc",
        "provenance.node.cargo",
        "provenance.lockfileHash",
        "harness.name",
        "harness.version",
        "harness.commit",
        "harness.driver",
        "protocol.statistic",
        "provenance.commit",
        "provenance.library.commit",
    ] {
        if non_empty_str(doc, path).is_none() {
            out.push(format!("{path} is blank"));
        }
    }
    for path in [
        "provenance.ncpu",
        "provenance.containerLimits",
        "provenance.node.features",
        "provenance.emulated",
        "protocol.warmups",
        "protocol.runs",
        "load.before",
        "load.during",
        "load.after",
    ] {
        if at(doc, path).is_none_or(Value::is_null) {
            out.push(format!("{path} is absent"));
        }
    }
    for path in ["provenance.dirty", "provenance.library.dirty"] {
        if !at(doc, path).is_some_and(Value::is_boolean) {
            out.push(format!("{path} is not a bool"));
        }
    }
    let roles = ["aa-1", "aa-2", "baseline", "candidate", "release"];
    if non_empty_str(doc, "role").is_none_or(|r| !roles.contains(&r)) {
        out.push("role is not one of the five".to_string());
    }
    match at(doc, "fixtures").and_then(Value::as_array) {
        Some(items) if !items.is_empty() => {
            for (i, f) in items.iter().enumerate() {
                for field in ["id", "digest"] {
                    if non_empty_str(f, field).is_none() {
                        out.push(format!("fixtures[{i}].{field} is blank"));
                    }
                }
            }
        }
        _ => out.push("fixtures is empty".to_string()),
    }
    let rows = match at(doc, "rows").and_then(Value::as_array) {
        Some(rows) if !rows.is_empty() => rows.clone(),
        _ => {
            out.push("rows is empty".to_string());
            return out;
        }
    };
    let mut time_rows = 0;
    for (i, row) in rows.iter().enumerate() {
        for field in ["metric", "unit", "host"] {
            if non_empty_str(row, field).is_none() {
                out.push(format!("rows[{i}].{field} is blank"));
            }
        }
        if row.get("value").is_none_or(|v| !v.is_number()) {
            out.push(format!("rows[{i}].value is not a number"));
        }
        match non_empty_str(row, "kind") {
            Some("time") => {
                time_rows += 1;
                if !non_empty_str(row, "host").is_some_and(|h| h.eq_ignore_ascii_case("MERCURY")) {
                    out.push(format!("rows[{i}] is a time row off MERCURY"));
                }
            }
            Some("count" | "bytes" | "peak") => {}
            _ => out.push(format!("rows[{i}].kind is not one of the four")),
        }
    }
    if time_rows > 0 {
        if non_empty_str(doc, "harness.queueJob").is_none() {
            out.push("a time row without harness.queueJob".to_string());
        }
        let during = at(doc, "load.during")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        if during.is_empty() {
            out.push("a time row with no load.during sample".to_string());
        }
        for load in [at(doc, "load.before"), at(doc, "load.after")]
            .into_iter()
            .flatten()
            .chain(during.iter())
        {
            if !load.get("loadAvg1m").is_some_and(Value::is_number) {
                out.push("a load sample has no loadAvg1m".to_string());
            }
        }
    }
    out
}

fn assert_admissible(doc: &Value, suite: &str) {
    assert_eq!(refusals_of_165(doc), Vec::<String>::new());
    assert_eq!(doc["schema"], "bench-run");
    assert_eq!(doc["schemaVersion"], 1);
    assert_eq!(doc["family"], "bench-run");
    assert_eq!(doc["suite"], suite);
    assert_eq!(doc["role"], "candidate");
    assert_eq!(doc["provenance"]["hostName"], "MERCURY");
    assert_eq!(
        doc["provenance"]["commit"],
        "69949e6d0f1e2d3c4b5a69788796a5b4c3d2e1f0"
    );
    assert_eq!(doc["provenance"]["dirty"], false);
    assert_eq!(doc["harness"]["queueJob"], "libviprs-g16-red-green");
    let started = doc["startedAt"].as_str().expect("startedAt");
    assert!(
        started.len() == 24 && started.ends_with('Z') && started.as_bytes()[10] == b'T',
        "{started}"
    );
}

fn pvec_rows() -> Vec<Value> {
    vec![
        pvec_bench::bench_run::sampled_row(
            "entities_per_s",
            "time",
            "entities/s",
            &[0.80, 1.0, 1.30],
            json!({"cell": "simple"}),
        ),
        pvec_bench::bench_run::row(
            "tracked_peak",
            "peak",
            "bytes",
            1048576.0,
            json!({"cell": "simple"}),
        ),
    ]
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_tiny_pvec_cell_writes_a_document_with_every_field_165_requires() {
    let dir = scratch("pvec-doc");
    let written = with_bench_env(Some(&dir), || {
        pvec_bench::archive_rows("tests/pvec_provider_bench.rs", 1, 3, pvec_rows())
    });
    assert!(
        written.is_some(),
        "LIBVIPRS_BENCH_OUT was set and nothing was written"
    );
    assert_admissible(&read_only_document(&dir), "libviprs.pvec-convert");
}

#[test]
#[cfg_attr(miri, ignore)]
fn the_pvec_document_names_the_manifest_cells_with_their_digests() {
    let dir = scratch("pvec-fixtures");
    with_bench_env(Some(&dir), || {
        pvec_bench::archive_rows("tests/pvec_provider_bench.rs", 1, 3, pvec_rows())
    });
    let doc = read_only_document(&dir);
    let manifest = pvec_bench::manifest();
    let fixtures = doc["fixtures"].as_array().expect("fixtures");
    let mut expected = 0;
    for (name, cell) in pvec_bench::cells(&manifest) {
        let Some(sha) = cell["sha256"].as_str() else {
            continue;
        };
        expected += 1;
        let id = format!("libviprs.pvec-convert/{name}");
        let found = fixtures
            .iter()
            .find(|f| f["id"] == id)
            .unwrap_or_else(|| panic!("{id} is missing from {fixtures:?}"));
        assert_eq!(found["digest"], format!("sha256:{sha}"));
    }
    assert!(expected > 0);
    assert_eq!(fixtures.len(), expected);
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_row_carries_median_min_max_samples_and_the_unstable_mark_over_twenty_percent() {
    let dir = scratch("pvec-stats");
    with_bench_env(Some(&dir), || {
        let rows = vec![
            pvec_bench::bench_run::sampled_row(
                "wobbly",
                "time",
                "s",
                &[0.80, 1.0, 1.30],
                json!({}),
            ),
            pvec_bench::bench_run::sampled_row(
                "steady",
                "time",
                "s",
                &[0.92, 1.0, 1.08],
                json!({}),
            ),
        ];
        pvec_bench::archive_rows("tests/pvec_provider_bench.rs", 1, 3, rows)
    });
    let doc = read_only_document(&dir);
    let rows = doc["rows"].as_array().expect("rows");
    let wobbly = rows
        .iter()
        .find(|r| r["metric"] == "wobbly")
        .expect("wobbly");
    let steady = rows
        .iter()
        .find(|r| r["metric"] == "steady")
        .expect("steady");
    assert_eq!(wobbly["value"], 1.0);
    assert_eq!(wobbly["min"], 0.80);
    assert_eq!(wobbly["max"], 1.30);
    assert_eq!(wobbly["samples"], json!([0.80, 1.0, 1.30]));
    assert_eq!(wobbly["unstable"], true);
    assert_eq!(steady["unstable"], false);
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_row_with_a_blank_value_stops_the_harness_instead_of_being_written() {
    let dir = scratch("pvec-blank");
    let outcome = std::panic::catch_unwind(|| {
        with_bench_env(Some(&dir), || {
            let blank = pvec_bench::bench_run::row(
                "entities_per_s",
                "time",
                "entities/s",
                f64::NAN,
                json!({}),
            );
            pvec_bench::archive_rows("tests/pvec_provider_bench.rs", 1, 3, vec![blank])
        })
    });
    assert!(outcome.is_err(), "a blank value was archived");
    assert!(
        std::fs::read_dir(&dir).expect("dir").next().is_none(),
        "a document was written for a blank row"
    );
}

#[test]
fn with_the_variable_unset_nothing_is_written() {
    let written = with_bench_env(None, || {
        pvec_bench::archive_rows("tests/pvec_provider_bench.rs", 1, 3, pvec_rows())
    });
    assert!(written.is_none());
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_tiny_pmtiles_cell_writes_a_document_with_every_field_165_requires() {
    let dir = scratch("pmtiles-doc");
    let measurement = bench::Measurement::new(
        "generate",
        "pmtiles",
        bench::Profile::Ci,
        2048,
        2048,
        256,
        1,
        Duration::from_millis(1200),
        Some(1 << 20),
        Some(50 << 20),
        64,
    )
    .with_output(Some((4096, 70)));
    let rows: Value = serde_json::from_str(&bench::rows_to_json(&[measurement])).expect("rows");
    let envelope = json!({"schema": 2, "rows": rows});
    let written = with_bench_env(Some(&dir), || {
        bench::archive_envelope("tests/pmtiles_benchmarks.rs", &envelope)
    });
    assert!(
        written.is_some(),
        "LIBVIPRS_BENCH_OUT was set and nothing was written"
    );
    let doc = read_only_document(&dir);
    assert_admissible(&doc, "libviprs.pmtiles");
    let metrics: Vec<&str> = doc["rows"]
        .as_array()
        .expect("rows")
        .iter()
        .map(|r| r["metric"].as_str().expect("metric"))
        .collect();
    for wanted in [
        "wall_time_ms",
        "peak_rss_mb",
        "tiles_produced",
        "output_bytes",
    ] {
        assert!(
            metrics.contains(&wanted),
            "{wanted} missing from {metrics:?}"
        );
    }
}

#[test]
fn issue_1943_the_conv_fixed_row_example_times_the_fixed_and_the_integer_path() {
    let data: Vec<u8> = (0..16 * 16 * 3).map(|i| (i * 7 % 251) as u8).collect();
    let image = libviprs::Raster::new(16, 16, libviprs::PixelFormat::Rgb8, data).expect("raster");
    let kernel = libviprs::Kernel {
        data: vec![vec![1.0; 5]; 5],
        scale: 25.0,
    };
    let timed = conv_fixed_row::time_both(&image, &kernel, 4);
    let labels: Vec<&str> = timed.iter().map(|(label, _)| *label).collect();
    assert_eq!(labels, ["fixed_ms", "integer_ms"]);
    for (label, samples) in &timed {
        assert_eq!(samples.len(), 4, "{label}");
        assert!(samples.iter().all(|ms| *ms > 0.0), "{label}");
    }
}

#[test]
fn issue_1943_the_integer_path_the_example_times_gives_the_bytes_conv_gives() {
    let data: Vec<u8> = (0..16 * 16 * 3).map(|i| (i * 13 % 247) as u8).collect();
    let image = libviprs::Raster::new(16, 16, libviprs::PixelFormat::Rgb8, data).expect("raster");
    let kernel = libviprs::Kernel {
        data: vec![vec![1.0; 5]; 5],
        scale: 25.0,
    };
    let routed = image.conv(&kernel, libviprs::Precision::Integer);
    let unrouted = image
        .try_conv_integer_unrouted(&kernel)
        .expect("integer path");
    assert_eq!(routed.data(), unrouted.data());
}

#[test]
#[cfg_attr(miri, ignore)]
fn the_conv_fixed_row_example_writes_a_document_for_its_two_kernels() {
    let dir = scratch("conv-doc");
    let image =
        libviprs::Raster::new(4, 4, libviprs::PixelFormat::Rgb8, vec![7u8; 48]).expect("raster");
    let nine: Vec<f64> = (1..=9).map(f64::from).collect();
    let results = vec![
        (
            "gauss_s1.4".to_string(),
            [("fixed_ms", nine.clone()), ("integer_ms", nine.clone())],
        ),
        (
            "box5".to_string(),
            [("fixed_ms", nine.clone()), ("integer_ms", nine)],
        ),
    ];
    let written = with_bench_env(Some(&dir), || {
        conv_fixed_row::write_document(&image, &results)
    });
    assert!(
        written.is_some(),
        "LIBVIPRS_BENCH_OUT was set and nothing was written"
    );
    let doc = read_only_document(&dir);
    assert_admissible(&doc, "libviprs.conv-fixed");
    assert_eq!(doc["protocol"]["runs"], 9);
    let rows = doc["rows"].as_array().expect("rows");
    for kernel in ["gauss_s1.4", "box5"] {
        for metric in ["fixed_ms", "integer_ms"] {
            let row = rows
                .iter()
                .find(|r| r["metric"] == metric && r["cell"]["kernel"] == kernel)
                .unwrap_or_else(|| panic!("{kernel} {metric} missing"));
            assert_eq!(row["value"], 5.0);
            assert_eq!(row["samples"].as_array().expect("samples").len(), 9);
        }
    }
    assert_eq!(doc["fixtures"].as_array().expect("fixtures").len(), 1);
    assert_eq!(doc["fixtures"][0]["id"], "libviprs.conv-fixed/rgb8-4x4-lcg");
}

fn pvec_document_with(env: &[(&str, Option<&str>)], name: &str) -> Value {
    let dir = scratch(name);
    with_observed_env(Some(&dir), env, || {
        pvec_bench::archive_rows("tests/pvec_provider_bench.rs", 1, 3, pvec_rows())
    });
    read_only_document(&dir)
}

#[test]
#[cfg_attr(miri, ignore)]
fn emulated_is_null_and_refused_by_name_when_the_variable_is_unset() {
    let doc = pvec_document_with(
        &[
            ("LIBVIPRS_BENCH_EMULATED", None),
            ("LIBVIPRS_BENCH_CPUS", Some("2")),
            ("LIBVIPRS_BENCH_MEMORY", Some("3g")),
        ],
        "emulated-unset",
    );
    assert!(doc["provenance"]["emulated"].is_null());
    assert!(refusals_of_165(&doc).contains(&"provenance.emulated is absent".to_string()));
}

#[test]
#[cfg_attr(miri, ignore)]
fn emulated_follows_the_variable_when_it_says_true_or_false() {
    for (value, expected) in [("true", true), ("false", false)] {
        let doc = pvec_document_with(
            &[
                ("LIBVIPRS_BENCH_EMULATED", Some(value)),
                ("LIBVIPRS_BENCH_CPUS", Some("2")),
                ("LIBVIPRS_BENCH_MEMORY", Some("3g")),
            ],
            "emulated-set",
        );
        assert_eq!(doc["provenance"]["emulated"], expected);
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn container_limits_are_null_unless_both_cpus_and_memory_are_set() {
    for (cpus, memory, name) in [
        (None, None, "limits-none"),
        (Some("2"), None, "limits-cpus-only"),
        (None, Some("3g"), "limits-memory-only"),
    ] {
        let doc = pvec_document_with(
            &[
                ("LIBVIPRS_BENCH_EMULATED", Some("false")),
                ("LIBVIPRS_BENCH_CPUS", cpus),
                ("LIBVIPRS_BENCH_MEMORY", memory),
            ],
            name,
        );
        assert!(doc["provenance"]["containerLimits"].is_null(), "{name}");
        assert!(
            refusals_of_165(&doc).contains(&"provenance.containerLimits is absent".to_string())
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn container_limits_are_written_when_both_are_set() {
    let doc = pvec_document_with(
        &[
            ("LIBVIPRS_BENCH_EMULATED", Some("false")),
            ("LIBVIPRS_BENCH_CPUS", Some("2")),
            ("LIBVIPRS_BENCH_MEMORY", Some("3g")),
        ],
        "limits-both",
    );
    assert_eq!(
        doc["provenance"]["containerLimits"],
        json!({"cpus": "2", "memory": "3g"})
    );
}
