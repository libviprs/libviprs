use std::path::PathBuf;

use serde_json::Value;

const SECTION: &str = "### Raster sink generation on arm64 (mercury, #175)";

fn repo(path: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(path)
}

fn section() -> String {
    let doc =
        std::fs::read_to_string(repo("docs/pmtiles-benchmarks.md")).expect("the benchmarks doc");
    let start = doc
        .find(SECTION)
        .unwrap_or_else(|| panic!("docs/pmtiles-benchmarks.md has no section {SECTION:?}"));
    let rest = &doc[start + SECTION.len()..];
    let end = rest.find("\n#").unwrap_or(rest.len());
    rest[..end].to_string()
}

fn field(section: &str, label: &str) -> String {
    let prefix = format!("- {label}: `");
    section
        .lines()
        .find_map(|l| l.strip_prefix(&prefix))
        .and_then(|l| l.split('`').next())
        .unwrap_or_else(|| panic!("the section has no line \"{prefix}...`\""))
        .to_string()
}

fn document() -> Value {
    let text = std::fs::read_to_string(repo("tests/fixtures/bench_g36_pvec_sink_run.json"))
        .expect("the archived run document is committed next to the test");
    serde_json::from_str(&text).expect("the run document is JSON")
}

fn median(document: &Value, backend: &str, metric: &str) -> f64 {
    let row = document["cells"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["backend"] == backend && c["metric"] == metric)
        .unwrap_or_else(|| panic!("no {metric} row for {backend}"));
    row["median"].as_f64().unwrap()
}

fn minimum(document: &Value, backend: &str, metric: &str) -> f64 {
    let row = document["cells"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["backend"] == backend && c["metric"] == metric)
        .unwrap();
    row["min"].as_f64().unwrap()
}

fn grouped(value: f64) -> String {
    let digits = format!("{value:.0}");
    let mut out = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out
}

fn table_row(section: &str, backend: &str) -> Vec<String> {
    section
        .lines()
        .find(|l| l.starts_with(&format!("| {backend} |")))
        .unwrap_or_else(|| panic!("the section has no row for {backend}"))
        .split('|')
        .map(|c| c.trim().to_string())
        .collect()
}

#[test]
#[cfg_attr(miri, ignore)]
fn the_doc_table_reads_the_numbers_of_the_archived_arm64_document() {
    let section = section();
    let document = document();
    for backend in ["pvec", "pmtiles", "gdal-cog", "libvips-zip"] {
        let row = table_row(&section, backend);
        let wall = median(&document, backend, "wall") / 1000.0;
        let wall_min = minimum(&document, backend, "wall") / 1000.0;
        assert_eq!(row[2], format!("{wall:.2}"), "{backend} wall median");
        assert_eq!(row[3], format!("{wall_min:.2}"), "{backend} wall min");
        assert_eq!(
            row[4],
            grouped(median(&document, backend, "peak_rss")),
            "{backend} peak"
        );
        let heap = if backend == "pvec" || backend == "pmtiles" {
            grouped(median(&document, backend, "heap_peak"))
        } else {
            "not reported".to_string()
        };
        assert_eq!(row[5], heap, "{backend} heap");
        assert_eq!(
            row[6],
            grouped(median(&document, backend, "output_bytes")),
            "{backend} output"
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn the_run_id_and_commits_in_the_doc_are_the_archived_documents() {
    let section = section();
    let document = document();
    let run_id = field(&section, "Run id");
    let commit = field(&section, "libviprs-bench commit");
    let library = field(&section, "libviprs commit");
    assert_eq!(document["provenance"]["commit"], commit.as_str());
    assert_eq!(
        document["provenance"]["library"]["commit"],
        library.as_str()
    );
    assert_eq!(document["provenance"]["dirty"], false);
    assert_eq!(document["provenance"]["library"]["dirty"], false);
    let stamp: String = document["startedAt"]
        .as_str()
        .unwrap()
        .chars()
        .take(19)
        .filter(char::is_ascii_digit)
        .collect();
    let stamp = format!("{}T{}Z", &stamp[..8], &stamp[8..]);
    assert!(
        run_id.starts_with(&format!("{stamp}-{library}-")),
        "run id {run_id} does not start with {stamp}-{library}-"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn the_run_says_where_it_ran_and_under_which_limits() {
    let section = section();
    let document = document();
    assert_eq!(document["provenance"]["arch"], "aarch64");
    assert_eq!(document["provenance"]["emulated"], false);
    assert_eq!(document["provenance"]["cgroupCpuQuota"], 5.0);
    assert_eq!(
        document["provenance"]["cgroupMemoryLimit"],
        10_737_418_240u64
    );
    assert_eq!(field(&section, "Host"), "MERCURY aarch64");
    assert_eq!(field(&section, "Container limits"), "5 cpus, 10g");
    assert_eq!(field(&section, "Foreign containers"), "none");
}

#[test]
#[cfg_attr(miri, ignore)]
fn the_run_was_taken_quiet_with_seven_reps_per_backend() {
    let document = document();
    let load: f64 = field(&section(), "Load before the run")
        .parse()
        .expect("the load before the run is a number");
    assert!(load <= 2.0, "load before the run was {load}");
    for row in document["cells"].as_array().unwrap() {
        assert_eq!(row["reps"], 7);
        assert_eq!(row["cell"], "scan@18720x13240");
        assert!(row["machineLoad"]["loadAvg1m"].as_f64().unwrap() <= 2.0);
    }
}
