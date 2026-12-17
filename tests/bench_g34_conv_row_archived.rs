use std::path::PathBuf;

use serde_json::Value;

fn repo(path: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(path)
}

fn section() -> String {
    const SECTION: &str = "### Fixed-point u8 convolution row (#1913)";
    let doc = std::fs::read_to_string(repo("docs/pvec-benchmarks.md")).expect("the benchmarks doc");
    let start = doc
        .find(SECTION)
        .unwrap_or_else(|| panic!("docs/pvec-benchmarks.md has no section {SECTION:?}"));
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
    let text = std::fs::read_to_string(repo("tests/fixtures/bench_g34_conv_fixed_run.json"))
        .expect("the archived run document is committed next to the test");
    serde_json::from_str(&text).expect("the run document is JSON")
}

#[test]
#[cfg_attr(miri, ignore)]
fn the_doc_row_reads_the_same_medians_as_the_archived_run_for_both_kernels() {
    let section = section();
    let document = document();
    let table_row = |kernel: &str| -> (f64, f64, f64) {
        let cells: Vec<String> = section
            .lines()
            .find(|l| l.starts_with(&format!("| {kernel} |")))
            .unwrap_or_else(|| panic!("the section has no row for {kernel}"))
            .split('|')
            .map(|c| c.trim().to_string())
            .collect();
        let cell = |i: usize| -> f64 { cells[i].parse().unwrap_or_else(|_| panic!("{:?}", cells)) };
        (cell(2), cell(3), cell(4))
    };
    let median = |metric: &str, kernel: &str| -> f64 {
        document["rows"]
            .as_array()
            .unwrap()
            .iter()
            .find(|r| r["metric"] == metric && r["cell"]["kernel"] == kernel)
            .unwrap_or_else(|| panic!("no {metric} row for {kernel}"))["value"]
            .as_f64()
            .unwrap()
    };
    for kernel in ["gauss_s1.4", "box5"] {
        let (integer, fixed, ratio) = table_row(kernel);
        let archived_integer = median("integer_ms", kernel);
        let archived_fixed = median("fixed_ms", kernel);
        assert_eq!(format!("{integer:.1}"), format!("{archived_integer:.1}"));
        assert_eq!(format!("{fixed:.1}"), format!("{archived_fixed:.1}"));
        assert_eq!(
            format!("{ratio:.2}"),
            format!("{:.2}", archived_integer / archived_fixed)
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn the_run_id_in_the_doc_starts_with_the_archived_documents_start_stamp_and_commit() {
    let section = section();
    let document = document();
    let run_id = field(&section, "Run id");
    let commit = field(&section, "Commit");
    assert_eq!(document["provenance"]["commit"], commit.as_str());
    assert_eq!(document["provenance"]["dirty"], false);
    let stamp: String = document["startedAt"]
        .as_str()
        .unwrap()
        .chars()
        .take(19)
        .filter(char::is_ascii_digit)
        .collect();
    let stamp = format!("{}T{}Z", &stamp[..8], &stamp[8..]);
    assert!(
        run_id.starts_with(&format!("{stamp}-{commit}-")),
        "run id {run_id} does not start with {stamp}-{commit}-"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn the_run_says_where_it_ran_and_under_which_limits() {
    let section = section();
    let document = document();
    assert_eq!(document["suite"], "libviprs.conv-fixed");
    assert_eq!(document["provenance"]["hostName"], "MERCURY");
    assert_eq!(document["provenance"]["arch"], "aarch64");
    assert_eq!(document["provenance"]["emulated"], false);
    assert_eq!(document["provenance"]["containerLimits"]["cpus"], "4");
    assert_eq!(document["provenance"]["containerLimits"]["memory"], "8g");
    assert!(
        document["harness"]["queueJob"]
            .as_str()
            .is_some_and(|j| j.starts_with("libviprs-g34-")),
        "the run names no libviprs-g34- queue job"
    );
    assert_eq!(field(&section, "Host"), "MERCURY aarch64");
    assert_eq!(field(&section, "Container limits"), "4 cpus, 8g");
}

#[test]
#[cfg_attr(miri, ignore)]
fn the_run_was_taken_quiet_with_nine_samples_per_cell() {
    let document = document();
    let load: f64 = field(&section(), "Load before the run")
        .parse()
        .expect("the load before the run is a number");
    assert!(load <= 2.0, "load before the run was {load}");
    assert_eq!(field(&section(), "Foreign containers"), "none");
    for row in document["rows"].as_array().unwrap() {
        assert_eq!(row["samples"].as_array().unwrap().len(), 9);
        assert_eq!(row["cell"]["width"], 4096);
        assert_eq!(row["cell"]["height"], 4096);
        assert_eq!(row["cell"]["format"], "Rgb8");
    }
}
