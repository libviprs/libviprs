#![cfg(all(feature = "pvec-convert", feature = "dwg-acadrust"))]

#[path = "common/pvec_bench.rs"]
mod pvec_bench;
#[path = "common/pvec_viewport.rs"]
mod pvec_viewport;

use pvec_bench::{generate, manifest};
use pvec_viewport::{Reads, extent, flat, quadrants, viewport};
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::PathBuf;

const RUN_ID: &str = "20261216T161042Z-b3f8a970d5d6e9d30707c99df0dbdaea27a6c705-db959c6e";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn quiet_rows() -> Vec<BTreeMap<String, String>> {
    let text = std::fs::read_to_string(root().join("tests/fixtures/g35_quiet_geometry_rows.csv"))
        .expect("the quiet geometry rows are committed");
    let mut lines = text.lines();
    let header: Vec<&str> = lines.next().expect("a header").split(',').collect();
    lines
        .map(|l| {
            header
                .iter()
                .map(|h| h.to_string())
                .zip(l.split(',').map(str::to_string))
                .collect()
        })
        .collect()
}

fn value(
    rows: &[BTreeMap<String, String>],
    curve: &str,
    transform: &str,
    metric: &str,
    note_start: &str,
) -> f64 {
    let hits: Vec<f64> = rows
        .iter()
        .filter(|r| {
            r["table"] == "eval"
                && r["entry"] == "synthetic"
                && r["curve"] == curve
                && r["transform"] == transform
                && r["metric"] == metric
                && r["note"].starts_with(note_start)
        })
        .map(|r| r["value"].parse().expect("a number"))
        .collect();
    assert_eq!(hits.len(), 1, "{curve} {transform} {metric}");
    hits[0]
}

fn derived_costs(rows: &[BTreeMap<String, String>]) -> BTreeMap<&'static str, f64> {
    let curves = [
        "line",
        "polyline",
        "circle",
        "ellipse",
        "trimmed",
        "composite",
        "bezier",
        "bspline3",
        "bspline7",
        "nurbs",
    ];
    let prototype = value(rows, "bspline3", "identity", "prototype_point_at_ns", "");
    let reference = value(
        rows,
        "bspline3",
        "identity",
        "point_at_ns",
        "the reference cubic alone",
    );
    let bounds_increase: f64 = curves
        .iter()
        .map(|c| {
            (value(rows, c, "rotation-scale", "bounds_ns", "")
                - value(rows, c, "identity", "bounds_ns", ""))
            .max(0.0)
        })
        .sum::<f64>()
        / curves.len() as f64;
    BTreeMap::from([
        (
            "flat_leaf_read",
            value(rows, "line", "identity", "point_at_ns", ""),
        ),
        ("placement_read", prototype - reference),
        ("prototype_leaf_read", prototype),
        ("transform", bounds_increase),
    ])
}

fn line_transform(rows: &[BTreeMap<String, String>]) -> f64 {
    value(rows, "line", "rotation-scale", "bounds_ns", "")
        - value(rows, "line", "identity", "bounds_ns", "")
}

fn flat_us(r: &Reads, c: &BTreeMap<&'static str, f64>) -> f64 {
    r.flat_leaves as f64 * c["flat_leaf_read"] / 1000.0
}

fn instanced_us(r: &Reads, c: &BTreeMap<&'static str, f64>) -> f64 {
    (r.placements as f64 * c["placement_read"]
        + r.prototype_leaves as f64 * c["prototype_leaf_read"]
        + r.transforms as f64 * c["transform"])
        / 1000.0
}

fn doc_line(name: &str, r: &Reads, c: &BTreeMap<&'static str, f64>) -> String {
    let (f, i) = (flat_us(r, c), instanced_us(r, c));
    format!(
        "| {name} | {} | {} | {} | {} | {f:.1} | {i:.1} | {:.2} |",
        r.flat_leaves,
        r.placements,
        r.prototype_leaves,
        r.transforms,
        i / f
    )
}

fn doc_lines() -> Vec<String> {
    let rows = quiet_rows();
    let c = derived_costs(&rows);
    let cell = &manifest()["cells"]["block_heavy"];
    let f = flat(&generate(
        cell["generator"].as_str().unwrap(),
        &cell["params"],
    ));
    let w = extent(&f);
    let centre = [
        w[0] + (w[2] - w[0]) / 4.0,
        w[1] + (w[3] - w[1]) / 4.0,
        w[2] - (w[2] - w[0]) / 4.0,
        w[3] - (w[3] - w[1]) / 4.0,
    ];
    let windows = std::iter::once(("whole", w))
        .chain(
            ["lower left", "lower right", "upper left", "upper right"]
                .into_iter()
                .zip(quadrants(w)),
        )
        .chain(std::iter::once(("centre", centre)));
    let mut reads: Vec<(String, Reads)> = windows
        .map(|(name, win)| (name.to_string(), viewport(&f, win)))
        .collect();
    for (name, path) in [
        (
            "g13_many_inserts",
            "tests/fixtures/cad/g13/g13_many_inserts.dwg",
        ),
        ("sample_AC1018", "tests/fixtures/cad/sample_AC1018.dwg"),
    ] {
        let f = flat(&std::fs::read(root().join(path)).expect("the drawing"));
        reads.push((format!("{name}, whole"), viewport(&f, extent(&f))));
    }
    let mut lines: Vec<String> = reads.iter().map(|(n, r)| doc_line(n, r, &c)).collect();
    let line_rate = line_transform(&rows);
    let leaf = c["flat_leaf_read"] + c["placement_read"];
    lines.extend(reads.iter().map(|(name, r)| {
        let flat = flat_us(r, &c);
        let base = r.placements as f64 * c["placement_read"] + r.prototype_leaves as f64 * leaf;
        let at_line = (base + r.transforms as f64 * line_rate) / 1000.0;
        let at_mean = (base + r.transforms as f64 * c["transform"]) / 1000.0;
        format!(
            "| {name} | {at_line:.1} | {:.2} | {at_mean:.1} | {:.2} |",
            at_line / flat,
            at_mean / flat
        )
    }));
    lines
}

fn doc() -> String {
    std::fs::read_to_string(root().join("docs/pvec-benchmarks.md")).expect("the doc")
}

#[test]
#[cfg_attr(miri, ignore)]
#[ignore = "prints the table for docs/pvec-benchmarks.md: cargo test --features 'pvec-convert dwg-acadrust' --test pvec_g35_viewport_time_column -- --ignored --nocapture table"]
fn table() {
    for l in doc_lines() {
        println!("{l}");
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1914_the_quiet_rows_are_committed_from_one_commit_and_one_lock() {
    let rows = quiet_rows();
    assert_eq!(rows.len(), 955);
    let pin = "b3f8a970d5d6e9d30707c99df0dbdaea27a6c705";
    assert!(rows.iter().all(|r| r["commit"] == pin));
    assert!(rows.iter().all(|r| r["lock_hash"] == "03ab2464c605959b"));
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1914_the_four_costs_come_from_the_quiet_rows_by_hand() {
    let c = derived_costs(&quiet_rows());
    let near = |got: f64, want: f64| (got - want).abs() < 1e-3;
    assert!(near(c["flat_leaf_read"], 5.461511));
    assert!(near(c["placement_read"], 29.086595 - 25.672475));
    assert!(near(c["prototype_leaf_read"], 29.086595));
    assert!(near(c["transform"], 24.690778));
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1914_the_cost_file_of_the_g16_model_is_what_the_quiet_rows_give() {
    let raw: Value = serde_json::from_str(
        &std::fs::read_to_string(root().join("tests/fixtures/g35_viewport_cost_rows.json"))
            .expect("the cost file is committed"),
    )
    .expect("json");
    assert_eq!(raw["run"], RUN_ID);
    let c = derived_costs(&quiet_rows());
    let rows = raw["rows"].as_array().expect("rows");
    assert_eq!(rows.len(), c.len());
    for r in rows {
        let op = r["op"].as_str().expect("op");
        assert!((r["ns"].as_f64().expect("ns") - c[op]).abs() < 1e-9, "{op}");
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1914_the_doc_carries_a_time_row_per_window_and_per_drawing() {
    let d = doc();
    for l in doc_lines() {
        assert!(d.contains(&l), "{l}");
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1914_the_doc_names_the_run_and_states_the_assumptions() {
    let d = doc();
    let at = d.find("### Viewport model").expect("the viewport section");
    let s = &d[at..];
    assert!(s.contains(RUN_ID));
    for op in [
        "flat_leaf_read",
        "placement_read",
        "prototype_leaf_read",
        "transform",
    ] {
        assert!(s.contains(op), "{op}");
    }
    assert!(!s.contains("Not done. The time column"));
    assert!(s.contains("ADR 0017"));
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1914_the_instanced_form_wins_no_window_on_time() {
    let c = derived_costs(&quiet_rows());
    let cell = &manifest()["cells"]["block_heavy"];
    let f = flat(&generate(
        cell["generator"].as_str().unwrap(),
        &cell["params"],
    ));
    for win in std::iter::once(extent(&f)).chain(quadrants(extent(&f))) {
        let r = viewport(&f, win);
        assert!(instanced_us(&r, &c) > flat_us(&r, &c));
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1914_a_line_only_drawing_is_priced_at_the_line_transform_not_the_curve_mean() {
    let rows = quiet_rows();
    let c = derived_costs(&rows);
    assert!((line_transform(&rows) - 5.043934).abs() < 1e-3);
    let cell = &manifest()["cells"]["block_heavy"];
    let f = flat(&generate(
        cell["generator"].as_str().unwrap(),
        &cell["params"],
    ));
    let r = viewport(&f, extent(&f));
    let flat_ns = r.flat_leaves as f64 * c["flat_leaf_read"];
    let like = r.placements as f64 * c["placement_read"]
        + r.prototype_leaves as f64 * (c["flat_leaf_read"] + c["placement_read"])
        + r.transforms as f64 * line_transform(&rows);
    let ratio = like / flat_ns;
    assert!((1.20..1.28).contains(&ratio), "{ratio}");
    assert!(ratio > 1.0);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1914_the_doc_gives_a_range_per_window_and_does_not_claim_one_figure() {
    let d = doc();
    let at = d.find("### Viewport model").expect("the viewport section");
    let s = &d[at..];
    assert!(s.contains("1.2 to 4.9 times on `block_heavy`"));
    assert!(s.contains("6.1 to 9.7 times on `sample_AC1018`"));
    assert!(!s.contains("4.7 to 4.9 times"));
    assert!(!s.contains("the cheapest curve"));
    assert!(s.contains("polyline"));
    assert!(s.contains("No window won on time") || s.contains("no window won on time"));
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1914_the_doc_keeps_both_reproduce_commands() {
    let d = doc();
    let at = d.find("### Viewport model").expect("the viewport section");
    let s = &d[at..];
    assert!(s.contains("--test pvec_e33b_instance_model -- --ignored --nocapture table"));
    assert!(s.contains("--test pvec_g35_viewport_time_column -- --ignored --nocapture table"));
}
