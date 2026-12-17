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
const PIN: &str = "b3f8a970d5d6e9d30707c99df0dbdaea27a6c705";
const CURVES: [&str; 10] = [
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
    let prototype = value(rows, "bspline3", "identity", "prototype_point_at_ns", "");
    let reference = value(
        rows,
        "bspline3",
        "identity",
        "point_at_ns",
        "the reference cubic alone",
    );
    let bounds_increase: f64 = CURVES
        .iter()
        .map(|c| {
            (value(rows, c, "rotation-scale", "bounds_ns", "")
                - value(rows, c, "identity", "bounds_ns", ""))
            .max(0.0)
        })
        .sum::<f64>()
        / CURVES.len() as f64;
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
    let c = derived_costs(&quiet_rows());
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
    let mut lines: Vec<String> = windows
        .map(|(name, win)| doc_line(name, &viewport(&f, win), &c))
        .collect();
    for (name, path) in [
        (
            "g13_many_inserts",
            "tests/fixtures/cad/g13/g13_many_inserts.dwg",
        ),
        ("sample_AC1018", "tests/fixtures/cad/sample_AC1018.dwg"),
    ] {
        let f = flat(&std::fs::read(root().join(path)).expect("the drawing"));
        lines.push(doc_line(
            &format!("{name}, whole"),
            &viewport(&f, extent(&f)),
            &c,
        ));
    }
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
    assert!(rows.iter().all(|r| r["commit"] == PIN));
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
