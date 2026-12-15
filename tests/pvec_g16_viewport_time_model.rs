#![cfg(all(feature = "pvec-convert", feature = "dwg-acadrust"))]

#[path = "common/pvec_bench.rs"]
mod pvec_bench;
#[path = "common/pvec_viewport.rs"]
mod pvec_viewport;

use pvec_bench::{generate, manifest};
use pvec_viewport::{Reads, extent, flat, quadrants, viewport};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::PathBuf;

const OPS: [&str; 4] = [
    "flat_leaf_read",
    "placement_read",
    "prototype_leaf_read",
    "transform",
];

fn cost_rows_path() -> PathBuf {
    std::env::var_os("LIBVIPRS_VIEWPORT_COST_ROWS")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures/g16_viewport_cost_rows.json")
        })
}

fn load_costs(path: &std::path::Path) -> Result<BTreeMap<String, f64>, String> {
    let raw: Value =
        serde_json::from_str(&std::fs::read_to_string(path).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
    let rows = raw["rows"].as_array().ok_or("no rows")?;
    let mut costs = BTreeMap::new();
    for row in rows {
        let op = row["op"].as_str().ok_or("a row without an op")?;
        let ns = row["ns"]
            .as_f64()
            .ok_or_else(|| format!("{op} has a blank cost"))?;
        costs.insert(op.to_string(), ns);
    }
    for op in OPS {
        if !costs.contains_key(op) {
            return Err(format!("no row for {op}"));
        }
    }
    Ok(costs)
}

fn flat_time_ns(reads: &Reads, costs: &BTreeMap<String, f64>) -> f64 {
    reads.flat_leaves as f64 * costs["flat_leaf_read"]
}

fn instanced_time_ns(reads: &Reads, costs: &BTreeMap<String, f64>) -> f64 {
    reads.placements as f64 * costs["placement_read"]
        + reads.prototype_leaves as f64 * costs["prototype_leaf_read"]
        + reads.transforms as f64 * costs["transform"]
}

fn hand_built_cell() -> Vec<u8> {
    generate("block_heavy", &json!({"depth": 4, "fanout": 2, "roots": 8}))
}

fn within_5_percent(estimate: f64, expected: f64) -> bool {
    (estimate - expected).abs() / expected <= 0.05
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1912_the_whole_window_is_priced_from_the_cost_rows_by_hand() {
    let costs = load_costs(&cost_rows_path()).expect("the fixture is complete");
    let f = flat(&hand_built_cell());
    let r = viewport(&f, extent(&f));
    let flat_ns = 240.0 * costs["flat_leaf_read"];
    let instanced_ns = 120.0 * costs["placement_read"]
        + 8.0 * costs["prototype_leaf_read"]
        + 240.0 * costs["transform"];
    assert_eq!(flat_ns, 9600.0);
    assert_eq!(instanced_ns, 15920.0);
    assert!(within_5_percent(flat_time_ns(&r, &costs), flat_ns));
    assert!(within_5_percent(
        instanced_time_ns(&r, &costs),
        instanced_ns
    ));
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1912_the_quadrants_flat_time_adds_up_to_the_whole_window() {
    let costs = load_costs(&cost_rows_path()).expect("the fixture is complete");
    let f = flat(&hand_built_cell());
    let w = extent(&f);
    let parts: f64 = quadrants(w)
        .iter()
        .map(|q| flat_time_ns(&viewport(&f, *q), &costs))
        .sum();
    assert!(within_5_percent(
        parts,
        flat_time_ns(&viewport(&f, w), &costs)
    ));
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1912_a_window_off_the_drawing_costs_nothing() {
    let costs = load_costs(&cost_rows_path()).expect("the fixture is complete");
    let f = flat(&hand_built_cell());
    let w = extent(&f);
    let far = viewport(&f, [w[2] + 1e6, w[3] + 1e6, w[2] + 2e6, w[3] + 2e6]);
    assert_eq!(far, Reads::default());
    assert_eq!(flat_time_ns(&far, &costs), 0.0);
    assert_eq!(instanced_time_ns(&far, &costs), 0.0);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1912_a_cost_file_with_a_blank_or_missing_row_is_refused() {
    let dir = std::env::temp_dir().join(format!("g16-cost-rows-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("dir");
    let blank = dir.join("blank.json");
    std::fs::write(
        &blank,
        json!({"rows": [
            {"op": "flat_leaf_read", "ns": 40.0},
            {"op": "placement_read", "ns": null},
            {"op": "prototype_leaf_read", "ns": 40.0},
            {"op": "transform", "ns": 15.0}
        ]})
        .to_string(),
    )
    .expect("writes");
    let missing = dir.join("missing.json");
    std::fs::write(
        &missing,
        json!({"rows": [{"op": "flat_leaf_read", "ns": 40.0}]}).to_string(),
    )
    .expect("writes");
    assert!(load_costs(&blank).is_err());
    assert!(load_costs(&missing).is_err());
    std::fs::remove_dir_all(&dir).expect("cleans up");
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1912_the_fixture_names_every_op_with_a_positive_cost() {
    let raw: Value =
        serde_json::from_str(&std::fs::read_to_string(cost_rows_path()).expect("reads"))
            .expect("json");
    let ops: BTreeMap<&str, f64> = raw["rows"]
        .as_array()
        .expect("rows")
        .iter()
        .map(|r| (r["op"].as_str().expect("op"), r["ns"].as_f64().expect("ns")))
        .collect();
    for op in OPS {
        assert!(ops[op] > 0.0, "{op}");
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1912_the_block_heavy_counts_are_the_ones_in_the_benchmarks_doc() {
    let c = &manifest()["cells"]["block_heavy"];
    let f = flat(&generate(c["generator"].as_str().unwrap(), &c["params"]));
    let w = extent(&f);
    let r = viewport(&f, w);
    assert_eq!(
        (
            r.flat_leaves,
            r.placements,
            r.prototype_leaves,
            r.transforms
        ),
        (22_440, 11_220, 16, 22_440)
    );
    let doc = std::fs::read_to_string(
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("docs/pvec-benchmarks.md"),
    )
    .expect("the doc");
    assert!(doc.contains("| whole | 22,440 | 11,220 | 16 | 22,440 |"));
}
