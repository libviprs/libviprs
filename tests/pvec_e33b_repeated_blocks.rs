#[path = "common/pvec_instance_price.rs"]
mod pvec_instance_price;

use pvec_instance_price::{Reads, instanced_bytes, parse_boxes, reads};
use serde_json::Value;

const FOOTPRINTS: &str = include_str!("fixtures/pvec/e33b_repeated_blocks_footprints.csv");
const WINDOWS: &str = include_str!("fixtures/pvec/e33b_repeated_blocks_windows.csv");

const TWO_BY_TWO: [[f64; 4]; 4] = [
    [0.0, 0.0, 10.0, 10.0],
    [20.0, 0.0, 30.0, 10.0],
    [0.0, 20.0, 10.0, 30.0],
    [20.0, 20.0, 30.0, 30.0],
];

fn figure(name: &str) -> f64 {
    let v: Value = serde_json::from_str(include_str!("fixtures/pvec/e33b_repeated_blocks.json"))
        .expect("figures parse");
    v[name]
        .as_f64()
        .unwrap_or_else(|| panic!("no figure {name}"))
}

fn cost(op: &str) -> f64 {
    let v: Value = serde_json::from_str(include_str!("fixtures/g35_viewport_cost_rows.json"))
        .expect("costs parse");
    v["rows"]
        .as_array()
        .expect("rows")
        .iter()
        .find(|r| r["op"] == op)
        .and_then(|r| r["ns"].as_f64())
        .unwrap_or_else(|| panic!("no cost {op}"))
}

#[test]
fn issue_1837_a_window_over_the_whole_synthetic_drawing_reads_every_placement_and_leaf() {
    let r = reads(&TWO_BY_TWO, 3, [-5.0, -5.0, 35.0, 35.0]);
    assert_eq!(
        r,
        Reads {
            placements: 4,
            flat_leaves: 12,
            prototype_leaves: 3,
            transforms: 12
        }
    );
}

#[test]
fn issue_1837_a_window_over_one_cell_of_the_synthetic_drawing_reads_one_placement() {
    let r = reads(&TWO_BY_TWO, 3, [-1.0, -1.0, 11.0, 11.0]);
    assert_eq!(
        r,
        Reads {
            placements: 1,
            flat_leaves: 3,
            prototype_leaves: 3,
            transforms: 3
        }
    );
}

#[test]
fn issue_1837_a_window_between_cells_or_only_touching_an_edge_reads_nothing() {
    assert_eq!(
        reads(&TWO_BY_TWO, 3, [11.0, 0.0, 19.0, 10.0]),
        Reads::default()
    );
    assert_eq!(
        reads(&TWO_BY_TWO, 3, [10.0, 0.0, 20.0, 10.0]),
        Reads::default()
    );
}

#[test]
fn issue_1837_the_instanced_bytes_are_the_prototype_once_48_a_placement_and_a_reference() {
    assert_eq!(instanced_bytes(100, 4), 100 + 4 * 48 + 16);
    assert_eq!(instanced_bytes(100, 0), 116);
    assert_eq!(instanced_bytes(100, 5) - instanced_bytes(100, 4), 48);
}

#[test]
fn issue_1837_the_entry_expands_forty_leaves_over_two_thousand_five_hundred_placements() {
    let footprints = parse_boxes(FOOTPRINTS);
    assert_eq!(footprints.len(), 2500);
    let whole = reads(&footprints, 40, [-1e9, -1e9, 1e9, 1e9]);
    assert_eq!(
        whole,
        Reads {
            placements: 2500,
            flat_leaves: 100_000,
            prototype_leaves: 40,
            transforms: 100_000
        }
    );
    assert_eq!(figure("leaves") / figure("prototype_leaves"), 2500.0);
}

#[test]
fn issue_1837_the_entry_is_over_three_times_smaller_instanced_on_stored_bytes() {
    let instanced = instanced_bytes(figure("prototype_bytes") as u64, 2500);
    assert_eq!(instanced, 123_128);
    let ratio = figure("flattened_bytes") / instanced as f64;
    assert!((17.94..17.96).contains(&ratio), "{ratio}");
}

#[test]
fn issue_1837_the_recorded_script_has_two_hundred_windows_that_all_read_something() {
    let footprints = parse_boxes(FOOTPRINTS);
    let windows = parse_boxes(WINDOWS);
    assert_eq!(windows.len(), 200);
    let placed: Vec<u64> = windows
        .iter()
        .map(|w| reads(&footprints, 40, *w).placements)
        .collect();
    assert!(placed.iter().all(|p| *p > 0));
    assert_eq!(placed.iter().sum::<u64>(), 49_573);
    assert_eq!(*placed.iter().min().unwrap(), 3);
    assert_eq!(*placed.iter().max().unwrap(), 2500);
}

#[test]
fn issue_1837_the_instanced_form_reads_fewer_bytes_in_all_but_one_window() {
    let footprints = parse_boxes(FOOTPRINTS);
    let rate = figure("flattened_bytes") / figure("leaves");
    let wins = parse_boxes(WINDOWS)
        .iter()
        .filter(|w| {
            let r = reads(&footprints, 40, **w);
            let flat = r.flat_leaves as f64 * rate;
            let inst = r.placements as f64 * 48.0 + figure("prototype_bytes");
            inst < flat
        })
        .count();
    assert_eq!(wins, 199);
}

#[test]
fn issue_1837_the_instanced_form_wins_no_window_on_time_at_the_recorded_costs() {
    let footprints = parse_boxes(FOOTPRINTS);
    let wins = parse_boxes(WINDOWS)
        .iter()
        .filter(|w| {
            let r = reads(&footprints, 40, **w);
            let flat = r.flat_leaves as f64 * cost("flat_leaf_read");
            let inst = r.placements as f64 * cost("placement_read")
                + r.prototype_leaves as f64 * cost("prototype_leaf_read")
                + r.transforms as f64 * cost("transform");
            inst < flat
        })
        .count();
    assert_eq!(wins, 0);
}

#[test]
fn issue_1837_the_three_placement_file_costs_1128_bytes_a_copy_past_the_first() {
    let copy = (figure("three_placement_bytes") - figure("prototype_bytes")) / 2.0;
    assert_eq!(copy, 1128.0);
}

#[test]
fn issue_1837_at_a_lines_own_transform_price_the_instanced_form_wins_half_the_windows() {
    let footprints = parse_boxes(FOOTPRINTS);
    let (mut flat_total, mut inst_total, mut wins) = (0.0, 0.0, 0);
    for w in parse_boxes(WINDOWS) {
        let r = reads(&footprints, 40, w);
        let flat = r.flat_leaves as f64 * cost("flat_leaf_read");
        let inst = r.placements as f64 * cost("placement_read")
            + r.prototype_leaves as f64 * cost("prototype_leaf_read")
            + r.transforms as f64 * 5.04;
        flat_total += flat;
        inst_total += inst;
        wins += usize::from(inst < flat);
    }
    assert_eq!(wins, 100);
    let ratio = inst_total / flat_total;
    assert!((0.955..0.965).contains(&ratio), "{ratio}");
}

#[test]
fn issue_1837_the_benchmarks_doc_carries_the_entry_row_and_the_verdict() {
    let doc = include_str!("../docs/pvec-benchmarks.md");
    let at = doc
        .find("## Instanced form byte model")
        .expect("a section for the model");
    let s = &doc[at..];
    assert!(s.contains("| repeated-blocks-1e5 |"), "a row for the entry");
    for figure in [
        "2,210,048",
        "123,128",
        "17.95",
        "199 of 200",
        "100 of 200",
        "0.96",
        "9.95 ns",
        "reopening branch",
        "Blocks::flatten",
        "1,128",
    ] {
        assert!(s.contains(figure), "the doc states {figure}");
    }
    assert!(s.contains("ADR 0017"), "the ADR 0017 consequence is stated");
}

#[test]
#[ignore = "prints the entry row and the script totals for docs/pvec-benchmarks.md: cargo test --test pvec_e33b_repeated_blocks -- --ignored --nocapture table"]
fn table() {
    let footprints = parse_boxes(FOOTPRINTS);
    let instanced = instanced_bytes(figure("prototype_bytes") as u64, 2500);
    println!(
        "| repeated-blocks-1e5 | {} | {} | {} | {}x | {} | {} | {instanced} | {:.2} |",
        figure("leaves"),
        figure("prototype_leaves"),
        figure("placements"),
        figure("leaves") / figure("prototype_leaves"),
        figure("flattened_bytes"),
        figure("prototype_bytes"),
        figure("flattened_bytes") / instanced as f64
    );
    let rate = figure("flattened_bytes") / figure("leaves");
    let mut totals = [0.0f64; 6];
    for w in parse_boxes(WINDOWS) {
        let r = reads(&footprints, 40, w);
        totals[0] += r.placements as f64;
        totals[1] += r.flat_leaves as f64 * rate;
        totals[2] += r.placements as f64 * 48.0 + figure("prototype_bytes");
        totals[3] += r.flat_leaves as f64 * cost("flat_leaf_read") / 1000.0;
        totals[4] += (r.placements as f64 * cost("placement_read")
            + r.prototype_leaves as f64 * cost("prototype_leaf_read")
            + r.transforms as f64 * cost("transform"))
            / 1000.0;
        totals[5] += r.flat_leaves as f64;
    }
    println!(
        "placements {} flat leaves {} bytes read flat {:.0} instanced {:.0} time us flat {:.0} instanced {:.0}",
        totals[0], totals[5], totals[1], totals[2], totals[3], totals[4]
    );
}
