#![cfg(all(feature = "pvec-convert", feature = "dwg-acadrust"))]

#[path = "common/pvec_bench.rs"]
mod pvec_bench;

use libviprs::CancelToken;
use libviprs::cad::CadSource;
use libviprs::pvec::dwg_acadrust::AcadrustProvider;
use libviprs::pvec::flatten::{BlockResolver, FlattenBounds, LineageStore};
use libviprs::pvec::provenance::NoProvenance;
use libviprs::pvec::writer::{WriteConfig, write_geometry};
use libviprs::pvec::{
    DwgProvider, EntityId, EntityScope, LayoutKind, Normalized2DGeometry, OrderingPolicy,
    SourceUnit, ViewProfile, dwg_basic, dwg_spline, order_entities,
};
use pvec_bench::{generate, manifest};
use serde_json::json;

const PLACEMENT_BYTES: f64 = 48.0;
const REFERENCE_BYTES: f64 = 16.0;

struct Counts {
    entities: u64,
    instances: u64,
    distinct_blocks: u64,
    prototype_leaves: u64,
    top_level_leaves: u64,
}

fn counts(bytes: &[u8]) -> Counts {
    let p = AcadrustProvider::open(CadSource::Bytes(bytes)).expect("opens");
    let layout = p
        .layouts()
        .expect("layouts")
        .into_iter()
        .find(|l| l.kind == LayoutKind::Model)
        .expect("model space");
    let flat = BlockResolver::new(&p, FlattenBounds::default())
        .flatten(
            &EntityScope::Layout(layout.id),
            "cell",
            &layout.name,
            &mut NoProvenance,
            &mut LineageStore::new(),
        )
        .expect("flattens");
    Counts {
        entities: flat.entities.len() as u64,
        instances: flat.instances,
        distinct_blocks: flat.distinct_blocks,
        prototype_leaves: flat.prototype_leaves,
        top_level_leaves: flat
            .entities
            .iter()
            .filter(|f| f.entity.provenance.block_path.depth() == 0)
            .count() as u64,
    }
}

fn flattened_bytes(bytes: &[u8]) -> u64 {
    let provider = AcadrustProvider::open(CadSource::Bytes(bytes)).expect("opens");
    let view = ViewProfile::default_profile()
        .apply(&provider)
        .expect("view");
    let raws = view.included.into_iter().map(|v| v.entity).collect();
    let ordered = order_entities(provider.name(), "", &OrderingPolicy::new(), raws);
    let items: Vec<(EntityId, Normalized2DGeometry)> = ordered
        .entities
        .into_iter()
        .filter_map(|o| {
            let r = if let Ok(b) = dwg_basic::extract(&o.entity) {
                Normalized2DGeometry::from_curve(b.curve, b.classification.class()).ok()?
            } else {
                Normalized2DGeometry::from_spline(&dwg_spline::extract(&o.entity).ok()?).ok()?
            };
            Some((o.id, r))
        })
        .collect();
    write_geometry(
        &WriteConfig {
            unit: SourceUnit::Meters,
            leaves: None,
            producer_version: None,
        },
        items.iter().map(|(i, r)| (*i, r)),
        Vec::new(),
        &CancelToken::new(),
        &mut |_, _| {},
    )
    .expect("writes")
    .bytes
    .len() as u64
}

struct Fit {
    header: f64,
    per_leaf: f64,
}

impl Fit {
    fn flattened(&self, entities: u64) -> f64 {
        self.header + self.per_leaf * entities as f64
    }

    fn instanced(&self, c: &Counts) -> f64 {
        self.header
            + self.per_leaf * (c.top_level_leaves + c.prototype_leaves) as f64
            + PLACEMENT_BYTES * c.instances as f64
            + REFERENCE_BYTES
    }
}

fn cell(roots: u64) -> Vec<u8> {
    generate(
        "block_heavy",
        &json!({"depth": 4, "fanout": 2, "roots": roots}),
    )
}

fn fit() -> Fit {
    let (a, b) = (cell(8), cell(16));
    let (ea, eb) = (counts(&a).entities as f64, counts(&b).entities as f64);
    let (ba, bb) = (flattened_bytes(&a) as f64, flattened_bytes(&b) as f64);
    let per_leaf = (bb - ba) / (eb - ea);
    Fit {
        header: ba - per_leaf * ea,
        per_leaf,
    }
}

#[test]
fn issue_1843_counters_of_the_hand_built_case_are_worked_out_by_hand() {
    let c = counts(&cell(8));
    assert_eq!(c.entities, 8 * 30);
    assert_eq!(c.instances, 8 * 15);
    assert_eq!(c.distinct_blocks, 4);
    assert_eq!(c.prototype_leaves, 8);
    assert_eq!(c.top_level_leaves, 0);
}

#[test]
fn issue_1843_flattened_estimate_is_within_5_percent_of_the_bytes_written() {
    let f = fit();
    let big = cell(40);
    let actual = flattened_bytes(&big) as f64;
    let est = f.flattened(counts(&big).entities);
    assert!(
        (est - actual).abs() / actual <= 0.05,
        "estimate {est} against written {actual}"
    );
}

#[test]
fn issue_1843_prototype_estimate_is_within_5_percent_of_one_instance_written() {
    let f = fit();
    let one = cell(1);
    let c = counts(&one);
    let actual = flattened_bytes(&one) as f64;
    let est = f.header + f.per_leaf * c.entities as f64;
    assert!(
        (est - actual).abs() / actual <= 0.05,
        "estimate {est} against written {actual}"
    );
    let proto = f.header + f.per_leaf * c.prototype_leaves as f64;
    assert!(
        proto < actual,
        "prototypes {proto} are fewer than leaves written {actual}"
    );
}

#[test]
#[ignore = "prints the table for docs/pvec-benchmarks.md: cargo test --features 'pvec-convert dwg-acadrust' --test pvec_e33b_instance_model -- --ignored --nocapture table"]
fn table() {
    let f = fit();
    println!(
        "fit: header {:.0} B, per leaf {:.2} B, placement {PLACEMENT_BYTES} B, reference {REFERENCE_BYTES} B",
        f.header, f.per_leaf
    );
    for roots in [1, 40] {
        let b = cell(roots);
        let actual = flattened_bytes(&b) as f64;
        let est = f.flattened(counts(&b).entities);
        println!(
            "hand-built roots {roots}: estimate {est:.0} written {actual:.0} off by {:.2}%",
            (est - actual).abs() / actual * 100.0
        );
    }
    println!(
        "| cell | entities | instances | distinct blocks | prototype leaves | flattened bytes | instanced bytes | ratio |"
    );
    println!("|---|---|---|---|---|---|---|---|");
    let m = manifest();
    for name in ["simple", "block_heavy", "paper_space", "spline_heavy"] {
        let c = &m["cells"][name];
        let bytes = generate(c["generator"].as_str().unwrap(), &c["params"]);
        let k = counts(&bytes);
        let flat = flattened_bytes(&bytes) as f64;
        let per = (flat - f.header) / k.entities.max(1) as f64;
        let g = Fit {
            header: f.header,
            per_leaf: per,
        };
        let inst = g.instanced(&k);
        println!(
            "| {name} | {} | {} | {} | {} | {flat:.0} | {inst:.0} | {:.2} |",
            k.entities,
            k.instances,
            k.distinct_blocks,
            k.prototype_leaves,
            flat / inst
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1843_the_benchmarks_doc_carries_the_table_and_the_verdict() {
    let doc = std::fs::read_to_string(
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("docs/pvec-benchmarks.md"),
    )
    .expect("the doc");
    let at = doc
        .find("## Instanced form byte model")
        .expect("a section for the model");
    let s = &doc[at..];
    for cell in ["simple", "block_heavy", "paper_space", "spline_heavy"] {
        assert!(s.contains(&format!("| {cell} |")), "a row for {cell}");
    }
    assert!(s.contains("48 bytes"), "the assumption is stated");
    assert!(s.contains("ADR 0017"), "the ADR 0017 consequence is stated");
    assert!(
        s.contains("viewport model"),
        "the viewport model is named as waiting"
    );
}
