#![cfg(all(feature = "pvec-convert", feature = "dwg-acadrust"))]

#[path = "common/pvec_bench.rs"]
mod pvec_bench;

use libviprs::CancelToken;
use libviprs::cad::CadSource;
use libviprs::pvec::dwg_acadrust::AcadrustProvider;
use libviprs::pvec::flatten::{BlockResolver, FlattenBounds, Flattened, LineageStore};
use libviprs::pvec::provenance::NoProvenance;
use libviprs::pvec::writer::{WriteConfig, write_geometry};
use libviprs::pvec::{
    DwgProvider, EntityId, EntityScope, LayoutKind, Normalized2DGeometry, OrderingPolicy,
    RawGeometry, SourceUnit, ViewProfile, dwg_basic, dwg_spline, order_entities,
};
use pvec_bench::{generate, manifest};
use serde_json::json;
use std::collections::BTreeSet;

const PLACEMENT_BYTES: f64 = 48.0;
const REFERENCE_BYTES: f64 = 16.0;

struct Counts {
    entities: u64,
    instances: u64,
    distinct_blocks: u64,
    prototype_leaves: u64,
    top_level_leaves: u64,
    root_placements: u64,
    nested_placements: u64,
}

fn flat(bytes: &[u8]) -> Flattened {
    let p = AcadrustProvider::open(CadSource::Bytes(bytes)).expect("opens");
    let layout = p
        .layouts()
        .expect("layouts")
        .into_iter()
        .find(|l| l.kind == LayoutKind::Model)
        .expect("model space");
    BlockResolver::new(&p, FlattenBounds::default())
        .flatten(
            &EntityScope::Layout(layout.id),
            "cell",
            &layout.name,
            &mut NoProvenance,
            &mut LineageStore::new(),
        )
        .expect("flattens")
}

fn counts(bytes: &[u8]) -> Counts {
    let flat = flat(bytes);
    let mut roots = BTreeSet::new();
    let mut nested = BTreeSet::new();
    for e in &flat.entities {
        let steps = e.entity.provenance.block_path.steps();
        if let Some(first) = steps.first() {
            roots.insert(format!("{:?}", first.insert_handle));
        }
        for s in steps.iter().skip(1) {
            nested.insert(format!("{:?}", s.insert_handle));
        }
    }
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
        root_placements: roots.len() as u64,
        nested_placements: nested.len() as u64,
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

    fn instanced_roots(&self, c: &Counts) -> f64 {
        self.header
            + self.per_leaf * (c.top_level_leaves + c.prototype_leaves) as f64
            + PLACEMENT_BYTES * (c.root_placements + c.nested_placements) as f64
            + REFERENCE_BYTES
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
fn issue_1843_the_hand_built_case_has_eight_root_placements_and_six_nested_ones() {
    let c = counts(&cell(8));
    assert_eq!(c.root_placements, 8);
    assert_eq!(c.nested_placements, 6);
}

#[test]
fn issue_1843_nested_placements_stored_once_price_the_block_heavy_cell_below_every_instance() {
    let f = fit();
    let m = manifest();
    let c = &m["cells"]["block_heavy"];
    let bytes = generate(c["generator"].as_str().unwrap(), &c["params"]);
    let k = counts(&bytes);
    let flat = flattened_bytes(&bytes) as f64;
    let roots = f.instanced_roots(&k);
    assert!(roots > 0.0 && roots <= f.instanced(&k), "{roots}");
    assert!(roots < flat, "flattened {flat} against instanced {roots}");
}

#[derive(Debug, Default, PartialEq)]
struct Reads {
    flat_leaves: u64,
    placements: u64,
    prototype_leaves: u64,
    transforms: u64,
}

fn anchor(g: &RawGeometry) -> [f64; 2] {
    match g {
        RawGeometry::Line { start, .. } => [start[0], start[1]],
        RawGeometry::Arc { center, .. } | RawGeometry::Circle { center, .. } => {
            [center[0], center[1]]
        }
        RawGeometry::Polyline { vertices, .. } => vertices.first().map_or([0.0; 2], |v| [v.x, v.y]),
        _ => [0.0; 2],
    }
}

fn world_anchors(f: &Flattened) -> Vec<[f64; 2]> {
    f.entities
        .iter()
        .map(|e| {
            e.map_point([
                anchor(&e.entity.geometry)[0],
                anchor(&e.entity.geometry)[1],
                0.0,
            ])
        })
        .collect()
}

fn viewport(f: &Flattened, window: [f64; 4]) -> Reads {
    let inside = |a: &[f64; 2]| {
        a[0] >= window[0] && a[0] < window[2] && a[1] >= window[1] && a[1] < window[3]
    };
    let mut placements = BTreeSet::new();
    let mut prototypes = BTreeSet::new();
    let mut leaves = 0;
    for (e, a) in f.entities.iter().zip(world_anchors(f)) {
        if !inside(&a) {
            continue;
        }
        leaves += 1;
        placements.insert(format!("{:?}", e.entity.provenance.block_path.steps()));
        let block = e
            .entity
            .provenance
            .block_path
            .steps()
            .last()
            .map(|s| s.block_name.clone());
        prototypes.insert((block, format!("{:?}", e.entity.provenance.handle)));
    }
    Reads {
        flat_leaves: leaves,
        placements: placements.len() as u64,
        prototype_leaves: prototypes.len() as u64,
        transforms: leaves,
    }
}

fn extent(f: &Flattened) -> [f64; 4] {
    let a = world_anchors(f);
    let fold =
        |i: usize, init: f64, pick: fn(f64, f64) -> f64| a.iter().map(|p| p[i]).fold(init, pick);
    [
        fold(0, f64::INFINITY, f64::min),
        fold(1, f64::INFINITY, f64::min),
        fold(0, f64::NEG_INFINITY, f64::max) + 1.0,
        fold(1, f64::NEG_INFINITY, f64::max) + 1.0,
    ]
}

fn quadrants(w: [f64; 4]) -> [[f64; 4]; 4] {
    let (mx, my) = ((w[0] + w[2]) / 2.0, (w[1] + w[3]) / 2.0);
    [
        [w[0], w[1], mx, my],
        [mx, w[1], w[2], my],
        [w[0], my, mx, w[3]],
        [mx, my, w[2], w[3]],
    ]
}

#[test]
fn issue_1843_the_whole_extent_reads_what_the_counters_say() {
    let f = flat(&cell(8));
    let r = viewport(&f, extent(&f));
    assert_eq!(r.flat_leaves, 8 * 30);
    assert_eq!(r.placements, 8 * 15);
    assert_eq!(r.prototype_leaves, 8);
    assert_eq!(r.transforms, 8 * 30);
}

#[test]
fn issue_1843_the_quadrants_partition_the_flattened_leaves() {
    let f = flat(&cell(8));
    let w = extent(&f);
    let total: u64 = quadrants(w)
        .iter()
        .map(|q| viewport(&f, *q).flat_leaves)
        .sum();
    assert_eq!(total, 8 * 30);
    let parts: Vec<u64> = quadrants(w)
        .iter()
        .map(|q| viewport(&f, *q).flat_leaves)
        .collect();
    assert!(parts.iter().filter(|n| **n > 0).count() >= 2, "{parts:?}");
}

#[test]
fn issue_1843_a_window_off_the_drawing_reads_nothing() {
    let f = flat(&cell(8));
    let w = extent(&f);
    let far = [w[2] + 1e6, w[3] + 1e6, w[2] + 2e6, w[3] + 2e6];
    assert_eq!(viewport(&f, far), Reads::default());
}

#[test]
fn issue_1843_a_smaller_window_reads_no_more_prototypes_than_the_whole() {
    let f = flat(&cell(8));
    let w = extent(&f);
    let all = viewport(&f, w);
    for q in quadrants(w) {
        let r = viewport(&f, q);
        assert!(r.prototype_leaves <= all.prototype_leaves);
        assert!(r.placements <= all.placements);
        assert_eq!(r.transforms, r.flat_leaves);
    }
}

#[test]
#[cfg_attr(miri, ignore)]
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
        "| cell | entities | instances | distinct blocks | prototype leaves | flattened bytes | instanced, every instance | ratio | instanced, nested stored once | ratio |"
    );
    println!("|---|---|---|---|---|---|---|---|---|---|");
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
        let roots = g.instanced_roots(&k);
        println!(
            "| {name} | {} | {} | {} | {} | {flat:.0} | {inst:.0} | {:.2} | {roots:.0} | {:.2} |",
            k.entities,
            k.instances,
            k.distinct_blocks,
            k.prototype_leaves,
            flat / inst,
            flat / roots
        );
    }

    println!("| window | flat leaves | placements | prototype leaves | transforms |");
    println!("|---|---|---|---|---|");
    let hand = flat(&generate(
        "block_heavy",
        &manifest()["cells"]["block_heavy"]["params"],
    ));
    let w = extent(&hand);
    let centre = [
        w[0] + (w[2] - w[0]) / 4.0,
        w[1] + (w[3] - w[1]) / 4.0,
        w[2] - (w[2] - w[0]) / 4.0,
        w[3] - (w[3] - w[1]) / 4.0,
    ];
    let script = std::iter::once(("whole", w))
        .chain(
            ["lower left", "lower right", "upper left", "upper right"]
                .into_iter()
                .zip(quadrants(w)),
        )
        .chain(std::iter::once(("centre", centre)));
    for (name, win) in script {
        let r = viewport(&hand, win);
        println!(
            "| {name} | {} | {} | {} | {} |",
            r.flat_leaves, r.placements, r.prototype_leaves, r.transforms
        );
    }
    println!(
        "| fixture | entities | instances | distinct blocks | prototype leaves | max depth | flattened bytes | instanced, every instance | ratio | instanced, nested stored once | ratio |"
    );
    println!("|---|---|---|---|---|---|---|---|---|---|---|");
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/cad");
    let mut files: Vec<_> = std::fs::read_dir(&dir)
        .into_iter()
        .flatten()
        .chain(std::fs::read_dir(dir.join("g13")).into_iter().flatten())
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "dwg"))
        .collect();
    files.sort();
    for path in files {
        let bytes = std::fs::read(&path).expect("reads");
        let Ok((k, flat_bytes, depth)) = std::panic::catch_unwind(|| {
            (
                counts(&bytes),
                flattened_bytes(&bytes),
                flat(&bytes).max_depth,
            )
        }) else {
            continue;
        };
        if k.instances == 0 || k.entities < 100 {
            continue;
        }
        let g = Fit {
            header: f.header,
            per_leaf: (flat_bytes as f64 - f.header) / k.entities as f64,
        };
        let (every, once) = (g.instanced(&k), g.instanced_roots(&k));
        println!(
            "| {} | {} | {} | {} | {} | {depth} | {flat_bytes} | {every:.0} | {:.2} | {once:.0} | {:.2} |",
            path.file_name().unwrap().to_string_lossy(),
            k.entities,
            k.instances,
            k.distinct_blocks,
            k.prototype_leaves,
            flat_bytes as f64 / every,
            flat_bytes as f64 / once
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
