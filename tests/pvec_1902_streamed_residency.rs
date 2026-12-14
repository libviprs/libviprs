#![cfg(all(feature = "pvec-convert", feature = "dwg-acadrust"))]

#[path = "common/pvec_alloc.rs"]
mod pvec_alloc;
#[path = "common/pvec_bench.rs"]
mod pvec_bench;
#[path = "common/pvec_stages.rs"]
mod pvec_stages;

use libviprs::pvec::SourceUnit;
use libviprs::pvec::writer::{LeafConfig, SpillConfig};
use pvec_bench::{cells, generate, manifest};

#[global_allocator]
static ALLOC: pvec_alloc::Counting = pvec_alloc::Counting;

const TARGET_BYTES_PER_ENTITY: u64 = 1238;
const SCALE: f64 = 0.05;
const SCALE_ENV: &str = "LIBVIPRS_1902_SCALE";
const ARTIFACT_DIGEST: &str = "6b44588393f7eb93736cf26bba93a3ebcfbdce4d2bae6b5b3753f5db53f1e554";

#[test]
#[cfg_attr(miri, ignore)]
fn the_streamed_peak_per_entity_is_inside_the_4m_target() {
    let scale = std::env::var(SCALE_ENV)
        .ok()
        .map(|s| s.parse::<f64>().unwrap())
        .unwrap_or(SCALE);
    let m = manifest();
    let mut params = cells(&m)["large_industrial"]["params"].clone();
    params["entities"] = ((params["entities"].as_f64().unwrap() * scale).round() as u64).into();
    let dwg = generate("large_industrial", &params);
    let dir = tempfile::tempdir().unwrap();
    let dest = dir.path().join("out.pvec");
    let spill = dir.path().join("spill");
    std::fs::create_dir(&spill).unwrap();
    let figures = pvec_stages::measure_with(&dwg, &dest, SourceUnit::Meters, |conversion| {
        conversion
            .leaves(LeafConfig {
                cell_capacity: 256,
                tier0_max_error: None,
            })
            .spill(SpillConfig {
                root: spill.clone(),
                budget: 8 << 20,
            })
    });
    let entities = figures["entities"].as_u64().unwrap();
    println!("STAGES {} {figures}", entities);
    for (name, v) in figures["stages"].as_object().unwrap() {
        println!(
            "STAGE {name:<9} held {:>5} B/entity peak {:>5} B/entity",
            v["held"].as_u64().unwrap() / entities,
            v["peak"].as_u64().unwrap() / entities
        );
    }
    let digest = blake3::hash(&std::fs::read(&dest).unwrap())
        .to_hex()
        .to_string();
    println!("DIGEST {digest}");
    if scale != SCALE {
        return;
    }
    assert_eq!(digest, ARTIFACT_DIGEST, "the streamed artifact moved");
    let per_entity = figures["conversion_peak"].as_u64().unwrap() / entities;
    assert!(
        per_entity <= TARGET_BYTES_PER_ENTITY,
        "the streamed tracked peak is {per_entity} B an entity, over {TARGET_BYTES_PER_ENTITY}"
    );
}
