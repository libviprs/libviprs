#![cfg(all(feature = "pvec-convert", feature = "dwg-acadrust"))]

#[path = "common/pvec_alloc.rs"]
mod pvec_alloc;
#[path = "common/pvec_bench.rs"]
mod pvec_bench;

use libviprs::cad::CadSource;
use libviprs::pvec::SourceUnit;
use libviprs::pvec::components::StreamSelection;
use libviprs::pvec_convert::PvecConversion;
use pvec_bench::{cells, generate, manifest};

#[global_allocator]
static ALLOC: pvec_alloc::Counting = pvec_alloc::Counting;

const SCALE: f64 = 0.05;

fn peak(dwg: &[u8], dir: &std::path::Path, select: StreamSelection) -> (u64, u64, Vec<u8>) {
    let dest = dir.join("out.pvec");
    let mark = pvec_alloc::mark();
    let out = PvecConversion::new(CadSource::Bytes(dwg), &dest)
        .unit(SourceUnit::Meters)
        .components(select)
        .convert()
        .expect("converts");
    let (tracked, _) = pvec_alloc::since(mark);
    let bytes = std::fs::read(&dest).unwrap();
    (tracked, out.report.totals.encountered, bytes)
}

#[test]
#[cfg_attr(miri, ignore)]
fn the_provenance_and_layer_rows_stay_inside_128_bytes_an_entity() {
    let m = manifest();
    let mut params = cells(&m)["large_industrial"]["params"].clone();
    params["entities"] = ((params["entities"].as_f64().unwrap() * SCALE).round() as u64).into();
    let dwg = generate("large_industrial", &params);
    let dir = tempfile::tempdir().unwrap();
    let (base, entities, base_bytes) = peak(&dwg, dir.path(), StreamSelection::NONE);
    let provenance = StreamSelection {
        layer: false,
        line_style: false,
        provenance: true,
        stroke_paint: false,
    };
    let mut over = Vec::new();
    for (name, select) in [("provenance", provenance), ("all-streams", StreamSelection::ALL)] {
        let (tracked, _, bytes) = peak(&dwg, dir.path(), select);
        let grew = tracked.saturating_sub(base);
        let budget = (base / 10).max(128 * entities);
        println!(
            "ROW {name} entities {entities} grew {grew} B ({} B an entity) budget {budget} B, artifact {} B, streams off {} B",
            grew / entities,
            bytes.len(),
            base_bytes.len()
        );
        if grew > budget {
            over.push(format!(
                "{name}: the tracked peak grew by {grew} B ({} B an entity), over {budget} B",
                grew / entities
            ));
        }
    }
    assert!(over.is_empty(), "{}", over.join("\n"));
}
