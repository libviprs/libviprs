#![cfg(all(feature = "pvec-convert", feature = "dwg-acadrust"))]

#[path = "common/pvec_bench.rs"]
mod pvec_bench;

use std::path::Path;
use std::time::Instant;

use libviprs::cad::acadrust::AcadrustDecoder;
use libviprs::cad::{CadDecoder, CadSource};
use libviprs::pvec::SourceUnit;
use libviprs::pvec_convert::PvecConversion;
use libviprs::vector::tiler::{TilerConfig, build_archive_from_view};
use pvec_bench::{generate, manifest};

struct Both {
    pvec_bytes: u64,
    pvec_secs: f64,
    pmtiles_bytes: u64,
    pmtiles_tiles: u64,
    pmtiles_secs: f64,
}

fn both(drawing: &[u8], dir: &Path) -> Both {
    let _ = (drawing, dir);
    Both {
        pvec_bytes: 0,
        pvec_secs: 0.0,
        pmtiles_bytes: 0,
        pmtiles_tiles: 0,
        pmtiles_secs: 0.0,
    }
}

fn cell(name: &str) -> Vec<u8> {
    let m = manifest();
    let c = &m["cells"][name];
    generate(c["generator"].as_str().unwrap(), &c["params"])
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1852_a_corpus_cell_has_a_pvec_artifact_and_an_epic_l_derivative() {
    let dir = tempfile::tempdir().unwrap();
    let b = both(&cell("simple"), dir.path());
    assert!(b.pvec_bytes > 0, "the PVec artifact has bytes");
    assert!(b.pmtiles_bytes > 0, "the derivative has bytes");
    assert!(b.pmtiles_tiles > 0, "the derivative has tiles");
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1852_the_same_cell_converted_twice_gives_the_same_sizes() {
    let drawing = cell("paper_space");
    let (a, b) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let (x, y) = (both(&drawing, a.path()), both(&drawing, b.path()));
    assert!(x.pvec_bytes > 0 && x.pmtiles_bytes > 0, "both forms have bytes");
    assert_eq!(x.pvec_bytes, y.pvec_bytes);
    assert_eq!(x.pmtiles_bytes, y.pmtiles_bytes);
    assert_eq!(x.pmtiles_tiles, y.pmtiles_tiles);
}

#[test]
#[cfg_attr(miri, ignore)]
#[ignore = "prints the sizes for docs/pvec-benchmarks.md, no timing: cargo test --features 'pvec-convert dwg-acadrust' --test pvec_1852_side_by_side -- --ignored --nocapture sizes"]
fn sizes() {
    println!("| cell | PVec artifact bytes | PMTiles bytes | PMTiles tiles |");
    println!("|---|---|---|---|");
    for name in ["simple", "block_heavy", "paper_space", "spline_heavy"] {
        let dir = tempfile::tempdir().unwrap();
        let b = both(&cell(name), dir.path());
        println!(
            "| {name} | {} | {} | {} |",
            b.pvec_bytes, b.pmtiles_bytes, b.pmtiles_tiles
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)]
#[ignore = "a timing, for the benchmark queue only: LIBVIPRS_BENCH_HOST=<host> cargo test --release --features 'pvec-convert dwg-acadrust' --test pvec_1852_side_by_side -- --ignored --nocapture timing"]
fn timing() {
    let host = std::env::var("LIBVIPRS_BENCH_HOST").expect("LIBVIPRS_BENCH_HOST names the host");
    println!(
        "host {host}, {}, release={}",
        std::env::consts::ARCH,
        !cfg!(debug_assertions)
    );
    println!("| cell | PVec generation (s) | PMTiles generation (s) |");
    println!("|---|---|---|");
    for name in ["simple", "block_heavy", "paper_space", "spline_heavy"] {
        let mut pv = Vec::new();
        let mut pm = Vec::new();
        for _ in 0..3 {
            let dir = tempfile::tempdir().unwrap();
            let b = both(&cell(name), dir.path());
            pv.push(b.pvec_secs);
            pm.push(b.pmtiles_secs);
        }
        pv.sort_by(f64::total_cmp);
        pm.sort_by(f64::total_cmp);
        println!("| {name} | {:.3} | {:.3} |", pv[1], pm[1]);
    }
}
