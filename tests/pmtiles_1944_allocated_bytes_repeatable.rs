#![cfg(unix)]

use std::os::unix::fs::MetadataExt;
use std::path::Path;

use libviprs::pmtiles::tileid_to_zxy;
use libviprs::pmtiles::writer::{Writer, WriterOptions};
use libviprs::pmtiles::TileType;
use sha2::{Digest, Sha256};

const REPS: usize = 7;

struct Cell {
    name: &'static str,
    tiles: u64,
    payload_floor: u64,
    payload_span: u64,
}

const CELLS: [Cell; 3] = [
    Cell {
        name: "8192x8192@256",
        tiles: 1365,
        payload_floor: 600,
        payload_span: 4000,
    },
    Cell {
        name: "4096x6256@46",
        tiles: 12000,
        payload_floor: 90,
        payload_span: 700,
    },
    Cell {
        name: "8192x8192@64",
        tiles: 21845,
        payload_floor: 120,
        payload_span: 900,
    },
];

fn write_cell(cell: &Cell, out: &Path) {
    let mut writer =
        Writer::create(out, WriterOptions::default().with_tile_type(TileType::Png)).unwrap();
    for id in 0..cell.tiles {
        let (z, x, y) = tileid_to_zxy(id).unwrap();
        let mut state = id.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let length = cell.payload_floor + next() % cell.payload_span;
        let payload: Vec<u8> = (0..length).map(|_| next() as u8).collect();
        writer.add_tile(z, x, y, &payload).unwrap();
    }
    writer.finish().unwrap();
}

fn allocated(path: &Path) -> u64 {
    std::fs::metadata(path).unwrap().blocks() * 512
}

fn rep_archives(cell: &Cell) -> Vec<(String, u64, u64)> {
    let dir = tempfile::tempdir().unwrap();
    (0..REPS)
        .map(|rep| {
            let out = dir.path().join(format!("rep-{rep}.pmtiles"));
            write_cell(cell, &out);
            let digest = Sha256::digest(std::fs::read(&out).unwrap())
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect::<String>();
            (
                digest,
                std::fs::metadata(&out).unwrap().len(),
                allocated(&out),
            )
        })
        .collect()
}

fn archive_bytes_are_identical_across_reps(cell: &Cell) {
    let reps = rep_archives(cell);
    assert!(
        reps.windows(2).all(|w| w[0].0 == w[1].0),
        "{}: the archive bytes differ between reps",
        cell.name
    );
    assert!(
        reps.windows(2).all(|w| w[0].1 == w[1].1),
        "{}: the logical length differs between reps: {:?}",
        cell.name,
        reps.iter().map(|r| r.1).collect::<Vec<_>>()
    );
}

fn allocation_is_bounded_by_the_data(cell: &Cell) {
    let dir = tempfile::tempdir().unwrap();
    for rep in 0..REPS {
        let out = dir.path().join(format!("rep-{rep}.pmtiles"));
        write_cell(cell, &out);
        let meta = std::fs::metadata(&out).unwrap();
        let block = meta.blksize().max(512);
        let length = meta.len();
        let ceiling = length.div_ceil(block) * block + 4 * block;
        let allocation = allocated(&out);
        assert!(
            allocation >= length,
            "{} rep {rep}: {allocation} allocated bytes hold fewer blocks than the {length} bytes of data",
            cell.name
        );
        assert!(
            allocation <= ceiling,
            "{} rep {rep}: {allocation} allocated bytes exceed the {length} bytes of data by more than four blocks of metadata",
            cell.name
        );
    }
}

fn allocation_is_deterministic_for_one_file(cell: &Cell) {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("archive.pmtiles");
    write_cell(cell, &out);
    let first = allocated(&out);
    for _ in 0..REPS {
        assert_eq!(
            allocated(&out),
            first,
            "{}: st_blocks moved with no write in between",
            cell.name
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1944_8192x8192_at_256_archives_are_byte_identical_across_reps() {
    archive_bytes_are_identical_across_reps(&CELLS[0]);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1944_4096x6256_at_46_archives_are_byte_identical_across_reps() {
    archive_bytes_are_identical_across_reps(&CELLS[1]);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1944_8192x8192_at_64_archives_are_byte_identical_across_reps() {
    archive_bytes_are_identical_across_reps(&CELLS[2]);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1944_8192x8192_at_256_allocation_is_bounded_by_the_data() {
    allocation_is_bounded_by_the_data(&CELLS[0]);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1944_4096x6256_at_46_allocation_is_bounded_by_the_data() {
    allocation_is_bounded_by_the_data(&CELLS[1]);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1944_8192x8192_at_64_allocation_is_bounded_by_the_data() {
    allocation_is_bounded_by_the_data(&CELLS[2]);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1944_8192x8192_at_256_allocation_of_a_finished_file_is_stable() {
    allocation_is_deterministic_for_one_file(&CELLS[0]);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1944_4096x6256_at_46_allocation_of_a_finished_file_is_stable() {
    allocation_is_deterministic_for_one_file(&CELLS[1]);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1944_8192x8192_at_64_allocation_of_a_finished_file_is_stable() {
    allocation_is_deterministic_for_one_file(&CELLS[2]);
}

[exited with code 0]
