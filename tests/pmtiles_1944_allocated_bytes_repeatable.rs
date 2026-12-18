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
    Cell { name: "8192x8192@256", tiles: 1365, payload_floor: 600, payload_span: 4000 },
    Cell { name: "4096x6256@46", tiles: 12000, payload_floor: 90, payload_span: 700 },
    Cell { name: "8192x8192@64", tiles: 21845, payload_floor: 120, payload_span: 900 },
];

fn write_cell(cell: &Cell, out: &Path) {
    let mut writer = Writer::create(out, WriterOptions::default().with_tile_type(TileType::Png)).unwrap();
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

fn digest(path: &Path) -> String {
    Sha256::digest(std::fs::read(path).unwrap())
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn rounded_up_to_block(length: u64, block: u64) -> u64 {
    length.div_ceil(block) * block
}

fn seven_reps_allocate_the_same_bytes(cell: &Cell) {
    let dir = tempfile::tempdir().unwrap();
    let mut digests = Vec::new();
    let mut allocations = Vec::new();
    for rep in 0..REPS {
        let out = dir.path().join(format!("rep-{rep}.pmtiles"));
        write_cell(cell, &out);
        digests.push(digest(&out));
        allocations.push(allocated(&out));
    }
    assert!(
        digests.windows(2).all(|w| w[0] == w[1]),
        "{}: the archive bytes differ between reps, so this is not the defect of #1944",
        cell.name
    );
    assert!(
        allocations.windows(2).all(|w| w[0] == w[1]),
        "{}: allocated_bytes differs between {REPS} reps of identical bytes: {allocations:?}",
        cell.name
    );
}

fn allocation_is_the_length_rounded_up_to_a_block(cell: &Cell) {
    let dir = tempfile::tempdir().unwrap();
    for rep in 0..REPS {
        let out = dir.path().join(format!("rep-{rep}.pmtiles"));
        write_cell(cell, &out);
        let meta = std::fs::metadata(&out).unwrap();
        let block = meta.blksize().max(512);
        let expected = rounded_up_to_block(meta.len(), block);
        assert_eq!(
            allocated(&out),
            expected,
            "{} rep {rep}: a finished archive of {} bytes holds more or fewer blocks than its length needs",
            cell.name,
            meta.len()
        );
    }
}

#[test]
fn issue_1944_seven_reps_of_8192x8192_at_256_allocate_the_same_bytes() {
    seven_reps_allocate_the_same_bytes(&CELLS[0]);
}

#[test]
fn issue_1944_seven_reps_of_4096x6256_at_46_allocate_the_same_bytes() {
    seven_reps_allocate_the_same_bytes(&CELLS[1]);
}

#[test]
fn issue_1944_seven_reps_of_8192x8192_at_64_allocate_the_same_bytes() {
    seven_reps_allocate_the_same_bytes(&CELLS[2]);
}

#[test]
fn issue_1944_8192x8192_at_256_allocates_its_length_rounded_up_to_a_block() {
    allocation_is_the_length_rounded_up_to_a_block(&CELLS[0]);
}

#[test]
fn issue_1944_4096x6256_at_46_allocates_its_length_rounded_up_to_a_block() {
    allocation_is_the_length_rounded_up_to_a_block(&CELLS[1]);
}

#[test]
fn issue_1944_8192x8192_at_64_allocates_its_length_rounded_up_to_a_block() {
    allocation_is_the_length_rounded_up_to_a_block(&CELLS[2]);
}
