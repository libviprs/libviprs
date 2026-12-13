use std::io;
use std::path::PathBuf;
use std::sync::Mutex;

use libviprs::pmtiles::directory::{deserialize_entries, serialize_entries};
use libviprs::pmtiles::reader::{
    MAX_DIRECTORY_BYTES, MAX_LEAF_DEPTH, MAX_METADATA_BYTES, MAX_ROOT_SPAN, Reader,
};
use libviprs::pmtiles::{
    Compression, Entry, FileRangeReader, Header, LibviprsMetadata, Metadata, PmTilesError,
    RangeReader, TileType, tileid_to_zxy, zxy_to_tileid,
};
use serde_json::Value;
use sha2::{Digest, Sha256};

#[path = "common/pmtiles_oracle.rs"]
mod oracle;

const RASTER: &str = "raster-z0z2.pmtiles";
const DUPES: &str = "dupes-z0z3.pmtiles";
const LEAVES: &str = "leaves-z0z7.pmtiles";
const DISTINCT: &str = "distinct-z0z7.pmtiles";

fn fixture_bytes(name: &str) -> Vec<u8> {
    match name {
        RASTER => oracle::golden(RASTER, oracle::RASTER_GOLDEN_SHA256),
        DUPES => oracle::golden(DUPES, oracle::DUPES_GOLDEN_SHA256),
        LEAVES => oracle::golden(LEAVES, oracle::LEAVES_GOLDEN_SHA256),
        DISTINCT => oracle::golden(DISTINCT, oracle::DISTINCT_GOLDEN_SHA256),
        other => panic!("{other} is not one of the goldens"),
    }
}

fn fixture_path(name: &str) -> PathBuf {
    oracle::fixtures_dir().join(name)
}

fn vectors(name: &str) -> Value {
    match name {
        "tiles.json" => oracle::vectors("tiles.json", oracle::TILES_JSON_SHA256),
        "header.json" => oracle::header_vectors(),
        "directory.json" => oracle::directory_vectors(),
        "directory-leaves.json" => oracle::directory_leaves_vectors(),
        "tileid.json" => oracle::tileid_vectors(),
        other => panic!("{other} is not one of the oracle's vector files"),
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn u64_at(value: &Value, key: &str) -> u64 {
    value[key]
        .as_u64()
        .unwrap_or_else(|| panic!("{key} is not an unsigned integer: {}", value[key]))
}

fn str_at(value: &Value, key: &str) -> String {
    value[key]
        .as_str()
        .unwrap_or_else(|| panic!("{key} is not a string: {}", value[key]))
        .to_string()
}

fn rows<'a>(value: &'a Value, key: &str) -> &'a Vec<Value> {
    value[key]
        .as_array()
        .unwrap_or_else(|| panic!("{key} is not an array"))
}

struct CountingReader<R: RangeReader> {
    inner: R,
    log: Mutex<Vec<(u64, usize)>>,
}

impl<R: RangeReader> CountingReader<R> {
    fn new(inner: R) -> Self {
        Self {
            inner,
            log: Mutex::new(Vec::new()),
        }
    }

    fn reads(&self) -> Vec<(u64, usize)> {
        self.log.lock().expect("read log is not poisoned").clone()
    }

    fn clear(&self) {
        self.log.lock().expect("read log is not poisoned").clear();
    }

    fn bytes_read(&self) -> usize {
        self.reads().iter().map(|(_, len)| len).sum()
    }

    fn reads_within(&self, start: u64, length: u64) -> Vec<(u64, usize)> {
        self.reads()
            .into_iter()
            .filter(|(offset, _)| *offset >= start && *offset < start + length)
            .collect()
    }
}

impl<R: RangeReader> RangeReader for CountingReader<R> {
    fn read_range(&self, offset: u64, len: usize) -> io::Result<Vec<u8>> {
        self.log
            .lock()
            .expect("read log is not poisoned")
            .push((offset, len));
        self.inner.read_range(offset, len)
    }

    fn size(&self) -> io::Result<Option<u64>> {
        self.inner.size()
    }
}

struct InMemory(Vec<u8>);

impl RangeReader for InMemory {
    fn read_range(&self, offset: u64, len: usize) -> io::Result<Vec<u8>> {
        let start = usize::try_from(offset)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "offset past usize"))?;
        let end = start
            .checked_add(len)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "offset + len overflows"))?;
        if end > self.0.len() {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "range past the end of the archive",
            ));
        }
        Ok(self.0[start..end].to_vec())
    }

    fn size(&self) -> io::Result<Option<u64>> {
        Ok(Some(self.0.len() as u64))
    }
}

fn counted(name: &str) -> Reader<CountingReader<FileRangeReader>> {
    let _ = fixture_bytes(name);
    let source =
        FileRangeReader::open(fixture_path(name)).unwrap_or_else(|e| panic!("opening {name}: {e}"));
    Reader::new(CountingReader::new(source))
        .unwrap_or_else(|e| panic!("reading the header of {name}: {e}"))
}

fn memory_reader(bytes: Vec<u8>) -> Result<Reader<InMemory>, PmTilesError> {
    Reader::new(InMemory(bytes))
}

#[test]
#[cfg_attr(miri, ignore)]
fn the_vector_files_are_the_ones_the_oracle_produced_and_they_parse_to_the_rows_they_claim() {
    for name in [RASTER, DUPES, LEAVES, DISTINCT] {
        assert!(!fixture_bytes(name).is_empty(), "{name} is empty");
    }
    for name in [
        "tiles.json",
        "header.json",
        "directory.json",
        "directory-leaves.json",
        "tileid.json",
    ] {
        assert!(vectors(name).is_object(), "vectors/{name} is not an object");
    }

    let tileid = vectors("tileid.json");
    assert_eq!(
        rows(&tileid, "convention_discriminators").len(),
        oracle::declared_count(&tileid, "convention_discriminators"),
        "the discriminator rows parsed do not match the file's own count"
    );
    assert_eq!(
        oracle::declared_count(&tileid, "convention_discriminators"),
        12,
        "the twelve rows that tell the Hilbert conventions apart"
    );

    let tiles = vectors("tiles.json");
    let expected: &[(&str, usize, usize, usize)] =
        &[(RASTER, 11, 2, 3), (DUPES, 8, 1, 1), (LEAVES, 6, 1, 1)];
    for (archive, hits, absent, out_of_range) in expected {
        let a = &tiles["archives"][archive];
        assert_eq!(rows(a, "hits").len(), *hits, "{archive} hits");
        assert_eq!(rows(a, "absent").len(), *absent, "{archive} absent");
        assert_eq!(
            rows(a, "out_of_range").len(),
            *out_of_range,
            "{archive} out_of_range"
        );
    }

    let directory = vectors("directory.json");
    assert_eq!(
        rows(&directory["archives"][RASTER]["root_directory"], "entries").len(),
        21
    );
    assert_eq!(
        rows(&directory["archives"][DUPES]["root_directory"], "entries").len(),
        67
    );

    let leaves = vectors("directory-leaves.json");
    assert_eq!(rows(&leaves["root_directory"], "entries").len(), 6);
    let leaf_entries: usize = rows(&leaves, "leaf_directories")
        .iter()
        .map(|leaf| rows(&leaf["entries_columnar"], "tile_id").len())
        .sum();
    assert_eq!(
        leaf_entries, 21844,
        "the 21844 entries behind the six leaves"
    );

    let header = vectors("header.json");
    let described: Vec<&String> = header["archives"]
        .as_object()
        .expect("archives is an object")
        .keys()
        .collect();
    for name in [RASTER, DUPES, LEAVES, DISTINCT] {
        assert!(
            described.iter().any(|d| d.as_str() == name),
            "{name} is committed and header.json does not describe it; it \
             describes {described:?}"
        );
    }
    assert_eq!(
        described.len(),
        4,
        "header.json describes {described:?} and four archives are committed"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn the_header_decodes_to_what_go_pmtiles_reports_for_every_golden() {
    let vectors_json = vectors("header.json");
    for name in [RASTER, DUPES, LEAVES, DISTINCT] {
        let want = &vectors_json["archives"][name]["decoded_by_pmtiles_DeserializeHeader"];
        let reader = counted(name);
        let got: &Header = reader.header();

        assert_eq!(got.root_offset, u64_at(want, "root_offset"), "{name}");
        assert_eq!(got.root_length, u64_at(want, "root_length"), "{name}");
        assert_eq!(
            got.metadata_offset,
            u64_at(want, "metadata_offset"),
            "{name}"
        );
        assert_eq!(
            got.metadata_length,
            u64_at(want, "metadata_length"),
            "{name}"
        );
        assert_eq!(
            got.leaf_directories_offset,
            u64_at(want, "leaf_directory_offset"),
            "{name}"
        );
        assert_eq!(
            got.leaf_directories_length,
            u64_at(want, "leaf_directory_length"),
            "{name}"
        );
        assert_eq!(
            got.tile_data_offset,
            u64_at(want, "tile_data_offset"),
            "{name}"
        );
        assert_eq!(
            got.tile_data_length,
            u64_at(want, "tile_data_length"),
            "{name}"
        );
        assert_eq!(
            got.addressed_tiles_count,
            u64_at(want, "addressed_tiles_count"),
            "{name}"
        );
        assert_eq!(
            got.tile_entries_count,
            u64_at(want, "tile_entries_count"),
            "{name}"
        );
        assert_eq!(
            got.tile_contents_count,
            u64_at(want, "tile_contents_count"),
            "{name}"
        );
        assert_eq!(
            got.clustered,
            want["clustered"].as_bool().expect("clustered is a bool"),
            "{name}"
        );
        assert_eq!(
            got.internal_compression.to_byte() as u64,
            u64_at(want, "internal_compression"),
            "{name}"
        );
        assert_eq!(
            got.tile_compression.to_byte() as u64,
            u64_at(want, "tile_compression"),
            "{name}"
        );

        assert_eq!(u64::from(reader.min_zoom()), u64_at(want, "min_zoom"));
        assert_eq!(u64::from(reader.max_zoom()), u64_at(want, "max_zoom"));
        assert_eq!(
            u64::from(reader.tile_format().to_byte()),
            u64_at(want, "tile_type")
        );
        assert_eq!(reader.tile_format(), TileType::Png, "{name}");

        let (min_lon, min_lat, max_lon, max_lat) = reader.bounds();
        let e7 = |degrees: f64| (degrees * 1e7).round() as i64;
        assert_eq!(e7(min_lon), want["min_lon_e7"].as_i64().expect("i64"));
        assert_eq!(e7(min_lat), want["min_lat_e7"].as_i64().expect("i64"));
        assert_eq!(e7(max_lon), want["max_lon_e7"].as_i64().expect("i64"));
        assert_eq!(e7(max_lat), want["max_lat_e7"].as_i64().expect("i64"));
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn opening_an_archive_reads_the_header_and_the_root_and_stops() {
    let reader = counted(RASTER);
    let header = *reader.header();
    let reads = reader.source().reads();

    assert_eq!(
        reads.len(),
        2,
        "header then root, and nothing else: {reads:?}"
    );
    assert_eq!(reads[0], (0, 127), "the 127-byte header");
    assert_eq!(
        reads[1],
        (header.root_offset, header.root_length as usize),
        "the root directory, exactly as the header sizes it"
    );

    assert!(
        reader
            .source()
            .reads_within(header.metadata_offset, header.metadata_length)
            .is_empty(),
        "opening an archive must not read its metadata"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn every_tile_go_pmtiles_serves_comes_back_byte_for_byte() {
    let tiles = vectors("tiles.json");
    let mut checked = 0usize;
    for name in [RASTER, DUPES, LEAVES] {
        let reader = counted(name);
        for hit in rows(&tiles["archives"][name], "hits") {
            let z = u64_at(hit, "z") as u8;
            let x = u64_at(hit, "x") as u32;
            let y = u64_at(hit, "y") as u32;
            let want_len = u64_at(hit, "length") as usize;
            let want_sha = str_at(hit, "sha256");

            let got = reader
                .get_tile(z, x, y)
                .unwrap_or_else(|e| panic!("{name} {z}/{x}/{y}: {e}"))
                .unwrap_or_else(|| panic!("{name} {z}/{x}/{y} came back absent"));

            assert_eq!(got.len(), want_len, "{name} {z}/{x}/{y} length");
            assert_eq!(sha256_hex(&got), want_sha, "{name} {z}/{x}/{y} payload");
            assert!(reader.tile_exists(z, x, y).expect("existence is decidable"));
            checked += 1;
        }
    }
    assert_eq!(checked, 25, "11 + 8 + 6 rows across the three goldens");
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_coordinate_the_archive_does_not_hold_is_absent_rather_than_the_previous_tile() {
    let tiles = vectors("tiles.json");
    let mut checked = 0usize;
    for name in [RASTER, DUPES, LEAVES] {
        let reader = counted(name);
        for absent in rows(&tiles["archives"][name], "absent") {
            let z = u64_at(absent, "z") as u8;
            let x = u64_at(absent, "x") as u32;
            let y = u64_at(absent, "y") as u32;
            assert_eq!(
                reader.get_tile(z, x, y).expect("a miss is not an error"),
                None,
                "{name} {z}/{x}/{y}"
            );
            assert!(!reader.tile_exists(z, x, y).expect("existence is decidable"));
            checked += 1;
        }
    }
    assert_eq!(checked, 4, "the oracle's own absent probes");

    let reader = counted(RASTER);
    for (z, x, y) in [(3, 0, 0), (3, 7, 7), (3, 4, 2), (4, 0, 0), (5, 31, 31)] {
        assert_eq!(
            reader.get_tile(z, x, y).expect("a miss is not an error"),
            None,
            "{z}/{x}/{y} is past the last entry of the archive"
        );
    }

    assert!(reader.get_tile(2, 3, 3).expect("a hit").is_some());
    assert!(reader.get_tile(0, 0, 0).expect("a hit").is_some());
}

#[test]
fn a_hole_between_two_runs_is_absent_and_not_the_run_before_it() {
    let a = b"AAAA".to_vec();
    let b = b"BBBB".to_vec();
    let mut tile_data = a.clone();
    tile_data.extend_from_slice(&b);

    let root = vec![
        Entry {
            tile_id: 5,
            offset: 0,
            length: 4,
            run_length: 1,
        },
        Entry {
            tile_id: 9,
            offset: 4,
            length: 4,
            run_length: 1,
        },
    ];
    let archive = build_archive(&root, &[], b"{}", &tile_data, |_| {});
    let reader = memory_reader(archive).expect("the archive opens");

    let at = |id: u64| {
        let (z, x, y) = tileid_to_zxy(id).expect("an addressable id");
        reader.get_tile(z, x, y).expect("a lookup is not an error")
    };

    assert_eq!(at(5).as_deref(), Some(&a[..]), "tile 5 is present");
    assert_eq!(at(9).as_deref(), Some(&b[..]), "tile 9 is present");
    for id in [6, 7, 8] {
        assert_eq!(at(id), None, "tile {id} is a hole, not tile 5 again");
    }
    assert_eq!(at(4), None, "tile 4 is below the first entry");
    assert_eq!(at(0), None, "tile 0 is below the first entry");
}

#[test]
fn a_run_serves_its_whole_span_and_not_one_id_past_it() {
    let payload = b"RUNRUNRUN".to_vec();
    let root = vec![Entry {
        tile_id: 5,
        offset: 0,
        length: payload.len() as u32,
        run_length: 3,
    }];
    let archive = build_archive(&root, &[], b"{}", &payload, |_| {});
    let reader = memory_reader(archive).expect("the archive opens");

    for id in [5, 6, 7] {
        let (z, x, y) = tileid_to_zxy(id).expect("an addressable id");
        assert_eq!(
            reader.get_tile(z, x, y).expect("a lookup").as_deref(),
            Some(&payload[..]),
            "tile {id} is inside the run"
        );
    }
    let (z, x, y) = tileid_to_zxy(8).expect("an addressable id");
    assert_eq!(
        reader.get_tile(z, x, y).expect("a lookup"),
        None,
        "tile 8 is one past the run and must be absent"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_coordinate_outside_its_own_zoom_grid_is_refused_where_go_pmtiles_masks_it() {
    let tiles = vectors("tiles.json");
    let mut checked = 0usize;
    for name in [RASTER, DUPES, LEAVES] {
        let reader = counted(name);
        for row in rows(&tiles["archives"][name], "out_of_range") {
            let z = u64_at(row, "z") as u8;
            let x = u64_at(row, "x") as u32;
            let y = u64_at(row, "y") as u32;
            assert_eq!(u64_at(row, "exit_code"), 0, "{name} {z}/{x}/{y}");
            assert!(u64_at(row, "length") > 0, "{name} {z}/{x}/{y}");

            let got = reader.get_tile(z, x, y);
            assert!(
                matches!(&got, Err(PmTilesError::CoordOutOfRange { .. })),
                "{name} {z}/{x}/{y} must be refused, got {got:?}"
            );
            assert!(reader.tile_exists(z, x, y).is_err());
            checked += 1;
        }
    }
    assert_eq!(checked, 5, "the oracle's five out-of-range probes");
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_zoom_the_id_space_cannot_address_is_refused_rather_than_saturated() {
    let reader = counted(RASTER);
    for z in [32u8, 33, 63, 127, 255] {
        let got = reader.get_tile(z, 0, 0);
        assert!(
            matches!(&got, Err(PmTilesError::ZoomOutOfRange { .. })),
            "zoom {z} must be refused, got {got:?}"
        );
    }
    assert_eq!(
        reader.get_tile(31, 0, 0).expect("zoom 31 is addressable"),
        None
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_single_tile_read_touches_the_header_the_root_and_one_payload_range() {
    let archive_len = fixture_bytes(RASTER).len();
    let reader = counted(RASTER);
    let header = *reader.header();

    assert_eq!(reader.source().reads().len(), 2);
    reader.source().clear();

    let tile = reader
        .get_tile(2, 3, 3)
        .expect("a lookup")
        .expect("z2 (3,3) is in the archive");

    let reads = reader.source().reads();
    assert_eq!(
        reads.len(),
        1,
        "a leafless archive needs exactly one read for the payload: {reads:?}"
    );
    let (offset, len) = reads[0];
    assert_eq!(
        len,
        tile.len(),
        "the read is sized by the entry, not padded"
    );
    assert!(
        offset >= header.tile_data_offset
            && offset + len as u64 <= header.tile_data_offset + header.tile_data_length,
        "the payload read lands inside the tile data section"
    );

    assert!(
        reader.source().bytes_read() < archive_len,
        "the reader must not have read the whole archive"
    );
    assert!(
        reader.source().bytes_read() <= 236,
        "header, root and one 74-byte payload: {} bytes",
        reader.source().bytes_read()
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn tile_exists_answers_without_reading_the_payload() {
    let reader = counted(RASTER);
    let header = *reader.header();
    reader.source().clear();

    assert!(reader.tile_exists(2, 3, 3).expect("existence is decidable"));
    assert!(
        reader
            .source()
            .reads_within(header.tile_data_offset, header.tile_data_length)
            .is_empty(),
        "tile_exists must not fetch the tile: {:?}",
        reader.source().reads()
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn both_shapes_of_deduplication_resolve_and_both_are_exercised() {
    let reader = counted(DUPES);
    let header = *reader.header();
    let entries = reader.root_entries().to_vec();

    assert_eq!(
        entries.len() as u64,
        header.tile_entries_count,
        "67 entries"
    );
    let addressed: u64 = entries.iter().map(|e| u64::from(e.run_length)).sum();
    assert_eq!(
        addressed, header.addressed_tiles_count,
        "run lengths sum to the header's addressed count"
    );
    assert_eq!(addressed, 85);

    let shared_offsets: Vec<u64> = {
        let mut offsets: Vec<u64> = entries.iter().map(|e| e.offset).collect();
        offsets.sort_unstable();
        let mut shared = Vec::new();
        for window in offsets.windows(2) {
            if window[0] == window[1] && !shared.contains(&window[0]) {
                shared.push(window[0]);
            }
        }
        shared
    };
    assert!(
        shared_offsets.contains(&148),
        "the fixture's four non-adjacent duplicates share offset 148, found {shared_offsets:?}"
    );
    assert!(
        shared_offsets.contains(&0),
        "the z0 tile and the whole of z2 are the same red PNG at offset 0, found {shared_offsets:?}"
    );

    let mut served_by_a_run = 0usize;
    let mut served_from_a_shared_offset = 0usize;
    let mut resolved = 0usize;

    for entry in &entries {
        for step in 0..u64::from(entry.run_length) {
            let id = entry.tile_id + step;
            let (z, x, y) = tileid_to_zxy(id).expect("an addressable id");

            reader.source().clear();
            let tile = reader
                .get_tile(z, x, y)
                .unwrap_or_else(|e| panic!("tile {id}: {e}"))
                .unwrap_or_else(|| panic!("tile {id} came back absent"));

            let reads = reader.source().reads();
            assert_eq!(reads.len(), 1, "one payload read for tile {id}: {reads:?}");
            assert_eq!(
                reads[0],
                (
                    header.tile_data_offset + entry.offset,
                    entry.length as usize
                ),
                "tile {id} read the range its entry names"
            );
            assert_eq!(tile.len(), entry.length as usize);

            if step > 0 {
                served_by_a_run += 1;
            }
            if shared_offsets.contains(&entry.offset) {
                served_from_a_shared_offset += 1;
            }
            resolved += 1;
        }
    }

    assert_eq!(resolved, 85, "every addressed tile resolved");
    assert!(
        served_by_a_run >= 1,
        "no lookup was served by a run length above 1, so that path never ran"
    );
    assert!(
        served_from_a_shared_offset >= 1,
        "no lookup landed on a shared offset, so that path never ran"
    );
    assert_eq!(served_by_a_run, 18, "85 addressed tiles across 67 entries");
    assert_eq!(
        served_from_a_shared_offset, 21,
        "4 at offset 148, 1 + 16 at offset 0"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn the_root_directory_is_the_entry_list_go_pmtiles_decoded() {
    let directory = vectors("directory.json");
    for name in [RASTER, DUPES] {
        let reader = counted(name);
        let want = rows(&directory["archives"][name]["root_directory"], "entries");
        let got = reader.root_entries();
        assert_eq!(got.len(), want.len(), "{name} entry count");
        for (index, (entry, row)) in got.iter().zip(want).enumerate() {
            assert_eq!(entry.tile_id, u64_at(row, "tile_id"), "{name}[{index}] id");
            assert_eq!(
                entry.offset,
                u64_at(row, "offset"),
                "{name}[{index}] offset"
            );
            assert_eq!(
                u64::from(entry.length),
                u64_at(row, "length"),
                "{name}[{index}] length"
            );
            assert_eq!(
                u64::from(entry.run_length),
                u64_at(row, "run_length"),
                "{name}[{index}] run length"
            );
        }
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn the_leaf_path_runs_and_every_entry_behind_it_resolves() {
    let leaves = vectors("directory-leaves.json");
    let reader = counted(LEAVES);
    let header = *reader.header();

    assert!(header.leaf_directories_length > 0, "the golden has leaves");
    assert_eq!(header.leaf_directories_offset, 334);
    assert_eq!(header.tile_data_offset, 725);

    let want_root = rows(&leaves["root_directory"], "entries");
    let got_root = reader.root_entries();
    assert_eq!(got_root.len(), 6);
    for (index, (entry, row)) in got_root.iter().zip(want_root).enumerate() {
        assert_eq!(entry.tile_id, u64_at(row, "tile_id"), "root[{index}]");
        assert_eq!(entry.offset, u64_at(row, "offset"), "root[{index}]");
        assert_eq!(
            u64::from(entry.length),
            u64_at(row, "length"),
            "root[{index}]"
        );
        assert_eq!(entry.run_length, 0, "root[{index}] is a leaf pointer");
        assert!(entry.is_leaf(), "root[{index}] is a leaf pointer");
    }

    reader.source().clear();
    for row in want_root {
        let id = u64_at(row, "tile_id");
        let (z, x, y) = tileid_to_zxy(id).expect("an addressable id");
        let tile = reader
            .get_tile(z, x, y)
            .unwrap_or_else(|e| panic!("tile {id}: {e}"))
            .unwrap_or_else(|| panic!("tile {id} came back absent"));
        assert_eq!(tile.len(), 72);
    }
    for (z, x, y) in [(5u8, 10u32, 11u32), (7, 63, 64)] {
        assert!(
            reader.get_tile(z, x, y).expect("a lookup").is_some(),
            "{z}/{x}/{y} is one of the oracle's offset-72 rows"
        );
    }

    let leaf_reads = reader.source().reads_within(
        header.leaf_directories_offset,
        header.leaf_directories_length,
    );
    assert!(
        !leaf_reads.is_empty(),
        "no read landed inside the leaf section, so the leaf path never ran"
    );

    let want_leaf_ranges: Vec<(u64, usize)> = rows(&leaves, "leaf_directories")
        .iter()
        .map(|leaf| {
            (
                u64_at(leaf, "absolute_offset"),
                u64_at(leaf, "compressed_length") as usize,
            )
        })
        .collect();
    assert_eq!(
        want_leaf_ranges,
        vec![
            (334, 71),
            (405, 65),
            (470, 66),
            (536, 66),
            (602, 65),
            (667, 58)
        ],
        "the oracle's six leaf ranges"
    );
    let mut got_leaf_ranges = leaf_reads.clone();
    got_leaf_ranges.sort_unstable();
    got_leaf_ranges.dedup();
    assert_eq!(
        got_leaf_ranges, want_leaf_ranges,
        "the reader fetched exactly the six leaves the oracle recorded"
    );

    let mut payload_reads = reader
        .source()
        .reads_within(header.tile_data_offset, header.tile_data_length);
    payload_reads.sort_unstable();
    payload_reads.dedup();
    assert_eq!(
        payload_reads,
        vec![(725, 72), (797, 72)],
        "entry offsets 0 and 72 are relative to tile_data_offset, so they land at 725 and 797"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn all_twenty_one_thousand_entries_behind_the_leaves_come_back_correct() {
    let leaves = vectors("directory-leaves.json");
    let reader = counted(LEAVES);
    let header = *reader.header();

    let mut expected: Vec<Option<(u64, u64)>> = vec![None; 21_845];
    let mut entry_count = 0usize;
    for leaf in rows(&leaves, "leaf_directories") {
        let columns = &leaf["entries_columnar"];
        let ids = rows(columns, "tile_id");
        let offsets = rows(columns, "offset");
        let lengths = rows(columns, "length");
        let runs = rows(columns, "run_length");
        assert_eq!(ids.len(), offsets.len());
        assert_eq!(ids.len(), lengths.len());
        assert_eq!(ids.len(), runs.len());
        for index in 0..ids.len() {
            let id = ids[index].as_u64().expect("a tile id");
            let offset = offsets[index].as_u64().expect("an offset");
            let length = lengths[index].as_u64().expect("a length");
            let run = runs[index].as_u64().expect("a run length");
            assert!(run > 0, "a leaf of this golden holds no nested pointers");
            for step in 0..run {
                let slot = usize::try_from(id + step).expect("an id inside the archive");
                assert!(expected[slot].is_none(), "id {slot} is covered twice");
                expected[slot] = Some((offset, length));
            }
            entry_count += 1;
        }
    }
    assert_eq!(entry_count, 21_844, "the oracle's entry count");
    assert!(
        expected.iter().all(Option::is_some),
        "the archive addresses every id from 0 to 21844"
    );

    let archive = fixture_bytes(LEAVES);
    let payload_at = |offset: u64, length: u64| -> Vec<u8> {
        let start = (header.tile_data_offset + offset) as usize;
        archive[start..start + length as usize].to_vec()
    };

    let mut leaf_reads = 0usize;
    for (id, want) in expected.iter().enumerate() {
        let (offset, length) = want.expect("every id is addressed");
        let (z, x, y) = tileid_to_zxy(id as u64).expect("an addressable id");

        reader.source().clear();
        let tile = reader
            .get_tile(z, x, y)
            .unwrap_or_else(|e| panic!("tile {id} ({z}/{x}/{y}): {e}"))
            .unwrap_or_else(|| panic!("tile {id} ({z}/{x}/{y}) came back absent"));
        assert_eq!(tile, payload_at(offset, length), "tile {id} payload");

        let reads = reader.source().reads();
        let payload_reads: Vec<(u64, usize)> = reads
            .iter()
            .copied()
            .filter(|(at, _)| *at >= header.tile_data_offset)
            .collect();
        assert_eq!(
            payload_reads,
            vec![(header.tile_data_offset + offset, length as usize)],
            "tile {id} read exactly the range its entry names, relative to tile_data_offset"
        );
        leaf_reads += reader
            .source()
            .reads_within(
                header.leaf_directories_offset,
                header.leaf_directories_length,
            )
            .len();
    }

    assert!(
        leaf_reads >= 6,
        "the sweep crossed six leaves and fetched {leaf_reads} of them"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_leaf_read_once_serves_the_next_tile_without_a_second_fetch() {
    let reader = counted(LEAVES);
    let header = *reader.header();

    reader.source().clear();
    assert!(reader.get_tile(0, 0, 0).expect("a lookup").is_some());
    let first = reader
        .source()
        .reads_within(
            header.leaf_directories_offset,
            header.leaf_directories_length,
        )
        .len();
    assert_eq!(first, 1, "the first tile fetched its leaf");

    reader.source().clear();
    assert_eq!(zxy_to_tileid(1, 0, 0).expect("an addressable id"), 1);
    assert!(reader.get_tile(1, 0, 0).expect("a lookup").is_some());
    let second = reader
        .source()
        .reads_within(
            header.leaf_directories_offset,
            header.leaf_directories_length,
        )
        .len();
    assert_eq!(second, 0, "the second tile reused the cached leaf");
}

#[test]
#[cfg_attr(miri, ignore)]
fn the_metadata_of_a_foreign_archive_parses_and_keeps_its_keys() {
    let directory = vectors("directory.json");
    let leaves = vectors("directory-leaves.json");

    let expectations: Vec<(&str, String)> = vec![
        (
            RASTER,
            str_at(&directory["archives"][RASTER]["metadata"], "decompressed"),
        ),
        (
            DUPES,
            str_at(&directory["archives"][DUPES]["metadata"], "decompressed"),
        ),
        (LEAVES, str_at(&leaves["metadata"], "decompressed")),
    ];

    for (name, raw) in expectations {
        let want: Value = serde_json::from_str(&raw).expect("the oracle's metadata is JSON");
        let want_keys: Vec<&String> = want.as_object().expect("an object").keys().collect();
        assert!(!want_keys.is_empty(), "{name} metadata has keys to lose");

        let reader = counted(name);
        let meta: &Metadata = reader.metadata().unwrap_or_else(|e| panic!("{name}: {e}"));

        let got: Value =
            serde_json::from_slice(&meta.to_json().expect("serialising")).expect("valid JSON");
        for key in want_keys {
            assert_eq!(
                got.get(key),
                want.get(key),
                "{name} metadata lost or changed {key}"
            );
        }
        assert!(
            meta.vnd_libviprs.is_none(),
            "{name} was not written by libviprs"
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn metadata_is_read_lazily_and_only_once() {
    let reader = counted(RASTER);
    let header = *reader.header();
    reader.source().clear();

    let first = reader.metadata().expect("metadata parses").clone();
    let reads = reader.source().reads();
    assert_eq!(
        reads,
        vec![(header.metadata_offset, header.metadata_length as usize)],
        "one read, sized by the header"
    );

    reader.source().clear();
    let second = reader.metadata().expect("metadata parses");
    assert_eq!(&first, second, "the same object comes back");
    assert!(
        reader.source().reads().is_empty(),
        "the second call must not go back to the archive"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn the_libviprs_namespace_round_trips_through_an_archive() {
    let mut metadata =
        Metadata::from_json(br#"{"name":"drawing"}"#).expect("the seed metadata parses");
    metadata.vnd_libviprs = Some(LibviprsMetadata::default());
    let json = metadata.to_json().expect("serialising metadata");
    assert!(
        String::from_utf8_lossy(&json).contains("\"vnd.libviprs\""),
        "the namespace is stored under its dotted name: {}",
        String::from_utf8_lossy(&json)
    );

    let root = vec![Entry {
        tile_id: 0,
        offset: 0,
        length: 4,
        run_length: 1,
    }];
    let archive = build_archive(&root, &[], &json, b"TILE", |_| {});
    let reader = memory_reader(archive).expect("the archive opens");

    let got = reader.metadata().expect("metadata parses");
    assert_eq!(got.name.as_deref(), Some("drawing"));
    let namespace = got
        .vnd_libviprs
        .as_ref()
        .expect("the vnd.libviprs key survived");
    assert_eq!(namespace.coordinate_convention, "zxy");
    assert_eq!(namespace.libviprs_meta_version, 1);
}

fn build_archive(
    root: &[Entry],
    leaves: &[Vec<Entry>],
    metadata_json: &[u8],
    tile_data: &[u8],
    tweak: impl FnOnce(&mut Header),
) -> Vec<u8> {
    let root_bytes = Compression::Gzip
        .compress(&serialize_entries(root).expect("the root serialises"))
        .expect("gzip");
    let metadata_bytes = Compression::Gzip.compress(metadata_json).expect("gzip");
    let leaf_blobs: Vec<Vec<u8>> = leaves
        .iter()
        .map(|leaf| {
            Compression::Gzip
                .compress(&serialize_entries(leaf).expect("a leaf serialises"))
                .expect("gzip")
        })
        .collect();

    let root_offset = 127u64;
    let metadata_offset = root_offset + root_bytes.len() as u64;
    let leaf_offset = metadata_offset + metadata_bytes.len() as u64;
    let leaf_length: u64 = leaf_blobs.iter().map(|b| b.len() as u64).sum();
    let tile_data_offset = leaf_offset + leaf_length;

    let mut header = Header {
        root_offset,
        root_length: root_bytes.len() as u64,
        metadata_offset,
        metadata_length: metadata_bytes.len() as u64,
        leaf_directories_offset: leaf_offset,
        leaf_directories_length: leaf_length,
        tile_data_offset,
        tile_data_length: tile_data.len() as u64,
        addressed_tiles_count: root.iter().map(|e| u64::from(e.run_length)).sum(),
        tile_entries_count: root.iter().filter(|e| e.run_length > 0).count() as u64,
        tile_contents_count: 0,
        clustered: true,
        tile_type: TileType::Png,
        min_zoom: 0,
        max_zoom: 7,
        ..Header::default()
    };
    tweak(&mut header);

    let mut out = Vec::new();
    out.extend_from_slice(&header.encode());
    out.extend_from_slice(&root_bytes);
    out.extend_from_slice(&metadata_bytes);
    for blob in &leaf_blobs {
        out.extend_from_slice(blob);
    }
    out.extend_from_slice(tile_data);
    out
}

fn leaf_offsets(leaves: &[Vec<Entry>]) -> Vec<(u64, u32)> {
    let mut at = 0u64;
    let mut out = Vec::new();
    for leaf in leaves {
        let blob = Compression::Gzip
            .compress(&serialize_entries(leaf).expect("a leaf serialises"))
            .expect("gzip");
        out.push((at, blob.len() as u32));
        at += blob.len() as u64;
    }
    out
}

#[test]
fn something_that_is_not_a_pmtiles_archive_is_refused_by_its_magic() {
    let mut bytes = vec![0u8; 400];
    bytes[..7].copy_from_slice(b"NOTPMTS");
    let got = memory_reader(bytes);
    assert!(
        matches!(&got, Err(PmTilesError::BadMagic { .. })),
        "got {:?}",
        got.err()
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_version_two_archive_is_refused_by_the_version_it_carries() {
    let mut bytes = fixture_bytes(RASTER);
    bytes[7] = 2;
    let got = memory_reader(bytes);
    assert!(
        matches!(&got, Err(PmTilesError::UnsupportedVersion { found: 2 })),
        "a v2 archive shares the magic and has a different layout, so it must be refused by name"
    );
}

#[test]
fn an_archive_shorter_than_a_header_is_refused_rather_than_read_short() {
    for len in [0usize, 1, 7, 126] {
        let got = memory_reader(vec![0u8; len]);
        assert!(
            matches!(&got, Err(PmTilesError::ShortHeader { .. })),
            "{len} bytes is not an archive, got {:?}",
            got.err()
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_truncated_archive_is_refused_rather_than_read_short() {
    let mut bytes = fixture_bytes(RASTER);
    bytes.truncate(900);
    let got = memory_reader(bytes);
    assert!(
        matches!(&got, Err(PmTilesError::SectionOutOfBounds { .. })),
        "got {:?}",
        got.err()
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_root_offset_past_the_end_is_refused_where_the_reference_nil_dereferences() {
    let mut bytes = fixture_bytes(RASTER);
    assert_eq!(bytes.len(), 1878);
    bytes[8..16].copy_from_slice(&999_999u64.to_le_bytes());
    let got = memory_reader(bytes);
    assert!(
        matches!(&got, Err(PmTilesError::SectionOutOfBounds { .. })),
        "got {:?}",
        got.err()
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_section_whose_offset_and_length_overflow_is_refused_without_wrapping() {
    let mut bytes = fixture_bytes(RASTER);
    bytes[8..16].copy_from_slice(&(u64::MAX - 8).to_le_bytes());
    bytes[16..24].copy_from_slice(&64u64.to_le_bytes());
    let got = memory_reader(bytes);
    assert!(
        matches!(&got, Err(PmTilesError::Overflow { .. })),
        "a root whose offset and length wrap must be refused, got {:?}",
        got.err()
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_root_length_past_the_end_is_refused() {
    let mut bytes = fixture_bytes(RASTER);
    bytes[16..24].copy_from_slice(&(1u64 << 40).to_le_bytes());
    let got = memory_reader(bytes);
    assert!(
        matches!(&got, Err(PmTilesError::SectionOutOfBounds { .. })),
        "got {:?}",
        got.err()
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_root_that_is_not_gzip_is_a_typed_error_and_not_a_panic() {
    let mut bytes = fixture_bytes(RASTER);
    let root_offset = u64::from_le_bytes(bytes[8..16].try_into().expect("8 bytes")) as usize;
    let root_length = u64::from_le_bytes(bytes[16..24].try_into().expect("8 bytes")) as usize;
    for byte in &mut bytes[root_offset..root_offset + root_length] {
        *byte = 0x41;
    }
    let got = memory_reader(bytes);
    assert!(
        matches!(&got, Err(PmTilesError::Io(_))),
        "a root that will not inflate is the gzip error, surfaced, got {:?}",
        got.err()
    );
}

#[test]
fn a_root_reaching_past_the_sixteen_kilobyte_budget_is_refused() {
    let entries = [Entry {
        tile_id: 0,
        offset: 0,
        length: 4,
        run_length: 1,
    }];
    let root = Compression::Gzip
        .compress(&serialize_entries(&entries).expect("the root serialises"))
        .expect("gzip");

    let root_offset = MAX_ROOT_SPAN - 4;
    let tail = root_offset + root.len() as u64;
    let header = Header {
        root_offset,
        root_length: root.len() as u64,
        metadata_offset: tail,
        metadata_length: 0,
        leaf_directories_offset: tail,
        leaf_directories_length: 0,
        tile_data_offset: tail,
        tile_data_length: 4,
        ..Header::default()
    };

    let mut archive = vec![0u8; (tail + 4) as usize];
    archive[..127].copy_from_slice(&header.encode());
    archive[root_offset as usize..tail as usize].copy_from_slice(&root);
    assert!(
        archive.len() as u64 > MAX_ROOT_SPAN,
        "the archive is long enough that only the budget is violated"
    );

    let got = memory_reader(archive);
    assert!(
        matches!(&got, Err(PmTilesError::RootDirectoryTooLarge { .. })),
        "got {:?}",
        got.err()
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_metadata_bomb_is_refused_at_the_ceiling_rather_than_inflated() {
    let bomb_source = vec![b'{'; MAX_METADATA_BYTES + 4096];
    let root = vec![Entry {
        tile_id: 0,
        offset: 0,
        length: 4,
        run_length: 1,
    }];
    let archive = build_archive(&root, &[], &bomb_source, b"TILE", |_| {});
    assert!(
        archive.len() < 64 * 1024,
        "the bomb compresses to {} bytes, which is the whole point",
        archive.len()
    );

    let reader = memory_reader(archive).expect("the archive opens, the metadata is lazy");
    let got = reader.metadata();
    assert!(
        matches!(&got, Err(PmTilesError::DecompressionLimit { .. })),
        "got {:?}",
        got.err()
    );
}

#[test]
fn a_directory_bomb_is_refused_at_the_ceiling_rather_than_inflated() {
    let bomb = Compression::Gzip
        .compress(&vec![0u8; MAX_DIRECTORY_BYTES + 4096])
        .expect("gzip");
    let tail = 127 + bomb.len() as u64;
    assert!(
        tail <= MAX_ROOT_SPAN,
        "the compressed bomb is {} bytes, which would trip the root budget first",
        bomb.len()
    );
    let header = Header {
        root_offset: 127,
        root_length: bomb.len() as u64,
        metadata_offset: tail,
        metadata_length: 0,
        leaf_directories_offset: tail,
        tile_data_offset: tail,
        ..Header::default()
    };

    let mut archive = Vec::new();
    archive.extend_from_slice(&header.encode());
    archive.extend_from_slice(&bomb);

    let got = memory_reader(archive);
    assert!(
        matches!(&got, Err(PmTilesError::DecompressionLimit { .. })),
        "got {:?}",
        got.err()
    );
}

#[test]
fn a_tile_entry_pointing_outside_the_tile_data_section_is_refused() {
    let root = vec![Entry {
        tile_id: 0,
        offset: 0,
        length: 4,
        run_length: 1,
    }];
    let archive = build_archive(&root, &[], b"{}", b"TILE", |header| {
        header.tile_data_length = 2;
    });
    let reader = memory_reader(archive).expect("the archive opens");
    let got = reader.get_tile(0, 0, 0);
    assert!(
        matches!(&got, Err(PmTilesError::EntryOutOfBounds { .. })),
        "got {got:?}"
    );
}

#[test]
fn a_leaf_pointer_pointing_outside_the_leaf_section_is_refused() {
    let leaf = vec![Entry {
        tile_id: 0,
        offset: 0,
        length: 4,
        run_length: 1,
    }];
    let leaves = vec![leaf];
    let placed = leaf_offsets(&leaves);
    let root = vec![Entry {
        tile_id: 0,
        offset: placed[0].0,
        length: placed[0].1,
        run_length: 0,
    }];
    let archive = build_archive(&root, &leaves, b"{}", b"TILE", |header| {
        header.leaf_directories_length = 2;
    });
    let reader = memory_reader(archive).expect("the archive opens");
    let got = reader.get_tile(0, 0, 0);
    assert!(
        matches!(&got, Err(PmTilesError::EntryOutOfBounds { .. })),
        "got {got:?}"
    );
}

#[test]
fn a_leaf_chain_deeper_than_the_cap_is_refused() {
    let gzipped = |leaf: &[Entry]| {
        Compression::Gzip
            .compress(&serialize_entries(leaf).expect("a leaf serialises"))
            .expect("gzip")
    };

    let mut leaf = vec![Entry {
        tile_id: 0,
        offset: 0,
        length: 1,
        run_length: 0,
    }];
    for _ in 0..8 {
        let len = gzipped(&leaf).len() as u32;
        if leaf[0].length == len {
            break;
        }
        leaf[0].length = len;
    }
    assert_eq!(
        leaf[0].length,
        gzipped(&leaf).len() as u32,
        "the self-referencing leaf has to describe its own size"
    );

    let leaves = vec![leaf.clone()];
    let root = vec![Entry {
        tile_id: 0,
        offset: 0,
        length: leaf[0].length,
        run_length: 0,
    }];
    let archive = build_archive(&root, &leaves, b"{}", b"TILE", |_| {});
    let reader = memory_reader(archive).expect("the archive opens");
    let got = reader.get_tile(0, 0, 0);
    assert!(
        matches!(&got, Err(PmTilesError::LeafDepthExceeded { .. })),
        "a cycle must stop at the depth cap of {MAX_LEAF_DEPTH}, got {got:?}"
    );
}

#[test]
fn a_directory_claiming_more_entries_than_its_bytes_can_hold_is_refused() {
    let mut body = Vec::new();
    libviprs::pmtiles::varint::encode_uvarint(1_000_000, &mut body);
    body.extend_from_slice(&[1u8; 20]);
    let compressed = Compression::Gzip.compress(&body).expect("gzip");

    let tail = 127 + compressed.len() as u64;
    let header = Header {
        root_offset: 127,
        root_length: compressed.len() as u64,
        metadata_offset: tail,
        leaf_directories_offset: tail,
        tile_data_offset: tail,
        ..Header::default()
    };

    let mut archive = Vec::new();
    archive.extend_from_slice(&header.encode());
    archive.extend_from_slice(&compressed);

    let got = memory_reader(archive);
    assert!(
        matches!(&got, Err(PmTilesError::DirectoryTooManyEntries { .. })),
        "got {:?}",
        got.err()
    );
}

#[test]
fn an_internal_compression_this_build_cannot_decode_is_refused_by_name() {
    let root = vec![Entry {
        tile_id: 0,
        offset: 0,
        length: 4,
        run_length: 1,
    }];
    for compression in [Compression::Unknown, Compression::Brotli, Compression::Zstd] {
        let archive = build_archive(&root, &[], b"{}", b"TILE", |header| {
            header.internal_compression = compression;
        });
        let got = memory_reader(archive);
        assert!(
            matches!(&got, Err(PmTilesError::UnsupportedCompression { .. })),
            "{compression:?}: got {:?}",
            got.err()
        );
    }
}

#[test]
fn a_tile_compression_this_build_cannot_decode_still_serves_the_stored_bytes() {
    let root = vec![Entry {
        tile_id: 0,
        offset: 0,
        length: 4,
        run_length: 1,
    }];
    let archive = build_archive(&root, &[], b"{}", b"TILE", |header| {
        header.tile_compression = Compression::Brotli;
    });
    let reader = memory_reader(archive).expect("the archive opens");
    assert_eq!(
        reader.get_tile(0, 0, 0).expect("a lookup").as_deref(),
        Some(&b"TILE"[..]),
        "the stored bytes come back untouched"
    );
    assert_eq!(reader.header().tile_compression, Compression::Brotli);
}

#[test]
#[cfg_attr(miri, ignore)]
fn one_reader_serves_several_threads_at_once() {
    let reader = counted(RASTER);
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                for _ in 0..8 {
                    assert!(reader.get_tile(2, 3, 3).expect("a lookup").is_some());
                }
            });
        }
    });
}

#[test]
fn the_reader_type_is_shareable() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Reader<InMemory>>();
    assert_send_sync::<Reader<FileRangeReader>>();
}

#[test]
#[cfg_attr(miri, ignore)]
fn an_archive_opens_by_path_through_the_convenience_constructor() {
    let _ = fixture_bytes(RASTER);
    let reader = Reader::open(fixture_path(RASTER)).expect("the golden opens by path");
    assert_eq!(reader.min_zoom(), 0);
    assert_eq!(reader.max_zoom(), 2);
    assert_eq!(reader.tile_format(), TileType::Png);
    assert!(reader.get_tile(0, 0, 0).expect("a lookup").is_some());
}

#[test]
fn a_tile_entry_in_a_leaf_resolves_against_tile_data_and_not_against_any_other_base() {
    let headers = vectors("header.json");
    let want = &headers["archives"][DISTINCT]["decoded_by_pmtiles_DeserializeHeader"];
    let leaf_offset = u64_at(want, "leaf_directory_offset");
    let leaf_length = u64_at(want, "leaf_directory_length");
    let data_offset = u64_at(want, "tile_data_offset");
    let root_offset = u64_at(want, "root_offset");
    let root_length = u64_at(want, "root_length");

    assert!(leaf_length > 0, "{DISTINCT} has no leaf directories");
    assert_ne!(
        leaf_offset, data_offset,
        "the two candidate bases are the same number in this fixture, so it \
         cannot tell them apart"
    );

    let archive = fixture_bytes(DISTINCT);
    let reader = Reader::open(fixture_path(DISTINCT)).expect("open the distinct golden");
    assert_eq!(reader.header().leaf_directories_offset, leaf_offset);
    assert_eq!(reader.header().tile_data_offset, data_offset);

    let section = |offset: u64, length: u64| -> Vec<u8> {
        let at = usize::try_from(offset).expect("a committed offset");
        let len = usize::try_from(length).expect("a committed length");
        Compression::Gzip
            .decompress(&archive[at..at + len], MAX_DIRECTORY_BYTES)
            .expect("a committed directory decompresses")
    };
    let at = |offset: u64, length: u32| -> Option<&[u8]> {
        let start = usize::try_from(offset).ok()?;
        let end = start.checked_add(length as usize)?;
        (end <= archive.len()).then(|| &archive[start..end])
    };

    let root = deserialize_entries(&section(root_offset, root_length)).expect("the root");
    let pointers: Vec<Entry> = root.iter().filter(|e| e.run_length == 0).copied().collect();
    assert!(
        pointers.len() >= 2,
        "{DISTINCT} has {} leaf pointers, so there is no second leaf for a \
         per-leaf base to be wrong about",
        pointers.len()
    );
    let starts: Vec<u64> = pointers.iter().map(|p| p.offset).collect();
    assert!(
        starts.iter().any(|s| *s != 0),
        "every leaf starts at 0, which makes a per-leaf rebase the identity and \
         this cell decorative. They start at {starts:?}"
    );

    let mut checked = 0usize;
    let mut discriminating = 0usize;
    for pointer in &pointers {
        let leaf = section(leaf_offset + pointer.offset, u64::from(pointer.length));
        let entries = deserialize_entries(&leaf).expect("a leaf directory");
        let first_offset = entries.first().map(|e| e.offset).unwrap_or(0);

        for entry in entries.iter().filter(|e| e.run_length > 0).take(16) {
            let (z, x, y) = tileid_to_zxy(entry.tile_id).expect("a committed id");
            let got = reader
                .get_tile(z, x, y)
                .unwrap_or_else(|e| panic!("({z}, {x}, {y}): {e}"))
                .unwrap_or_else(|| panic!("({z}, {x}, {y}) is absent"));
            let right = at(data_offset + entry.offset, entry.length)
                .expect("a committed entry is inside the archive");
            assert_eq!(
                sha256_hex(&got),
                sha256_hex(right),
                "({z}, {x}, {y}) did not come back from tile_data_offset + entry.offset"
            );
            checked += 1;

            for (label, base) in [
                ("leaf_directory_offset", leaf_offset),
                ("the leaf's own start", leaf_offset + pointer.offset),
                ("the leaf's first entry offset", data_offset + first_offset),
                ("root_offset", root_offset),
            ] {
                if base == data_offset {
                    continue;
                }
                let Some(wrong) = at(base + entry.offset, entry.length) else {
                    continue;
                };
                assert_ne!(
                    sha256_hex(wrong),
                    sha256_hex(right),
                    "({z}, {x}, {y}) reads the same whether the base is \
                     tile_data_offset or {label}, so this fixture cannot tell \
                     those two apart"
                );
                discriminating += 1;
            }
        }
    }

    assert!(
        checked >= 32,
        "only {checked} entries behind a leaf were resolved"
    );
    assert!(
        discriminating >= checked * 2,
        "only {discriminating} base comparisons over {checked} entries could \
         tell two bases apart"
    );
}

const COLLIDING_ZOOM: u8 = 3;

const SHORT_POINTER_ID: u64 = 30;
const LONG_POINTER_ID: u64 = 65;

fn coordinate_of(zoom: u8, tile_id: u64) -> (u32, u32) {
    let side = 1u32 << zoom;
    for y in 0..side {
        for x in 0..side {
            if zxy_to_tileid(zoom, x, y).is_ok_and(|id| id == tile_id) {
                return (x, y);
            }
        }
    }
    panic!("no coordinate at z={zoom} has tile id {tile_id}");
}

fn archive_with_two_pointers_at_one_leaf_offset() -> Vec<u8> {
    let tile_data: &[u8] = b"AAAABBBB";

    let leaf = vec![
        Entry {
            tile_id: SHORT_POINTER_ID,
            offset: 0,
            length: 4,
            run_length: 1,
        },
        Entry {
            tile_id: 40,
            offset: 4,
            length: 4,
            run_length: 50,
        },
    ];
    let filler = vec![Entry {
        tile_id: 100,
        offset: 0,
        length: 4,
        run_length: 1,
    }];

    let leaf_bytes = serialize_entries(&leaf).expect("the leaf serialises");
    let filler_bytes = serialize_entries(&filler).expect("the filler serialises");
    let short_length = u32::try_from(leaf_bytes.len()).expect("a leaf this small fits a u32");
    let long_length = u32::try_from(leaf_bytes.len() + filler_bytes.len())
        .expect("two leaves this small fit a u32");
    assert!(
        long_length > short_length,
        "the two pointers have to differ in length or there is nothing to collide"
    );

    let root = vec![
        Entry {
            tile_id: SHORT_POINTER_ID,
            offset: 0,
            length: short_length,
            run_length: 0,
        },
        Entry {
            tile_id: 60,
            offset: 0,
            length: long_length,
            run_length: 0,
        },
    ];
    let root_bytes = serialize_entries(&root).expect("the root serialises");
    let metadata_json: &[u8] = b"{}";

    let root_offset = 127u64;
    let metadata_offset = root_offset + root_bytes.len() as u64;
    let leaf_offset = metadata_offset + metadata_json.len() as u64;
    let leaf_length = long_length as u64;
    let tile_data_offset = leaf_offset + leaf_length;

    let header = Header {
        root_offset,
        root_length: root_bytes.len() as u64,
        metadata_offset,
        metadata_length: metadata_json.len() as u64,
        leaf_directories_offset: leaf_offset,
        leaf_directories_length: leaf_length,
        tile_data_offset,
        tile_data_length: tile_data.len() as u64,
        addressed_tiles_count: 51,
        tile_entries_count: 2,
        tile_contents_count: 2,
        clustered: true,
        internal_compression: Compression::None,
        tile_compression: Compression::None,
        tile_type: TileType::Png,
        min_zoom: COLLIDING_ZOOM,
        max_zoom: COLLIDING_ZOOM,
        ..Header::default()
    };

    let mut out = Vec::new();
    out.extend_from_slice(&header.encode());
    out.extend_from_slice(&root_bytes);
    out.extend_from_slice(metadata_json);
    out.extend_from_slice(&leaf_bytes);
    out.extend_from_slice(&filler_bytes);
    out.extend_from_slice(tile_data);
    out
}

#[test]
fn a_warm_leaf_cache_answers_a_lookup_the_way_a_cold_one_does() {
    let bytes = archive_with_two_pointers_at_one_leaf_offset();

    let control = memory_reader(bytes.clone()).expect("the archive opens");
    let pointers: Vec<(u64, u32)> = control
        .root_entries()
        .iter()
        .filter(|entry| entry.is_leaf())
        .map(|entry| (entry.offset, entry.length))
        .collect();
    assert_eq!(pointers.len(), 2, "the root should hold two leaf pointers");
    assert_eq!(
        pointers[0].0, pointers[1].0,
        "the two pointers should share an offset"
    );
    assert_ne!(
        pointers[0].1, pointers[1].1,
        "the two pointers should differ in length"
    );

    let (short_x, short_y) = coordinate_of(COLLIDING_ZOOM, SHORT_POINTER_ID);
    let (long_x, long_y) = coordinate_of(COLLIDING_ZOOM, LONG_POINTER_ID);

    let cold_reader = memory_reader(bytes.clone()).expect("the archive opens");
    let cold = cold_reader.get_tile(COLLIDING_ZOOM, long_x, long_y);

    let warm_reader = memory_reader(bytes).expect("the archive opens");
    let first = warm_reader
        .get_tile(COLLIDING_ZOOM, short_x, short_y)
        .expect("the short pointer resolves");
    assert_eq!(
        first.as_deref(),
        Some(&b"AAAA"[..]),
        "the short pointer should serve its own tile, or nothing here is warm"
    );
    let warm = warm_reader.get_tile(COLLIDING_ZOOM, long_x, long_y);

    assert_eq!(
        format!("{cold:?}"),
        format!("{warm:?}"),
        "the same coordinate on the same archive answered differently depending on \
         whether an earlier lookup had warmed the leaf cache"
    );
}
