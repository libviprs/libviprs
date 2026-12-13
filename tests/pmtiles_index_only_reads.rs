use std::io;
use std::sync::Mutex;

use libviprs::pmtiles::directory::serialize_entries;
use libviprs::pmtiles::reader::{MAX_CACHED_LEAF_ENTRIES, MAX_CACHED_LEAVES};
use libviprs::pmtiles::{
    Compression, Entry, Header, RangeReader, Reader, TileType, WriterOptions, zxy_to_tileid,
};

const TILE_DATA_LENGTH: u64 = 6 * 1024 * 1024 * 1024;

const ROOT_OFFSET: u64 = 127;
const METADATA_OFFSET: u64 = 8_192;
const LEAF_OFFSET: u64 = 12_288;
const TILE_DATA_OFFSET: u64 = 65_536;

const METADATA: &[u8] = br#"{"name":"synthetic","vector_layers":[]}"#;

const ZOOM: u8 = 10;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Request {
    offset: u64,
    len: usize,
}

struct Counting {
    segments: Vec<(u64, Vec<u8>)>,
    size: u64,
    requests: Mutex<Vec<Request>>,
}

impl Counting {
    fn fetched_bytes(&self) -> u64 {
        self.requests
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .map(|r| r.len as u64)
            .sum()
    }

    fn requests(&self) -> Vec<Request> {
        self.requests
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    fn forget(&self) {
        self.requests
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
    }
}

fn synthetic_byte(offset: u64) -> u8 {
    let mut z = offset.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    (z ^ (z >> 31)) as u8
}

impl RangeReader for Counting {
    fn read_range(&self, offset: u64, len: usize) -> io::Result<Vec<u8>> {
        self.requests
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(Request { offset, len });

        let end = offset.checked_add(len as u64).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "offset + len overflowed")
        })?;
        if end > self.size {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!("{offset}..{end} runs past the {} byte archive", self.size),
            ));
        }

        for (start, bytes) in &self.segments {
            let seg_end = start + bytes.len() as u64;
            if offset >= *start && end <= seg_end {
                let from = (offset - start) as usize;
                return Ok(bytes[from..from + len].to_vec());
            }
        }

        if offset >= TILE_DATA_OFFSET {
            if len > 1 << 20 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("a {len} byte read of the tile data section is not a tile"),
                ));
            }
            return Ok((offset..end).map(synthetic_byte).collect());
        }

        Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("{offset}..{end} is not inside any section"),
        ))
    }

    fn size(&self) -> io::Result<Option<u64>> {
        Ok(Some(self.size))
    }
}

#[derive(Debug, Clone, Copy)]
struct Placed {
    x: u32,
    y: u32,
    tile_id: u64,
    offset: u64,
    length: u32,
}

impl Placed {
    fn at(x: u32, y: u32, offset: u64, length: u32) -> Self {
        Self {
            x,
            y,
            tile_id: zxy_to_tileid(ZOOM, x, y).expect("inside the zoom's grid"),
            offset,
            length,
        }
    }

    fn absolute(&self) -> u64 {
        TILE_DATA_OFFSET + self.offset
    }

    fn expected(&self) -> Vec<u8> {
        (self.absolute()..self.absolute() + u64::from(self.length))
            .map(synthetic_byte)
            .collect()
    }
}

struct Fabricated {
    source: Counting,
    from_root: [Placed; 2],
    from_leaf: [Placed; 2],
    missing: (u32, u32),
}

fn fabricate() -> Fabricated {
    let four_gib = u64::from(u32::MAX) + 1;

    let mut placed = [
        Placed::at(1, 1, four_gib + 4_096, 512),
        Placed::at(2, 2, four_gib + 1_048_576, 700),
        Placed::at(300, 300, TILE_DATA_LENGTH - 100_000, 1_024),
        Placed::at(301, 301, TILE_DATA_LENGTH - 50_000, 256),
    ];

    placed.sort_by_key(|t| t.tile_id);
    let root_tiles = [placed[0], placed[1]];
    let leaf_tiles = [placed[2], placed[3]];
    assert!(
        root_tiles[1].tile_id < leaf_tiles[0].tile_id,
        "the four tile ids should be distinct and ordered"
    );

    let leaf_entries: Vec<Entry> = leaf_tiles
        .iter()
        .map(|t| Entry {
            tile_id: t.tile_id,
            offset: t.offset,
            length: t.length,
            run_length: 1,
        })
        .collect();
    let leaf_bytes = Compression::None
        .compress(&serialize_entries(&leaf_entries).expect("the leaf serialises"))
        .expect("no compression is the identity");

    let mut root_entries: Vec<Entry> = root_tiles
        .iter()
        .map(|t| Entry {
            tile_id: t.tile_id,
            offset: t.offset,
            length: t.length,
            run_length: 1,
        })
        .collect();
    root_entries.push(Entry {
        tile_id: leaf_tiles[0].tile_id,
        offset: 0,
        length: u32::try_from(leaf_bytes.len()).expect("a leaf this small fits a u32"),
        run_length: 0,
    });
    let root_bytes = Compression::None
        .compress(&serialize_entries(&root_entries).expect("the root serialises"))
        .expect("no compression is the identity");

    let header = Header {
        root_offset: ROOT_OFFSET,
        root_length: root_bytes.len() as u64,
        metadata_offset: METADATA_OFFSET,
        metadata_length: METADATA.len() as u64,
        leaf_directories_offset: LEAF_OFFSET,
        leaf_directories_length: leaf_bytes.len() as u64,
        tile_data_offset: TILE_DATA_OFFSET,
        tile_data_length: TILE_DATA_LENGTH,
        addressed_tiles_count: 4,
        tile_entries_count: 4,
        tile_contents_count: 4,
        clustered: true,
        internal_compression: Compression::None,
        tile_compression: Compression::None,
        tile_type: TileType::Png,
        min_zoom: ZOOM,
        max_zoom: ZOOM,
        ..Header::default()
    };

    let source = Counting {
        segments: vec![
            (0, header.encode().to_vec()),
            (ROOT_OFFSET, root_bytes),
            (METADATA_OFFSET, METADATA.to_vec()),
            (LEAF_OFFSET, leaf_bytes),
        ],
        size: TILE_DATA_OFFSET + TILE_DATA_LENGTH,
        requests: Mutex::new(Vec::new()),
    };

    let missing = (900u32, 900u32);
    let missing_id = zxy_to_tileid(ZOOM, missing.0, missing.1).expect("inside the zoom's grid");
    assert!(
        placed.iter().all(|t| t.tile_id != missing_id),
        "the coordinate chosen as a miss is one of the four the archive holds"
    );

    Fabricated {
        source,
        from_root: root_tiles,
        from_leaf: leaf_tiles,
        missing,
    }
}

#[test]
fn opening_an_archive_reads_the_header_and_the_root_and_nothing_else() {
    let fabricated = fabricate();
    let archive_size = fabricated.source.size;
    let reader = Reader::new(fabricated.source).expect("the fabricated archive opens");

    let fetched = reader.source().fetched_bytes();
    assert!(
        fetched < 16_384,
        "opening fetched {fetched} bytes, which is past the spec's 16 KiB header-plus-root budget"
    );
    assert!(
        fetched > 0,
        "opening fetched no bytes at all, so there is no ratio to report"
    );
    assert!(
        archive_size / fetched > 100_000,
        "opening a {archive_size} byte archive fetched {fetched} bytes, a ratio of {}",
        archive_size / fetched
    );
    assert_eq!(reader.archive_size(), Some(archive_size));
    assert_eq!(reader.root_entries().len(), 3);
}

#[test]
fn a_root_addressed_tile_costs_one_read_of_its_own_length() {
    let fabricated = fabricate();
    let expected: Vec<(Vec<u8>, u64, usize)> = fabricated
        .from_root
        .iter()
        .map(|t| (t.expected(), t.absolute(), t.length as usize))
        .collect();
    let reader = Reader::new(fabricated.source).expect("the fabricated archive opens");

    for (tile, (bytes, absolute, length)) in fabricated.from_root.iter().zip(expected) {
        reader.source().forget();
        let got = reader
            .get_tile(ZOOM, tile.x, tile.y)
            .expect("the lookup succeeds")
            .expect("the archive holds this tile");

        assert_eq!(got, bytes, "the tile came back from the wrong offset");
        assert_eq!(
            reader.source().requests(),
            vec![Request {
                offset: absolute,
                len: length
            }],
            "a root-addressed tile should be exactly one read"
        );
    }
}

#[test]
fn a_leaf_addressed_tile_costs_the_leaf_once_and_then_only_the_tile() {
    let fabricated = fabricate();
    let first = fabricated.from_leaf[0];
    let second = fabricated.from_leaf[1];
    let reader = Reader::new(fabricated.source).expect("the fabricated archive opens");

    reader.source().forget();
    let got = reader
        .get_tile(ZOOM, first.x, first.y)
        .expect("the lookup succeeds")
        .expect("the archive holds this tile");
    assert_eq!(got, first.expected());
    let cold = reader.source().requests();
    assert_eq!(
        cold.len(),
        2,
        "a cold leaf lookup should be the leaf and the tile, got {cold:?}"
    );
    assert_eq!(cold[0].offset, LEAF_OFFSET, "the leaf comes first");
    assert_eq!(cold[1].offset, first.absolute());

    reader.source().forget();
    let got = reader
        .get_tile(ZOOM, second.x, second.y)
        .expect("the lookup succeeds")
        .expect("the archive holds this tile");
    assert_eq!(got, second.expected());
    assert_eq!(
        reader.source().requests(),
        vec![Request {
            offset: second.absolute(),
            len: second.length as usize
        }],
        "the second lookup into a cached leaf should be the tile alone"
    );
}

#[test]
fn the_reads_really_land_past_the_four_gibibyte_line() {
    let fabricated = fabricate();
    let tile = fabricated.from_root[0];
    let reader = Reader::new(fabricated.source).expect("the fabricated archive opens");
    reader.source().forget();
    reader
        .get_tile(ZOOM, tile.x, tile.y)
        .expect("the lookup succeeds")
        .expect("the archive holds this tile");

    let requests = reader.source().requests();
    assert!(
        requests.iter().any(|r| r.offset > u64::from(u32::MAX)),
        "no request landed past 4 GiB, so this fabrication proves nothing: {requests:?}"
    );
    for tile in fabricated.from_leaf {
        assert!(
            tile.absolute() > u64::from(u32::MAX),
            "the leaf tiles should also be past 4 GiB"
        );
    }
}

#[test]
fn a_whole_workload_never_fetches_the_metadata() {
    let fabricated = fabricate();
    let archive_size = fabricated.source.size;
    let tiles: Vec<Placed> = fabricated
        .from_root
        .iter()
        .chain(fabricated.from_leaf.iter())
        .copied()
        .collect();
    let missing = fabricated.missing;
    let reader = Reader::new(fabricated.source).expect("the fabricated archive opens");

    for _ in 0..8 {
        for tile in &tiles {
            let got = reader
                .get_tile(ZOOM, tile.x, tile.y)
                .expect("the lookup succeeds")
                .expect("the archive holds this tile");
            assert_eq!(
                got,
                tile.expected(),
                "({}, {}) came back from the wrong offset",
                tile.x,
                tile.y
            );
        }
    }
    assert!(
        reader
            .get_tile(ZOOM, missing.0, missing.1)
            .expect("a miss is not an error")
            .is_none(),
        "the archive should not hold the coordinate chosen as a miss"
    );

    let requests = reader.source().requests();
    assert!(
        !requests.iter().any(|r| r.offset == METADATA_OFFSET),
        "the metadata was fetched by a workload that never asked for it: {requests:?}"
    );

    let fetched = reader.source().fetched_bytes();
    assert!(
        fetched < 64 * 1024,
        "33 lookups over a {archive_size} byte archive fetched {fetched} bytes"
    );
    assert!(
        fetched > 0,
        "33 lookups fetched no bytes at all, which is not a workload"
    );
    assert!(
        archive_size / fetched > 100_000,
        "the whole workload read 1 byte for every {} in the archive, which is not index-only",
        archive_size / fetched
    );
}

const LEAVES: usize = 8;

const TILES_PER_LEAF: usize = 4;

const OVER_CACHE_LEAVES: usize = 96;

fn fabricate_leafy(leaves: usize) -> (Counting, Vec<Vec<Placed>>) {
    let four_gib = u64::from(u32::MAX) + 1;
    let mut placed: Vec<Placed> = (0..(leaves * TILES_PER_LEAF) as u32)
        .map(|i| {
            Placed::at(
                i,
                (i * 3) % 1024,
                four_gib + u64::from(i) * 4_096,
                64 + i % 7,
            )
        })
        .collect();
    placed.sort_by_key(|t| t.tile_id);

    let groups: Vec<Vec<Placed>> = placed
        .chunks(TILES_PER_LEAF)
        .map(<[Placed]>::to_vec)
        .collect();
    assert_eq!(groups.len(), leaves);

    let mut leaf_section: Vec<u8> = Vec::new();
    let mut pointers: Vec<Entry> = Vec::new();
    for group in &groups {
        let entries: Vec<Entry> = group
            .iter()
            .map(|t| Entry {
                tile_id: t.tile_id,
                offset: t.offset,
                length: t.length,
                run_length: 1,
            })
            .collect();
        let body = Compression::None
            .compress(&serialize_entries(&entries).expect("a leaf serialises"))
            .expect("no compression is the identity");
        pointers.push(Entry {
            tile_id: group[0].tile_id,
            offset: leaf_section.len() as u64,
            length: u32::try_from(body.len()).expect("a leaf this small fits a u32"),
            run_length: 0,
        });
        leaf_section.extend_from_slice(&body);
    }

    let root_bytes = Compression::None
        .compress(&serialize_entries(&pointers).expect("the root serialises"))
        .expect("no compression is the identity");

    let header = Header {
        root_offset: ROOT_OFFSET,
        root_length: root_bytes.len() as u64,
        metadata_offset: METADATA_OFFSET,
        metadata_length: METADATA.len() as u64,
        leaf_directories_offset: LEAF_OFFSET,
        leaf_directories_length: leaf_section.len() as u64,
        tile_data_offset: TILE_DATA_OFFSET,
        tile_data_length: TILE_DATA_LENGTH,
        addressed_tiles_count: (leaves * TILES_PER_LEAF) as u64,
        tile_entries_count: (leaves * TILES_PER_LEAF) as u64,
        tile_contents_count: (leaves * TILES_PER_LEAF) as u64,
        clustered: true,
        internal_compression: Compression::None,
        tile_compression: Compression::None,
        tile_type: TileType::Png,
        min_zoom: ZOOM,
        max_zoom: ZOOM,
        ..Header::default()
    };

    let source = Counting {
        segments: vec![
            (0, header.encode().to_vec()),
            (ROOT_OFFSET, root_bytes),
            (METADATA_OFFSET, METADATA.to_vec()),
            (LEAF_OFFSET, leaf_section),
        ],
        size: TILE_DATA_OFFSET + TILE_DATA_LENGTH,
        requests: Mutex::new(Vec::new()),
    };
    (source, groups)
}

#[test]
fn every_leaf_of_a_multi_leaf_archive_stays_cached() {
    let (source, groups) = fabricate_leafy(LEAVES);
    let reader = Reader::new(source).expect("the fabricated archive opens");
    assert_eq!(
        reader.root_entries().len(),
        LEAVES,
        "the root should hold one pointer per leaf and no tile entries"
    );

    reader.source().forget();
    for group in &groups {
        let tile = group[0];
        let got = reader
            .get_tile(ZOOM, tile.x, tile.y)
            .expect("the lookup succeeds")
            .expect("the archive holds this tile");
        assert_eq!(got, tile.expected());
    }
    let warming = reader.source().requests();
    let leaf_reads = warming
        .iter()
        .filter(|r| r.offset >= LEAF_OFFSET && r.offset < TILE_DATA_OFFSET)
        .count();
    assert_eq!(
        leaf_reads, LEAVES,
        "the first pass should decode each leaf exactly once, got {warming:?}"
    );

    reader.source().forget();
    for group in groups.iter().rev() {
        let tile = group[TILES_PER_LEAF - 1];
        let got = reader
            .get_tile(ZOOM, tile.x, tile.y)
            .expect("the lookup succeeds")
            .expect("the archive holds this tile");
        assert_eq!(got, tile.expected());
    }
    let second = reader.source().requests();
    assert_eq!(
        second.len(),
        LEAVES,
        "the second pass should be one read per tile and nothing else, got {second:?}"
    );
    assert!(
        second
            .iter()
            .all(|r| r.offset >= TILE_DATA_OFFSET + u64::from(u32::MAX)),
        "every read in the second pass should be a tile past 4 GiB, got {second:?}"
    );
}

struct Splitmix(u64);

impl Splitmix {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn below(&mut self, bound: usize) -> usize {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) % bound as u64) as usize
    }
}

#[test]
fn the_miss_rate_over_a_cache_too_small_tracks_the_cache_size() {
    const LOOKUPS: usize = 4_096;

    let (source, groups) = fabricate_leafy(OVER_CACHE_LEAVES);
    let reader = Reader::new(source).expect("the fabricated archive opens");

    let cache = MAX_CACHED_LEAVES;
    let writer_leaf_entries = WriterOptions::default().leaf_entries;
    assert_eq!(
        cache * writer_leaf_entries,
        MAX_CACHED_LEAF_ENTRIES,
        "the leaf count ({cache}) and the entry budget ({MAX_CACHED_LEAF_ENTRIES}) disagree at \
         the writer's {writer_leaf_entries} entries a leaf, which is the mistake #993 found"
    );

    let total = groups.len();
    assert!(
        total > cache,
        "this archive has {total} leaves and the cache holds {cache}, so there is nothing here \
         a full cache would not also pass"
    );

    for group in &groups {
        let tile = group[0];
        reader
            .get_tile(ZOOM, tile.x, tile.y)
            .expect("the lookup succeeds")
            .expect("the archive holds this tile");
    }

    reader.source().forget();
    let mut rng = Splitmix::new(0x5EED_0993_CACE_0001);
    for _ in 0..LOOKUPS {
        let group = &groups[rng.below(total)];
        let tile = group[rng.below(TILES_PER_LEAF)];
        let got = reader
            .get_tile(ZOOM, tile.x, tile.y)
            .expect("the lookup succeeds")
            .expect("the archive holds this tile");
        assert_eq!(
            got,
            tile.expected(),
            "a lookup came back from the wrong offset"
        );
    }

    let leaf_reads = reader
        .source()
        .requests()
        .iter()
        .filter(|r| r.offset >= LEAF_OFFSET && r.offset < TILE_DATA_OFFSET)
        .count();
    let observed = leaf_reads as f64 / LOOKUPS as f64;
    let predicted = 1.0 - cache as f64 / total as f64;
    println!(
        "{cache} of {total} leaves cached: {leaf_reads} misses in {LOOKUPS} lookups, \
         {observed:.4} against a predicted {predicted:.4}"
    );
    assert!(
        (observed - predicted).abs() < 0.05,
        "an LRU of {cache} over {total} uniformly random leaves missed {observed:.4} of the \
         time, and 1 - k/N says {predicted:.4}"
    );
}

#[test]
fn the_synthetic_bytes_can_tell_a_truncated_offset_from_a_whole_one() {
    let four_gib = u64::from(u32::MAX) + 1;
    let probes = [
        TILE_DATA_OFFSET + four_gib + 4_096,
        TILE_DATA_OFFSET + four_gib + 1_048_576,
        TILE_DATA_OFFSET + TILE_DATA_LENGTH - 100_000,
        TILE_DATA_OFFSET + TILE_DATA_LENGTH - 50_000,
    ];
    for offset in probes {
        let truncated = TILE_DATA_OFFSET + u64::from(offset as u32);
        assert_ne!(
            offset, truncated,
            "{offset} is unchanged by a 32-bit truncation, so it probes nothing"
        );
        assert_ne!(
            synthetic_byte(offset),
            synthetic_byte(truncated),
            "the filler gives {offset} and its truncation {truncated} the same byte, so a byte \
             comparison cannot see a reader that dropped the high half of an offset"
        );
    }
}
