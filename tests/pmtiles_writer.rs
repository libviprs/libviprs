use std::collections::{BTreeMap, BTreeSet};
use std::io::Read;
use std::path::{Path, PathBuf};

use libviprs::pmtiles::directory::{deserialize_entries, serialize_entries};
use libviprs::pmtiles::writer::{DEDUPE_WINDOW_WAYS, Layout, Writer, WriterOptions};
use libviprs::pmtiles::{Compression, Entry, Header, Metadata, PmTilesError, TileType};

const GOLDENS: &[(&str, &str)] = &[
    (
        "raster-z0z2.pmtiles",
        "e2ed5e64f3c29efa3ec3b679ec5f1b06569c1b234c6eea762fb9f02fc23e9c12",
    ),
    (
        "dupes-z0z3.pmtiles",
        "bfc9db4c6ce6a04194e02b3d4815814adb05209f1aaba8591e4e1332f6e56a27",
    ),
    (
        "leaves-z0z7.pmtiles",
        "fe5c9636be61abc60046d7f13837f8a3efb20ce3c38303644dac0cbec8248b8d",
    ),
];

fn fixture_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("pmtiles")
}

fn golden(name: &str) -> Vec<u8> {
    let want = GOLDENS
        .iter()
        .find(|(n, _)| *n == name)
        .map(|(_, h)| *h)
        .unwrap_or_else(|| panic!("{name} is not one of the pinned goldens"));

    let path = fixture_dir().join(name);
    let bytes = std::fs::read(&path)
        .unwrap_or_else(|e| panic!("golden {} is not readable: {e}", path.display()));

    use sha2::Digest;
    let got: String = sha2::Sha256::digest(&bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    assert_eq!(
        got, want,
        "golden {name} is not the archive this suite pins"
    );
    bytes
}

struct Golden {
    header: Header,
    entries: Vec<Entry>,
    tiles: Vec<(u64, Vec<u8>)>,
    bytes: Vec<u8>,
}

fn gunzip(bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    flate2::read::GzDecoder::new(bytes)
        .read_to_end(&mut out)
        .expect("a golden's gzip members decompress");
    out
}

fn parse_golden(name: &str) -> Golden {
    let bytes = golden(name);
    let header = Header::decode(&bytes[..127]).expect("a golden has a decodable header");

    let root_slice = section(&bytes, header.root_offset, header.root_length);
    let mut entries = Vec::new();
    for entry in deserialize_entries(&gunzip(root_slice)).expect("a golden's root decodes") {
        if entry.is_leaf() {
            let leaf_at = header.leaf_directories_offset + entry.offset;
            let leaf = section(&bytes, leaf_at, u64::from(entry.length));
            entries.extend(deserialize_entries(&gunzip(leaf)).expect("a golden's leaf decodes"));
        } else {
            entries.push(entry);
        }
    }

    let mut tiles = Vec::new();
    let mut contents = BTreeSet::new();
    for entry in &entries {
        assert!(
            !entry.is_leaf(),
            "no golden here nests leaves inside leaves"
        );
        let at = header.tile_data_offset + entry.offset;
        let payload = section(&bytes, at, u64::from(entry.length)).to_vec();
        contents.insert((entry.offset, entry.length));
        for k in 0..u64::from(entry.run_length) {
            tiles.push((entry.tile_id + k, payload.clone()));
        }
    }

    assert_eq!(
        entries.len() as u64,
        header.tile_entries_count,
        "{name}: parsed a different number of entries than the header states"
    );
    assert_eq!(
        tiles.len() as u64,
        header.addressed_tiles_count,
        "{name}: the run lengths do not sum to the addressed tile count"
    );
    assert_eq!(
        contents.len() as u64,
        header.tile_contents_count,
        "{name}: parsed a different number of distinct blobs than the header states"
    );
    assert!(
        tiles.windows(2).all(|w| w[0].0 < w[1].0),
        "{name}: tile ids are not strictly ascending"
    );

    Golden {
        header,
        entries,
        tiles,
        bytes,
    }
}

fn section(bytes: &[u8], offset: u64, length: u64) -> &[u8] {
    let start = usize::try_from(offset).expect("a golden fits in memory");
    let end = start + usize::try_from(length).expect("a golden fits in memory");
    &bytes[start..end]
}

fn shuffled<T>(items: &mut [T], seed: u64) {
    let mut state = seed | 1;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state.wrapping_mul(0x2545_F491_4F6C_DD1D)
    };
    for i in (1..items.len()).rev() {
        let j = (next() % (i as u64 + 1)) as usize;
        items.swap(i, j);
    }
}

fn rewrite(g: &Golden, dir: &Path, seed: u64) -> (PathBuf, Vec<u8>) {
    let mut tiles: Vec<(u64, Vec<u8>)> = g.tiles.clone();
    shuffled(&mut tiles, seed);

    let out = dir.join(format!("rewritten-{seed}.pmtiles"));
    let mut writer = Writer::create(
        &out,
        WriterOptions::default()
            .with_tile_type(g.header.tile_type)
            .with_tile_compression(g.header.tile_compression),
    )
    .expect("a writer opens");
    for (tile_id, payload) in &tiles {
        let (z, x, y) = libviprs::pmtiles::tileid_to_zxy(*tile_id).unwrap();
        writer
            .add_tile(z, x, y, payload)
            .expect("a tile is accepted");
    }
    let finished = writer.finish().expect("the archive finalises");
    assert_eq!(finished.path.as_deref(), Some(out.as_path()));

    let bytes = std::fs::read(&out).expect("the archive is on disk");
    (out, bytes)
}

fn parse_ours(bytes: &[u8]) -> Golden {
    let header = Header::decode(&bytes[..127]).expect("our header decodes");
    let mut entries = Vec::new();
    for entry in deserialize_entries(&gunzip(section(
        bytes,
        header.root_offset,
        header.root_length,
    )))
    .expect("our root decodes")
    {
        if entry.is_leaf() {
            let leaf = section(
                bytes,
                header.leaf_directories_offset + entry.offset,
                u64::from(entry.length),
            );
            entries.extend(deserialize_entries(&gunzip(leaf)).expect("our leaf decodes"));
        } else {
            entries.push(entry);
        }
    }
    let mut tiles = Vec::new();
    for entry in &entries {
        let payload = section(
            bytes,
            header.tile_data_offset + entry.offset,
            u64::from(entry.length),
        )
        .to_vec();
        for k in 0..u64::from(entry.run_length) {
            tiles.push((entry.tile_id + k, payload.clone()));
        }
    }
    Golden {
        header,
        entries,
        tiles,
        bytes: bytes.to_vec(),
    }
}

fn scratch() -> tempfile::TempDir {
    tempfile::tempdir().expect("a scratch directory")
}

#[test]
#[cfg_attr(miri, ignore)]
fn the_root_directory_is_byte_identical_to_the_one_go_pmtiles_wrote() {
    let dir = scratch();
    for name in ["raster-z0z2.pmtiles", "dupes-z0z3.pmtiles"] {
        let g = parse_golden(name);
        assert_eq!(
            g.header.leaf_directories_length, 0,
            "{name} is supposed to be a leafless golden"
        );

        let (_, ours) = rewrite(&g, dir.path(), 0x5eed_0001);
        let theirs = gunzip(section(
            &g.bytes,
            g.header.root_offset,
            g.header.root_length,
        ));
        let mine = parse_ours(&ours);
        let mine_root = gunzip(section(
            &ours,
            mine.header.root_offset,
            mine.header.root_length,
        ));

        assert_eq!(
            mine_root.len(),
            theirs.len(),
            "{name}: our root directory is a different length than go-pmtiles'"
        );
        assert_eq!(
            mine_root, theirs,
            "{name}: our root directory is not the bytes go-pmtiles wrote"
        );

        let their_data = section(
            &g.bytes,
            g.header.tile_data_offset,
            g.header.tile_data_length,
        );
        let our_data = section(
            &ours,
            mine.header.tile_data_offset,
            mine.header.tile_data_length,
        );
        assert_eq!(
            our_data, their_data,
            "{name}: our tile data section is not the bytes go-pmtiles wrote"
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn serialising_the_reference_entries_reproduces_the_reference_bytes() {
    for name in [
        "raster-z0z2.pmtiles",
        "dupes-z0z3.pmtiles",
        "leaves-z0z7.pmtiles",
    ] {
        let g = parse_golden(name);
        let root = gunzip(section(
            &g.bytes,
            g.header.root_offset,
            g.header.root_length,
        ));
        let decoded = deserialize_entries(&root).expect("the root decodes");
        assert!(!decoded.is_empty(), "{name}: the root decoded to nothing");
        assert_eq!(
            serialize_entries(&decoded).expect("the root re-serialises"),
            root,
            "{name}: re-serialising the root did not reproduce its bytes"
        );

        for entry in &decoded {
            if !entry.is_leaf() {
                continue;
            }
            let leaf = gunzip(section(
                &g.bytes,
                g.header.leaf_directories_offset + entry.offset,
                u64::from(entry.length),
            ));
            let leaf_entries = deserialize_entries(&leaf).expect("a leaf decodes");
            assert!(
                !leaf_entries.is_empty(),
                "{name}: a leaf decoded to nothing"
            );
            assert_eq!(
                serialize_entries(&leaf_entries).expect("a leaf re-serialises"),
                leaf,
                "{name}: re-serialising a leaf did not reproduce its bytes"
            );
        }
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_tile_entry_inside_a_leaf_is_relative_to_the_tile_data_section() {
    let dir = scratch();
    let g = parse_golden("leaves-z0z7.pmtiles");
    assert!(
        g.header.leaf_directories_length > 0,
        "leaves-z0z7 is supposed to have leaves"
    );

    let (_, ours) = rewrite(&g, dir.path(), 0x5eed_0002);
    let header = Header::decode(&ours[..127]).expect("our header decodes");
    assert!(
        header.leaf_directories_length > 0,
        "our archive of 21845 tiles should not have fitted in the root alone"
    );

    let root = deserialize_entries(&gunzip(section(
        &ours,
        header.root_offset,
        header.root_length,
    )))
    .expect("our root decodes");
    assert!(
        root.iter().all(|e| e.is_leaf()),
        "a root that spilled into leaves holds only leaf pointers"
    );

    let pointer = *root.last().expect("at least one leaf");
    let leaf_start = header.leaf_directories_offset + pointer.offset;
    let leaf = deserialize_entries(&gunzip(section(
        &ours,
        leaf_start,
        u64::from(pointer.length),
    )))
    .expect("our leaf decodes");
    let entry = *leaf.last().expect("a leaf is never empty");

    let want: &Vec<u8> = &g
        .tiles
        .iter()
        .find(|(id, _)| *id == entry.tile_id)
        .expect("the golden holds that tile")
        .1;

    let right = section(
        &ours,
        header.tile_data_offset + entry.offset,
        u64::from(entry.length),
    );
    assert_eq!(right, &want[..], "the tile data offset is the base");

    assert_ne!(
        header.tile_data_offset, header.leaf_directories_offset,
        "this fixture cannot discriminate the bases unless the sections differ"
    );
    assert_ne!(
        header.tile_data_offset, leaf_start,
        "this fixture cannot discriminate the bases unless the leaf sits elsewhere"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn every_tile_in_every_leaf_resolves_through_the_tile_data_offset() {
    let dir = scratch();
    let out = dir.path().join("many-leaves.pmtiles");

    let ids: Vec<u64> = (5461u64..5461 + 16384).collect();
    let payload_for = |id: u64| format!("a distinct payload for tile {id}").into_bytes();

    let mut w = Writer::create(
        &out,
        WriterOptions::default()
            .with_tile_type(TileType::Png)
            .with_leaf_entries(2048),
    )
    .unwrap();
    for id in &ids {
        let (z, x, y) = libviprs::pmtiles::tileid_to_zxy(*id).unwrap();
        let payload = payload_for(*id);
        w.add_tile(z, x, y, &payload).unwrap();
    }
    w.finish().unwrap();

    let bytes = std::fs::read(&out).unwrap();
    let header = Header::decode(&bytes[..127]).unwrap();
    assert!(
        header.leaf_directories_length > 0,
        "this should have spilled"
    );

    let root = deserialize_entries(&gunzip(section(
        &bytes,
        header.root_offset,
        header.root_length,
    )))
    .unwrap();
    assert!(
        root.len() >= 8,
        "expected at least eight leaves, got {}",
        root.len()
    );

    let mut leaf_starts = Vec::new();
    let mut checked = 0usize;
    let mut leaf_base_would_differ = 0usize;
    for pointer in &root {
        assert!(pointer.is_leaf());
        let leaf_start = header.leaf_directories_offset + pointer.offset;
        let leaf = deserialize_entries(&gunzip(section(
            &bytes,
            leaf_start,
            u64::from(pointer.length),
        )))
        .unwrap();
        leaf_starts.push(leaf[0].offset);
        for entry in &leaf {
            let want = payload_for(entry.tile_id);
            let got = section(
                &bytes,
                header.tile_data_offset + entry.offset,
                u64::from(entry.length),
            );
            assert_eq!(
                got,
                &want[..],
                "tile {} resolved to the wrong bytes",
                entry.tile_id
            );
            checked += 1;
            if leaf[0].offset != 0 {
                leaf_base_would_differ += 1;
            }
        }
    }

    assert_eq!(checked, 16384, "the sweep did not visit every tile");
    let away_from_zero = leaf_starts.iter().filter(|o| **o != 0).count();
    assert!(
        away_from_zero >= 7,
        "only {away_from_zero} of {} leaves start away from offset 0, so this \
         fixture cannot tell the two bases apart",
        leaf_starts.len()
    );
    assert!(leaf_base_would_differ >= 14000);
}

#[test]
#[cfg_attr(miri, ignore)]
fn the_leaf_offset_is_not_the_flag_the_leaf_length_is() {
    let dir = scratch();
    let g = parse_golden("raster-z0z2.pmtiles");
    assert_eq!(g.header.leaf_directories_length, 0);
    assert_eq!(g.header.leaf_directories_offset, g.header.tile_data_offset);

    let (_, ours) = rewrite(&g, dir.path(), 0x5eed_0003);
    let header = Header::decode(&ours[..127]).unwrap();
    assert_eq!(header.leaf_directories_length, 0);
    assert_ne!(
        header.leaf_directories_offset, 0,
        "a leafless archive still points its leaf section somewhere real"
    );
    assert_eq!(header.leaf_directories_offset, header.tile_data_offset);
    assert!(!header.has_leaves());
}

#[test]
#[cfg_attr(miri, ignore)]
fn the_root_directory_fits_the_sixteen_kilobyte_budget() {
    let dir = scratch();
    let g = parse_golden("leaves-z0z7.pmtiles");
    let (_, ours) = rewrite(&g, dir.path(), 0x5eed_0004);
    let header = Header::decode(&ours[..127]).unwrap();
    assert_eq!(header.root_offset, 127);
    assert!(
        header.root_offset + header.root_length <= 16384,
        "root at {} for {} bytes runs past the 16 KiB ceiling",
        header.root_offset,
        header.root_length
    );
    assert!(header.leaf_directories_length > 0);
}

#[test]
#[cfg_attr(miri, ignore)]
fn non_adjacent_duplicates_share_one_payload_without_sharing_an_entry() {
    let dir = scratch();
    let g = parse_golden("dupes-z0z3.pmtiles");
    let (_, ours) = rewrite(&g, dir.path(), 0x5eed_0005);
    let mine = parse_ours(&ours);

    assert_eq!(
        mine.entries, g.entries,
        "our entry list differs from theirs"
    );
    assert_eq!(
        mine.header.addressed_tiles_count,
        g.header.addressed_tiles_count
    );
    assert_eq!(mine.header.tile_entries_count, g.header.tile_entries_count);
    assert_eq!(
        mine.header.tile_contents_count,
        g.header.tile_contents_count
    );

    let runs: Vec<u32> = mine
        .entries
        .iter()
        .map(|e| e.run_length)
        .filter(|r| *r > 1)
        .collect();
    assert_eq!(runs, vec![4, 16], "the two runs this fixture carries");

    let mut by_offset: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
    for (index, entry) in mine.entries.iter().enumerate() {
        by_offset.entry(entry.offset).or_default().push(index);
    }
    let non_adjacent: Vec<(u64, usize)> = by_offset
        .iter()
        .filter(|(_, ix)| ix.len() > 1 && ix.windows(2).any(|w| w[1] != w[0] + 1))
        .map(|(off, ix)| (*off, ix.len()))
        .collect();
    assert!(
        non_adjacent.contains(&(148, 4)),
        "offset 148 should be shared by four non-adjacent entries, got {non_adjacent:?}"
    );

    assert_eq!(mine.header.tile_data_length, g.header.tile_data_length);
    assert!(
        mine.header.tile_contents_count < mine.header.tile_entries_count,
        "dedupe found nothing, so this fixture is not testing dedupe"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn identical_payloads_within_the_window_are_stored_once_whatever_the_engine_dedupe_strategy_is() {
    let dir = scratch();
    let out = dir.path().join("dupes.pmtiles");
    let ocean = b"the same forty-two bytes, over and over ok".to_vec();
    let land = b"something else entirely".to_vec();

    let mut w = Writer::create(&out, WriterOptions::default().with_tile_type(TileType::Png))
        .expect("a writer opens");
    w.add_tile(0, 0, 0, &ocean).unwrap();
    for (x, y) in [(0, 0), (0, 1), (1, 1), (1, 0)] {
        w.add_tile(1, x, y, &land).unwrap();
    }
    w.add_tile(2, 0, 0, &ocean).unwrap();
    w.add_tile(2, 1, 0, &ocean).unwrap();
    let done = w.finish().unwrap();

    assert_eq!(
        done.header.tile_data_length,
        (ocean.len() + land.len()) as u64,
        "seven tiles over two distinct payloads stored more than two blobs"
    );
    assert_eq!(done.header.tile_contents_count, 2);
    assert_eq!(done.header.addressed_tiles_count, 7);
    assert_eq!(done.header.tile_entries_count, 3);

    let bytes = std::fs::read(&out).unwrap();
    let mine = parse_ours(&bytes);
    assert_eq!(
        mine.entries,
        vec![
            Entry {
                tile_id: 0,
                offset: 0,
                length: ocean.len() as u32,
                run_length: 1
            },
            Entry {
                tile_id: 1,
                offset: ocean.len() as u64,
                length: land.len() as u32,
                run_length: 4
            },
            Entry {
                tile_id: 5,
                offset: 0,
                length: ocean.len() as u32,
                run_length: 2
            },
        ]
    );
    assert_eq!(mine.entries[0].offset, mine.entries[2].offset);
    assert!(mine.entries[2].tile_id > mine.entries[0].tile_id + 1);
}

#[test]
#[cfg_attr(miri, ignore)]
fn both_edges_of_the_dedupe_window_are_where_the_window_says_they_are() {
    let dir = scratch();
    let out = dir.path().join("window.pmtiles");
    let ocean = b"the same forty-two bytes, over and over ok".to_vec();
    let filler = |n: usize| format!("filler number {n:04}, distinct from every other").into_bytes();

    let mut w = Writer::create(
        &out,
        WriterOptions::default()
            .with_tile_type(TileType::Png)
            .with_dedupe_memory_bytes(0),
    )
    .expect("a writer opens");

    let mut id = 21u64;
    let add = |w: &mut Writer<std::fs::File>, id: &mut u64, payload: &[u8]| {
        let (z, x, y) = libviprs::pmtiles::tileid_to_zxy(*id).unwrap();
        w.add_tile(z, x, y, payload).unwrap();
        let used = *id;
        *id += 1;
        used
    };

    let first = add(&mut w, &mut id, &ocean);
    for n in 0..DEDUPE_WINDOW_WAYS - 2 {
        add(&mut w, &mut id, &filler(n));
    }
    let inside = add(&mut w, &mut id, &ocean);
    for n in 0..DEDUPE_WINDOW_WAYS {
        add(&mut w, &mut id, &filler(100 + n));
    }
    let beyond = add(&mut w, &mut id, &ocean);

    let done = w.finish().unwrap();
    let bytes = std::fs::read(&out).unwrap();
    let mine = parse_ours(&bytes);
    let offset_of = |tile_id: u64| {
        mine.entries
            .iter()
            .find(|e| e.tile_id == tile_id)
            .unwrap_or_else(|| panic!("tile {tile_id} is missing from the archive"))
            .offset
    };

    assert_eq!(
        offset_of(inside),
        offset_of(first),
        "a duplicate inside the window should share the first one's blob"
    );
    assert_ne!(
        offset_of(beyond),
        offset_of(first),
        "a duplicate past the window should have been stored again"
    );

    let at = |offset: u64| {
        section(
            &bytes,
            mine.header.tile_data_offset + offset,
            ocean.len() as u64,
        )
        .to_vec()
    };
    assert_eq!(at(offset_of(beyond)), ocean);
    assert_eq!(at(offset_of(first)), ocean);

    let tiles = 3 + 2 * DEDUPE_WINDOW_WAYS as u64 - 2;
    assert_eq!(done.header.addressed_tiles_count, tiles);
    assert_eq!(
        done.header.tile_contents_count,
        tiles - 1,
        "exactly one of the three ocean tiles should have been deduplicated"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_run_of_identical_adjacent_tiles_is_one_entry() {
    let dir = scratch();
    let out = dir.path().join("runs.pmtiles");
    let ocean = b"ocean".to_vec();
    let land = b"land!".to_vec();

    let mut w = Writer::create(&out, WriterOptions::default().with_tile_type(TileType::Png))
        .expect("a writer opens");
    for id in 21u64..=41 {
        let (z, x, y) = libviprs::pmtiles::tileid_to_zxy(id).unwrap();
        let payload = if id <= 40 { &ocean } else { &land };
        w.add_tile(z, x, y, payload).unwrap();
    }
    let done = w.finish().unwrap();
    assert_eq!(done.header.addressed_tiles_count, 21);
    assert_eq!(done.header.tile_entries_count, 2);
    assert_eq!(done.header.tile_contents_count, 2);

    let bytes = std::fs::read(&out).unwrap();
    let mine = parse_ours(&bytes);
    assert_eq!(
        mine.entries[0].run_length, 20,
        "the run should cover 21..=40"
    );
    assert_eq!(mine.entries[0].tile_id, 21);
    assert_eq!(mine.entries[1].tile_id, 41);
    assert_eq!(mine.entries[1].run_length, 1);
    assert_ne!(
        mine.entries[0].offset, mine.entries[1].offset,
        "two different payloads must not share an offset"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn what_the_gzip_level_costs_at_the_root_budget() {
    const ROOT_BUDGET: usize = 16384 - 127;

    fn next(state: &mut u64) -> u64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *state >> 33
    }

    fn flat(count: u64) -> Vec<Entry> {
        let mut rng = 0x243f_6a88_85a3_08d3u64;
        let mut offset = 0u64;
        (0..count)
            .map(|index| {
                let length = 2048 + (next(&mut rng) % 16384) as u32;
                let entry = Entry {
                    tile_id: index,
                    offset,
                    length,
                    run_length: 1,
                };
                offset += u64::from(length);
                entry
            })
            .collect()
    }

    fn leaf_pointers(count: u64) -> Vec<Entry> {
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        let mut offset = 0u64;
        (0..count)
            .map(|index| {
                let length = 1000 + (next(&mut rng) % 6000) as u32;
                let entry = Entry {
                    tile_id: index * 4096,
                    offset,
                    length,
                    run_length: 0,
                };
                offset += u64::from(length);
                entry
            })
            .collect()
    }

    fn back_references(count: u64) -> Vec<Entry> {
        let mut rng = 0xdead_beef_1234_5678u64;
        let mut offset = 0u64;
        let mut seen: Vec<(u64, u32)> = Vec::new();
        (0..count)
            .map(|index| {
                let reuse = !seen.is_empty() && next(&mut rng) % 5 < 2;
                let (at, length) = if reuse {
                    seen[(next(&mut rng) as usize) % seen.len()]
                } else {
                    let length = 2048 + (next(&mut rng) % 16384) as u32;
                    let at = offset;
                    offset += u64::from(length);
                    seen.push((at, length));
                    (at, length)
                };
                Entry {
                    tile_id: index,
                    offset: at,
                    length,
                    run_length: 1,
                }
            })
            .collect()
    }

    fn with_gaps(count: u64) -> Vec<Entry> {
        let mut rng = 0x0123_4567_89ab_cdefu64;
        let mut offset = 0u64;
        let mut tile_id = 0u64;
        (0..count)
            .map(|_| {
                tile_id += 1 + next(&mut rng) % (1 << 20);
                let length = 2048 + (next(&mut rng) % 16384) as u32;
                let entry = Entry {
                    tile_id,
                    offset,
                    length,
                    run_length: 1,
                };
                offset += u64::from(length);
                entry
            })
            .collect()
    }

    let gzip = |bytes: &[u8], level: u32| -> Vec<u8> {
        use std::io::Write;
        let mut encoder =
            flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::new(level));
        encoder.write_all(bytes).expect("gzip takes the bytes");
        encoder.finish().expect("gzip finishes")
    };

    let fits = |build: &dyn Fn(u64) -> Vec<Entry>, level: u32| -> u64 {
        let mut count = 0u64;
        let mut step = 8192u64;
        while step > 0 {
            let plain = serialize_entries(&build(count + step)).expect("entries serialise");
            if gzip(&plain, level).len() <= ROOT_BUDGET {
                count += step;
            } else {
                step /= 2;
            }
        }
        count
    };

    type Shape<'a> = (&'a str, &'a dyn Fn(u64) -> Vec<Entry>);

    let shapes: [Shape; 4] = [
        ("flat tiles", &flat),
        ("leaf pointers", &leaf_pointers),
        ("back references", &back_references),
        ("sparse ids", &with_gaps),
    ];

    let mut lengths_differ = false;
    for (name, build) in &shapes {
        let plain = serialize_entries(&build(16_383)).expect("16383 entries serialise");
        let best = gzip(&plain, 9).len();
        let default = gzip(&plain, 6).len();
        lengths_differ |= best != default;
        println!(
            "16383-entry root, {name}: {} raw, {best} at level 9, {default} at level 6",
            plain.len()
        );
    }

    let mut budget_differs = false;
    for (name, build) in &shapes {
        let at_best = fits(*build, 9);
        let at_default = fits(*build, 6);
        budget_differs |= at_best != at_default;
        println!(
            "entries fitting the root budget, {name}: {at_best} at level 9, {at_default} at level 6"
        );
    }

    assert!(
        lengths_differ || budget_differs,
        "level 6 and level 9 agreed on every shape and every size measured here, so the level \
         really would be free and the only thing keeping `Compression::compress` on best() \
         would be matching go-pmtiles"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn two_shuffled_insertion_orders_produce_a_byte_identical_archive() {
    let dir = scratch();
    let g = parse_golden("dupes-z0z3.pmtiles");
    let (_, a) = rewrite(&g, dir.path(), 0x5eed_1111);
    let (_, b) = rewrite(&g, dir.path(), 0x7eed_2222);
    assert_eq!(
        a.len(),
        b.len(),
        "two orders produced different sized archives"
    );
    assert_eq!(a, b, "the archive is not a pure function of its tile set");

    let mut one: Vec<(u64, Vec<u8>)> = g.tiles.clone();
    let mut two = one.clone();
    shuffled(&mut one, 0x5eed_1111);
    shuffled(&mut two, 0x7eed_2222);
    let ids_one: Vec<u64> = one.iter().map(|(id, _)| *id).collect();
    let ids_two: Vec<u64> = two.iter().map(|(id, _)| *id).collect();
    assert_ne!(ids_one, ids_two, "the two shuffles produced the same order");
}

#[test]
#[cfg_attr(miri, ignore)]
fn two_orders_stop_agreeing_once_the_window_cannot_hold_the_tile_set() {
    let dir = scratch();
    let ocean = b"the same forty-two bytes, over and over ok".to_vec();
    let filler = |n: usize| format!("filler number {n:04}, distinct from every other").into_bytes();

    let mut tiles: Vec<(u64, Vec<u8>)> = Vec::new();
    let mut id = 21u64;
    let push = |tiles: &mut Vec<(u64, Vec<u8>)>, id: &mut u64, bytes: Vec<u8>| {
        tiles.push((*id, bytes));
        *id += 1;
    };
    push(&mut tiles, &mut id, ocean.clone());
    for n in 0..DEDUPE_WINDOW_WAYS - 2 {
        push(&mut tiles, &mut id, filler(n));
    }
    push(&mut tiles, &mut id, ocean.clone());
    for n in 0..DEDUPE_WINDOW_WAYS {
        push(&mut tiles, &mut id, filler(100 + n));
    }
    push(&mut tiles, &mut id, ocean.clone());

    let write = |order: &[(u64, Vec<u8>)], name: &str| -> (Vec<u8>, Header) {
        let out = dir.path().join(name);
        let mut w = Writer::create(
            &out,
            WriterOptions::default()
                .with_tile_type(TileType::Png)
                .with_dedupe_memory_bytes(0),
        )
        .expect("a writer opens");
        for (tile_id, payload) in order {
            let (z, x, y) = libviprs::pmtiles::tileid_to_zxy(*tile_id).unwrap();
            w.add_tile(z, x, y, payload).unwrap();
        }
        let done = w.finish().expect("the archive finalises");
        (
            std::fs::read(&out).expect("the archive is on disk"),
            done.header,
        )
    };

    let (ascending, ascending_header) = write(&tiles, "ascending.pmtiles");

    let mut grouped: Vec<(u64, Vec<u8>)> = tiles
        .iter()
        .filter(|(_, bytes)| *bytes == ocean)
        .cloned()
        .collect();
    grouped.extend(tiles.iter().filter(|(_, bytes)| *bytes != ocean).cloned());
    let (regrouped, regrouped_header) = write(&grouped, "regrouped.pmtiles");

    let mut one: Vec<u64> = tiles.iter().map(|(id, _)| *id).collect();
    let mut two: Vec<u64> = grouped.iter().map(|(id, _)| *id).collect();
    assert_ne!(one, two, "the two orders are the same order");
    one.sort_unstable();
    two.sort_unstable();
    assert_eq!(one, two, "the two orders are not the same tile set");
    assert_eq!(
        ascending_header.addressed_tiles_count,
        regrouped_header.addressed_tiles_count
    );

    assert_eq!(
        ascending_header.tile_contents_count,
        regrouped_header.tile_contents_count + 1,
        "the two orders should disagree by exactly the duplicate the window lost"
    );
    assert_ne!(
        ascending, regrouped,
        "the archive is still a pure function of its tile set at a window that cannot hold it, \
         so the contract issue #1137 changed did not change"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn clustered_is_true_and_the_layout_backs_it_up() {
    let dir = scratch();
    let g = parse_golden("dupes-z0z3.pmtiles");
    let (_, ours) = rewrite(&g, dir.path(), 0x5eed_0006);
    let mine = parse_ours(&ours);
    assert!(
        mine.header.clustered,
        "we lay the data out in tile id order"
    );

    assert_eq!(
        mine.entries[0].offset, 0,
        "the first tile entry starts the section"
    );
    let mut next_byte = 0u64;
    for entry in &mine.entries {
        let contiguous_with_the_previous_blob = entry.offset == next_byte;
        let back_reference_to_a_deduplicated_one = entry.offset < next_byte;
        assert!(
            contiguous_with_the_previous_blob || back_reference_to_a_deduplicated_one,
            "entry at {} is neither contiguous nor a back reference",
            entry.tile_id
        );
        next_byte = next_byte.max(entry.offset + u64::from(entry.length));
    }
    assert_eq!(
        next_byte, mine.header.tile_data_length,
        "the blobs do not tile the data section exactly"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn the_three_counts_are_filled_in_and_consistent() {
    let dir = scratch();
    let g = parse_golden("dupes-z0z3.pmtiles");
    let (_, ours) = rewrite(&g, dir.path(), 0x5eed_0007);
    let h = parse_ours(&ours).header;
    assert!(h.tile_contents_count > 0 && h.tile_entries_count > 0 && h.addressed_tiles_count > 0);
    assert!(h.tile_contents_count <= h.tile_entries_count);
    assert!(h.tile_entries_count <= h.addressed_tiles_count);
    assert_eq!(h.min_zoom, 0);
    assert_eq!(h.max_zoom, 3);
    assert_eq!(h.internal_compression, Compression::Gzip);
    assert_eq!(h.tile_type, TileType::Png);
}

#[test]
#[cfg_attr(miri, ignore)]
fn the_metadata_section_carries_the_libviprs_namespace() {
    let dir = scratch();
    let out = dir.path().join("meta.pmtiles");
    let mut meta = Metadata::default();
    meta.name = Some("a drawing".to_string());
    meta.vnd_libviprs = Some(libviprs::pmtiles::LibviprsMetadata::default());

    let mut w = Writer::create(
        &out,
        WriterOptions::default()
            .with_tile_type(TileType::Png)
            .with_metadata(meta),
    )
    .unwrap();
    w.add_tile(0, 0, 0, b"tile").unwrap();
    let done = w.finish().unwrap();

    let bytes = std::fs::read(&out).unwrap();
    let raw = gunzip(section(
        &bytes,
        done.header.metadata_offset,
        done.header.metadata_length,
    ));
    let back = Metadata::from_json(&raw).expect("our metadata parses");
    assert_eq!(back.name.as_deref(), Some("a drawing"));
    assert_eq!(
        back.vnd_libviprs
            .as_ref()
            .map(|m| m.coordinate_convention.as_str()),
        Some("zxy")
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn an_archive_with_no_tiles_is_refused() {
    let dir = scratch();
    let out = dir.path().join("empty.pmtiles");
    let w = Writer::create(&out, WriterOptions::default()).unwrap();
    let err = w
        .finish()
        .expect_err("an empty archive is not representable");
    assert!(matches!(err, PmTilesError::EmptyDirectory), "got {err:?}");
    assert!(!out.exists(), "a refused finalize must not publish a file");
}

#[test]
#[cfg_attr(miri, ignore)]
fn adding_one_tile_twice_is_refused() {
    let dir = scratch();
    let out = dir.path().join("dupe-id.pmtiles");
    let mut w = Writer::create(&out, WriterOptions::default()).unwrap();
    w.add_tile(1, 0, 1, b"a").unwrap();
    w.add_tile(1, 0, 1, b"b").unwrap();
    let err = w
        .finish()
        .expect_err("two entries cannot claim one tile id");
    assert!(
        matches!(err, PmTilesError::DuplicateTile { tile_id: 2 }),
        "got {err:?}"
    );
    assert!(!out.exists());
}

#[test]
#[cfg_attr(miri, ignore)]
fn an_out_of_range_coordinate_is_refused_not_wrapped() {
    let dir = scratch();
    let out = dir.path().join("oob.pmtiles");
    let mut w = Writer::create(&out, WriterOptions::default()).unwrap();
    let err = w
        .add_tile(2, 4, 0, b"x")
        .expect_err("(2, 4, 0) is not a tile");
    assert!(
        matches!(err, PmTilesError::CoordOutOfRange { .. }),
        "got {err:?}"
    );
}

#[test]
fn offsets_past_four_gibibytes_survive_the_arithmetic() {
    const FOUR_GIB: u64 = 4 * 1024 * 1024 * 1024;
    let entries = vec![
        Entry {
            tile_id: 0,
            offset: FOUR_GIB - 1,
            length: 3,
            run_length: 1,
        },
        Entry {
            tile_id: 1,
            offset: FOUR_GIB + 2,
            length: 7,
            run_length: 2,
        },
        Entry {
            tile_id: 5,
            offset: FOUR_GIB * 3,
            length: u32::MAX,
            run_length: 1,
        },
    ];
    let bytes = serialize_entries(&entries).expect("large offsets serialise");
    assert_eq!(
        deserialize_entries(&bytes).expect("large offsets decode"),
        entries
    );

    let header = Header {
        root_offset: 127,
        root_length: bytes.len() as u64,
        tile_data_offset: FOUR_GIB,
        tile_data_length: FOUR_GIB * 5,
        addressed_tiles_count: 4,
        tile_entries_count: 3,
        tile_contents_count: 3,
        clustered: true,
        tile_type: TileType::Png,
        ..Header::default()
    };
    let encoded = header.encode();
    let back = Header::decode(&encoded).expect("a large header decodes");
    assert_eq!(back.tile_data_length, FOUR_GIB * 5);
    assert_eq!(back, header);
}

const KILL_CHILD_DIR: &str = "LIBVIPRS_PMTILES_KILL_CHILD_DIR";

#[test]
#[cfg_attr(miri, ignore)]
fn killing_the_process_leaves_no_final_archive() {
    if let Ok(dir) = std::env::var(KILL_CHILD_DIR) {
        let out = Path::new(&dir).join("killed.pmtiles");
        let mut w = Writer::create(&out, WriterOptions::default().with_tile_type(TileType::Png))
            .expect("the child opens a writer");
        for id in 21u64..29 {
            let (z, x, y) = libviprs::pmtiles::tileid_to_zxy(id).unwrap();
            let payload = format!("tile {id}").into_bytes();
            w.add_tile(z, x, y, &payload)
                .expect("the child adds a tile");
        }
        std::process::abort();
    }

    let dir = scratch();
    let status = std::process::Command::new(std::env::current_exe().expect("the test binary"))
        .args([
            "--exact",
            "killing_the_process_leaves_no_final_archive",
            "--nocapture",
        ])
        .env(KILL_CHILD_DIR, dir.path())
        .status()
        .expect("the child runs");
    assert!(
        !status.success(),
        "the child was supposed to abort, not to pass"
    );

    let out = dir.path().join("killed.pmtiles");
    assert!(!out.exists(), "a killed run published {}", out.display());

    let staged: Vec<PathBuf> = std::fs::read_dir(dir.path())
        .expect("the scratch directory is readable")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .collect();
    assert!(
        !staged.is_empty(),
        "the child died after eight tiles and left nothing staged, so it cannot have been writing"
    );
    assert!(
        staged.iter().any(|p| p
            .file_name()
            .map(|n| n.to_string_lossy().starts_with("killed.pmtiles.tmp"))
            == Some(true)),
        "expected a killed.pmtiles.tmp* staging file, found {staged:?}"
    );

    let ok = dir.path().join("survivor.pmtiles");
    let mut w =
        Writer::create(&ok, WriterOptions::default().with_tile_type(TileType::Png)).unwrap();
    w.add_tile(0, 0, 0, b"tile").unwrap();
    w.finish().unwrap();
    assert!(ok.exists(), "a completed run must publish");
}

#[test]
#[cfg_attr(miri, ignore)]
fn dropping_a_writer_without_finishing_cleans_up_after_itself() {
    let dir = scratch();
    let out = dir.path().join("abandoned.pmtiles");
    {
        let mut w =
            Writer::create(&out, WriterOptions::default().with_tile_type(TileType::Png)).unwrap();
        w.add_tile(0, 0, 0, b"tile").unwrap();
        let during: Vec<String> = std::fs::read_dir(dir.path())
            .unwrap()
            .filter_map(|e| e.ok().map(|e| e.file_name().to_string_lossy().into_owned()))
            .collect();
        assert!(
            during
                .iter()
                .any(|n| n.starts_with("abandoned.pmtiles.tmp")),
            "nothing was staged while the writer was live: {during:?}"
        );
        assert!(!out.exists(), "the final path appeared before finish()");
    }
    let after: Vec<String> = std::fs::read_dir(dir.path())
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.file_name().to_string_lossy().into_owned()))
        .collect();
    assert!(after.is_empty(), "a dropped writer left {after:?} behind");
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_finalize_that_cannot_publish_leaves_no_partial_archive() {
    let dir = scratch();
    let out = dir.path().join("blocked.pmtiles");
    std::fs::create_dir(&out).unwrap();

    let mut w =
        Writer::create(&out, WriterOptions::default().with_tile_type(TileType::Png)).unwrap();
    w.add_tile(0, 0, 0, b"tile").unwrap();
    let err = w.finish().expect_err("publishing over a directory fails");
    assert!(matches!(err, PmTilesError::Io(_)), "got {err:?}");

    assert!(out.is_dir(), "the destination should be untouched");
    let left: Vec<String> = std::fs::read_dir(dir.path())
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.file_name().to_string_lossy().into_owned()))
        .filter(|n| n != "blocked.pmtiles")
        .collect();
    assert!(left.is_empty(), "a failed finalize left {left:?} behind");
}

#[test]
#[cfg_attr(miri, ignore)]
fn an_external_merge_produces_the_same_archive_as_an_in_memory_sort() {
    let dir = scratch();

    let mut ids: Vec<u64> = (1365u64..1365 + 3000).collect();
    shuffled(&mut ids, 0x5eed_0009);

    let build = |name: &str, buffer: usize| -> (Vec<u8>, usize) {
        let out = dir.path().join(name);
        let mut w = Writer::create(
            &out,
            WriterOptions::default()
                .with_tile_type(TileType::Png)
                .with_sort_buffer_records(buffer),
        )
        .unwrap();
        for id in &ids {
            let (z, x, y) = libviprs::pmtiles::tileid_to_zxy(*id).unwrap();
            let payload = format!("payload {}", id % 4).into_bytes();
            w.add_tile(z, x, y, &payload).unwrap();
        }
        let runs = w.spilled_run_count();
        w.finish().unwrap();
        (std::fs::read(&out).unwrap(), runs)
    };

    let (merged, merged_runs) = build("merged.pmtiles", 128);
    let (in_memory, in_memory_runs) = build("in-memory.pmtiles", usize::MAX);

    assert!(
        merged_runs >= 23,
        "3000 records at 128 to a run should spill 23 runs, got {merged_runs}"
    );
    assert_eq!(
        in_memory_runs, 0,
        "the in-memory build should not have spilled a run before finish"
    );
    assert_eq!(
        merged, in_memory,
        "the external merge produced a different archive than the in-memory sort"
    );

    let mine = parse_ours(&merged);
    assert_eq!(mine.header.addressed_tiles_count, 3000);
    assert_eq!(mine.header.tile_contents_count, 4);
    assert!(
        mine.entries.windows(2).all(|w| w[0].tile_id < w[1].tile_id),
        "the merge did not produce ascending tile ids"
    );
    assert_eq!(mine.tiles.len(), 3000);
}

#[test]
#[cfg_attr(miri, ignore)]
fn the_writer_works_over_any_write_and_seek_sink() {
    let dir = scratch();
    let g = parse_golden("raster-z0z2.pmtiles");
    let (_, published) = rewrite(&g, dir.path(), 0x5eed_0008);

    let mut sink = std::io::Cursor::new(Vec::new());
    {
        let scratch_dir = scratch();
        let mut w = Writer::new(
            &mut sink,
            scratch_dir.path(),
            WriterOptions::default()
                .with_tile_type(g.header.tile_type)
                .with_tile_compression(g.header.tile_compression),
        )
        .unwrap();
        let mut tiles = g.tiles.clone();
        shuffled(&mut tiles, 0x1234_5678);
        for (tile_id, payload) in &tiles {
            let (z, x, y) = libviprs::pmtiles::tileid_to_zxy(*tile_id).unwrap();
            w.add_tile(z, x, y, payload).unwrap();
        }
        let done = w.finish().unwrap();
        assert_eq!(done.path, None, "an in-memory sink has nothing to publish");
    }
    assert_eq!(
        sink.into_inner(),
        published,
        "the same tiles through a Cursor produced a different archive"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn the_bounds_the_writer_is_given_are_the_bounds_the_archive_carries() {
    const WEST: f64 = -12.25;
    const SOUTH: f64 = 4.5;
    const EAST: f64 = 33.75;
    const NORTH: f64 = 51.125;
    const CENTRE: (f64, f64) = (7.5, 22.25);

    let corners = [WEST, SOUTH, EAST, NORTH, CENTRE.0, CENTRE.1];
    for (i, a) in corners.iter().enumerate() {
        for b in corners.iter().skip(i + 1) {
            assert_ne!(a, b, "two of the bounds are the same number");
            assert_ne!(*a, -*b, "two of the bounds are each other's negation");
        }
    }

    let dir = scratch();
    let out = dir.path().join("bounded.pmtiles");
    let tile = b"a payload, of some length or other".to_vec();

    let mut w = Writer::create(
        &out,
        WriterOptions::default()
            .with_tile_type(TileType::Png)
            .with_bounds_degrees([WEST, SOUTH, EAST, NORTH])
            .with_center_degrees(CENTRE.0, CENTRE.1),
    )
    .expect("a writer opens");
    for (z, x, y) in [
        (0u8, 0u32, 0u32),
        (1, 0, 0),
        (1, 1, 0),
        (1, 0, 1),
        (1, 1, 1),
    ] {
        w.add_tile(z, x, y, &tile).unwrap();
    }
    w.finish().expect("the writer finishes");

    let bytes = std::fs::read(&out).expect("read the archive back");
    let header = Header::decode(&bytes[..127]).expect("decode the header we wrote");
    let (west, south, east, north) = header.bounds_degrees();
    let (lon, lat) = header.center_degrees();

    for (label, got, want) in [
        ("west", west, WEST),
        ("south", south, SOUTH),
        ("east", east, EAST),
        ("north", north, NORTH),
        ("centre longitude", lon, CENTRE.0),
        ("centre latitude", lat, CENTRE.1),
    ] {
        assert!(
            (got - want).abs() < 1e-6,
            "the writer was asked for a {label} of {want} and the archive \
             carries {got}"
        );
    }

    for (label, value) in [("west", west), ("east", east), ("centre longitude", lon)] {
        assert!(
            value.is_finite() && (-180.0..=180.0).contains(&value),
            "the {label} in the archive is {value}, which is not a longitude. \
             A latitude and a longitude exchanged on the way out reads exactly \
             like this."
        );
    }
    for (label, value) in [("south", south), ("north", north), ("centre latitude", lat)] {
        assert!(
            value.is_finite() && (-90.0..=90.0).contains(&value),
            "the {label} in the archive is {value}, which is not a latitude. \
             A latitude and a longitude exchanged on the way out reads exactly \
             like this."
        );
    }

    assert!(west <= east, "the bounds run west {west} to east {east}");
    assert!(
        south <= north,
        "the bounds run south {south} to north {north}"
    );
    assert!(
        (west..=east).contains(&lon) && (south..=north).contains(&lat),
        "the centre ({lon}, {lat}) is outside the bounds"
    );
    assert!(
        header.min_zoom <= header.max_zoom
            && (header.min_zoom..=header.max_zoom).contains(&header.center_zoom),
        "the zoom range is {}..={} with a centre zoom of {}",
        header.min_zoom,
        header.max_zoom,
        header.center_zoom
    );
}

fn arrival_options(g: &Golden) -> WriterOptions {
    WriterOptions::default()
        .with_tile_type(g.header.tile_type)
        .with_tile_compression(g.header.tile_compression)
        .with_layout(Layout::Arrival)
}

fn write_shuffled(
    g: &Golden,
    out: &Path,
    seed: u64,
    options: WriterOptions,
) -> Vec<(u64, Vec<u8>)> {
    let mut tiles: Vec<(u64, Vec<u8>)> = g.tiles.clone();
    shuffled(&mut tiles, seed);
    let mut writer = Writer::create(out, options).expect("a writer opens");
    for (tile_id, payload) in &tiles {
        let (z, x, y) = libviprs::pmtiles::tileid_to_zxy(*tile_id).unwrap();
        writer
            .add_tile(z, x, y, payload)
            .expect("a tile is accepted");
    }
    writer.finish().expect("the archive finalises");
    tiles
}

fn arrival_offsets(order: &[(u64, Vec<u8>)]) -> (BTreeMap<u64, u64>, u64) {
    let mut placed: BTreeMap<Vec<u8>, u64> = BTreeMap::new();
    let mut per_tile: BTreeMap<u64, u64> = BTreeMap::new();
    let mut next = 0u64;
    for (tile_id, payload) in order {
        let offset = *placed.entry(payload.clone()).or_insert_with(|| {
            let at = next;
            next += payload.len() as u64;
            at
        });
        per_tile.insert(*tile_id, offset);
    }
    (per_tile, next)
}

fn tile_id_offsets(order: &[(u64, Vec<u8>)]) -> BTreeMap<u64, u64> {
    let mut sorted: Vec<(u64, Vec<u8>)> = order.to_vec();
    sorted.sort_by_key(|(id, _)| *id);
    arrival_offsets(&sorted).0
}

#[test]
#[cfg_attr(miri, ignore)]
fn an_arrival_archive_puts_the_tile_data_before_the_metadata_and_the_leaves() {
    let dir = scratch();

    for (name, expect_leaves) in [("dupes-z0z3.pmtiles", false), ("leaves-z0z7.pmtiles", true)] {
        let label = name.trim_end_matches(".pmtiles");
        let g = parse_golden(name);
        let out = dir.path().join(format!("arrival-{label}.pmtiles"));
        write_shuffled(&g, &out, 0x5eed_1143, arrival_options(&g));
        let bytes = std::fs::read(&out).expect("the archive is on disk");
        let h = Header::decode(&bytes[..127]).expect("our header decodes");

        assert_eq!(h.root_offset, 127, "{label}: the root follows the header");
        assert!(
            h.root_offset + h.root_length <= 16384,
            "{label}: the root runs to {}, past the 16384 the spec allows it",
            h.root_offset + h.root_length
        );
        assert_eq!(
            h.tile_data_offset, 16384,
            "{label}: the tile data starts at {} rather than at the reserved \
             prefix's end, so the payloads were placed after the directories \
             and had to be copied there",
            h.tile_data_offset
        );
        assert_eq!(
            h.metadata_offset,
            h.tile_data_offset + h.tile_data_length,
            "{label}: the metadata is not immediately after the tile data"
        );
        assert_eq!(
            h.leaf_directories_offset,
            h.metadata_offset + h.metadata_length,
            "{label}: the leaf section is not immediately after the metadata"
        );
        assert_eq!(
            h.leaf_directories_offset + h.leaf_directories_length,
            bytes.len() as u64,
            "{label}: the archive does not end where its last section does"
        );

        assert_eq!(
            bytes.len() as u64,
            16384 + h.metadata_length + h.leaf_directories_length + h.tile_data_length,
            "{label}: the archive is not the size go-pmtiles computes for a \
             padded one"
        );
        let walk = clustering_of(&parse_ours(&bytes).entries);
        assert!(
            walk.is_err(),
            "{label}: this seed did not break the tile id ordering, so the \
             assertion below cannot tell the two verdicts apart: {walk:?}"
        );
        assert!(
            !h.clustered,
            "{label}: the archive claims clustering its own entries deny"
        );

        assert_eq!(
            h.leaf_directories_length > 0,
            expect_leaves,
            "{label}: the fixture did not produce the leaf structure it was picked for"
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn an_arrival_archive_round_trips_every_tile_and_its_blobs_are_in_arrival_order() {
    let dir = scratch();
    for name in ["dupes-z0z3.pmtiles", "leaves-z0z7.pmtiles"] {
        round_trips_in_arrival_order(name, dir.path());
    }
}

fn round_trips_in_arrival_order(name: &str, dir: &Path) {
    let g = parse_golden(name);
    let out = dir.join(format!("arrival-roundtrip-{name}"));
    let order = write_shuffled(&g, &out, 0x5eed_1144, arrival_options(&g));

    let (expected, total) = arrival_offsets(&order);
    let by_tile_id = tile_id_offsets(&order);
    assert!(
        expected != by_tile_id,
        "{name}: this seed put the tiles in tile id order, so the two layouts \
         predict the same offsets and nothing below can tell them apart"
    );

    let reader = libviprs::pmtiles::Reader::open(&out).expect("the archive opens");
    assert_eq!(
        reader.header().tile_data_length,
        total,
        "{name}: the data region is not the distinct payloads laid end to end"
    );

    for (tile_id, payload) in &g.tiles {
        let (z, x, y) = libviprs::pmtiles::tileid_to_zxy(*tile_id).unwrap();
        let got = reader.get_tile(z, x, y).expect("a read succeeds");
        assert_eq!(
            got.as_deref(),
            Some(payload.as_slice()),
            "{name}: tile {tile_id} did not come back as it went in"
        );
        let (at, length) = reader
            .tile_span(z, x, y)
            .expect("a span resolves")
            .expect("the tile is present");
        assert_eq!(
            length as usize,
            payload.len(),
            "{name}: tile {tile_id} changed length"
        );
        assert_eq!(
            at,
            reader.header().tile_data_offset + expected[tile_id],
            "{name}: tile {tile_id} is at {at}, which is where tile id order \
             would put it rather than where it arrived",
        );
    }

    let bytes = std::fs::read(&out).expect("the archive is on disk");
    let report = libviprs::pmtiles::validate::validate_bytes(
        &bytes,
        &libviprs::pmtiles::validate::ValidationLimits::default(),
    )
    .expect("the validator runs");
    assert!(
        report.is_valid(),
        "{name}: the validator found {:?}",
        report.findings
    );
}

#[test]
#[ignore = "a capture tool for the go-pmtiles oracle, not a gate"]
#[cfg_attr(miri, ignore)]
fn capture_an_arrival_archive_for_the_go_pmtiles_oracle() {
    let dir = std::env::var("LIBVIPRS_ARRIVAL_CAPTURE_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| std::env::temp_dir());
    std::fs::create_dir_all(&dir).expect("the capture directory is writable");

    for name in ["dupes-z0z3.pmtiles", "leaves-z0z7.pmtiles"] {
        let label = name.trim_end_matches(".pmtiles");
        let g = parse_golden(name);
        for (suffix, layout, shuffle) in [
            ("arrival", Layout::Arrival, true),
            ("arrival-inorder", Layout::Arrival, false),
            ("tileid", Layout::TileId, true),
        ] {
            let out = dir.join(format!("{label}-{suffix}.pmtiles"));
            let options = WriterOptions::default()
                .with_tile_type(g.header.tile_type)
                .with_tile_compression(g.header.tile_compression)
                .with_layout(layout);
            if shuffle {
                write_shuffled(&g, &out, 0x5eed_1143, options);
            } else {
                let order: Vec<(u64, &[u8])> =
                    g.tiles.iter().map(|(id, p)| (*id, p.as_slice())).collect();
                write_in_this_order(&out, &order, options);
            }
            let bytes = std::fs::read(&out).expect("the archive is on disk");
            let h = Header::decode(&bytes[..127]).expect("our header decodes");
            println!(
                "{} {} bytes, tile data at {} for {}, metadata at {}, leaves at {} for {}, clustered {}",
                out.display(),
                bytes.len(),
                h.tile_data_offset,
                h.tile_data_length,
                h.metadata_offset,
                h.leaf_directories_offset,
                h.leaf_directories_length,
                h.clustered,
            );
        }
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_dropped_arrival_run_takes_its_partial_archive_with_it() {
    let dir = scratch();
    let out = dir.path().join("abandoned-arrival.pmtiles");
    {
        let mut w = Writer::create(
            &out,
            WriterOptions::default()
                .with_tile_type(TileType::Png)
                .with_layout(Layout::Arrival),
        )
        .unwrap();
        w.add_tile(0, 0, 0, b"tile").unwrap();

        let staged = dir.path().join("abandoned-arrival.pmtiles.tmp");
        let size = std::fs::metadata(&staged)
            .expect("the destination is open and holding the payload")
            .len();
        assert_eq!(
            size,
            16384 + 4,
            "the reserved prefix plus the one four-byte payload is what should \
             be on disk mid-run"
        );
        assert!(!out.exists(), "the final path appeared before finish()");
    }
    let after: Vec<String> = std::fs::read_dir(dir.path())
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.file_name().to_string_lossy().into_owned()))
        .collect();
    assert!(
        after.is_empty(),
        "a dropped arrival writer left {after:?} behind"
    );
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Clustering {
    contiguous: usize,
    back_references: usize,
}

fn clustering_of(entries: &[Entry]) -> Result<Clustering, String> {
    let mut laid_down = 0u64;
    let mut found = Clustering {
        contiguous: 0,
        back_references: 0,
    };
    for entry in entries {
        let end = entry.offset.saturating_add(u64::from(entry.length));
        if entry.offset == laid_down {
            laid_down = end;
            found.contiguous += 1;
        } else if end <= laid_down {
            found.back_references += 1;
        } else {
            return Err(format!(
                "the entry for tile {} is at offset {} for {} bytes, which is \
                 neither contiguous with the {laid_down} bytes laid down \
                 before it nor a back reference inside them",
                entry.tile_id, entry.offset, entry.length
            ));
        }
    }
    Ok(found)
}

const BLOB_A: &[u8] = b"aaaa";
const BLOB_B: &[u8] = b"bbbbbb";
const BLOB_C: &[u8] = b"cc";

fn clustering_tiles() -> Vec<(u64, &'static [u8])> {
    vec![
        (0, BLOB_A),
        (1, BLOB_B),
        (2, BLOB_B),
        (3, BLOB_C),
        (5, BLOB_C),
        (6, BLOB_A),
    ]
}

fn synthetic_options(layout: Layout) -> WriterOptions {
    WriterOptions::default()
        .with_tile_type(TileType::Png)
        .with_layout(layout)
        .with_dedupe_memory_bytes(64 * 1024)
}

fn write_in_this_order(out: &Path, order: &[(u64, &[u8])], options: WriterOptions) -> Golden {
    let mut writer = Writer::create(out, options).expect("a writer opens");
    for (tile_id, payload) in order {
        let (z, x, y) = libviprs::pmtiles::tileid_to_zxy(*tile_id).unwrap();
        writer
            .add_tile(z, x, y, payload)
            .expect("a tile is accepted");
    }
    writer.finish().expect("the archive finalises");
    parse_ours(&std::fs::read(out).expect("the archive is on disk"))
}

fn permutations<T: Clone>(items: &[T]) -> Vec<Vec<T>> {
    if items.len() <= 1 {
        return vec![items.to_vec()];
    }
    let mut out = Vec::new();
    for i in 0..items.len() {
        let mut rest = items.to_vec();
        let head = rest.remove(i);
        for mut tail in permutations(&rest) {
            tail.insert(0, head.clone());
            out.push(tail);
        }
    }
    out
}

fn ids_of(order: &[(u64, &[u8])]) -> Vec<u64> {
    order.iter().map(|(id, _)| *id).collect()
}

#[test]
#[cfg_attr(miri, ignore)]
fn an_arrival_run_in_tile_id_order_earns_clustered() {
    let dir = scratch();
    let g = parse_golden("dupes-z0z3.pmtiles");
    let out = dir.path().join("in-order-arrival.pmtiles");

    assert!(
        g.tiles.windows(2).all(|w| w[0].0 < w[1].0),
        "the golden's tiles come out of the parse ascending, which is what \
         makes feeding them straight in an in-order arrival run"
    );
    let mut writer = Writer::create(&out, arrival_options(&g)).expect("a writer opens");
    for (tile_id, payload) in &g.tiles {
        let (z, x, y) = libviprs::pmtiles::tileid_to_zxy(*tile_id).unwrap();
        writer
            .add_tile(z, x, y, payload)
            .expect("a tile is accepted");
    }
    writer.finish().expect("the archive finalises");

    let ours = parse_ours(&std::fs::read(&out).expect("the archive is on disk"));
    assert_eq!(
        ours.header.tile_data_offset, 16384,
        "this is not the arrival layout, so nothing below is about it"
    );
    let walk = clustering_of(&ours.entries).expect("the data section is laid out clustered");
    assert!(
        walk.back_references > 0,
        "dupes-z0z3 stopped producing duplicates, so this cell no longer \
         covers the permission a back reference uses: {walk:?}"
    );
    assert!(
        ours.header.clustered,
        "the tiles arrived in tile id order and the data section is laid out \
         clustered ({walk:?}), so the archive has no business telling a reader \
         otherwise"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn the_clustered_flag_agrees_with_the_archive_for_every_arrival_order() {
    let dir = scratch();
    let mut earned = 0usize;
    let mut refused = 0usize;

    for (n, order) in permutations(&clustering_tiles()).into_iter().enumerate() {
        let out = dir.path().join(format!("perm-{n}.pmtiles"));
        let ours = write_in_this_order(&out, &order, synthetic_options(Layout::Arrival));
        let ids = ids_of(&order);
        match (clustering_of(&ours.entries), ours.header.clustered) {
            (Ok(_), true) => earned += 1,
            (Err(_), false) => refused += 1,
            (Ok(found), false) => panic!(
                "arrival order {ids:?} laid the data section out clustered \
                 ({found:?}) and the archive says it did not"
            ),
            (Err(why), true) => panic!(
                "arrival order {ids:?} claims clustering its own entries deny: \
                 {why}"
            ),
        }
    }

    assert!(
        earned > 0 && refused > 0,
        "this tile set produced {earned} clustered and {refused} unclustered \
         archives, so one of the two verdicts was never exercised and the \
         agreement above came for free"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_dedupe_back_reference_does_not_cost_an_arrival_run_its_clustering() {
    let dir = scratch();
    let out = dir.path().join("back-reference.pmtiles");
    let ours = write_in_this_order(
        &out,
        &clustering_tiles(),
        synthetic_options(Layout::Arrival),
    );

    let last = *ours.entries.last().expect("the archive has entries");
    assert_eq!(last.tile_id, 6, "the fixture's last entry moved");
    let in_front = ours.entries[..ours.entries.len() - 1]
        .iter()
        .map(|e| e.offset)
        .max()
        .expect("there is something in front of it");
    assert!(
        last.offset < in_front,
        "tile 6's entry is at offset {} with {in_front} in front of it, so \
         this fixture no longer holds a descent in the offset column and the \
         assertion below is about nothing",
        last.offset
    );

    let walk = clustering_of(&ours.entries).expect("the data section is laid out clustered");
    assert!(
        ours.header.clustered,
        "a back reference to a lesser offset is the spec's second permission \
         rather than a break in the ordering ({walk:?})"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn two_entries_at_one_offset_are_not_a_descent() {
    let dir = scratch();
    let out = dir.path().join("repeated-offset.pmtiles");
    let ours = write_in_this_order(
        &out,
        &clustering_tiles(),
        synthetic_options(Layout::Arrival),
    );

    let at = |tile_id: u64| {
        ours.entries
            .iter()
            .position(|e| e.tile_id == tile_id)
            .unwrap_or_else(|| panic!("tile {tile_id} has an entry of its own"))
    };
    let (three, five) = (at(3), at(5));
    assert_eq!(five, three + 1, "tiles 3 and 5 are no longer neighbours");
    assert_eq!(
        ours.entries[three].offset, ours.entries[five].offset,
        "tiles 3 and 5 stopped sharing a blob, so the offset column no longer \
         repeats here and this cell covers nothing"
    );
    assert_eq!(
        (
            ours.entries[three].run_length,
            ours.entries[five].run_length
        ),
        (1, 1),
        "the two folded into runs, which is the shape the cell below this one \
         is for"
    );

    let walk = clustering_of(&ours.entries).expect("the data section is laid out clustered");
    assert!(
        ours.header.clustered,
        "an offset that repeats is a back reference into bytes already laid \
         down, not a step backwards ({walk:?})"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_run_of_identical_adjacent_tiles_still_clusters_under_arrival() {
    let dir = scratch();
    let out = dir.path().join("run-arrival.pmtiles");
    let tiles: Vec<(u64, &[u8])> = vec![
        (0, BLOB_A),
        (1, BLOB_B),
        (2, BLOB_B),
        (3, BLOB_B),
        (4, BLOB_B),
        (5, BLOB_C),
    ];
    let ours = write_in_this_order(&out, &tiles, synthetic_options(Layout::Arrival));

    assert_eq!(
        ours.entries.len(),
        3,
        "six tiles did not fold into three entries, so there is no run here"
    );
    assert_eq!(
        (ours.entries[1].tile_id, ours.entries[1].run_length),
        (1, 4),
        "the middle entry is not the four-tile run this cell is about"
    );

    let walk = clustering_of(&ours.entries).expect("the data section is laid out clustered");
    assert!(
        ours.header.clustered,
        "a run is one blob covering four tile ids, not four steps through the \
         data section ({walk:?})"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_run_whose_tiles_arrived_backwards_still_clusters() {
    let dir = scratch();
    let out = dir.path().join("run-backwards.pmtiles");
    let order: Vec<(u64, &[u8])> = vec![
        (0, BLOB_A),
        (4, BLOB_B),
        (3, BLOB_B),
        (2, BLOB_B),
        (1, BLOB_B),
        (5, BLOB_C),
    ];
    let descents = order.windows(2).filter(|w| w[1].0 < w[0].0).count();
    assert_eq!(
        descents, 3,
        "this arrival order no longer goes backwards, so it cannot tell a \
         placement tracker apart from an arrival one"
    );

    let ours = write_in_this_order(&out, &order, synthetic_options(Layout::Arrival));
    let walk = clustering_of(&ours.entries).expect("the data section is laid out clustered");
    assert!(
        ours.header.clustered,
        "the three descents in the arrival order all landed on a blob that was \
         already placed, so nothing about the data section moved ({walk:?})"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn one_descent_at_the_last_tile_clears_clustered() {
    let dir = scratch();
    let payloads: Vec<Vec<u8>> = (0..8u64)
        .map(|i| format!("tile {i} carries its own bytes").into_bytes())
        .collect();
    let ascending: Vec<(u64, &[u8])> = (0..8u64)
        .map(|i| (i, payloads[i as usize].as_slice()))
        .collect();
    let mut moved = ascending.clone();
    let first = moved.remove(0);
    moved.push(first);

    let descents = |order: &[(u64, &[u8])]| order.windows(2).filter(|w| w[1].0 < w[0].0).count();
    assert_eq!(descents(&ascending), 0, "the control is not in order");
    assert_eq!(
        descents(&moved),
        1,
        "moving tile 0 to the end has to leave exactly one descent, or this \
         cell is not about the boundary it names"
    );
    assert_eq!(
        moved.last().expect("the order is not empty").0,
        0,
        "the one descent is not at the last arrival"
    );

    let control = write_in_this_order(
        &dir.path().join("ascending.pmtiles"),
        &ascending,
        synthetic_options(Layout::Arrival),
    );
    let broken = write_in_this_order(
        &dir.path().join("moved.pmtiles"),
        &moved,
        synthetic_options(Layout::Arrival),
    );

    let walk = clustering_of(&control.entries).expect("the in-order run lays out clustered");
    assert_eq!(
        walk.back_references, 0,
        "the payloads stopped being distinct, so the moved tile below could \
         deduplicate into place and the run would still be clustered: {walk:?}"
    );
    assert!(
        control.header.clustered,
        "the in-order control lost its flag"
    );

    let why = clustering_of(&broken.entries)
        .expect_err("one tile arriving last has to break the ordering");
    assert!(
        !broken.header.clustered,
        "the archive claims clustering its own entries deny: {why}"
    );
    assert_eq!(
        control.entries.len(),
        broken.entries.len(),
        "the two runs no longer carry the same tiles"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn layout_tile_id_earns_clustered_whatever_the_arrival_order() {
    let dir = scratch();
    for (n, order) in permutations(&clustering_tiles()).into_iter().enumerate() {
        let out = dir.path().join(format!("tileid-perm-{n}.pmtiles"));
        let ours = write_in_this_order(&out, &order, synthetic_options(Layout::TileId));
        let ids = ids_of(&order);
        let walk = clustering_of(&ours.entries).unwrap_or_else(|why| {
            panic!("tile id order laid out an unclustered data region from arrival order {ids:?}: {why}")
        });
        assert!(
            ours.header.clustered,
            "tile id order did not claim the clustering it produced from \
             arrival order {ids:?} ({walk:?})"
        );
    }
}
