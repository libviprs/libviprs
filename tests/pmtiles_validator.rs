use libviprs::pmtiles::validate::{
    DirectoryRef, Finding, Section, ValidationLimits, validate_bytes,
};
use libviprs::pmtiles::{Compression, Header};
use serde_json::Value;

#[path = "common/pmtiles_oracle.rs"]
mod pmtiles_oracle;

use pmtiles_oracle::{
    DUPES_GOLDEN_SHA256, LEAVES_GOLDEN_SHA256, RASTER_GOLDEN_SHA256, directory_leaves_vectors,
    golden,
};

const GOLDENS: &[(&str, &str)] = &[
    ("raster-z0z2.pmtiles", RASTER_GOLDEN_SHA256),
    ("dupes-z0z3.pmtiles", DUPES_GOLDEN_SHA256),
    ("leaves-z0z7.pmtiles", LEAVES_GOLDEN_SHA256),
];

const OFF_ROOT_OFFSET: usize = 8;
const OFF_ROOT_LENGTH: usize = 16;
const OFF_LEAF_OFFSET: usize = 40;
const OFF_ADDRESSED_TILES: usize = 72;

fn with_u64(bytes: &[u8], offset: usize, value: u64) -> Vec<u8> {
    let mut out = bytes.to_vec();
    out[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
    out
}

#[derive(Debug, Clone)]
struct OracleLeaf {
    offset_in_section: u64,
    absolute_offset: u64,
    compressed_length: u64,
    entries: Vec<(u64, u64, u32, u32)>,
}

fn u64_at(value: &Value, key: &str) -> u64 {
    value
        .get(key)
        .and_then(Value::as_u64)
        .unwrap_or_else(|| panic!("a leaf block has no unsigned {key}"))
}

fn oracle_leaves() -> Vec<OracleLeaf> {
    let doc = directory_leaves_vectors();
    let leaves = doc
        .get("leaf_directories")
        .and_then(Value::as_array)
        .expect("directory-leaves.json has a leaf_directories array");
    assert!(
        !leaves.is_empty(),
        "the leaf-bearing golden parsed to zero leaves, so nothing below could fail"
    );

    leaves
        .iter()
        .map(|leaf| {
            let declared =
                usize::try_from(u64_at(leaf, "entry_count")).expect("a count fits in a usize");
            let columns = leaf
                .get("entries_columnar")
                .expect("a leaf block has entries_columnar");
            let column = |name: &str| -> Vec<u64> {
                columns
                    .get(name)
                    .and_then(Value::as_array)
                    .unwrap_or_else(|| panic!("a leaf block has no {name} column"))
                    .iter()
                    .map(|v| v.as_u64().expect("a column holds unsigned integers"))
                    .collect()
            };
            let ids = column("tile_id");
            let offsets = column("offset");
            let lengths = column("length");
            let runs = column("run_length");
            assert_eq!(
                ids.len(),
                declared,
                "a leaf's tile_id column has {} values against a declared entry_count of \
                 {declared}",
                ids.len()
            );
            for (name, col) in [
                ("offset", &offsets),
                ("length", &lengths),
                ("run_length", &runs),
            ] {
                assert_eq!(
                    col.len(),
                    ids.len(),
                    "a leaf's {name} column is a different length from its tile_id column"
                );
            }
            OracleLeaf {
                offset_in_section: u64_at(leaf, "offset_in_leaf_section"),
                absolute_offset: u64_at(leaf, "absolute_offset"),
                compressed_length: u64_at(leaf, "compressed_length"),
                entries: (0..ids.len())
                    .map(|i| {
                        (
                            ids[i],
                            offsets[i],
                            u32::try_from(lengths[i]).expect("a length fits in a u32"),
                            u32::try_from(runs[i]).expect("a run length fits in a u32"),
                        )
                    })
                    .collect(),
            }
        })
        .collect()
}

#[test]
#[cfg_attr(miri, ignore)]
fn every_golden_archive_validates_clean() {
    let mut checked = 0;
    for (name, sha) in GOLDENS {
        let bytes = golden(name, sha);
        let report = validate_bytes(&bytes, &ValidationLimits::default())
            .unwrap_or_else(|e| panic!("{name}: the validator could not read the archive: {e}"));
        assert!(
            report.findings.is_empty(),
            "{name} is an archive the reference implementation wrote and it produced findings: \
             {:?}",
            report.findings
        );
        assert!(report.is_valid());

        let header = report.header.expect("a clean archive has a header");
        assert_eq!(
            report.tile_entries, header.tile_entries_count,
            "{name}: counted entries against the header's tile_entries_count"
        );
        assert_eq!(
            report.addressed_tiles, header.addressed_tiles_count,
            "{name}: the run lengths must sum to addressed_tiles_count"
        );
        assert_eq!(
            report.tile_contents,
            Some(header.tile_contents_count),
            "{name}: distinct entry offsets against tile_contents_count"
        );
        checked += 1;
    }
    assert_eq!(checked, 3, "all three goldens were validated");
}

#[test]
#[cfg_attr(miri, ignore)]
fn the_leaf_pointers_resolve_relative_to_the_leaf_section() {
    let bytes = golden("leaves-z0z7.pmtiles", LEAVES_GOLDEN_SHA256);
    let report = validate_bytes(&bytes, &ValidationLimits::default()).expect("the archive reads");
    assert!(report.findings.is_empty(), "{:?}", report.findings);

    let oracle = oracle_leaves();
    assert_eq!(oracle.len(), 6, "the oracle recorded six leaves");
    assert_eq!(
        report.leaves.len(),
        oracle.len(),
        "the validator found {} leaves against the oracle's {}",
        report.leaves.len(),
        oracle.len()
    );

    let header = report.header.expect("a clean archive has a header");
    assert_eq!(header.leaf_directories_offset, 334);
    assert_eq!(header.leaf_directories_length, 391);

    let mut lengths = 0u64;
    for (found, expected) in report.leaves.iter().zip(&oracle) {
        assert_eq!(
            found.offset_in_section, expected.offset_in_section,
            "a leaf pointer's relative offset"
        );
        assert_eq!(
            found.absolute_offset, expected.absolute_offset,
            "a leaf pointer resolved to the wrong place in the file"
        );
        assert_eq!(
            found.absolute_offset,
            header.leaf_directories_offset + expected.offset_in_section,
            "the base for a leaf offset is header.leaf_directories_offset"
        );
        assert_eq!(found.compressed_length, expected.compressed_length);
        assert_eq!(found.entries, expected.entries.len());
        lengths += found.compressed_length;
    }

    assert_eq!(
        lengths, header.leaf_directories_length,
        "the six leaf lengths must sum to leaf_directories_length"
    );
    assert_eq!(
        header.leaf_directories_offset + header.leaf_directories_length,
        header.tile_data_offset,
        "the leaf section ends where the tile data begins"
    );
    assert_eq!(report.tile_entries, 21844);
    assert_eq!(report.addressed_tiles, 21845);
}

#[test]
#[cfg_attr(miri, ignore)]
fn the_walked_leaf_entries_are_the_ones_go_pmtiles_decoded() {
    let bytes = golden("leaves-z0z7.pmtiles", LEAVES_GOLDEN_SHA256);
    let report = validate_bytes(
        &bytes,
        &ValidationLimits::default().with_collect_entries(true),
    )
    .expect("the archive reads");

    let oracle = oracle_leaves();
    let mut compared = 0usize;
    for (index, (found, expected)) in report.leaves.iter().zip(&oracle).enumerate() {
        let decoded = found
            .decoded
            .as_ref()
            .expect("collect_entries was asked for");
        assert_eq!(
            decoded.len(),
            expected.entries.len(),
            "leaf {index} decoded to {} entries against the oracle's {}",
            decoded.len(),
            expected.entries.len()
        );
        for (position, (got, want)) in decoded.iter().zip(&expected.entries).enumerate() {
            assert_eq!(
                (got.tile_id, got.offset, got.length, got.run_length),
                *want,
                "leaf {index} entry {position}"
            );
            compared += 1;
        }
    }
    assert_eq!(
        compared, 21844,
        "the comparison covered {compared} entries, not the whole archive"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn the_walk_counts_both_shapes_of_deduplication() {
    let report = validate_bytes(
        &golden("dupes-z0z3.pmtiles", DUPES_GOLDEN_SHA256),
        &ValidationLimits::default(),
    )
    .expect("the archive reads");
    assert!(report.findings.is_empty(), "{:?}", report.findings);
    assert_eq!(
        report.root_entries, 67,
        "entries after run-length collapsing"
    );
    assert_eq!(report.addressed_tiles, 85, "tiles the archive addresses");
    assert_eq!(report.tile_contents, Some(63), "distinct tile payloads");
}

#[test]
#[cfg_attr(miri, ignore)]
fn the_root_offset_that_walks_past_the_end_of_the_file_is_flagged() {
    let broken = with_u64(
        &golden("raster-z0z2.pmtiles", RASTER_GOLDEN_SHA256),
        OFF_ROOT_OFFSET,
        999_999,
    );
    let report = validate_bytes(&broken, &ValidationLimits::default()).expect("bytes are readable");
    assert!(
        report.findings.contains(&Finding::SectionOutOfBounds {
            section: Section::Root,
            offset: 999_999,
            length: 35,
            archive_size: 1878,
        }),
        "a root offset past the end of the file was not flagged: {:?}",
        report.findings
    );
    assert!(!report.is_valid());
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_section_whose_offset_plus_length_overflows_is_flagged() {
    let broken = with_u64(
        &with_u64(
            &golden("raster-z0z2.pmtiles", RASTER_GOLDEN_SHA256),
            OFF_ROOT_OFFSET,
            u64::MAX - 4,
        ),
        OFF_ROOT_LENGTH,
        64,
    );
    let report = validate_bytes(&broken, &ValidationLimits::default()).expect("bytes are readable");
    assert!(
        report.findings.contains(&Finding::SectionOverflow {
            section: Section::Root,
            offset: u64::MAX - 4,
            length: 64,
        }),
        "an overflowing section was not flagged: {:?}",
        report.findings
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_root_length_larger_than_the_archive_is_flagged() {
    let broken = with_u64(
        &golden("raster-z0z2.pmtiles", RASTER_GOLDEN_SHA256),
        OFF_ROOT_LENGTH,
        1 << 40,
    );
    let report = validate_bytes(&broken, &ValidationLimits::default()).expect("bytes are readable");
    assert!(
        report.findings.iter().any(|f| matches!(
            f,
            Finding::SectionOutOfBounds {
                section: Section::Root,
                ..
            }
        )),
        "{:?}",
        report.findings
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_truncated_archive_is_flagged() {
    let full = golden("raster-z0z2.pmtiles", RASTER_GOLDEN_SHA256);
    let report =
        validate_bytes(&full[..900], &ValidationLimits::default()).expect("bytes are readable");
    assert!(
        report.findings.iter().any(|f| matches!(
            f,
            Finding::SectionOutOfBounds {
                section: Section::TileData,
                ..
            }
        )),
        "a file cut off inside its tile data was not flagged: {:?}",
        report.findings
    );
    assert!(report.header.is_some(), "the header is still readable");
}

#[test]
#[cfg_attr(miri, ignore)]
fn wrong_magic_and_wrong_version_are_each_their_own_finding() {
    let mut wrong_magic = golden("raster-z0z2.pmtiles", RASTER_GOLDEN_SHA256);
    wrong_magic[..7].copy_from_slice(b"NOTPMTs");
    let report = validate_bytes(&wrong_magic, &ValidationLimits::default()).expect("readable");
    assert_eq!(
        report.findings,
        vec![Finding::BadMagic { found: *b"NOTPMTs" }],
        "a non-archive should produce exactly one finding and stop"
    );
    assert!(report.header.is_none());

    let mut wrong_version = golden("raster-z0z2.pmtiles", RASTER_GOLDEN_SHA256);
    wrong_version[7] = 2;
    let report = validate_bytes(&wrong_version, &ValidationLimits::default()).expect("readable");
    assert_eq!(
        report.findings,
        vec![Finding::UnsupportedVersion { found: 2 }],
        "PMTiles v2 shares the magic and has a completely different layout"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn an_archive_shorter_than_the_header_is_flagged() {
    let full = golden("raster-z0z2.pmtiles", RASTER_GOLDEN_SHA256);
    for len in [0usize, 1, 7, 8, 126] {
        let report = validate_bytes(&full[..len], &ValidationLimits::default()).expect("readable");
        assert_eq!(
            report.findings,
            vec![Finding::ArchiveTooShort {
                size: len as u64,
                need: 127
            }],
            "a {len}-byte input"
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_directory_that_does_not_decompress_is_a_finding_and_not_a_crash() {
    let archive = golden("raster-z0z2.pmtiles", RASTER_GOLDEN_SHA256);
    let header = Header::decode(&archive).expect("the header decodes");
    assert_eq!(header.internal_compression, Compression::Gzip);
    let broken = with_u64(&archive, OFF_ROOT_OFFSET, header.tile_data_offset);

    let report = validate_bytes(&broken, &ValidationLimits::default()).expect("readable");
    assert!(
        report.findings.iter().any(|f| matches!(
            f,
            Finding::DirectoryUnreadable {
                directory: DirectoryRef::Root,
                ..
            }
        )),
        "a root directory that is not gzip was not reported: {:?}",
        report.findings
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_leaf_pointer_outside_the_leaf_section_is_flagged() {
    let broken = with_u64(
        &golden("leaves-z0z7.pmtiles", LEAVES_GOLDEN_SHA256),
        OFF_LEAF_OFFSET,
        860,
    );
    let report = validate_bytes(&broken, &ValidationLimits::default()).expect("readable");
    assert!(
        report
            .findings
            .iter()
            .any(|f| matches!(f, Finding::LeafPointerOutOfBounds { .. })),
        "{:?}",
        report.findings
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_header_count_that_disagrees_with_the_directories_is_flagged() {
    let broken = with_u64(
        &golden("dupes-z0z3.pmtiles", DUPES_GOLDEN_SHA256),
        OFF_ADDRESSED_TILES,
        84,
    );
    let report = validate_bytes(&broken, &ValidationLimits::default()).expect("readable");
    assert!(
        report.findings.contains(&Finding::AddressedTilesMismatch {
            counted: 85,
            header: 84,
        }),
        "the run lengths sum to 85 and the header claims 84: {:?}",
        report.findings
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn overlapping_runs_are_flagged() {
    use libviprs::pmtiles::Entry;

    let entries = vec![
        Entry {
            tile_id: 0,
            offset: 0,
            length: 10,
            run_length: 5,
        },
        Entry {
            tile_id: 2,
            offset: 10,
            length: 10,
            run_length: 1,
        },
    ];
    let report = validate_bytes(
        &archive_around(&entries, &[0u8; 20]),
        &ValidationLimits::default(),
    )
    .expect("readable");
    assert!(
        report.findings.iter().any(|f| matches!(
            f,
            Finding::OverlappingRun {
                directory: DirectoryRef::Root,
                index: 1,
                ..
            }
        )),
        "two entries claiming tile 2 were not flagged: {:?}",
        report.findings
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn an_entry_pointing_outside_the_tile_data_is_flagged() {
    use libviprs::pmtiles::Entry;

    let entries = vec![Entry {
        tile_id: 0,
        offset: 0,
        length: 64,
        run_length: 1,
    }];
    let report = validate_bytes(
        &archive_around(&entries, &[0u8; 20]),
        &ValidationLimits::default(),
    )
    .expect("readable");
    assert!(
        report.findings.iter().any(|f| matches!(
            f,
            Finding::EntryOutOfTileData {
                directory: DirectoryRef::Root,
                index: 0,
                ..
            }
        )),
        "{:?}",
        report.findings
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn no_mutation_of_a_real_archive_makes_the_validator_panic() {
    let archive = golden("raster-z0z2.pmtiles", RASTER_GOLDEN_SHA256);
    let limits = ValidationLimits::default();

    let mut truncations = 0;
    for len in 0..=archive.len() {
        let report = validate_bytes(&archive[..len], &limits).expect("a slice is always readable");
        if len == archive.len() {
            assert!(report.findings.is_empty(), "the untouched archive is clean");
        }
        truncations += 1;
    }
    assert_eq!(truncations, archive.len() + 1);

    let mut flips = 0;
    for position in 0..archive.len() {
        let mut broken = archive.clone();
        broken[position] ^= 0xFF;
        let _ = validate_bytes(&broken, &limits).expect("a slice is always readable");
        flips += 1;
    }
    assert_eq!(
        flips, 1878,
        "the flip sweep covered every byte of the archive"
    );
}

fn archive_around(entries: &[libviprs::pmtiles::Entry], tile_data: &[u8]) -> Vec<u8> {
    use std::collections::BTreeSet;

    use libviprs::pmtiles::directory::serialize_entries;

    let directory = serialize_entries(entries).expect("the entries serialize");
    let mut header = Header {
        internal_compression: Compression::None,
        tile_compression: Compression::None,
        ..Header::default()
    };
    header.root_offset = 127;
    header.root_length = directory.len() as u64;
    header.metadata_offset = 127 + directory.len() as u64;
    header.metadata_length = 0;
    header.leaf_directories_offset = header.metadata_offset;
    header.leaf_directories_length = 0;
    header.tile_data_offset = header.metadata_offset;
    header.tile_data_length = tile_data.len() as u64;
    header.tile_entries_count = entries.iter().filter(|e| !e.is_leaf()).count() as u64;
    header.addressed_tiles_count = entries.iter().map(|e| u64::from(e.run_length)).sum();
    header.tile_contents_count = entries
        .iter()
        .filter(|e| !e.is_leaf())
        .map(|e| e.offset)
        .collect::<BTreeSet<u64>>()
        .len() as u64;

    let mut out = header.encode().to_vec();
    out.extend_from_slice(&directory);
    out.extend_from_slice(tile_data);
    out
}
