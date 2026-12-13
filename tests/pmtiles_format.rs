use std::io::Write;

use libviprs::pmtiles::directory::{deserialize_entries, serialize_entries};
use libviprs::pmtiles::tileid::{MAX_TILE_ID, MAX_ZOOM};
use libviprs::pmtiles::{
    Compression, Entry, FileRangeReader, Header, Metadata, PmTilesError, RangeReader, TileType,
    tileid_to_zxy, zxy_to_tileid,
};

const TILE_ID_VECTORS: &[(u8, u32, u32, u64)] = &[
    (0, 0, 0, 0),
    (1, 0, 0, 1),
    (1, 0, 1, 2),
    (1, 1, 1, 3),
    (1, 1, 0, 4),
    (2, 0, 0, 5),
    (2, 1, 0, 6),
    (2, 3, 1, 17),
    (2, 0, 3, 10),
    (3, 5, 2, 76),
    (3, 2, 5, 50),
    (5, 17, 9, 1213),
    (7, 37, 27, 7473),
    (9, 301, 178, 309_426),
    (14, 9001, 3, 335_872_411),
    (17, 83922, 44217, 20_571_255_868),
    (20, 999_983, 7, 1_461_989_237_823),
    (31, 1, 2, 1_537_228_672_809_129_314),
    (31, 2_147_483_647, 2_147_483_647, 4_611_686_018_427_387_903),
];

#[test]
fn tile_ids_match_the_published_reference_vectors() {
    for &(z, x, y, want) in TILE_ID_VECTORS {
        let got = zxy_to_tileid(z, x, y).expect("vector is inside the addressable range");
        assert_eq!(got, want, "zxy_to_tileid({z}, {x}, {y})");
        assert_eq!(
            tileid_to_zxy(want).expect("a vector id decodes"),
            (z, x, y),
            "tileid_to_zxy({want})"
        );
    }
}

#[test]
fn swapping_x_and_y_changes_the_tile_id() {
    let a = zxy_to_tileid(3, 5, 2).unwrap();
    let b = zxy_to_tileid(3, 2, 5).unwrap();
    assert_ne!(a, b, "(3,5,2) and (3,2,5) must not share a tile id");
    assert_eq!((a, b), (76, 50));
}

#[test]
fn tile_id_round_trips_over_a_sampled_grid() {
    let mut seen = std::collections::BTreeSet::new();
    for z in 0..=6u8 {
        let side = 1u32 << z;
        for y in 0..side {
            for x in 0..side {
                let id = zxy_to_tileid(z, x, y).unwrap();
                assert!(seen.insert(id), "id {id} is used twice");
                assert_eq!(tileid_to_zxy(id).unwrap(), (z, x, y));
            }
        }
    }
    assert_eq!(seen.len(), 5461, "the sweep did not visit the whole grid");
}

#[test]
fn coordinates_outside_the_addressable_range_are_refused_not_wrapped() {
    assert!(matches!(
        zxy_to_tileid(MAX_ZOOM + 1, 0, 0),
        Err(PmTilesError::ZoomOutOfRange { .. })
    ));
    assert!(matches!(
        zxy_to_tileid(3, 8, 0),
        Err(PmTilesError::CoordOutOfRange { .. })
    ));
    assert!(matches!(
        zxy_to_tileid(3, 0, 8),
        Err(PmTilesError::CoordOutOfRange { .. })
    ));
    assert!(zxy_to_tileid(3, 7, 7).is_ok());

    assert!(tileid_to_zxy(MAX_TILE_ID).is_ok());
    assert!(matches!(
        tileid_to_zxy(MAX_TILE_ID + 1),
        Err(PmTilesError::TileIdOutOfRange { .. })
    ));
}

#[test]
fn header_round_trips_through_exactly_127_bytes() {
    let header = sample_header();
    let bytes = header.encode();
    assert_eq!(bytes.len(), 127, "the v3 header is 127 bytes");
    assert_eq!(&bytes[..7], b"PMTiles");
    assert_eq!(bytes[7], 3);

    let decoded = Header::decode(&bytes).expect("a header this crate wrote decodes");
    assert_eq!(decoded, header);
}

#[test]
fn a_foreign_or_truncated_header_is_refused_with_a_typed_error() {
    let good = sample_header().encode();

    let mut bad_magic = good;
    bad_magic[0] = b'X';
    assert!(matches!(
        Header::decode(&bad_magic),
        Err(PmTilesError::BadMagic { .. })
    ));

    let mut bad_version = good;
    bad_version[7] = 4;
    assert!(matches!(
        Header::decode(&bad_version),
        Err(PmTilesError::UnsupportedVersion { .. })
    ));

    assert!(matches!(
        Header::decode(&good[..126]),
        Err(PmTilesError::ShortHeader { .. })
    ));

    assert!(Header::decode(&good).is_ok());
}

#[test]
fn a_directory_round_trips_through_the_column_oriented_form() {
    let entries = vec![
        Entry {
            tile_id: 0,
            offset: 0,
            length: 10,
            run_length: 1,
        },
        Entry {
            tile_id: 1,
            offset: 10,
            length: 20,
            run_length: 2,
        },
        Entry {
            tile_id: 5,
            offset: 100,
            length: 30,
            run_length: 0,
        },
    ];

    let bytes = serialize_entries(&entries).expect("a directory this small serializes");
    let back = deserialize_entries(&bytes).expect("what this crate wrote, it reads");
    assert_eq!(back, entries);
}

#[test]
fn metadata_carries_the_namespaced_libviprs_object() {
    let json = sample_metadata_json();
    let meta = Metadata::from_json(json.as_bytes()).expect("the sample metadata parses");
    let vnd = meta
        .vnd_libviprs
        .as_ref()
        .expect("the libviprs namespace survives a parse");
    assert_eq!(vnd.coordinate_convention, "zxy");
    assert!(vnd.libviprs_meta_version >= 1);

    let out = meta.to_json().expect("metadata re-serialises");
    let text = String::from_utf8(out).unwrap();
    assert!(
        text.contains("\"vnd.libviprs\""),
        "the namespaced key must survive a round trip, got: {text}"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn file_range_reader_returns_exactly_the_bytes_asked_for() {
    let mut file = tempfile::NamedTempFile::new().expect("temp file");
    let payload: Vec<u8> = (0..=255u8).collect();
    file.write_all(&payload).expect("write");
    file.flush().expect("flush");

    let reader = FileRangeReader::open(file.path()).expect("open");
    assert_eq!(reader.size().unwrap(), Some(256));

    assert_eq!(reader.read_range(0, 4).unwrap(), &payload[0..4]);
    assert_eq!(reader.read_range(200, 56).unwrap(), &payload[200..256]);
    assert_eq!(reader.read_range(255, 1).unwrap(), vec![255]);
    assert!(reader.read_range(0, 0).unwrap().is_empty());

    assert!(reader.read_range(250, 10).is_err());
    assert!(reader.read_range(256, 1).is_err());
    assert_eq!(reader.read_range(246, 10).unwrap().len(), 10);
}

#[test]
#[cfg_attr(miri, ignore)]
fn range_reader_is_object_safe() {
    let mut file = tempfile::NamedTempFile::new().expect("temp file");
    file.write_all(b"PMTiles").expect("write");
    file.flush().expect("flush");

    let boxed: Box<dyn RangeReader> = Box::new(FileRangeReader::open(file.path()).expect("open"));
    assert_eq!(boxed.read_range(0, 7).unwrap(), b"PMTiles");
}

#[deny(unreachable_patterns)]
#[allow(dead_code)]
fn assert_tile_type_non_exhaustive(v: &TileType) {
    match v {
        TileType::Unknown => {}
        TileType::Mvt => {}
        TileType::Png => {}
        TileType::Jpeg => {}
        TileType::Webp => {}
        TileType::Avif => {}
        _ => {}
    }
}

#[deny(unreachable_patterns)]
#[allow(dead_code)]
fn assert_compression_non_exhaustive(v: &Compression) {
    match v {
        Compression::Unknown => {}
        Compression::None => {}
        Compression::Gzip => {}
        Compression::Brotli => {}
        Compression::Zstd => {}
        _ => {}
    }
}

#[deny(unreachable_patterns)]
#[allow(dead_code)]
fn assert_pmtiles_error_non_exhaustive(v: &PmTilesError) {
    match v {
        PmTilesError::Io(_) => {}
        PmTilesError::BadMagic { .. } => {}
        PmTilesError::UnsupportedVersion { .. } => {}
        PmTilesError::ShortHeader { .. } => {}
        _ => {}
    }
}

fn sample_header() -> Header {
    Header {
        root_offset: 127,
        root_length: 301,
        metadata_offset: 428,
        metadata_length: 902,
        leaf_directories_offset: 1330,
        leaf_directories_length: 4096,
        tile_data_offset: 5426,
        tile_data_length: 9_876_543_210,
        addressed_tiles_count: 71,
        tile_entries_count: 53,
        tile_contents_count: 47,
        clustered: true,
        internal_compression: Compression::Gzip,
        tile_compression: Compression::None,
        tile_type: TileType::Webp,
        min_zoom: 3,
        max_zoom: 17,
        min_lon_e7: -123_456_789,
        min_lat_e7: -45_678_901,
        max_lon_e7: 109_876_543,
        max_lat_e7: 78_901_234,
        center_zoom: 11,
        center_lon_e7: -12_345_678,
        center_lat_e7: 87_654_321,
    }
}

fn sample_metadata_json() -> String {
    r#"{
      "name": "drawing",
      "vnd.libviprs": {
        "libviprs_meta_version": 1,
        "libviprs_version": "0.4.0",
        "coordinate_convention": "zxy",
        "source": {
          "width": 4001,
          "height": 2999,
          "pixel_format": "rgb8"
        },
        "generation": {
          "tile_size": 512,
          "overlap": 1,
          "layout": "xyz",
          "format": { "kind": "png" },
          "concurrency": 7,
          "background_rgb": [1, 2, 3],
          "blank_strategy": { "kind": "emit" }
        }
      }
    }"#
    .to_string()
}

#[path = "common/pmtiles_oracle.rs"]
mod oracle;

use libviprs::pmtiles::header::HEADER_BYTES;

const DECOMPRESS_CEILING: usize = 1 << 20;

#[test]
#[cfg_attr(miri, ignore)]
fn the_oracle_tile_id_vectors_are_the_file_this_suite_was_pinned_against() {
    let vectors = oracle::tileid_vectors();

    let sections = [
        "first_and_last_of_level",
        "orientation_boundaries",
        "off_grid",
        "hilbert_order_z2",
        "hilbert_order_z3",
        "convention_discriminators",
    ];
    let mut distinct = std::collections::BTreeSet::new();
    for section in sections {
        for row in oracle::tile_id_rows(&vectors, section) {
            distinct.insert((row.z, row.x, row.y, row.tile_id));
        }
    }
    assert_eq!(
        oracle::tile_id_rows(&vectors, "out_of_range_observations").len(),
        10,
        "the out-of-range rows are still ten, so 162 + 10 is still 172"
    );

    let declared = oracle::declared_count(&vectors, "distinct_zxy_to_tileid_pairs");
    assert_eq!(
        distinct.len(),
        declared,
        "the file declares {declared} distinct pairs and the parse found {}",
        distinct.len()
    );
    assert_eq!(
        declared, 162,
        "the pinned vector file has 162 distinct pairs"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn the_twelve_convention_discriminators_from_the_oracle_hold() {
    let vectors = oracle::tileid_vectors();
    let rows = oracle::tile_id_rows(&vectors, "convention_discriminators");
    assert_eq!(rows.len(), 12, "the discriminating set is twelve rows");

    for row in &rows {
        assert!(
            row.roundtrip_ok,
            "({}, {}, {}) is a discriminator, so the oracle must round-trip it",
            row.z, row.x, row.y
        );
        assert_eq!(
            zxy_to_tileid(row.z, row.x, row.y).expect("a discriminator is addressable"),
            row.tile_id,
            "zxy_to_tileid({}, {}, {})",
            row.z,
            row.x,
            row.y
        );
        assert_eq!(
            tileid_to_zxy(row.tile_id).expect("a discriminator id decodes"),
            (row.z, row.x, row.y),
            "tileid_to_zxy({})",
            row.tile_id
        );
    }

    let by_coord: std::collections::BTreeMap<(u8, u32, u32), u64> =
        rows.iter().map(|r| ((r.z, r.x, r.y), r.tile_id)).collect();
    let mut swapped = 0;
    for (&(z, x, y), &id) in &by_coord {
        if let Some(&other) = by_coord.get(&(z, y, x))
            && x != y
        {
            assert_ne!(id, other, "({z},{x},{y}) and ({z},{y},{x}) share an id");
            swapped += 1;
        }
    }
    assert_eq!(swapped, 6, "three swapped pairs, seen from both ends");
}

#[test]
#[cfg_attr(miri, ignore)]
fn the_structural_oracle_rows_hold() {
    let vectors = oracle::tileid_vectors();
    let mut checked = 0;
    for section in ["first_and_last_of_level", "orientation_boundaries"] {
        for row in oracle::tile_id_rows(&vectors, section) {
            assert_eq!(
                zxy_to_tileid(row.z, row.x, row.y).expect("a structural row is addressable"),
                row.tile_id,
                "{section}: zxy_to_tileid({}, {}, {})",
                row.z,
                row.x,
                row.y
            );
            assert_eq!(
                tileid_to_zxy(row.tile_id).expect("a structural id decodes"),
                (row.z, row.x, row.y),
                "{section}: tileid_to_zxy({})",
                row.tile_id
            );
            checked += 1;
        }
    }
    assert_eq!(checked, 32 + 44, "the structural sweep lost rows");
}

#[test]
#[cfg_attr(miri, ignore)]
fn the_off_grid_oracle_rows_hold() {
    let vectors = oracle::tileid_vectors();
    let rows = oracle::tile_id_rows(&vectors, "off_grid");
    assert_eq!(rows.len(), 17, "the off-grid section is seventeen rows");
    for row in &rows {
        assert_eq!(
            zxy_to_tileid(row.z, row.x, row.y).expect("an off-grid row is addressable"),
            row.tile_id,
            "zxy_to_tileid({}, {}, {})",
            row.z,
            row.x,
            row.y
        );
        assert_eq!(
            tileid_to_zxy(row.tile_id).expect("an off-grid id decodes"),
            (row.z, row.x, row.y),
            "tileid_to_zxy({})",
            row.tile_id
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn the_enumerated_low_zoom_orders_are_hilbert_and_not_z_order() {
    let vectors = oracle::tileid_vectors();
    let mut checked = 0;
    for (section, first) in [("hilbert_order_z2", 5u64), ("hilbert_order_z3", 21)] {
        let rows = oracle::tile_id_rows(&vectors, section);
        for (index, row) in rows.iter().enumerate() {
            assert_eq!(
                row.tile_id,
                first + index as u64,
                "{section} is supposed to be in id order"
            );
            assert_eq!(
                zxy_to_tileid(row.z, row.x, row.y).expect("addressable"),
                row.tile_id,
                "{section}: zxy_to_tileid({}, {}, {})",
                row.z,
                row.x,
                row.y
            );
            assert_eq!(
                tileid_to_zxy(row.tile_id).expect("decodes"),
                (row.z, row.x, row.y),
                "{section}: tileid_to_zxy({})",
                row.tile_id
            );
            checked += 1;
        }
    }
    assert_eq!(checked, 16 + 64, "the enumerated sweep lost rows");
}

#[test]
#[cfg_attr(miri, ignore)]
fn the_oracle_level_bases_are_where_each_zoom_starts_and_ends() {
    let vectors = oracle::tileid_vectors();
    let rows = vectors["level_bases"]
        .as_array()
        .expect("level_bases is an array");
    assert_eq!(
        rows.len(),
        oracle::declared_count(&vectors, "level_bases"),
        "level_bases lost rows in the parse"
    );

    for row in rows {
        let z = u8::try_from(row["z"].as_u64().expect("z")).expect("a zoom fits in a u8");
        let first = row["first_tile_id"].as_u64().expect("first_tile_id");
        let last = row["last_tile_id"].as_u64().expect("last_tile_id");
        let count = row["tile_count"].as_u64().expect("tile_count");

        assert_eq!(
            zxy_to_tileid(z, 0, 0).expect("(z, 0, 0) is addressable"),
            first,
            "zoom {z} starts at the wrong id"
        );
        assert_eq!(last - first + 1, count, "zoom {z}'s own arithmetic");
        assert_eq!(
            count,
            1u64 << (2 * u32::from(z)),
            "zoom {z} holds 4^z tiles"
        );
        let (dz, _, _) = tileid_to_zxy(last).expect("the last id of a level decodes");
        assert_eq!(dz, z, "the last id of zoom {z} decodes into another zoom");
        if z < 31 {
            let (nz, _, _) = tileid_to_zxy(last + 1).expect("the next id decodes");
            assert_eq!(nz, z + 1, "the id after zoom {z} is not zoom {}", z + 1);
        }
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn the_rows_go_pmtiles_masks_are_refused_by_name() {
    let vectors = oracle::tileid_vectors();
    let rows = oracle::tile_id_rows(&vectors, "out_of_range_observations");
    assert_eq!(rows.len(), 10, "the out-of-range observations are ten rows");

    let mut zoom_refusals = 0;
    let mut coord_refusals = 0;
    for row in &rows {
        assert!(
            !row.roundtrip_ok,
            "({}, {}, {}) is supposed to be a row the reference mangles",
            row.z, row.x, row.y
        );
        match zxy_to_tileid(row.z, row.x, row.y) {
            Err(PmTilesError::ZoomOutOfRange { zoom, max }) => {
                assert_eq!(zoom, row.z);
                assert_eq!(max, MAX_ZOOM);
                zoom_refusals += 1;
            }
            Err(PmTilesError::CoordOutOfRange { z, x, y, side }) => {
                assert_eq!((z, x, y), (row.z, row.x, row.y));
                assert_eq!(side, 1u64 << row.z);
                coord_refusals += 1;
            }
            other => panic!(
                "({}, {}, {}) must be refused by name, not answered; go-pmtiles masks it to {}. Got {other:?}",
                row.z, row.x, row.y, row.tile_id
            ),
        }
    }
    assert_eq!(
        zoom_refusals, 4,
        "four of the ten rows are out-of-range zooms"
    );
    assert_eq!(
        coord_refusals, 6,
        "six of the ten rows are out-of-range coordinates"
    );

    let mut substituted = 0;
    let mut unaddressable = 0;
    for row in &rows {
        if row.z > MAX_ZOOM {
            assert!(
                matches!(
                    tileid_to_zxy(row.tile_id),
                    Err(PmTilesError::TileIdOutOfRange { .. })
                ),
                "the id go-pmtiles saturates to ({}) is not addressable",
                row.tile_id
            );
            unaddressable += 1;
            continue;
        }
        let (rz, rx, ry) = row.roundtrip;
        let (rz, rx, ry) = (rz as u8, rx as u32, ry as u32);
        assert_eq!(
            zxy_to_tileid(rz, rx, ry).expect("the substituted tile is a real tile"),
            row.tile_id,
            "({rz}, {rx}, {ry}) is the tile go-pmtiles answered with, and it must address"
        );
        substituted += 1;
    }
    assert_eq!(
        substituted, 6,
        "the substituted-tile control ran on the wrong number of rows"
    );
    assert_eq!(
        unaddressable, 4,
        "four rows saturate the zoom rather than mask a coordinate"
    );

    let mut answered = 0;
    for section in ["first_and_last_of_level", "orientation_boundaries"] {
        for row in oracle::tile_id_rows(&vectors, section) {
            assert_eq!(
                zxy_to_tileid(row.z, row.x, row.y).expect("a live oracle row still answers"),
                row.tile_id
            );
            answered += 1;
        }
    }
    assert_eq!(
        answered,
        32 + 44,
        "the positive control ran on nothing like the whole file"
    );
}

fn golden_sha256(name: &str) -> &'static str {
    match name {
        "raster-z0z2.pmtiles" => oracle::RASTER_GOLDEN_SHA256,
        "dupes-z0z3.pmtiles" => oracle::DUPES_GOLDEN_SHA256,
        "leaves-z0z7.pmtiles" => oracle::LEAVES_GOLDEN_SHA256,
        "distinct-z0z7.pmtiles" => oracle::DISTINCT_GOLDEN_SHA256,
        other => panic!("no pinned sha256 for the golden {other:?}"),
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn every_golden_header_decodes_and_re_encodes_byte_for_byte() {
    let vectors = oracle::header_vectors();
    let archives = vectors["archives"]
        .as_object()
        .expect("header.json has an archives object");
    assert_eq!(archives.len(), 4, "four goldens are pinned");

    let mut checked = 0;
    for (name, entry) in archives {
        let hex = entry["header_bytes_hex"]
            .as_str()
            .expect("header_bytes_hex is a string");
        let bytes = oracle::unhex(hex);
        assert_eq!(
            bytes.len(),
            HEADER_BYTES,
            "{name}'s header is not 127 bytes"
        );

        let archive = oracle::golden(name, golden_sha256(name));
        assert_eq!(
            archive.len() as u64,
            entry["golden_size"].as_u64().expect("golden_size"),
            "{name} is not the size the vectors say"
        );
        assert_eq!(
            &archive[..HEADER_BYTES],
            &bytes[..],
            "{name}'s first 127 bytes are not the header the vectors carry"
        );

        let header = Header::decode(&bytes).expect("a real archive's header decodes");
        let want = &entry["decoded_by_pmtiles_DeserializeHeader"];

        let u64_field = |key: &str| want[key].as_u64().unwrap_or_else(|| panic!("{name}.{key}"));
        let i64_field = |key: &str| want[key].as_i64().unwrap_or_else(|| panic!("{name}.{key}"));

        assert_eq!(header.root_offset, u64_field("root_offset"), "{name}");
        assert_eq!(header.root_length, u64_field("root_length"), "{name}");
        assert_eq!(
            header.metadata_offset,
            u64_field("metadata_offset"),
            "{name}"
        );
        assert_eq!(
            header.metadata_length,
            u64_field("metadata_length"),
            "{name}"
        );
        assert_eq!(
            header.leaf_directories_offset,
            u64_field("leaf_directory_offset"),
            "{name}"
        );
        assert_eq!(
            header.leaf_directories_length,
            u64_field("leaf_directory_length"),
            "{name}"
        );
        assert_eq!(
            header.tile_data_offset,
            u64_field("tile_data_offset"),
            "{name}"
        );
        assert_eq!(
            header.tile_data_length,
            u64_field("tile_data_length"),
            "{name}"
        );
        assert_eq!(
            header.addressed_tiles_count,
            u64_field("addressed_tiles_count"),
            "{name}"
        );
        assert_eq!(
            header.tile_entries_count,
            u64_field("tile_entries_count"),
            "{name}"
        );
        assert_eq!(
            header.tile_contents_count,
            u64_field("tile_contents_count"),
            "{name}"
        );
        assert_eq!(
            header.clustered,
            want["clustered"].as_bool().expect("clustered"),
            "{name}"
        );
        assert_eq!(
            header.internal_compression,
            Compression::from_byte(u64_field("internal_compression") as u8),
            "{name}"
        );
        assert_eq!(
            header.tile_compression,
            Compression::from_byte(u64_field("tile_compression") as u8),
            "{name}"
        );
        assert_eq!(
            header.tile_type,
            TileType::from_byte(u64_field("tile_type") as u8),
            "{name}"
        );
        assert_eq!(header.min_zoom, u64_field("min_zoom") as u8, "{name}");
        assert_eq!(header.max_zoom, u64_field("max_zoom") as u8, "{name}");
        assert_eq!(header.center_zoom, u64_field("center_zoom") as u8, "{name}");
        assert_eq!(
            i64::from(header.min_lon_e7),
            i64_field("min_lon_e7"),
            "{name}"
        );
        assert_eq!(
            i64::from(header.min_lat_e7),
            i64_field("min_lat_e7"),
            "{name}"
        );
        assert_eq!(
            i64::from(header.max_lon_e7),
            i64_field("max_lon_e7"),
            "{name}"
        );
        assert_eq!(
            i64::from(header.max_lat_e7),
            i64_field("max_lat_e7"),
            "{name}"
        );
        assert_eq!(
            i64::from(header.center_lon_e7),
            i64_field("center_lon_e7"),
            "{name}"
        );
        assert_eq!(
            i64::from(header.center_lat_e7),
            i64_field("center_lat_e7"),
            "{name}"
        );

        assert_ne!(
            header.min_lon_e7, 0,
            "{name}'s bounds are all zero, so this archive cannot settle the endianness"
        );
        assert_ne!(
            header.max_lat_e7, 0,
            "{name}'s bounds are all zero, so this archive cannot settle the endianness"
        );

        assert_eq!(
            header.encode().to_vec(),
            bytes,
            "{name} does not re-encode to the reference's bytes"
        );
        checked += 1;
    }
    assert_eq!(
        checked, 4,
        "the header sweep did not visit all four goldens"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn the_golden_root_directories_decode_and_re_serialise_byte_for_byte() {
    let vectors = oracle::directory_vectors();
    let archives = vectors["archives"]
        .as_object()
        .expect("directory.json has an archives object");
    assert_eq!(archives.len(), 2, "two flat goldens are pinned here");

    let mut checked = 0;
    for (name, entry) in archives {
        let root = &entry["root_directory"];
        let raw = oracle::unhex(root["raw_gzip_hex"].as_str().expect("raw_gzip_hex"));
        let plain = oracle::unhex(root["decompressed_hex"].as_str().expect("decompressed_hex"));
        assert_eq!(
            plain.len() as u64,
            root["decompressed_len"].as_u64().expect("decompressed_len"),
            "{name}: the decompressed hex is not the length the vectors say"
        );

        let archive = oracle::golden(name, golden_sha256(name));
        let at = root["absolute_offset"].as_u64().expect("absolute_offset") as usize;
        let len = root["compressed_length"]
            .as_u64()
            .expect("compressed_length") as usize;
        assert_eq!(
            &archive[at..at + len],
            &raw[..],
            "{name}: the archive's root directory bytes are not the ones the vectors carry"
        );
        assert_eq!(
            at as u64,
            entry["header_root_offset"]
                .as_u64()
                .expect("header_root_offset"),
            "{name}: the root directory is not where the header says"
        );

        assert_eq!(
            Compression::Gzip
                .decompress(&raw, DECOMPRESS_CEILING)
                .expect("a real archive's root directory decompresses"),
            plain,
            "{name}: gunzip did not reproduce the reference's plain bytes"
        );

        let entries = deserialize_entries(&plain).expect("a real archive's root directory parses");
        let want = root["entries"].as_array().expect("entries is an array");
        assert_eq!(
            entries.len(),
            want.len(),
            "{name}: entry count disagrees with the vectors"
        );
        assert_eq!(
            entries.len() as u64,
            root["entry_count"].as_u64().expect("entry_count"),
            "{name}: entry count disagrees with the file's own count"
        );
        assert_eq!(
            entries.len() as u64,
            entry["header_tile_entries_count"]
                .as_u64()
                .expect("header_tile_entries_count"),
            "{name}: entry count disagrees with the header"
        );

        for (index, (got, expected)) in entries.iter().zip(want).enumerate() {
            assert_eq!(
                *got,
                Entry {
                    tile_id: expected["tile_id"].as_u64().expect("tile_id"),
                    offset: expected["offset"].as_u64().expect("offset"),
                    length: expected["length"].as_u64().expect("length") as u32,
                    run_length: expected["run_length"].as_u64().expect("run_length") as u32,
                },
                "{name}: entry {index}"
            );
        }

        let addressed: u64 = entries.iter().map(|e| u64::from(e.run_length)).sum();
        assert_eq!(
            addressed,
            entry["header_addressed_tiles_count"]
                .as_u64()
                .expect("header_addressed_tiles_count"),
            "{name}: the run lengths do not sum to the addressed tile count"
        );
        let distinct: std::collections::BTreeSet<u64> = entries.iter().map(|e| e.offset).collect();
        assert_eq!(
            distinct.len() as u64,
            entry["header_tile_contents_count"]
                .as_u64()
                .expect("header_tile_contents_count"),
            "{name}: the distinct offsets do not count the tile contents"
        );

        assert!(
            root["reserialize_roundtrip_ok"]
                .as_bool()
                .expect("reserialize_roundtrip_ok"),
            "{name}: the vectors do not claim these bytes are a serializer target"
        );
        assert_eq!(
            serialize_entries(&entries).expect("the entries serialise"),
            plain,
            "{name}: this crate's serializer does not reproduce the reference's bytes"
        );
        checked += 1;
    }
    assert_eq!(checked, 2, "the directory sweep did not visit both goldens");
}

#[test]
#[cfg_attr(miri, ignore)]
fn the_dupes_golden_carries_both_shapes_of_deduplication() {
    let vectors = oracle::directory_vectors();
    let entry = &vectors["archives"]["dupes-z0z3.pmtiles"];
    let plain = oracle::unhex(
        entry["root_directory"]["decompressed_hex"]
            .as_str()
            .expect("decompressed_hex"),
    );
    let entries = deserialize_entries(&plain).expect("the dupes root directory parses");

    let runs: std::collections::BTreeSet<u32> = entries.iter().map(|e| e.run_length).collect();
    assert_eq!(
        runs,
        [1u32, 4, 16].into_iter().collect(),
        "the run lengths are not the three the oracle measured"
    );
    assert!(entries.len() < 85, "nothing collapsed into a run at all");

    let shared: Vec<(usize, u64)> = entries
        .iter()
        .enumerate()
        .filter(|(_, e)| e.offset == 148)
        .map(|(i, e)| (i, e.tile_id))
        .collect();
    assert_eq!(
        shared,
        vec![(3, 21), (31, 49), (45, 63), (58, 76)],
        "offset 148 is not shared by the four non-adjacent entries"
    );
    for (index, _) in &shared {
        assert_eq!(
            entries[*index].run_length, 1,
            "a shared-offset entry is a run"
        );
    }

    assert!(
        entries[2].offset < entries[1].offset,
        "the golden has lost its backwards offset jump"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn the_leaf_golden_decodes_and_re_serialises_every_one_of_its_six_leaves() {
    let vectors = oracle::directory_leaves_vectors();
    let header_v = &vectors["header"];
    let leaf_section_offset = header_v["leaf_directory_offset"].as_u64().expect("offset");
    let leaf_section_length = header_v["leaf_directory_length"].as_u64().expect("length");
    let tile_data_offset = header_v["tile_data_offset"]
        .as_u64()
        .expect("tile_data_offset");
    let tile_data_length = header_v["tile_data_length"]
        .as_u64()
        .expect("tile_data_length");
    let archive = oracle::golden("leaves-z0z7.pmtiles", oracle::LEAVES_GOLDEN_SHA256);

    let root = &vectors["root_directory"];
    let root_plain = oracle::unhex(root["decompressed_hex"].as_str().expect("decompressed_hex"));
    let pointers = deserialize_entries(&root_plain).expect("the leaf golden's root parses");
    assert_eq!(pointers.len(), 6, "the root is six leaf pointers");
    for (index, pointer) in pointers.iter().enumerate() {
        assert_eq!(
            pointer.run_length, 0,
            "root entry {index} is not a leaf pointer"
        );
        assert!(
            pointer.is_leaf(),
            "root entry {index} does not report as a leaf"
        );
    }
    assert_eq!(
        serialize_entries(&pointers).expect("the pointers serialise"),
        root_plain,
        "the root of the leaf golden does not re-serialise to the reference's bytes"
    );

    let leaves = vectors["leaf_directories"]
        .as_array()
        .expect("leaf_directories is an array");
    assert_eq!(leaves.len(), 6, "six leaves");

    let mut total_entries = 0usize;
    let mut lengths_sum = 0u64;
    let mut tile_offsets = std::collections::BTreeSet::new();
    for (index, leaf) in leaves.iter().enumerate() {
        let relative = leaf["offset_in_leaf_section"]
            .as_u64()
            .expect("relative offset");
        let absolute = leaf["absolute_offset"].as_u64().expect("absolute offset");
        let compressed = leaf["compressed_length"]
            .as_u64()
            .expect("compressed_length");

        assert_eq!(
            pointers[index].offset, relative,
            "leaf {index}: the pointer does not carry the section-relative offset"
        );
        assert_eq!(
            leaf_section_offset + relative,
            absolute,
            "leaf {index}: section offset plus relative offset is not the absolute offset"
        );
        assert_eq!(
            u64::from(pointers[index].length),
            compressed,
            "leaf {index}: the pointer's length is not the leaf's compressed length"
        );

        let raw = oracle::unhex(leaf["raw_gzip_hex"].as_str().expect("raw_gzip_hex"));
        let plain = oracle::unhex(leaf["decompressed_hex"].as_str().expect("decompressed_hex"));
        assert_eq!(
            &archive[absolute as usize..(absolute + compressed) as usize],
            &raw[..],
            "leaf {index}: the archive does not hold these bytes there"
        );
        assert_eq!(
            Compression::Gzip
                .decompress(&raw, DECOMPRESS_CEILING)
                .expect("a leaf decompresses"),
            plain,
            "leaf {index}: gunzip did not reproduce the reference's plain bytes"
        );

        let entries = deserialize_entries(&plain).expect("a leaf parses");
        let columnar = &leaf["entries_columnar"];
        let ids = columnar["tile_id"].as_array().expect("tile_id column");
        let offsets = columnar["offset"].as_array().expect("offset column");
        let lengths = columnar["length"].as_array().expect("length column");
        let runs = columnar["run_length"]
            .as_array()
            .expect("run_length column");
        assert_eq!(
            entries.len(),
            leaf["entry_count"].as_u64().expect("entry_count") as usize,
            "leaf {index}: entry count"
        );
        assert_eq!(entries.len(), ids.len(), "leaf {index}: id column length");

        for (position, got) in entries.iter().enumerate() {
            assert_eq!(
                *got,
                Entry {
                    tile_id: ids[position].as_u64().expect("tile_id"),
                    offset: offsets[position].as_u64().expect("offset"),
                    length: lengths[position].as_u64().expect("length") as u32,
                    run_length: runs[position].as_u64().expect("run_length") as u32,
                },
                "leaf {index}: entry {position}"
            );
            assert_ne!(
                got.run_length, 0,
                "leaf {index}: entry {position} is a leaf pointer inside a leaf"
            );
            assert!(
                got.offset + u64::from(got.length) <= tile_data_length,
                "leaf {index}: entry {position} runs past the tile data section"
            );
            tile_offsets.insert(got.offset);
        }

        assert_eq!(
            serialize_entries(&entries).expect("a leaf serialises"),
            plain,
            "leaf {index}: this crate's serializer does not reproduce the reference's bytes"
        );

        total_entries += entries.len();
        lengths_sum += compressed;
    }

    assert_eq!(
        total_entries as u64,
        header_v["tile_entries_count"]
            .as_u64()
            .expect("tile_entries_count"),
        "the six leaves do not hold the header's entry count"
    );
    assert_eq!(total_entries, 21844, "21844 entries over six leaves");
    assert_eq!(
        lengths_sum, leaf_section_length,
        "the six leaf lengths do not sum to the leaf section length"
    );
    assert_eq!(
        leaf_section_offset + leaf_section_length,
        tile_data_offset,
        "the leaf section does not end where the tile data begins"
    );
    assert_eq!(
        tile_offsets.iter().copied().collect::<Vec<u64>>(),
        vec![0, 72],
        "the leaf tile entries do not point at the two payloads"
    );
    assert_eq!(
        header_v["tile_contents_count"]
            .as_u64()
            .expect("tile_contents_count"),
        2,
        "the archive is supposed to hold two distinct payloads"
    );
}

#[test]
fn issue_1328_geo_transform_json_shape_is_pinned_and_older_archives_still_parse() {
    let old = r#"{"vnd.libviprs":{"libviprs_meta_version":1,"libviprs_version":"1.0.0","coordinate_convention":"zxy"}}"#;
    let meta = Metadata::from_json(old.as_bytes()).expect("old metadata parses");
    assert!(
        meta.vnd_libviprs
            .expect("namespace")
            .geo_transform
            .is_none()
    );

    let new = r#"{"vnd.libviprs":{"libviprs_meta_version":1,"libviprs_version":"1.0.0","coordinate_convention":"zxy","geo_transform":{"coefficients":[0.5,0.0,100.0,0.0,-0.5,200.0],"pixel_origin":"corner"}}}"#;
    let meta = Metadata::from_json(new.as_bytes()).expect("new metadata parses");
    let geo = meta
        .vnd_libviprs
        .as_ref()
        .unwrap()
        .geo_transform
        .as_ref()
        .unwrap();
    assert_eq!(geo.coefficients, [0.5, 0.0, 100.0, 0.0, -0.5, 200.0]);
    assert_eq!(geo.pixel_origin, libviprs::PixelOrigin::Corner);
    let again = String::from_utf8(meta.to_json().unwrap()).unwrap();
    assert!(again.contains(r#""geo_transform":{"coefficients":[0.5,0.0,100.0,0.0,-0.5,200.0],"pixel_origin":"corner"}"#), "{again}");

    let odd = new.replace("corner", "somewhere");
    assert!(Metadata::from_json(odd.as_bytes()).is_err());
}
