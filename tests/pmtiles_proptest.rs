use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

use libviprs::pmtiles::directory::{deserialize_entries, push_entry, serialize_entries};
use libviprs::pmtiles::tileid::{MAX_TILE_ID, MAX_ZOOM, first_tileid_of_zoom};
use libviprs::pmtiles::varint::{MAX_UVARINT_LEN, decode_uvarint, encode_uvarint, uvarint_len};
use libviprs::pmtiles::{
    Compression, Entry, Header, PmTilesError, TileType, tileid_to_zxy, zxy_to_tileid,
};
use proptest::prelude::*;

const CHEAP_CASES: u32 = 4096;

const STRUCTURAL_CASES: u32 = 512;

const MAX_GENERATED_ENTRIES: usize = 64;

fn config(cases: u32) -> ProptestConfig {
    ProptestConfig {
        cases,
        failure_persistence: None,
        ..ProptestConfig::default()
    }
}

static TILEID_CASES: AtomicUsize = AtomicUsize::new(0);
static TILEID_ZOOMS: AtomicU32 = AtomicU32::new(0);

#[test]
fn zxy_and_tileid_are_inverses() {
    proptest!(
        config(CHEAP_CASES),
        |(z in 0u8..=MAX_ZOOM, raw_x in any::<u32>(), raw_y in any::<u32>())| {
            TILEID_CASES.fetch_add(1, Ordering::Relaxed);
            TILEID_ZOOMS.fetch_or(1u32 << z, Ordering::Relaxed);

            let side = 1u64 << z;
            let x = u32::try_from(u64::from(raw_x) % side).unwrap();
            let y = u32::try_from(u64::from(raw_y) % side).unwrap();

            let id = zxy_to_tileid(z, x, y).unwrap();
            prop_assert!(id <= MAX_TILE_ID);
            prop_assert!(id >= first_tileid_of_zoom(z).unwrap(), "id {} is below its level's base", id);
            prop_assert_eq!(tileid_to_zxy(id).unwrap(), (z, x, y));

            if x + 1 < u32::try_from(side).unwrap_or(u32::MAX) {
                prop_assert_ne!(zxy_to_tileid(z, x + 1, y).unwrap(), id);
            }
        }
    );

    let cases = TILEID_CASES.load(Ordering::Relaxed);
    assert!(
        cases >= CHEAP_CASES as usize,
        "the property body ran {cases} times against a configured \
         {CHEAP_CASES}, so most of it was never exercised"
    );
    let zooms = TILEID_ZOOMS.load(Ordering::Relaxed).count_ones();
    assert!(
        zooms >= 16,
        "only {zooms} distinct zoom levels were generated out of 32, so the \
         strategy has collapsed and the property covers a sliver of the space"
    );
}

static ID_CASES: AtomicUsize = AtomicUsize::new(0);

#[test]
fn every_addressable_tile_id_decodes_and_re_encodes() {
    proptest!(
        config(CHEAP_CASES),
        |(id in 0u64..=MAX_TILE_ID)| {
            ID_CASES.fetch_add(1, Ordering::Relaxed);
            let (z, x, y) = tileid_to_zxy(id).unwrap();
            prop_assert!(z <= MAX_ZOOM);
            let side = 1u64 << z;
            prop_assert!(u64::from(x) < side, "x {} escaped the grid of zoom {}", x, z);
            prop_assert!(u64::from(y) < side, "y {} escaped the grid of zoom {}", y, z);
            prop_assert_eq!(zxy_to_tileid(z, x, y).unwrap(), id);
        }
    );
    assert!(ID_CASES.load(Ordering::Relaxed) >= CHEAP_CASES as usize);
}

static REFUSAL_CASES: AtomicUsize = AtomicUsize::new(0);

#[test]
fn coordinates_outside_the_grid_are_always_refused() {
    proptest!(
        config(CHEAP_CASES),
        |(z in 0u8..=MAX_ZOOM, over in 0u32..1024, swap in any::<bool>())| {
            REFUSAL_CASES.fetch_add(1, Ordering::Relaxed);
            let side = 1u64 << z;
            let Ok(outside) = u32::try_from(side + u64::from(over)) else {
                return Ok(());
            };
            let (x, y) = if swap { (outside, 0) } else { (0, outside) };
            prop_assert!(
                matches!(
                    zxy_to_tileid(z, x, y),
                    Err(PmTilesError::CoordOutOfRange { .. })
                ),
                "({}, {}, {}) was not refused; the reference folds it into a \
                 different valid tile instead", z, x, y
            );
        }
    );
    assert!(REFUSAL_CASES.load(Ordering::Relaxed) >= CHEAP_CASES as usize);
}

static ZOOM_REFUSAL_CASES: AtomicUsize = AtomicUsize::new(0);

#[test]
fn zooms_and_ids_past_the_addressable_range_are_always_refused() {
    proptest!(
        config(CHEAP_CASES),
        |(z in (MAX_ZOOM + 1)..=u8::MAX, id in (MAX_TILE_ID + 1)..=u64::MAX)| {
            ZOOM_REFUSAL_CASES.fetch_add(1, Ordering::Relaxed);
            prop_assert!(
                matches!(
                    zxy_to_tileid(z, 0, 0),
                    Err(PmTilesError::ZoomOutOfRange { .. })
                ),
                "zoom {} was not refused; the reference saturates here instead", z
            );
            prop_assert!(
                matches!(
                    first_tileid_of_zoom(z),
                    Err(PmTilesError::ZoomOutOfRange { .. })
                ),
                "first_tileid_of_zoom({}) was not refused", z
            );
            prop_assert!(
                matches!(
                    tileid_to_zxy(id),
                    Err(PmTilesError::TileIdOutOfRange { .. })
                ),
                "id {} is past the last addressable one and was not refused", id
            );
        }
    );
    assert!(ZOOM_REFUSAL_CASES.load(Ordering::Relaxed) >= CHEAP_CASES as usize);
}

static VARINT_CASES: AtomicUsize = AtomicUsize::new(0);

#[test]
fn varints_round_trip_and_stop_where_they_should() {
    proptest!(
        config(CHEAP_CASES),
        |(value in any::<u64>(), tail in proptest::collection::vec(any::<u8>(), 0..8))| {
            VARINT_CASES.fetch_add(1, Ordering::Relaxed);

            let mut buf = Vec::new();
            encode_uvarint(value, &mut buf);
            prop_assert!(!buf.is_empty());
            prop_assert!(buf.len() <= MAX_UVARINT_LEN);
            prop_assert_eq!(buf.len(), uvarint_len(value));

            for byte in &buf[..buf.len() - 1] {
                prop_assert!(byte & 0x80 != 0);
            }
            prop_assert!(buf[buf.len() - 1] & 0x80 == 0);
            if buf.len() > 1 {
                prop_assert!(buf[buf.len() - 1] != 0, "a trailing zero byte is not minimal");
            }

            let (decoded, used) = decode_uvarint(&buf, 0).unwrap();
            prop_assert_eq!(decoded, value);
            prop_assert_eq!(used, buf.len());

            let mut with_tail = buf.clone();
            with_tail.extend_from_slice(&tail);
            let (again, used_again) = decode_uvarint(&with_tail, 0).unwrap();
            prop_assert_eq!(again, value);
            prop_assert_eq!(used_again, used);
        }
    );
    assert!(VARINT_CASES.load(Ordering::Relaxed) >= CHEAP_CASES as usize);
}

static VARINT_REFUSAL_CASES: AtomicUsize = AtomicUsize::new(0);

#[test]
fn over_long_and_truncated_varints_are_refused() {
    proptest!(
        config(CHEAP_CASES),
        |(extra in 1usize..16, short in 0usize..MAX_UVARINT_LEN, last in 2u8..=0x7F)| {
            VARINT_REFUSAL_CASES.fetch_add(1, Ordering::Relaxed);

            let over_long = vec![0xFFu8; MAX_UVARINT_LEN + extra];
            prop_assert!(
                matches!(
                    decode_uvarint(&over_long, 0),
                    Err(PmTilesError::VarintOverflow { .. })
                ),
                "{} continuation bytes were not reported as an overflow",
                over_long.len()
            );

            let mut too_wide = vec![0xFFu8; MAX_UVARINT_LEN - 1];
            too_wide.push(last);
            prop_assert!(
                matches!(
                    decode_uvarint(&too_wide, 0),
                    Err(PmTilesError::VarintOverflow { .. })
                ),
                "a tenth byte of {} carries bits above 63 and was accepted", last
            );

            let mut widest_legal = vec![0xFFu8; MAX_UVARINT_LEN - 1];
            widest_legal.push(1);
            prop_assert_eq!(decode_uvarint(&widest_legal, 0).unwrap(), (u64::MAX, MAX_UVARINT_LEN));

            let truncated = vec![0x80u8; short];
            prop_assert!(
                matches!(
                    decode_uvarint(&truncated, 0),
                    Err(PmTilesError::TruncatedVarint { .. })
                ),
                "a {}-byte unterminated varint was not reported as truncated", short
            );
        }
    );
    assert!(VARINT_REFUSAL_CASES.load(Ordering::Relaxed) >= CHEAP_CASES as usize);
}

static ARBITRARY_VARINT_CASES: AtomicUsize = AtomicUsize::new(0);

#[test]
fn arbitrary_bytes_never_panic_the_varint_decoder() {
    proptest!(
        config(CHEAP_CASES),
        |(bytes in proptest::collection::vec(any::<u8>(), 0..24))| {
            ARBITRARY_VARINT_CASES.fetch_add(1, Ordering::Relaxed);
            if let Ok((value, used)) = decode_uvarint(&bytes, 0) {
                prop_assert!(used >= 1 && used <= bytes.len());
                prop_assert!(used <= MAX_UVARINT_LEN);
                prop_assert!(
                    uvarint_len(value) <= used,
                    "decoding {:?} gave {} out of {} bytes, but its canonical \
                     encoding is {} bytes long",
                    &bytes[..used], value, used, uvarint_len(value)
                );
                for byte in &bytes[..used - 1] {
                    prop_assert!(byte & 0x80 != 0);
                }
                prop_assert!(bytes[used - 1] & 0x80 == 0);

                let mut round = Vec::new();
                encode_uvarint(value, &mut round);
                prop_assert_eq!(decode_uvarint(&round, 0).unwrap(), (value, round.len()));
            }
        }
    );
    assert!(ARBITRARY_VARINT_CASES.load(Ordering::Relaxed) >= CHEAP_CASES as usize);
}

fn directory_strategy() -> impl Strategy<Value = Vec<Entry>> {
    proptest::collection::vec(
        (1u64..4096, 0u64..4096, 1u32..4096, 0u32..8, any::<bool>()),
        1..MAX_GENERATED_ENTRIES,
    )
    .prop_map(|rows| {
        let mut id: u64 = 0;
        let mut next_byte: u64 = 0;
        let mut entries = Vec::with_capacity(rows.len());
        for (gap, drawn_offset, length, run_length, contiguous) in rows {
            let offset = if !entries.is_empty() && contiguous {
                next_byte
            } else {
                drawn_offset
            };
            entries.push(Entry {
                tile_id: id,
                offset,
                length,
                run_length,
            });
            id += gap;
            next_byte = offset + u64::from(length);
        }
        entries
    })
}

#[test]
fn two_contiguous_entries_in_a_row_round_trip() {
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
            run_length: 1,
        },
        Entry {
            tile_id: 2,
            offset: 30,
            length: 5,
            run_length: 1,
        },
    ];
    let bytes = serialize_entries(&entries).expect("these entries serialize");
    assert_eq!(&bytes[bytes.len() - 3..], &[1, 0, 0], "the offset column");
    assert_eq!(deserialize_entries(&bytes).expect("it parses"), entries);
}

static DIRECTORY_CASES: AtomicUsize = AtomicUsize::new(0);
static DIRECTORY_SHORTHAND_HITS: AtomicUsize = AtomicUsize::new(0);
static DIRECTORY_LEAF_HITS: AtomicUsize = AtomicUsize::new(0);

#[test]
fn directories_round_trip_through_their_column_encoding() {
    proptest!(
        config(STRUCTURAL_CASES),
        |(entries in directory_strategy())| {
            DIRECTORY_CASES.fetch_add(1, Ordering::Relaxed);

            for window in entries.windows(2) {
                if window[1].offset == window[0].offset + u64::from(window[0].length) {
                    DIRECTORY_SHORTHAND_HITS.fetch_add(1, Ordering::Relaxed);
                }
            }
            for entry in &entries {
                if entry.run_length == 0 {
                    DIRECTORY_LEAF_HITS.fetch_add(1, Ordering::Relaxed);
                }
            }

            let bytes = serialize_entries(&entries).unwrap();
            let decoded = deserialize_entries(&bytes).unwrap();
            prop_assert_eq!(&decoded, &entries);

            prop_assert_eq!(serialize_entries(&decoded).unwrap(), bytes);
        }
    );

    let cases = DIRECTORY_CASES.load(Ordering::Relaxed);
    assert!(
        cases >= STRUCTURAL_CASES as usize,
        "only {cases} directories were built"
    );
    assert!(
        DIRECTORY_SHORTHAND_HITS.load(Ordering::Relaxed) > 0,
        "no generated directory used the contiguous-offset shorthand"
    );
    assert!(
        DIRECTORY_LEAF_HITS.load(Ordering::Relaxed) > 0,
        "no generated directory contained a leaf pointer"
    );
}

static RUN_CASES: AtomicUsize = AtomicUsize::new(0);
static RUN_COLLAPSES: AtomicUsize = AtomicUsize::new(0);

#[test]
fn run_length_collapsing_preserves_the_addressed_tile_count() {
    proptest!(
        config(STRUCTURAL_CASES),
        |(blobs in proptest::collection::vec((0u64..4, 1u32..4), 1..MAX_GENERATED_ENTRIES))| {
            RUN_CASES.fetch_add(1, Ordering::Relaxed);

            let mut entries: Vec<Entry> = Vec::new();
            for (index, (offset, length)) in blobs.iter().enumerate() {
                push_entry(&mut entries, index as u64, *offset, *length).unwrap();
            }

            let addressed: u64 = entries.iter().map(|e| u64::from(e.run_length)).sum();
            prop_assert_eq!(addressed, blobs.len() as u64,
                "the run lengths stopped summing to the tiles that went in");
            prop_assert!(entries.len() <= blobs.len());
            if entries.len() < blobs.len() {
                RUN_COLLAPSES.fetch_add(1, Ordering::Relaxed);
            }

            for id in 0..blobs.len() as u64 {
                prop_assert!(
                    entries.iter().any(|e| e.run_contains(id)),
                    "tile {} fell out of the directory", id
                );
            }

            let decoded = deserialize_entries(&serialize_entries(&entries).unwrap()).unwrap();
            prop_assert_eq!(decoded, entries);
        }
    );
    assert!(RUN_CASES.load(Ordering::Relaxed) >= STRUCTURAL_CASES as usize);
    assert!(
        RUN_COLLAPSES.load(Ordering::Relaxed) > 0,
        "no generated sequence ever collapsed into a run, so the property \
         never exercised the thing it is about"
    );
}

static HEADER_CASES: AtomicUsize = AtomicUsize::new(0);

#[test]
fn headers_round_trip_through_their_127_bytes() {
    proptest!(
        config(STRUCTURAL_CASES),
        |(
            offsets in proptest::collection::vec(any::<u64>(), 11),
            flags in proptest::collection::vec(any::<u8>(), 6),
            coords in proptest::collection::vec(any::<i32>(), 6),
            clustered in any::<bool>(),
        )| {
            HEADER_CASES.fetch_add(1, Ordering::Relaxed);

            let header = Header {
                root_offset: offsets[0],
                root_length: offsets[1],
                metadata_offset: offsets[2],
                metadata_length: offsets[3],
                leaf_directories_offset: offsets[4],
                leaf_directories_length: offsets[5],
                tile_data_offset: offsets[6],
                tile_data_length: offsets[7],
                addressed_tiles_count: offsets[8],
                tile_entries_count: offsets[9],
                tile_contents_count: offsets[10],
                clustered,
                internal_compression: Compression::from_byte(flags[0]),
                tile_compression: Compression::from_byte(flags[1]),
                tile_type: TileType::from_byte(flags[2]),
                min_zoom: flags[3],
                max_zoom: flags[4],
                center_zoom: flags[5],
                min_lon_e7: coords[0],
                min_lat_e7: coords[1],
                max_lon_e7: coords[2],
                max_lat_e7: coords[3],
                center_lon_e7: coords[4],
                center_lat_e7: coords[5],
            };

            let bytes = header.encode();
            prop_assert_eq!(bytes.len(), 127);
            prop_assert_eq!(&bytes[..7], b"PMTiles");
            prop_assert_eq!(bytes[7], 3);
            prop_assert_eq!(Header::decode(&bytes).unwrap(), header);

            let mut padded = bytes.to_vec();
            padded.extend_from_slice(&[0xAB; 64]);
            prop_assert_eq!(Header::decode(&padded).unwrap(), header);

            prop_assert!(
                matches!(
                    Header::decode(&bytes[..126]),
                    Err(PmTilesError::ShortHeader { got: 126, want: 127 })
                ),
                "126 bytes decoded as a header instead of being refused"
            );

            prop_assert_eq!(header.internal_compression.to_byte(), flags[0]);
            prop_assert_eq!(header.tile_compression.to_byte(), flags[1]);
            prop_assert_eq!(header.tile_type.to_byte(), flags[2]);
        }
    );
    assert!(HEADER_CASES.load(Ordering::Relaxed) >= STRUCTURAL_CASES as usize);
}

static BAD_HEADER_CASES: AtomicUsize = AtomicUsize::new(0);

#[test]
fn arbitrary_bytes_are_never_decoded_as_a_header_by_accident() {
    proptest!(
        config(STRUCTURAL_CASES),
        |(bytes in proptest::collection::vec(any::<u8>(), 0..300))| {
            BAD_HEADER_CASES.fetch_add(1, Ordering::Relaxed);
            match Header::decode(&bytes) {
                Ok(_) => {
                    prop_assert!(bytes.len() >= 127);
                    prop_assert_eq!(&bytes[..7], b"PMTiles");
                    prop_assert_eq!(bytes[7], 3);
                }
                Err(PmTilesError::ShortHeader { got, want }) => {
                    prop_assert_eq!((got, want), (bytes.len(), 127));
                }
                Err(PmTilesError::BadMagic { found }) => {
                    prop_assert_ne!(&found[..], b"PMTiles");
                }
                Err(PmTilesError::UnsupportedVersion { found }) => {
                    prop_assert_eq!(&bytes[..7], b"PMTiles");
                    prop_assert_ne!(found, 3);
                }
                Err(other) => prop_assert!(false, "unexpected refusal: {:?}", other),
            }
        }
    );
    assert!(BAD_HEADER_CASES.load(Ordering::Relaxed) >= STRUCTURAL_CASES as usize);
}
