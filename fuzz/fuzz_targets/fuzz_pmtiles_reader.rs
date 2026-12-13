#![no_main]

use libfuzzer_sys::fuzz_target;
use libviprs::pmtiles::directory::deserialize_entries;
use libviprs::pmtiles::tileid::MAX_TILE_ID;
use libviprs::pmtiles::validate::{ValidationLimits, validate_bytes};
use libviprs::pmtiles::varint::{decode_uvarint, encode_uvarint, uvarint_len};
use libviprs::pmtiles::{Header, tileid_to_zxy, zxy_to_tileid};

fuzz_target!(|data: &[u8]| {
    let limits = ValidationLimits::default()
        .with_max_directory_bytes(1 << 20)
        .with_max_leaf_directories(64);

    if let Ok(report) = validate_bytes(data, &limits) {
        if report.is_valid() {
            assert!(
                report.header.is_some(),
                "a report with no findings and no header"
            );
            assert!(
                Header::decode(data).is_ok(),
                "the validator found nothing wrong with bytes the header decoder refuses"
            );
        }
        assert!(report.leaves.len() <= 64);
    }

    let shipped = ValidationLimits::default();
    if let Ok(report) = validate_bytes(data, &shipped) {
        let floor = shipped.max_directory_bytes as u64;
        let budget = report
            .header
            .as_ref()
            .map(|header| {
                header
                    .root_length
                    .saturating_add(header.leaf_directories_length)
                    .saturating_mul(64)
                    .max(floor)
                    .min(shipped.max_total_directory_bytes)
            })
            .unwrap_or(floor);
        assert!(
            report.directory_bytes <= budget.saturating_add(floor),
            "the walk inflated {} bytes against a {budget} byte budget",
            report.directory_bytes
        );
        assert!(
            report.entries_visited <= shipped.max_total_entries.saturating_add(floor),
            "the walk visited {} entries against a {} budget",
            report.entries_visited,
            shipped.max_total_entries
        );
        assert!(
            report.shared_leaf_pointers == 0 || !report.findings.is_empty(),
            "leaf pointers were collapsed and nothing was reported"
        );
    }

    if let Ok(header) = Header::decode(data) {
        assert!(data.len() >= 127);
        assert_eq!(header.has_leaves(), header.leaf_directories_length > 0);
        assert_eq!(Header::decode(&header.encode()).ok(), Some(header));
    }

    if let Ok(entries) = deserialize_entries(data) {
        assert!(!entries.is_empty(), "an empty directory must be refused");
        let mut previous: Option<u64> = None;
        for entry in &entries {
            assert!(entry.length > 0, "a zero-length entry must be refused");
            assert!(
                entry.tile_id <= MAX_TILE_ID,
                "an unaddressable tile id must be refused"
            );
            if let Some(previous) = previous {
                assert!(
                    entry.tile_id > previous,
                    "the id column is an unsigned delta, so ids can only ascend"
                );
            }
            previous = Some(entry.tile_id);
        }
    }

    if let Ok((value, used)) = decode_uvarint(data, 0) {
        assert!(used >= 1 && used <= data.len());
        assert!(used <= 10, "a u64 varint is at most ten bytes");
        assert!(uvarint_len(value) <= used);
        let mut round = Vec::new();
        encode_uvarint(value, &mut round);
        let again = decode_uvarint(&round, 0).expect("a canonical encoding decodes");
        assert_eq!(again, (value, round.len()));
    }

    if data.len() >= 8 {
        let raw = u64::from_le_bytes(data[..8].try_into().expect("eight bytes"));
        let id = raw % (MAX_TILE_ID + 1);
        let (z, x, y) = tileid_to_zxy(id).expect("an id inside the addressable range decodes");
        assert!(z <= 31);
        assert!(u64::from(x) < 1u64 << z, "x escaped its level's grid");
        assert!(u64::from(y) < 1u64 << z, "y escaped its level's grid");
        assert_eq!(
            zxy_to_tileid(z, x, y).expect("a decoded coordinate re-encodes"),
            id
        );
        assert!(tileid_to_zxy(MAX_TILE_ID.wrapping_add(1 + (raw % 4096))).is_err());
    }
});
