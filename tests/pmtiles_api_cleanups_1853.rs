use libviprs::pmtiles::header::TileType;
use libviprs::pmtiles::reader::MAX_DIRECTORY_BYTES;
use libviprs::pmtiles::validate::ValidationLimits;
use libviprs::pmtiles::PmTilesError;
use libviprs::sink::TileFormat;

const ERRORS: &str = include_str!("../src/pmtiles/mod.rs");

#[test]
fn the_validator_and_the_reader_share_one_directory_limit() {
    assert_eq!(
        ValidationLimits::default().max_directory_bytes,
        MAX_DIRECTORY_BYTES
    );
}

#[test]
fn the_error_type_does_not_name_the_sink_layer() {
    assert!(!ERRORS.contains("sink::TileFormat"));
}

#[test]
fn a_raw_tile_format_is_refused_by_name() {
    let error = TileType::try_from_tile_format(TileFormat::Raw).expect_err("raw has no tile type");
    assert!(matches!(
        error,
        PmTilesError::UnsupportedTileFormat { format: "raw" }
    ));
    assert_eq!(error.to_string(), "raw has no PMTiles tile type");
}
