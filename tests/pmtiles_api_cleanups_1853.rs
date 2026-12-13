use libviprs::pmtiles::PmTilesError;
use libviprs::pmtiles::header::TileType;
use libviprs::sink::TileFormat;

const ERRORS: &str = include_str!("../src/pmtiles/mod.rs");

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
