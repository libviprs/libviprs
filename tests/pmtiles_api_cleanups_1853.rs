use libviprs::pmtiles::header::TileType;
use libviprs::pmtiles::range::FileRangeReader;
use libviprs::pmtiles::reader::MAX_DIRECTORY_BYTES;
use libviprs::pmtiles::validate::ValidationLimits;
use libviprs::pmtiles::{Header, Metadata, PmTilesError, Reader, Writer, WriterOptions};
use libviprs::sink::TileFormat;

const ERRORS: &str = include_str!("../src/pmtiles/mod.rs");

#[test]
fn the_error_type_does_not_name_the_sink_layer() {
    assert!(!ERRORS.contains("sink::TileFormat"));
}

#[test]
fn a_raw_tile_format_is_refused_by_name() {
    let error = TileType::from_tile_format(TileFormat::Raw).expect_err("raw has no tile type");
    assert!(matches!(
        error,
        PmTilesError::UnsupportedTileFormat { format: "raw" }
    ));
    assert_eq!(error.to_string(), "raw has no PMTiles tile type");
}

#[test]
#[cfg_attr(miri, ignore)]
fn the_fallible_constructors_drop_the_try_prefix() {
    assert!(Header::decode(&[]).is_err());
    assert!(Metadata::from_json(b"[]").is_err());
    assert!(FileRangeReader::open("/nonexistent/1853.pmtiles").is_err());
    let file = std::fs::File::open(concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml")).unwrap();
    assert!(FileRangeReader::from_file(file).is_ok());
    assert!(Reader::open("/nonexistent/1853.pmtiles").is_err());
    let source = FileRangeReader::open(concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml")).unwrap();
    assert!(Reader::new(source).is_err());
    let scratch = std::env::temp_dir().join("lv-1853-scratch");
    let sink = std::io::Cursor::new(Vec::new());
    assert!(Writer::new(sink, &scratch, WriterOptions::default()).is_ok());
}

#[test]
fn add_tile_hashes_the_payload_itself_and_the_trusted_digest_has_its_own_name() {
    let dir = std::env::temp_dir().join("lv-1853-add-tile");
    let payload = b"one payload, two tiles";
    let mut hashed = Writer::new(
        std::io::Cursor::new(Vec::new()),
        &dir,
        WriterOptions::default(),
    )
    .unwrap();
    hashed.add_tile(1, 0, 0, payload).unwrap();
    hashed.add_tile(1, 1, 0, payload).unwrap();
    let hashed = hashed.finish().unwrap();
    let mut trusted = Writer::new(
        std::io::Cursor::new(Vec::new()),
        &dir,
        WriterOptions::default(),
    )
    .unwrap();
    let digest = libviprs::pmtiles::writer::content_hash(payload);
    trusted
        .add_tile_with_hash(1, 0, 0, payload, digest)
        .unwrap();
    trusted
        .add_tile_with_hash(1, 1, 0, payload, digest)
        .unwrap();
    let trusted = trusted.finish().unwrap();
    assert_eq!(hashed.header, trusted.header);
    assert_eq!(hashed.header.addressed_tiles_count, 2);
    assert_eq!(hashed.header.tile_contents_count, 1);
}

#[test]
fn the_validator_and_the_reader_share_one_directory_limit() {
    assert_eq!(
        ValidationLimits::default().max_directory_bytes,
        MAX_DIRECTORY_BYTES
    );
}
