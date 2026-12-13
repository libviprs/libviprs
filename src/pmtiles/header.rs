use std::fmt;
use std::io::{Read, Write};

use crate::pmtiles::PmTilesError;
use crate::sink::TileFormat;

pub const HEADER_BYTES: usize = 127;

pub const MAGIC: &[u8; 7] = b"PMTiles";

pub const SPEC_VERSION: u8 = 3;

const OFF_MAGIC: usize = 0;
const OFF_VERSION: usize = 7;
const OFF_ROOT_OFFSET: usize = 8;
const OFF_ROOT_LENGTH: usize = 16;
const OFF_METADATA_OFFSET: usize = 24;
const OFF_METADATA_LENGTH: usize = 32;
const OFF_LEAF_OFFSET: usize = 40;
const OFF_LEAF_LENGTH: usize = 48;
const OFF_TILE_DATA_OFFSET: usize = 56;
const OFF_TILE_DATA_LENGTH: usize = 64;
const OFF_ADDRESSED_TILES: usize = 72;
const OFF_TILE_ENTRIES: usize = 80;
const OFF_TILE_CONTENTS: usize = 88;
const OFF_CLUSTERED: usize = 96;
const OFF_INTERNAL_COMPRESSION: usize = 97;
const OFF_TILE_COMPRESSION: usize = 98;
const OFF_TILE_TYPE: usize = 99;
const OFF_MIN_ZOOM: usize = 100;
const OFF_MAX_ZOOM: usize = 101;
const OFF_MIN_LON: usize = 102;
const OFF_MIN_LAT: usize = 106;
const OFF_MAX_LON: usize = 110;
const OFF_MAX_LAT: usize = 114;
const OFF_CENTER_ZOOM: usize = 118;
const OFF_CENTER_LON: usize = 119;
const OFF_CENTER_LAT: usize = 123;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum TileType {
    Unknown,
    Mvt,
    Png,
    Jpeg,
    Webp,
    Avif,
    Mlt,
    Other(u8),
}

impl TileType {
    pub fn from_byte(value: u8) -> Self {
        match value {
            0x00 => Self::Unknown,
            0x01 => Self::Mvt,
            0x02 => Self::Png,
            0x03 => Self::Jpeg,
            0x04 => Self::Webp,
            0x05 => Self::Avif,
            0x06 => Self::Mlt,
            other => Self::Other(other),
        }
    }

    pub fn to_byte(self) -> u8 {
        match self {
            Self::Unknown => 0x00,
            Self::Mvt => 0x01,
            Self::Png => 0x02,
            Self::Jpeg => 0x03,
            Self::Webp => 0x04,
            Self::Avif => 0x05,
            Self::Mlt => 0x06,
            Self::Other(other) => other,
        }
    }

    pub fn try_from_tile_format(format: TileFormat) -> Result<Self, PmTilesError> {
        match format {
            TileFormat::Png => Ok(Self::Png),
            TileFormat::Jpeg { .. } => Ok(Self::Jpeg),
            TileFormat::Webp => Ok(Self::Webp),
            TileFormat::Raw => Err(PmTilesError::UnsupportedTileFormat { format: "raw" }),
        }
    }

    pub fn extension(self) -> Option<&'static str> {
        match self {
            Self::Png => Some("png"),
            Self::Jpeg => Some("jpeg"),
            Self::Webp => Some("webp"),
            Self::Avif => Some("avif"),
            Self::Mvt => Some("mvt"),
            Self::Mlt => Some("mlt"),
            Self::Unknown | Self::Other(_) => None,
        }
    }
}

impl fmt::Display for TileType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unknown => f.write_str("unknown"),
            Self::Mvt => f.write_str("mvt"),
            Self::Png => f.write_str("png"),
            Self::Jpeg => f.write_str("jpeg"),
            Self::Webp => f.write_str("webp"),
            Self::Avif => f.write_str("avif"),
            Self::Mlt => f.write_str("mlt"),
            Self::Other(byte) => write!(f, "unrecognised tile type {byte}"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Compression {
    Unknown,
    None,
    Gzip,
    Brotli,
    Zstd,
    Other(u8),
}

impl Compression {
    pub fn from_byte(value: u8) -> Self {
        match value {
            0x00 => Self::Unknown,
            0x01 => Self::None,
            0x02 => Self::Gzip,
            0x03 => Self::Brotli,
            0x04 => Self::Zstd,
            other => Self::Other(other),
        }
    }

    pub fn to_byte(self) -> u8 {
        match self {
            Self::Unknown => 0x00,
            Self::None => 0x01,
            Self::Gzip => 0x02,
            Self::Brotli => 0x03,
            Self::Zstd => 0x04,
            Self::Other(other) => other,
        }
    }

    pub fn is_supported(self) -> bool {
        matches!(self, Self::None | Self::Gzip)
    }

    pub fn compress(self, bytes: &[u8]) -> Result<Vec<u8>, PmTilesError> {
        match self {
            Self::None => Ok(bytes.to_vec()),
            Self::Gzip => {
                let mut encoder =
                    flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::best());
                encoder.write_all(bytes)?;
                Ok(encoder.finish()?)
            }
            other => Err(PmTilesError::UnsupportedCompression { compression: other }),
        }
    }

    pub fn decompress(self, bytes: &[u8], limit: usize) -> Result<Vec<u8>, PmTilesError> {
        match self {
            Self::None => {
                if bytes.len() > limit {
                    return Err(PmTilesError::DecompressionLimit { limit });
                }
                Ok(bytes.to_vec())
            }
            Self::Gzip => {
                let mut out = Vec::new();
                let ceiling = limit.saturating_add(1);
                let mut decoder = flate2::read::GzDecoder::new(bytes).take(ceiling as u64);
                decoder.read_to_end(&mut out)?;
                if out.len() > limit {
                    return Err(PmTilesError::DecompressionLimit { limit });
                }
                Ok(out)
            }
            other => Err(PmTilesError::UnsupportedCompression { compression: other }),
        }
    }
}

impl fmt::Display for Compression {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unknown => f.write_str("unknown compression"),
            Self::None => f.write_str("no compression"),
            Self::Gzip => f.write_str("gzip"),
            Self::Brotli => f.write_str("brotli"),
            Self::Zstd => f.write_str("zstd"),
            Self::Other(byte) => write!(f, "unrecognised compression {byte}"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Header {
    pub root_offset: u64,
    pub root_length: u64,
    pub metadata_offset: u64,
    pub metadata_length: u64,
    pub leaf_directories_offset: u64,
    pub leaf_directories_length: u64,
    pub tile_data_offset: u64,
    pub tile_data_length: u64,
    pub addressed_tiles_count: u64,
    pub tile_entries_count: u64,
    pub tile_contents_count: u64,
    pub clustered: bool,
    pub internal_compression: Compression,
    pub tile_compression: Compression,
    pub tile_type: TileType,
    pub min_zoom: u8,
    pub max_zoom: u8,
    pub min_lon_e7: i32,
    pub min_lat_e7: i32,
    pub max_lon_e7: i32,
    pub max_lat_e7: i32,
    pub center_zoom: u8,
    pub center_lon_e7: i32,
    pub center_lat_e7: i32,
}

impl Default for Header {
    fn default() -> Self {
        Self {
            root_offset: 0,
            root_length: 0,
            metadata_offset: 0,
            metadata_length: 0,
            leaf_directories_offset: 0,
            leaf_directories_length: 0,
            tile_data_offset: 0,
            tile_data_length: 0,
            addressed_tiles_count: 0,
            tile_entries_count: 0,
            tile_contents_count: 0,
            clustered: false,
            internal_compression: Compression::Gzip,
            tile_compression: Compression::None,
            tile_type: TileType::Unknown,
            min_zoom: 0,
            max_zoom: 0,
            min_lon_e7: 0,
            min_lat_e7: 0,
            max_lon_e7: 0,
            max_lat_e7: 0,
            center_zoom: 0,
            center_lon_e7: 0,
            center_lat_e7: 0,
        }
    }
}

impl Header {
    pub fn encode(&self) -> [u8; HEADER_BYTES] {
        let mut out = [0u8; HEADER_BYTES];
        out[OFF_MAGIC..OFF_MAGIC + MAGIC.len()].copy_from_slice(MAGIC);
        out[OFF_VERSION] = SPEC_VERSION;

        put_u64(&mut out, OFF_ROOT_OFFSET, self.root_offset);
        put_u64(&mut out, OFF_ROOT_LENGTH, self.root_length);
        put_u64(&mut out, OFF_METADATA_OFFSET, self.metadata_offset);
        put_u64(&mut out, OFF_METADATA_LENGTH, self.metadata_length);
        put_u64(&mut out, OFF_LEAF_OFFSET, self.leaf_directories_offset);
        put_u64(&mut out, OFF_LEAF_LENGTH, self.leaf_directories_length);
        put_u64(&mut out, OFF_TILE_DATA_OFFSET, self.tile_data_offset);
        put_u64(&mut out, OFF_TILE_DATA_LENGTH, self.tile_data_length);
        put_u64(&mut out, OFF_ADDRESSED_TILES, self.addressed_tiles_count);
        put_u64(&mut out, OFF_TILE_ENTRIES, self.tile_entries_count);
        put_u64(&mut out, OFF_TILE_CONTENTS, self.tile_contents_count);

        out[OFF_CLUSTERED] = u8::from(self.clustered);
        out[OFF_INTERNAL_COMPRESSION] = self.internal_compression.to_byte();
        out[OFF_TILE_COMPRESSION] = self.tile_compression.to_byte();
        out[OFF_TILE_TYPE] = self.tile_type.to_byte();
        out[OFF_MIN_ZOOM] = self.min_zoom;
        out[OFF_MAX_ZOOM] = self.max_zoom;

        put_i32(&mut out, OFF_MIN_LON, self.min_lon_e7);
        put_i32(&mut out, OFF_MIN_LAT, self.min_lat_e7);
        put_i32(&mut out, OFF_MAX_LON, self.max_lon_e7);
        put_i32(&mut out, OFF_MAX_LAT, self.max_lat_e7);
        out[OFF_CENTER_ZOOM] = self.center_zoom;
        put_i32(&mut out, OFF_CENTER_LON, self.center_lon_e7);
        put_i32(&mut out, OFF_CENTER_LAT, self.center_lat_e7);

        out
    }

    pub fn try_decode(bytes: &[u8]) -> Result<Self, PmTilesError> {
        if bytes.len() < HEADER_BYTES {
            return Err(PmTilesError::ShortHeader {
                got: bytes.len(),
                want: HEADER_BYTES,
            });
        }

        let mut magic = [0u8; 7];
        magic.copy_from_slice(&bytes[OFF_MAGIC..OFF_MAGIC + 7]);
        if &magic != MAGIC {
            return Err(PmTilesError::BadMagic { found: magic });
        }
        if bytes[OFF_VERSION] != SPEC_VERSION {
            return Err(PmTilesError::UnsupportedVersion {
                found: bytes[OFF_VERSION],
            });
        }

        Ok(Self {
            root_offset: read_u64(bytes, OFF_ROOT_OFFSET),
            root_length: read_u64(bytes, OFF_ROOT_LENGTH),
            metadata_offset: read_u64(bytes, OFF_METADATA_OFFSET),
            metadata_length: read_u64(bytes, OFF_METADATA_LENGTH),
            leaf_directories_offset: read_u64(bytes, OFF_LEAF_OFFSET),
            leaf_directories_length: read_u64(bytes, OFF_LEAF_LENGTH),
            tile_data_offset: read_u64(bytes, OFF_TILE_DATA_OFFSET),
            tile_data_length: read_u64(bytes, OFF_TILE_DATA_LENGTH),
            addressed_tiles_count: read_u64(bytes, OFF_ADDRESSED_TILES),
            tile_entries_count: read_u64(bytes, OFF_TILE_ENTRIES),
            tile_contents_count: read_u64(bytes, OFF_TILE_CONTENTS),
            clustered: bytes[OFF_CLUSTERED] != 0,
            internal_compression: Compression::from_byte(bytes[OFF_INTERNAL_COMPRESSION]),
            tile_compression: Compression::from_byte(bytes[OFF_TILE_COMPRESSION]),
            tile_type: TileType::from_byte(bytes[OFF_TILE_TYPE]),
            min_zoom: bytes[OFF_MIN_ZOOM],
            max_zoom: bytes[OFF_MAX_ZOOM],
            min_lon_e7: read_i32(bytes, OFF_MIN_LON),
            min_lat_e7: read_i32(bytes, OFF_MIN_LAT),
            max_lon_e7: read_i32(bytes, OFF_MAX_LON),
            max_lat_e7: read_i32(bytes, OFF_MAX_LAT),
            center_zoom: bytes[OFF_CENTER_ZOOM],
            center_lon_e7: read_i32(bytes, OFF_CENTER_LON),
            center_lat_e7: read_i32(bytes, OFF_CENTER_LAT),
        })
    }

    pub fn has_leaves(&self) -> bool {
        self.leaf_directories_length > 0
    }

    pub fn bounds_degrees(&self) -> (f64, f64, f64, f64) {
        (
            f64::from(self.min_lon_e7) / 1e7,
            f64::from(self.min_lat_e7) / 1e7,
            f64::from(self.max_lon_e7) / 1e7,
            f64::from(self.max_lat_e7) / 1e7,
        )
    }

    pub fn set_bounds_degrees(&mut self, min_lon: f64, min_lat: f64, max_lon: f64, max_lat: f64) {
        self.min_lon_e7 = degrees_to_e7(min_lon);
        self.min_lat_e7 = degrees_to_e7(min_lat);
        self.max_lon_e7 = degrees_to_e7(max_lon);
        self.max_lat_e7 = degrees_to_e7(max_lat);
    }

    pub fn center_degrees(&self) -> (f64, f64) {
        (
            f64::from(self.center_lon_e7) / 1e7,
            f64::from(self.center_lat_e7) / 1e7,
        )
    }

    pub fn set_center_degrees(&mut self, lon: f64, lat: f64) {
        self.center_lon_e7 = degrees_to_e7(lon);
        self.center_lat_e7 = degrees_to_e7(lat);
    }
}

fn degrees_to_e7(degrees: f64) -> i32 {
    if degrees.is_nan() {
        return 0;
    }
    let scaled = (degrees * 1e7).round();
    if scaled >= f64::from(i32::MAX) {
        i32::MAX
    } else if scaled <= f64::from(i32::MIN) {
        i32::MIN
    } else {
        scaled as i32
    }
}

fn put_u64(out: &mut [u8; HEADER_BYTES], at: usize, value: u64) {
    out[at..at + 8].copy_from_slice(&value.to_le_bytes());
}

fn put_i32(out: &mut [u8; HEADER_BYTES], at: usize, value: i32) {
    out[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

fn read_u64(bytes: &[u8], at: usize) -> u64 {
    let mut buf = [0u8; 8];
    buf.copy_from_slice(&bytes[at..at + 8]);
    u64::from_le_bytes(buf)
}

fn read_i32(bytes: &[u8], at: usize) -> i32 {
    let mut buf = [0u8; 4];
    buf.copy_from_slice(&bytes[at..at + 4]);
    i32::from_le_bytes(buf)
}

#[cfg(test)]
mod tests {
    use super::*;

    const ORACLE_HEADER_HEX: &str = concat!(
        "504d54696c6573037f000000000000002300000000000000a200000000000000",
        "a200000000000000440100000000000000000000000000004401000000000000",
        "1206000000000000150000000000000015000000000000001500000000000000",
        "010201020002002eb694493a4ecd00d2496bb7c5b132010000000000000000",
    );

    fn oracle_header_bytes() -> Vec<u8> {
        let hex = ORACLE_HEADER_HEX;
        assert_eq!(
            hex.len(),
            HEADER_BYTES * 2,
            "the golden hex is not 127 bytes"
        );
        (0..hex.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).expect("golden hex"))
            .collect()
    }

    fn saturated_header() -> Header {
        Header {
            root_offset: 0x1122_3344_5566_7788,
            root_length: 0x0102_0304_0506_0708,
            metadata_offset: 0x1111_2222_3333_4444,
            metadata_length: 0x5555_6666_7777_8888,
            leaf_directories_offset: 0x0A0B_0C0D_0E0F_1011,
            leaf_directories_length: 0x1213_1415_1617_1819,
            tile_data_offset: 0x2021_2223_2425_2627,
            tile_data_length: 0x3031_3233_3435_3637,
            addressed_tiles_count: 0x4041_4243_4445_4647,
            tile_entries_count: 0x5051_5253_5455_5657,
            tile_contents_count: 0x6061_6263_6465_6667,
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

    #[test]
    fn the_oracle_s_header_decodes_to_the_values_go_pmtiles_reports() {
        let header = Header::try_decode(&oracle_header_bytes()).expect("a real archive's header");

        assert_eq!(header.root_offset, 127);
        assert_eq!(header.root_length, 35);
        assert_eq!(header.metadata_offset, 162);
        assert_eq!(header.metadata_length, 162);
        assert_eq!(header.leaf_directories_offset, 324);
        assert_eq!(header.leaf_directories_length, 0);
        assert_eq!(header.tile_data_offset, 324);
        assert_eq!(header.tile_data_length, 1554);
        assert_eq!(header.addressed_tiles_count, 21);
        assert_eq!(header.tile_entries_count, 21);
        assert_eq!(header.tile_contents_count, 21);
        assert!(header.clustered);
        assert_eq!(header.internal_compression, Compression::Gzip);
        assert_eq!(header.tile_compression, Compression::None);
        assert_eq!(header.tile_type, TileType::Png);
        assert_eq!(header.min_zoom, 0);
        assert_eq!(header.max_zoom, 2);
        assert_eq!(header.center_zoom, 1);

        assert_eq!(header.min_lon_e7, -1_800_000_000);
        assert_eq!(header.min_lat_e7, -850_511_287);
        assert_eq!(header.max_lon_e7, 1_800_000_000);
        assert_eq!(header.max_lat_e7, 850_511_287);
        let (min_lon, min_lat, max_lon, max_lat) = header.bounds_degrees();
        assert!((min_lon - -180.0).abs() < 1e-9, "min lon was {min_lon}");
        assert!(
            (min_lat - -85.051_128_7).abs() < 1e-9,
            "min lat was {min_lat}"
        );
        assert!((max_lon - 180.0).abs() < 1e-9, "max lon was {max_lon}");
        assert!(
            (max_lat - 85.051_128_7).abs() < 1e-9,
            "max lat was {max_lat}"
        );

        assert_eq!(header.encode().to_vec(), oracle_header_bytes());
    }

    #[test]
    fn the_length_is_the_flag_for_leaves_not_the_offset() {
        let header = Header::try_decode(&oracle_header_bytes()).unwrap();
        assert_eq!(header.leaf_directories_offset, header.tile_data_offset);
        assert_ne!(header.leaf_directories_offset, 0);
        assert!(!header.has_leaves());

        let with_leaves = Header {
            leaf_directories_length: 1,
            ..header
        };
        assert!(with_leaves.has_leaves());
    }

    #[test]
    fn every_field_lands_at_the_byte_offset_the_spec_gives_it() {
        let bytes = saturated_header().encode();
        let u64_at = |at: usize| {
            let mut buf = [0u8; 8];
            buf.copy_from_slice(&bytes[at..at + 8]);
            u64::from_le_bytes(buf)
        };
        let i32_at = |at: usize| {
            let mut buf = [0u8; 4];
            buf.copy_from_slice(&bytes[at..at + 4]);
            i32::from_le_bytes(buf)
        };

        assert_eq!(&bytes[0..7], b"PMTiles");
        assert_eq!(bytes[7], 3);
        assert_eq!(u64_at(8), 0x1122_3344_5566_7788, "root offset at 8");
        assert_eq!(u64_at(16), 0x0102_0304_0506_0708, "root length at 16");
        assert_eq!(u64_at(24), 0x1111_2222_3333_4444, "metadata offset at 24");
        assert_eq!(u64_at(32), 0x5555_6666_7777_8888, "metadata length at 32");
        assert_eq!(u64_at(40), 0x0A0B_0C0D_0E0F_1011, "leaf offset at 40");
        assert_eq!(u64_at(48), 0x1213_1415_1617_1819, "leaf length at 48");
        assert_eq!(u64_at(56), 0x2021_2223_2425_2627, "tile data offset at 56");
        assert_eq!(u64_at(64), 0x3031_3233_3435_3637, "tile data length at 64");
        assert_eq!(u64_at(72), 0x4041_4243_4445_4647, "addressed tiles at 72");
        assert_eq!(u64_at(80), 0x5051_5253_5455_5657, "tile entries at 80");
        assert_eq!(u64_at(88), 0x6061_6263_6465_6667, "tile contents at 88");
        assert_eq!(bytes[96], 1, "clustered at 96");
        assert_eq!(bytes[97], 2, "internal compression at 97");
        assert_eq!(bytes[98], 1, "tile compression at 98");
        assert_eq!(bytes[99], 4, "tile type at 99");
        assert_eq!(bytes[100], 3, "min zoom at 100");
        assert_eq!(bytes[101], 17, "max zoom at 101");
        assert_eq!(i32_at(102), -123_456_789, "min lon at 102");
        assert_eq!(i32_at(106), -45_678_901, "min lat at 106");
        assert_eq!(i32_at(110), 109_876_543, "max lon at 110");
        assert_eq!(i32_at(114), 78_901_234, "max lat at 114");
        assert_eq!(bytes[118], 11, "center zoom at 118");
        assert_eq!(i32_at(119), -12_345_678, "center lon at 119");
        assert_eq!(i32_at(123), 87_654_321, "center lat at 123");
        assert_eq!(bytes.len(), 127);
    }

    #[test]
    fn a_header_round_trips_through_its_bytes() {
        let header = saturated_header();
        assert_eq!(Header::try_decode(&header.encode()).unwrap(), header);

        let mut padded = header.encode().to_vec();
        padded.extend_from_slice(&[0xAB; 500]);
        assert_eq!(Header::try_decode(&padded).unwrap(), header);
    }

    #[test]
    fn a_negative_position_survives_the_round_trip() {
        let header = Header {
            min_lon_e7: i32::MIN,
            min_lat_e7: -1,
            max_lon_e7: i32::MAX,
            max_lat_e7: 1,
            center_lon_e7: -900_000_000,
            center_lat_e7: -450_000_000,
            ..Header::default()
        };
        let back = Header::try_decode(&header.encode()).unwrap();
        assert_eq!(back.min_lon_e7, i32::MIN);
        assert_eq!(back.min_lat_e7, -1);
        assert_eq!(back.center_lon_e7, -900_000_000);
        assert_eq!(back.center_lat_e7, -450_000_000);
        let (center_lon, center_lat) = back.center_degrees();
        assert!((center_lon - -90.0).abs() < 1e-9);
        assert!((center_lat - -45.0).abs() < 1e-9);
    }

    #[test]
    fn the_three_refusals_are_short_magic_and_version() {
        let good = saturated_header().encode();

        let mut bad_magic = good;
        bad_magic[3] = b'X';
        assert!(matches!(
            Header::try_decode(&bad_magic),
            Err(PmTilesError::BadMagic { .. })
        ));

        let mut v2 = good;
        v2[7] = 2;
        assert!(matches!(
            Header::try_decode(&v2),
            Err(PmTilesError::UnsupportedVersion { found: 2 })
        ));

        assert!(matches!(
            Header::try_decode(&good[..126]),
            Err(PmTilesError::ShortHeader {
                got: 126,
                want: 127
            })
        ));
        assert!(matches!(
            Header::try_decode(&[]),
            Err(PmTilesError::ShortHeader { got: 0, .. })
        ));

        assert!(Header::try_decode(&good).is_ok());
    }

    #[test]
    fn a_descriptive_field_this_build_does_not_understand_is_kept_not_refused() {
        let mut bytes = saturated_header().encode();
        bytes[97] = 9;
        bytes[98] = 3;
        bytes[99] = 7;
        bytes[100] = 20;
        bytes[101] = 4;

        let header = Header::try_decode(&bytes).expect("an archive must still open");
        assert_eq!(header.internal_compression, Compression::Other(9));
        assert_eq!(header.tile_compression, Compression::Brotli);
        assert_eq!(header.tile_type, TileType::Other(7));
        assert_eq!(header.min_zoom, 20);
        assert_eq!(header.max_zoom, 4);

        assert_eq!(header.encode(), bytes);

        assert!(matches!(
            header.internal_compression.decompress(b"anything", 1024),
            Err(PmTilesError::UnsupportedCompression { .. })
        ));
    }

    #[test]
    fn tile_types_and_compressions_round_trip_through_their_bytes() {
        for byte in 0u8..=255 {
            assert_eq!(TileType::from_byte(byte).to_byte(), byte);
            assert_eq!(Compression::from_byte(byte).to_byte(), byte);
        }
        assert_eq!(TileType::from_byte(0), TileType::Unknown);
        assert_eq!(TileType::from_byte(1), TileType::Mvt);
        assert_eq!(TileType::from_byte(2), TileType::Png);
        assert_eq!(TileType::from_byte(3), TileType::Jpeg);
        assert_eq!(TileType::from_byte(4), TileType::Webp);
        assert_eq!(TileType::from_byte(5), TileType::Avif);
        assert_eq!(TileType::from_byte(6), TileType::Mlt);
        assert_eq!(TileType::from_byte(7), TileType::Other(7));
        assert_eq!(Compression::from_byte(0), Compression::Unknown);
        assert_eq!(Compression::from_byte(1), Compression::None);
        assert_eq!(Compression::from_byte(2), Compression::Gzip);
        assert_eq!(Compression::from_byte(3), Compression::Brotli);
        assert_eq!(Compression::from_byte(4), Compression::Zstd);
    }

    #[test]
    fn the_libviprs_tile_formats_map_to_tile_types_and_raw_does_not() {
        assert_eq!(
            TileType::try_from_tile_format(TileFormat::Png).unwrap(),
            TileType::Png
        );
        assert_eq!(
            TileType::try_from_tile_format(TileFormat::Jpeg { quality: 80 }).unwrap(),
            TileType::Jpeg
        );
        assert!(matches!(
            TileType::try_from_tile_format(TileFormat::Raw),
            Err(PmTilesError::UnsupportedTileFormat { .. })
        ));
        assert_eq!(TileType::Png.extension(), Some("png"));
        assert_eq!(TileType::Other(7).extension(), None);
        assert_eq!(TileType::Unknown.extension(), None);
    }

    #[test]
    fn gzip_round_trips_and_only_two_schemes_are_supported() {
        let payload = b"the quick brown fox jumps over the lazy dog, repeatedly".repeat(20);

        let squashed = Compression::Gzip.compress(&payload).unwrap();
        assert!(squashed.len() < payload.len(), "gzip did not compress");
        assert_eq!(
            Compression::Gzip.decompress(&squashed, 1 << 20).unwrap(),
            payload
        );

        assert_eq!(Compression::None.compress(&payload).unwrap(), payload);
        assert_eq!(
            Compression::None.decompress(&payload, 1 << 20).unwrap(),
            payload
        );

        for unsupported in [
            Compression::Brotli,
            Compression::Zstd,
            Compression::Unknown,
            Compression::Other(9),
        ] {
            assert!(
                matches!(
                    unsupported.compress(&payload),
                    Err(PmTilesError::UnsupportedCompression { .. })
                ),
                "{unsupported} must refuse to compress rather than pass bytes through"
            );
            assert!(matches!(
                unsupported.decompress(&squashed, 1 << 20),
                Err(PmTilesError::UnsupportedCompression { .. })
            ));
            assert!(!unsupported.is_supported());
        }
        assert!(Compression::None.is_supported());
        assert!(Compression::Gzip.is_supported());
    }

    #[test]
    fn decompression_stops_at_the_ceiling_it_was_given() {
        let bomb = Compression::Gzip.compress(&vec![0u8; 1 << 20]).unwrap();
        assert!(
            bomb.len() < 4096,
            "the bomb fixture is not compressed enough"
        );

        assert!(matches!(
            Compression::Gzip.decompress(&bomb, 4096),
            Err(PmTilesError::DecompressionLimit { limit: 4096 })
        ));

        let exact = Compression::Gzip.compress(&vec![7u8; 1000]).unwrap();
        assert_eq!(
            Compression::Gzip.decompress(&exact, 1000).unwrap().len(),
            1000
        );
        assert!(matches!(
            Compression::Gzip.decompress(&exact, 999),
            Err(PmTilesError::DecompressionLimit { limit: 999 })
        ));

        assert!(matches!(
            Compression::None.decompress(&[0u8; 100], 99),
            Err(PmTilesError::DecompressionLimit { .. })
        ));
        assert_eq!(
            Compression::None
                .decompress(&[0u8; 100], 100)
                .unwrap()
                .len(),
            100
        );
    }

    #[test]
    fn degrees_convert_through_the_e7_fixed_point_without_wrapping() {
        let mut header = Header::default();
        header.set_bounds_degrees(-180.0, -85.0511287, 180.0, 85.0511287);
        assert_eq!(header.min_lon_e7, -1_800_000_000);
        assert_eq!(header.min_lat_e7, -850_511_287);
        assert_eq!(header.max_lon_e7, 1_800_000_000);
        assert_eq!(header.max_lat_e7, 850_511_287);

        header.set_bounds_degrees(0.000_000_05, -0.000_000_05, 0.000_000_14, -0.000_000_14);
        assert_eq!(header.min_lon_e7, 1);
        assert_eq!(header.min_lat_e7, -1);
        assert_eq!(header.max_lon_e7, 1);
        assert_eq!(header.max_lat_e7, -1);

        header.set_bounds_degrees(1e9, -1e9, f64::NAN, f64::INFINITY);
        assert_eq!(header.min_lon_e7, i32::MAX);
        assert_eq!(header.min_lat_e7, i32::MIN);
        assert_eq!(header.max_lon_e7, 0);
        assert_eq!(header.max_lat_e7, i32::MAX);
    }
}
