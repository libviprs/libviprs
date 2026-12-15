pub mod directory;
pub mod header;
pub mod metadata;
pub mod range;
pub mod reader;
pub mod tileid;
pub mod validate;
pub mod varint;
pub mod writer;

pub use directory::Entry;
pub use header::{Compression, Header, TileType};
pub use metadata::{GeoTransformMetadata, LibviprsMetadata, Metadata};
#[cfg(feature = "object-store-sink")]
#[cfg_attr(docsrs, doc(cfg(feature = "object-store-sink")))]
pub use range::ObjectStoreRangeReader;
pub use range::{FileRangeReader, RangeReader};
pub use reader::Reader;
pub use tileid::{tileid_to_zxy, zxy_to_tileid};
pub use writer::{Layout, Writer, WriterOptions};

#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum PmTilesError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("not a PMTiles archive: magic is {found:?}, expected b\"PMTiles\"")]
    BadMagic { found: [u8; 7] },

    #[error("unsupported PMTiles version {found}, this reader implements version 3")]
    UnsupportedVersion { found: u8 },

    #[error("header is {got} bytes, the v3 header is {want} bytes")]
    ShortHeader { got: usize, want: usize },

    #[error("zoom {zoom} is above the maximum addressable zoom {max}")]
    ZoomOutOfRange { zoom: u8, max: u8 },

    #[error("tile ({z}, {x}, {y}) is outside the {side}x{side} grid of zoom {z}")]
    CoordOutOfRange { z: u8, x: u32, y: u32, side: u64 },

    #[error("tile id {id} is above the maximum addressable id {max}")]
    TileIdOutOfRange { id: u64, max: u64 },

    #[error("varint at offset {offset} is truncated: the buffer ends mid-value")]
    TruncatedVarint { offset: usize },

    #[error("varint at offset {offset} does not fit in a u64")]
    VarintOverflow { offset: usize },

    #[error("directory claims {claimed} entries but only {remaining} bytes remain after the count")]
    DirectoryTooManyEntries { claimed: u64, remaining: usize },

    #[error("directory is empty, which the v3 spec forbids")]
    EmptyDirectory,

    #[error("directory entry {index} has a non-ascending tile id")]
    NonAscendingEntry { index: usize },

    #[error("directory entry {index} has a {field} of {value}, too large for the field")]
    EntryFieldTooLarge {
        index: usize,
        field: &'static str,
        value: u64,
    },

    #[error("directory entry {index} has a zero length, which the v3 spec forbids")]
    ZeroLengthEntry { index: usize },

    #[error("directory entry 0 uses the contiguous-offset shorthand, which has no previous entry")]
    ContiguousOffsetAtFirstEntry,

    #[error("{remaining} bytes left over after the directory's four columns")]
    TrailingDirectoryBytes { remaining: usize },

    #[error("overflow computing {what}")]
    Overflow { what: &'static str },

    #[error("{compression} is not a compression this build can decode")]
    UnsupportedCompression { compression: Compression },

    #[error("decompressed output exceeded the {limit} byte ceiling")]
    DecompressionLimit { limit: usize },

    #[error("metadata is not valid libviprs PMTiles metadata: {0}")]
    Metadata(#[from] serde_json::Error),

    #[error("{format} has no PMTiles tile type")]
    UnsupportedTileFormat { format: &'static str },

    #[error("tile id {tile_id} was added more than once")]
    DuplicateTile { tile_id: u64 },

    #[error("content hash covers {stored} stored bytes but {length} were offered")]
    ContentHashMismatch { length: u32, stored: u32 },

    #[error("root directory is {length} bytes, over the {budget} byte budget")]
    RootDirectoryOverBudget { length: usize, budget: usize },

    #[error("the writer failed while {during}, so it will not publish an archive")]
    WriterFailed { during: &'static str },

    #[error(
        "the {section} at offset {offset} for {length} bytes does not fit in a {archive} byte archive"
    )]
    SectionOutOfBounds {
        section: &'static str,
        offset: u64,
        length: u64,
        archive: u64,
    },

    #[error("the root directory ends at byte {end}, past the {limit} byte budget")]
    RootDirectoryTooLarge { end: u64, limit: u64 },

    #[error(
        "an entry at offset {offset} for {length} bytes does not fit in the {section} section of {section_length} bytes"
    )]
    EntryOutOfBounds {
        section: &'static str,
        offset: u64,
        length: u64,
        section_length: u64,
    },

    #[error("a lookup followed more than {limit} levels of leaf directory")]
    LeafDepthExceeded { limit: u8 },
}
