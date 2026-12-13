#![cfg(feature = "object-store-sink")]

use std::error::Error;
use std::io;
use std::sync::Arc;
use std::sync::Mutex;

use libviprs::pmtiles::header::HEADER_BYTES;
use libviprs::pmtiles::{
    Header, ObjectStoreRangeReader, PmTilesError, RangeReader, Reader, TileType,
};
use libviprs::pyramid_reader::{PmTilesPyramidReader, PyramidReader};
use libviprs::sink::{SinkError, TileFormat};
use libviprs::sink_object_store::ObjectStore;

#[path = "common/pmtiles_oracle.rs"]
mod oracle;

const RASTER: &str = "raster-z0z2.pmtiles";

fn golden() -> Vec<u8> {
    oracle::golden(RASTER, oracle::RASTER_GOLDEN_SHA256)
}

const LAST_TILE: (u8, u32, u32) = (2, 3, 3);

fn exact(bytes: &[u8], offset: u64, len: usize) -> Result<Vec<u8>, SinkError> {
    let start = usize::try_from(offset)
        .map_err(|_| SinkError::Other(format!("offset {offset} does not fit this machine")))?;
    let end = start
        .checked_add(len)
        .ok_or_else(|| SinkError::Other("range end overflows".to_string()))?;
    bytes
        .get(start..end)
        .map(<[u8]>::to_vec)
        .ok_or_else(|| SinkError::Io(io::Error::from(io::ErrorKind::UnexpectedEof)))
}

struct PutOnlyStore;

impl ObjectStore for PutOnlyStore {
    fn put(&self, _key: &str, _bytes: &[u8]) -> Result<(), SinkError> {
        Ok(())
    }
}

struct ExactStore(Vec<u8>);

impl ObjectStore for ExactStore {
    fn put(&self, _key: &str, _bytes: &[u8]) -> Result<(), SinkError> {
        Err(SinkError::Unsupported("this double only reads".into()))
    }

    fn get_range(&self, _key: &str, offset: u64, len: usize) -> Result<Vec<u8>, SinkError> {
        exact(&self.0, offset, len)
    }

    fn size(&self, _key: &str) -> Result<Option<u64>, SinkError> {
        Ok(Some(self.0.len() as u64))
    }
}

struct SizelessStore(Vec<u8>);

impl ObjectStore for SizelessStore {
    fn put(&self, _key: &str, _bytes: &[u8]) -> Result<(), SinkError> {
        Err(SinkError::Unsupported("this double only reads".into()))
    }

    fn get_range(&self, _key: &str, offset: u64, len: usize) -> Result<Vec<u8>, SinkError> {
        exact(&self.0, offset, len)
    }
}

fn sizeless(bytes: Vec<u8>) -> ObjectStoreRangeReader {
    ObjectStoreRangeReader::new(Arc::new(SizelessStore(bytes)), "archive.pmtiles")
}

fn sized(bytes: Vec<u8>) -> ObjectStoreRangeReader {
    ObjectStoreRangeReader::new(Arc::new(ExactStore(bytes)), "archive.pmtiles")
}

struct WholeObjectStore(Vec<u8>);

impl ObjectStore for WholeObjectStore {
    fn put(&self, _key: &str, _bytes: &[u8]) -> Result<(), SinkError> {
        Err(SinkError::Unsupported("this double only reads".into()))
    }

    fn get_range(&self, _key: &str, _offset: u64, _len: usize) -> Result<Vec<u8>, SinkError> {
        Ok(self.0.clone())
    }

    fn size(&self, _key: &str) -> Result<Option<u64>, SinkError> {
        Ok(Some(self.0.len() as u64))
    }
}

struct TruncatingStore(Vec<u8>);

impl ObjectStore for TruncatingStore {
    fn put(&self, _key: &str, _bytes: &[u8]) -> Result<(), SinkError> {
        Err(SinkError::Unsupported("this double only reads".into()))
    }

    fn get_range(&self, _key: &str, offset: u64, len: usize) -> Result<Vec<u8>, SinkError> {
        let full = exact(&self.0, offset, len)?;
        let half = len / 2;
        Ok(full[..half].to_vec())
    }

    fn size(&self, _key: &str) -> Result<Option<u64>, SinkError> {
        Ok(Some(self.0.len() as u64))
    }
}

struct BrokenSizeStore {
    bytes: Vec<u8>,
    failure: fn() -> SinkError,
}

impl ObjectStore for BrokenSizeStore {
    fn put(&self, _key: &str, _bytes: &[u8]) -> Result<(), SinkError> {
        Err(SinkError::Unsupported("this double only reads".into()))
    }

    fn get_range(&self, _key: &str, offset: u64, len: usize) -> Result<Vec<u8>, SinkError> {
        exact(&self.bytes, offset, len)
    }

    fn size(&self, _key: &str) -> Result<Option<u64>, SinkError> {
        Err((self.failure)())
    }
}

struct RecordingStore {
    bytes: Vec<u8>,
    ranges: Mutex<Vec<(u64, usize)>>,
    sizes: Mutex<usize>,
    keys: Mutex<Vec<String>>,
}

impl RecordingStore {
    fn new(bytes: Vec<u8>) -> Self {
        Self {
            bytes,
            ranges: Mutex::new(Vec::new()),
            sizes: Mutex::new(0),
            keys: Mutex::new(Vec::new()),
        }
    }

    fn ranges(&self) -> Vec<(u64, usize)> {
        self.ranges
            .lock()
            .expect("the recorder is not poisoned")
            .clone()
    }

    fn size_calls(&self) -> usize {
        *self.sizes.lock().expect("the recorder is not poisoned")
    }

    fn keys(&self) -> Vec<String> {
        self.keys
            .lock()
            .expect("the recorder is not poisoned")
            .clone()
    }
}

impl ObjectStore for RecordingStore {
    fn put(&self, _key: &str, _bytes: &[u8]) -> Result<(), SinkError> {
        Err(SinkError::Unsupported("this double only reads".into()))
    }

    fn get_range(&self, key: &str, offset: u64, len: usize) -> Result<Vec<u8>, SinkError> {
        self.ranges
            .lock()
            .expect("the recorder is not poisoned")
            .push((offset, len));
        self.keys
            .lock()
            .expect("the recorder is not poisoned")
            .push(key.to_string());
        exact(&self.bytes, offset, len)
    }

    fn size(&self, key: &str) -> Result<Option<u64>, SinkError> {
        *self.sizes.lock().expect("the recorder is not poisoned") += 1;
        self.keys
            .lock()
            .expect("the recorder is not poisoned")
            .push(key.to_string());
        Ok(Some(self.bytes.len() as u64))
    }
}

struct InMemory(Vec<u8>);

impl RangeReader for InMemory {
    fn read_range(&self, offset: u64, len: usize) -> io::Result<Vec<u8>> {
        let start = usize::try_from(offset)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "offset"))?;
        let end = start
            .checked_add(len)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "end"))?;
        self.0
            .get(start..end)
            .map(<[u8]>::to_vec)
            .ok_or_else(|| io::Error::from(io::ErrorKind::UnexpectedEof))
    }

    fn size(&self) -> io::Result<Option<u64>> {
        Ok(Some(self.0.len() as u64))
    }
}

fn sink_error_in_chain<'a>(err: &'a (dyn Error + 'static)) -> Option<&'a SinkError> {
    let mut current = Some(err);
    while let Some(link) = current {
        if let Some(sink) = link.downcast_ref::<SinkError>() {
            return Some(sink);
        }
        current = link.source();
    }
    None
}

#[test]
fn the_defaulted_read_methods_refuse_and_size_does_not_answer_ok_none() {
    let store = PutOnlyStore;

    match store.get_range("k", 0, 127) {
        Err(SinkError::Unsupported(message)) => {
            assert!(
                message.contains("get_range"),
                "the refusal must name the operation, got: {message}"
            );
        }
        other => panic!("a write-only backend must refuse get_range, got {other:?}"),
    }

    match store.size("k") {
        Err(SinkError::Unsupported(message)) => {
            assert!(
                message.contains("size"),
                "the refusal must name the operation, got: {message}"
            );
        }
        Ok(None) => panic!(
            "the default `size` must REFUSE. `Ok(None)` is a legal RangeReader \
             answer, so a backend inheriting it would silently disable the four \
             SectionOutOfBounds checks in Reader::new"
        ),
        other => panic!("a write-only backend must refuse size, got {other:?}"),
    }

    assert!(store.put("k", b"x").is_ok());
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_backend_that_ignores_the_range_is_refused_rather_than_read_from_the_front() {
    let bytes = golden();

    assert!(
        Header::decode(&bytes[..HEADER_BYTES]).is_ok(),
        "the control: the first 127 bytes of a whole-object body ARE a valid \
         header, which is why a bridge with no length check cannot notice"
    );

    let reader =
        ObjectStoreRangeReader::new(Arc::new(WholeObjectStore(bytes.clone())), "archive.pmtiles");

    let err = reader
        .read_range(0, HEADER_BYTES)
        .expect_err("a body longer than the range must be refused");
    let text = err.to_string();
    assert!(
        text.contains(&bytes.len().to_string()) && text.contains(&HEADER_BYTES.to_string()),
        "the refusal must name what it asked for and what it got, got: {text}"
    );

    assert!(
        Reader::new(reader).is_err(),
        "an archive opened over a backend that ignores Range must not open"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_truncated_body_is_refused_rather_than_handed_back_short() {
    let bytes = golden();
    let reader =
        ObjectStoreRangeReader::new(Arc::new(TruncatingStore(bytes.clone())), "archive.pmtiles");

    let err = reader
        .read_range(0, HEADER_BYTES)
        .expect_err("a short body must be refused");
    let text = err.to_string();
    assert!(
        text.contains(&HEADER_BYTES.to_string()) && text.contains(&(HEADER_BYTES / 2).to_string()),
        "the refusal must name both lengths, got: {text}"
    );

    assert!(
        Reader::new(reader).is_err(),
        "an archive opened over a truncating backend must not open"
    );

    let good = Reader::new(sized(bytes)).expect("the golden opens over an exact backend");
    let (z, x, y) = LAST_TILE;
    assert!(good.get_tile(z, x, y).expect("a lookup").is_some());
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_zero_length_range_is_answered_without_touching_the_backend() {
    let store = Arc::new(RecordingStore::new(golden()));
    let reader = ObjectStoreRangeReader::new(store.clone(), "archive.pmtiles");

    assert!(
        reader
            .read_range(324, 0)
            .expect("empty is not an error")
            .is_empty()
    );
    assert!(
        store.ranges().is_empty(),
        "a zero-length range must not become a request, got {:?}",
        store.ranges()
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_backend_with_no_size_opens_the_archive_and_serves_tiles() {
    let reader = Reader::new(sizeless(golden())).expect("an archive with no known size opens");

    assert_eq!(
        reader.archive_size(),
        None,
        "a refused size is reported as unknown, which is the legal RangeReader answer"
    );
    assert_eq!(reader.tile_format(), TileType::Png);

    let (z, x, y) = LAST_TILE;
    let tile = reader
        .get_tile(z, x, y)
        .expect("a lookup over a sizeless backend")
        .expect("the golden holds the top-right tile of its top level");
    assert!(!tile.is_empty());

    let sized_reader = Reader::new(sized(golden())).expect("the sized backend opens");
    assert_eq!(
        Some(tile),
        sized_reader.get_tile(z, x, y).expect("a lookup"),
        "the two backends must serve the same bytes"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_transient_size_failure_stops_the_open_rather_than_reading_as_unknown() {
    for failure in [
        (|| SinkError::Io(io::Error::from(io::ErrorKind::ConnectionReset))) as fn() -> SinkError,
        || SinkError::Other("the bucket answered 503".to_string()),
    ] {
        let reader = ObjectStoreRangeReader::new(
            Arc::new(BrokenSizeStore {
                bytes: golden(),
                failure,
            }),
            "archive.pmtiles",
        );

        assert!(
            reader.size().is_err(),
            "a failed size must stay a failure; only SinkError::Unsupported means unknown"
        );

        let err = Reader::new(reader)
            .expect_err("a reader must not open over a backend whose size failed");
        assert!(
            matches!(err, PmTilesError::Io(_)),
            "a transport failure surfaces as I/O, got {err:?}"
        );
    }

    assert!(
        Reader::new(sizeless(golden())).is_ok(),
        "the control: only SinkError::Unsupported reads as an unknown size"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn what_a_missing_size_costs_on_an_archive_that_is_actually_broken() {
    let mut truncated = golden();
    truncated.truncate(900);

    let err = Reader::new(sized(truncated.clone()))
        .expect_err("a truncated archive is refused when the size is known");
    assert!(
        matches!(err, PmTilesError::SectionOutOfBounds { .. }),
        "the bounds check is what refuses it, got {err:?}"
    );

    let reader = Reader::new(sizeless(truncated))
        .expect("without a size there is no total to check the sections against");
    assert_eq!(reader.archive_size(), None);

    let header_tile_data_offset = reader.header().tile_data_offset;
    let last = *reader
        .root_entries()
        .last()
        .expect("the golden's root addresses every tile");
    assert!(
        header_tile_data_offset + last.offset + u64::from(last.length) > 900,
        "the control: the last blob must really be past the truncation point"
    );

    let (z, x, y) = LAST_TILE;
    assert!(
        reader.get_tile(z, x, y).is_err(),
        "the failure is deferred to the fetch rather than prevented at open"
    );

    let mut moved_root = golden();
    assert_eq!(
        moved_root.len(),
        1878,
        "the golden is the one the pin names"
    );
    moved_root[8..16].copy_from_slice(&999_999u64.to_le_bytes());

    let err = Reader::new(sized(moved_root.clone()))
        .expect_err("a root past the end is refused when the size is known");
    assert!(
        matches!(err, PmTilesError::SectionOutOfBounds { .. }),
        "the bounds check is what refuses it, got {err:?}"
    );

    let err =
        Reader::new(sizeless(moved_root)).expect_err("the root budget still refuses this one");
    assert!(
        matches!(err, PmTilesError::RootDirectoryTooLarge { .. }),
        "a different, weaker refusal than the bounds check, got {err:?}"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn opening_an_archive_is_one_size_and_two_ranges_at_the_header_s_own_offsets() {
    let bytes = golden();
    let header = Header::decode(&bytes[..HEADER_BYTES]).expect("the golden's header decodes");
    assert!(
        header.root_length > 0,
        "the control: an archive with an empty root would make the second \
         range a zero-length one and this pin vacuous"
    );

    let store = Arc::new(RecordingStore::new(bytes));
    let reader = Reader::new(ObjectStoreRangeReader::new(
        store.clone(),
        "tiles/drawing.pmtiles",
    ))
    .expect("the golden opens");

    assert_eq!(
        store.size_calls(),
        1,
        "the size is asked for once at open and never again"
    );
    assert_eq!(
        store.ranges(),
        vec![
            (0, HEADER_BYTES),
            (
                header.root_offset,
                usize::try_from(header.root_length).expect("a root fits a usize")
            ),
        ],
        "an open is the header and the root, at the header's own numbers"
    );

    assert!(
        store.keys().iter().all(|k| k == "tiles/drawing.pmtiles"),
        "every call must carry the key verbatim, got {:?}",
        store.keys()
    );

    let (z, x, y) = LAST_TILE;
    assert!(reader.get_tile(z, x, y).expect("a lookup").is_some());
    assert_eq!(
        store.size_calls(),
        1,
        "a tile fetch must not ask for the size again"
    );
    assert_eq!(
        store.ranges().len(),
        3,
        "a clustered archive with no leaves serves a tile in one more range"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn the_bridge_reports_the_store_and_the_key_it_was_built_with() {
    let store: Arc<dyn ObjectStore> = Arc::new(ExactStore(golden()));
    let reader = ObjectStoreRangeReader::new(store.clone(), "tiles/drawing.pmtiles");

    assert_eq!(reader.key(), "tiles/drawing.pmtiles");
    assert!(
        Arc::ptr_eq(reader.store(), &store),
        "the bridge must hand back the backend it was given, not a copy"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn an_object_store_failure_keeps_its_typed_sink_error_in_the_source_chain() {
    let reader = ObjectStoreRangeReader::new(
        Arc::new(BrokenSizeStore {
            bytes: golden(),
            failure: || SinkError::Io(io::Error::from(io::ErrorKind::ConnectionReset)),
        }),
        "archive.pmtiles",
    );

    let err = Reader::new(reader).expect_err("the size failed, so the open fails");
    let sink = sink_error_in_chain(&err).expect(
        "the concrete SinkError must survive into the source() chain rather than \
         being stringified",
    );
    assert!(
        matches!(sink, SinkError::Io(_)),
        "and it must be the variant the backend reported, got {sink:?}"
    );

    let reader =
        ObjectStoreRangeReader::new(Arc::new(SizelessStore(vec![0u8; 10])), "archive.pmtiles");
    let err = reader
        .read_range(0, HEADER_BYTES)
        .expect_err("ten bytes is not a header");
    let sink = sink_error_in_chain(&err).expect("a read failure carries its SinkError too");
    assert!(matches!(sink, SinkError::Io(_)), "got {sink:?}");
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_boxed_and_an_arced_range_reader_can_open_an_archive() {
    let boxed: Box<dyn RangeReader> = Box::new(InMemory(golden()));
    let from_box = Reader::new(boxed).expect("a boxed trait object opens an archive");

    let arced: Arc<dyn RangeReader> = Arc::new(InMemory(golden()));
    let from_arc = Reader::new(arced).expect("an arced trait object opens an archive");

    let (z, x, y) = LAST_TILE;
    let a = from_box
        .get_tile(z, x, y)
        .expect("a lookup")
        .expect("a tile");
    let b = from_arc
        .get_tile(z, x, y)
        .expect("a lookup")
        .expect("a tile");
    assert_eq!(a, b, "the two wrappers must read the same bytes");

    let sized_box = Reader::new(Box::new(InMemory(golden())))
        .expect("a box around a concrete reader opens too");
    assert_eq!(sized_box.archive_size(), Some(1878));
}

#[test]
#[cfg_attr(miri, ignore)]
fn the_pyramid_reader_opens_over_an_injected_store() {
    let store: Arc<dyn ObjectStore> = Arc::new(ExactStore(golden()));
    let pyramid = PmTilesPyramidReader::try_from_object_store(store, "tiles/drawing.pmtiles")
        .expect("the golden opens through an object store");

    let described = pyramid.describe().expect("it describes itself");
    assert_eq!(described.min_level, 0);
    assert_eq!(described.max_level, 2);
    assert_eq!(described.tile_size, None);
    assert_eq!(described.layout, None);
    assert_eq!(described.format, Some(TileFormat::Png));

    let coord = libviprs::planner::TileCoord {
        level: 2,
        col: 3,
        row: 3,
    };
    assert!(
        pyramid.tile(coord).expect("a lookup").is_some(),
        "the pyramid reader must serve the tile the archive holds"
    );

    let boxed: Box<dyn PyramidReader> = Box::new(
        PmTilesPyramidReader::try_from_object_store(
            Arc::new(ExactStore(golden())),
            "tiles/drawing.pmtiles",
        )
        .expect("the golden opens"),
    );
    assert!(boxed.tile(coord).expect("a lookup").is_some());
}

#[test]
#[cfg_attr(miri, ignore)]
fn from_reader_and_reader_work_for_a_non_file_backend() {
    let inner = Reader::new(sized(golden())).expect("the golden opens");
    let pyramid = PmTilesPyramidReader::from_reader(inner);

    assert_eq!(pyramid.reader().archive_size(), Some(1878));
    assert_eq!(pyramid.reader().tile_format(), TileType::Png);
    assert_eq!(pyramid.reader().source().key(), "archive.pmtiles");

    let boxed: Reader<Box<dyn RangeReader>> =
        Reader::new(Box::new(InMemory(golden())) as Box<dyn RangeReader>)
            .expect("a boxed backend opens");
    let pyramid = PmTilesPyramidReader::from_reader(boxed);
    assert_eq!(
        pyramid.describe().expect("it describes itself").max_level,
        2
    );
}
