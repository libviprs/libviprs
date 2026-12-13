use std::io;
use std::path::Path;
use std::sync::Mutex;

use libviprs::observe::NoopObserver;
use libviprs::planner::{Layout, PyramidPlan, PyramidPlanner};
use libviprs::pmtiles::{RangeReader, Reader};
use libviprs::pyramid_reader::{PmTilesPyramidReader, PyramidReader};
use libviprs::sink::TileFormat;
use libviprs::sink_pmtiles::PmTilesSink;
use libviprs::verify::{TileEvidence, pyramid_verify};
use libviprs::{EngineBuilder, EngineKind, PixelFormat, Raster};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Request {
    offset: u64,
    len: usize,
}

struct Counting {
    bytes: Vec<u8>,
    requests: Mutex<Vec<Request>>,
    local: bool,
}

impl Counting {
    fn new(bytes: Vec<u8>) -> Self {
        Self {
            bytes,
            requests: Mutex::new(Vec::new()),
            local: true,
        }
    }

    fn ranged(bytes: Vec<u8>) -> Self {
        Self {
            bytes,
            requests: Mutex::new(Vec::new()),
            local: false,
        }
    }

    fn forget(&self) {
        self.requests
            .lock()
            .expect("the log is not poisoned")
            .clear();
    }

    fn requests(&self) -> Vec<Request> {
        self.requests
            .lock()
            .expect("the log is not poisoned")
            .clone()
    }
}

impl RangeReader for Counting {
    fn read_range(&self, offset: u64, len: usize) -> io::Result<Vec<u8>> {
        self.requests
            .lock()
            .expect("the log is not poisoned")
            .push(Request { offset, len });
        let start = usize::try_from(offset)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "offset past usize"))?;
        let end = start
            .checked_add(len)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "range overflows"))?;
        if end > self.bytes.len() {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "the range reaches past the archive",
            ));
        }
        Ok(self.bytes[start..end].to_vec())
    }

    fn size(&self) -> io::Result<Option<u64>> {
        Ok(Some(self.bytes.len() as u64))
    }

    fn is_local_file(&self) -> bool {
        self.local
    }
}

fn gradient(w: u32, h: u32) -> Raster {
    let mut data = vec![0u8; w as usize * h as usize * 3];
    for y in 0..h {
        for x in 0..w {
            let off = (y as usize * w as usize + x as usize) * 3;
            data[off] = (x % 251) as u8;
            data[off + 1] = (y % 241) as u8;
            data[off + 2] = ((x * 7 + y * 13) % 239) as u8;
        }
    }
    Raster::new(w, h, PixelFormat::Rgb8, data).expect("a gradient raster is well formed")
}

fn plan_for(w: u32, h: u32, tile: u32) -> PyramidPlan {
    PyramidPlanner::new(w, h, tile, 0, Layout::Xyz)
        .expect("an Xyz plan over a positive source is valid")
        .plan()
}

fn write_archive(path: &Path, plan: &PyramidPlan, src: &Raster) {
    let sink = PmTilesSink::builder(path)
        .plan(plan.clone())
        .build()
        .expect("the archive sink builds for an Overwrite run");
    EngineBuilder::new(src, plan.clone(), sink)
        .with_engine(EngineKind::Monolithic)
        .run()
        .expect("the archive run succeeds");
    assert!(path.is_file(), "the run published {}", path.display());
}

fn served(dir: &Path) -> (PyramidPlan, PmTilesPyramidReader<Counting>) {
    let plan = plan_for(512, 512, 256);
    let archive = dir.join("counted.pmtiles");
    write_archive(&archive, &plan, &gradient(512, 512));

    let bytes = std::fs::read(&archive).expect("read the archive back");
    let reader = Reader::new(Counting::new(bytes)).expect("the archive opens");
    reader.source().forget();
    (plan, PmTilesPyramidReader::from_reader(reader))
}

fn payload_bytes(pyramid: &PmTilesPyramidReader<Counting>) -> u64 {
    let header = pyramid.reader().header();
    let start = header.tile_data_offset;
    let end = start + header.tile_data_length;
    pyramid
        .reader()
        .source()
        .requests()
        .iter()
        .filter(|request| request.offset >= start && request.offset < end)
        .map(|request| request.len as u64)
        .sum()
}

fn header_fetches(pyramid: &PmTilesPyramidReader<Counting>) -> usize {
    pyramid
        .reader()
        .source()
        .requests()
        .iter()
        .filter(|request| request.offset == 0)
        .count()
}

#[test]
#[cfg_attr(miri, ignore)]
fn payload_reads_are_visible_to_the_classifier() {
    let dir = tempfile::tempdir().expect("tempdir");
    let (plan, pyramid) = served(dir.path());

    let mut fetched = 0u64;
    for coord in plan.tile_coords() {
        let bytes = pyramid
            .tile(coord)
            .expect("reading a tile from a sound archive")
            .unwrap_or_else(|| panic!("{coord:?} is missing from the archive"));
        fetched += bytes.len() as u64;
    }

    assert!(fetched > 0, "the archive stores no bytes at all");
    assert_eq!(
        payload_bytes(&pyramid),
        fetched,
        "the classifier saw {} payload bytes and the tiles were {fetched} bytes, \
         so it is not looking at the tile-data section",
        payload_bytes(&pyramid)
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_verify_over_a_local_archive_fetches_no_tile_payload() {
    let dir = tempfile::tempdir().expect("tempdir");
    let (plan, pyramid) = served(dir.path());

    let result = pyramid_verify(&pyramid, &plan, Some(TileFormat::Png), &NoopObserver)
        .expect("a good archive verifies against its own plan");

    assert_eq!(
        payload_bytes(&pyramid),
        0,
        "the verify pulled {} bytes out of the tile-data section to learn {} \
         lengths the directory already carries",
        payload_bytes(&pyramid),
        plan.tile_coords().count()
    );
    assert_eq!(
        result.bytes_read, 0,
        "the run reports {} bytes read and it read none, which is the same \
         claim the fetch above disproves",
        result.bytes_read
    );
    assert_eq!(
        result.tile_evidence,
        Some(TileEvidence::LengthsFromTheIndex),
        "a run that took lengths has to report that it took lengths"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_verify_over_a_ranged_transport_reads_every_payload() {
    let dir = tempfile::tempdir().expect("tempdir");
    let plan = plan_for(512, 512, 256);
    let archive = dir.path().join("ranged.pmtiles");
    write_archive(&archive, &plan, &gradient(512, 512));
    let bytes = std::fs::read(&archive).expect("read the archive back");

    let reader = Reader::new(Counting::ranged(bytes)).expect("the archive opens");
    reader.source().forget();
    let pyramid = PmTilesPyramidReader::from_reader(reader);

    let result = pyramid_verify(&pyramid, &plan, Some(TileFormat::Png), &NoopObserver)
        .expect("a good archive verifies whichever way its bytes arrive");

    let fetched = payload_bytes(&pyramid);
    assert!(
        fetched > 0,
        "the verify read nothing out of the tile-data section, so an archive \
         whose payloads are gone would look identical to this one"
    );
    assert_eq!(
        result.bytes_read, fetched,
        "the run reports {} bytes read and fetched {fetched} from the \
         tile-data section; those are the same bytes and have to agree",
        result.bytes_read
    );
    assert_eq!(
        result.tile_evidence,
        Some(TileEvidence::PayloadsRead),
        "a run that read every payload has to report that it did"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_verify_walks_the_archive_once() {
    let dir = tempfile::tempdir().expect("tempdir");
    let (plan, pyramid) = served(dir.path());

    pyramid_verify(&pyramid, &plan, Some(TileFormat::Png), &NoopObserver)
        .expect("a good archive verifies against its own plan");

    let walks = header_fetches(&pyramid);
    assert!(
        walks > 0,
        "the verify never read the header, so it never walked the archive at \
         all and this cell is no longer about walking it twice"
    );
    assert_eq!(
        walks, 1,
        "the verify walked the archive {walks} times; one walk answers both \
         the structural check and the addressed count"
    );
}

struct IndexOnly {
    bytes: Vec<u8>,
    tile_data: std::ops::Range<u64>,
}

impl IndexOnly {
    fn new(bytes: Vec<u8>) -> Self {
        let header =
            libviprs::pmtiles::Header::decode(&bytes[..libviprs::pmtiles::header::HEADER_BYTES])
                .expect("the sink wrote a v3 header");
        let start = header.tile_data_offset;
        Self {
            bytes,
            tile_data: start..start + header.tile_data_length,
        }
    }
}

impl RangeReader for IndexOnly {
    fn read_range(&self, offset: u64, len: usize) -> io::Result<Vec<u8>> {
        if self.tile_data.contains(&offset) {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "the tile data range is not there",
            ));
        }
        let start = usize::try_from(offset)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "offset past usize"))?;
        let end = start
            .checked_add(len)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "range overflows"))?;
        if end > self.bytes.len() {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "the range reaches past the archive",
            ));
        }
        Ok(self.bytes[start..end].to_vec())
    }

    fn size(&self) -> io::Result<Option<u64>> {
        Ok(Some(self.bytes.len() as u64))
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn an_archive_whose_tile_data_cannot_be_fetched_does_not_verify() {
    let dir = tempfile::tempdir().expect("tempdir");
    let plan = plan_for(512, 512, 256);
    let archive = dir.path().join("half-served.pmtiles");
    write_archive(&archive, &plan, &gradient(512, 512));
    let bytes = std::fs::read(&archive).expect("read the archive back");

    let whole = Reader::new(Counting::new(bytes.clone())).expect("the archive opens");
    pyramid_verify(
        &PmTilesPyramidReader::from_reader(whole),
        &plan,
        Some(TileFormat::Png),
        &NoopObserver,
    )
    .expect("served whole, this archive verifies");

    let reader = Reader::new(IndexOnly::new(bytes)).expect("the index alone opens the archive");
    let pyramid = PmTilesPyramidReader::from_reader(reader);

    pyramid
        .structural_summary()
        .expect("the index is intact, so the structural walk is clean");

    let result = pyramid_verify(&pyramid, &plan, Some(TileFormat::Png), &NoopObserver);
    let err = result.err().unwrap_or_else(|| {
        panic!(
            "an archive whose every tile payload is unfetchable verified clean; \
             a run that reads no tile data cannot tell that from an archive \
             that is all there"
        )
    });
    assert!(
        !err.to_string().is_empty(),
        "the refusal has to say something"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_local_file_still_reads_lengths_rather_than_payloads() {
    let dir = tempfile::tempdir().expect("tempdir");
    let plan = plan_for(512, 512, 256);
    let archive = dir.path().join("local.pmtiles");
    write_archive(&archive, &plan, &gradient(512, 512));

    let pyramid = PmTilesPyramidReader::try_open(&archive).expect("the archive opens");
    let result = pyramid_verify(&pyramid, &plan, Some(TileFormat::Png), &NoopObserver)
        .expect("a good archive on disk verifies");

    assert_eq!(
        result.tile_evidence,
        Some(TileEvidence::LengthsFromTheIndex),
        "a local file is exactly the case the cheap probe is justified for"
    );
    assert_eq!(result.bytes_read, 0, "and it read no payload to do it");
}
