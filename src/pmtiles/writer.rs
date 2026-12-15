use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::pmtiles::directory::serialize_entries;
use crate::pmtiles::header::HEADER_BYTES;
use crate::pmtiles::tileid::zxy_to_tileid;
use crate::pmtiles::{Compression, Entry, Header, Metadata, PmTilesError, TileType};

const ROOT_CEILING: u64 = 16384;

const ROOT_BUDGET: usize = (ROOT_CEILING as usize) - HEADER_BYTES;

const ROOT_ONLY_MAX_ENTRIES: u64 = 16384;

pub(crate) const DEFAULT_LEAF_ENTRIES: usize = 4096;

const SORT_RUN_RECORDS: usize = 1 << 20;

const SPILL_RECORD_BYTES: usize = 8 + 8 + 4;

const MAX_MERGE_FANIN: usize = 128;

const MERGE_CURSOR_RECORDS: usize = 256;

const ENTRY_RECORD_BYTES: usize = 8 + 8 + 4 + 4;

const ORDER_RECORD_BYTES: usize = 8 + 4;

const COPY_BUFFER_BYTES: usize = 64 * 1024;

pub const DEDUPE_WINDOW_WAYS: usize = 8;

pub const DEDUPE_BYTES_PER_PAYLOAD: usize = 65;

const DEFAULT_DEDUPE_MEMORY_BYTES: usize = 8 * 1024 * 1024;

const UNPLACED: u64 = u64::MAX;

static SCRATCH_SEQ: AtomicU64 = AtomicU64::new(0);

mod probe {
    #[cfg(test)]
    use std::cell::Cell;

    #[cfg(test)]
    thread_local! {
        static SYNCS: Cell<usize> = const { Cell::new(0) };
        static STAGED_READS: Cell<usize> = const { Cell::new(0) };
        static LEAF_ATTEMPTS: Cell<usize> = const { Cell::new(0) };
        static LEAF_ENTRIES_USED: Cell<usize> = const { Cell::new(0) };
    }

    pub(super) fn sync() {
        #[cfg(test)]
        SYNCS.with(|c| c.set(c.get() + 1));
    }

    pub(super) fn staged_read() {
        #[cfg(test)]
        STAGED_READS.with(|c| c.set(c.get() + 1));
    }

    pub(super) fn leaf_attempt() {
        #[cfg(test)]
        LEAF_ATTEMPTS.with(|c| c.set(c.get() + 1));
    }

    pub(super) fn leaf_entries_used(entries: usize) {
        #[cfg(test)]
        LEAF_ENTRIES_USED.with(|c| c.set(entries));
        #[cfg(not(test))]
        let _ = entries;
    }

    #[cfg(test)]
    pub(super) fn reset() {
        SYNCS.with(|c| c.set(0));
        STAGED_READS.with(|c| c.set(0));
        LEAF_ATTEMPTS.with(|c| c.set(0));
        LEAF_ENTRIES_USED.with(|c| c.set(0));
    }

    #[cfg(test)]
    pub(super) fn syncs() -> usize {
        SYNCS.with(Cell::get)
    }

    #[cfg(test)]
    pub(super) fn staged_reads() -> usize {
        STAGED_READS.with(Cell::get)
    }

    #[cfg(test)]
    pub(super) fn leaf_attempts() -> usize {
        LEAF_ATTEMPTS.with(Cell::get)
    }

    #[cfg(test)]
    pub(super) fn leaf_entries() -> usize {
        LEAF_ENTRIES_USED.with(Cell::get)
    }
}

fn sync_data(file: &File) -> std::io::Result<()> {
    probe::sync();
    file.sync_data()
}

fn sync_all(file: &File) -> std::io::Result<()> {
    probe::sync();
    file.sync_all()
}

#[derive(Clone, Copy)]
struct WindowSlot {
    hash: [u8; 32],
    data_offset: u64,
    length: u32,
}

impl WindowSlot {
    const EMPTY: Self = Self {
        hash: [0; 32],
        data_offset: 0,
        length: 0,
    };

    fn is_empty(&self) -> bool {
        self.length == 0
    }
}

const RECENCY_IDENTITY: u32 = 0x7654_3210;

fn touch(order: u32, way: usize) -> u32 {
    let way = way as u32;
    let mut out = way;
    let mut shift = 4;
    for slot in 0..DEDUPE_WINDOW_WAYS {
        let other = (order >> (4 * slot)) & 0xF;
        if other != way {
            out |= other << shift;
            shift += 4;
        }
    }
    out
}

fn least_recent(order: u32) -> usize {
    ((order >> (4 * (DEDUPE_WINDOW_WAYS - 1))) & 0xF) as usize
}

const INITIAL_SETS: usize = 16;

const EXACT_BELOW_SLOTS: usize = 16 * 1024;

fn wants_growth(len: usize, slots: usize, set_full: bool) -> bool {
    len * 2 > slots || (set_full && slots < EXACT_BELOW_SLOTS)
}

fn ways_oldest_first(order: u32) -> impl Iterator<Item = usize> {
    (0..DEDUPE_WINDOW_WAYS)
        .rev()
        .map(move |pos| ((order >> (4 * pos)) & 0xF) as usize)
}

struct DedupeWindow {
    slots: Box<[WindowSlot]>,
    recency: Box<[u32]>,
    sets: usize,
    max_sets: usize,
    len: usize,
}

impl DedupeWindow {
    #[cfg(test)]
    fn with_sets(sets: usize) -> Self {
        Self::sized(sets, sets)
    }

    fn growing(max_sets: usize) -> Self {
        Self::sized(max_sets.min(INITIAL_SETS), max_sets)
    }

    fn sized(sets: usize, max_sets: usize) -> Self {
        Self {
            slots: vec![WindowSlot::EMPTY; sets * DEDUPE_WINDOW_WAYS].into_boxed_slice(),
            recency: vec![RECENCY_IDENTITY; sets].into_boxed_slice(),
            sets,
            max_sets,
            len: 0,
        }
    }

    fn grow(&mut self) {
        let mut next = Self::sized((self.sets * 2).min(self.max_sets), self.max_sets);
        for set in 0..self.sets {
            let base = set * DEDUPE_WINDOW_WAYS;
            for way in ways_oldest_first(self.recency[set]) {
                let slot = self.slots[base + way];
                if !slot.is_empty() {
                    next.insert_slot(slot);
                }
            }
        }
        *self = next;
    }

    fn set_of(&self, hash: &[u8; 32]) -> usize {
        let key = u64::from_le_bytes(hash[..8].try_into().expect("8 bytes"));
        ((u128::from(key) * self.sets as u128) >> 64) as usize
    }

    fn get(&mut self, hash: &[u8; 32]) -> Option<(u64, u32)> {
        let set = self.set_of(hash);
        let base = set * DEDUPE_WINDOW_WAYS;
        for way in 0..DEDUPE_WINDOW_WAYS {
            let slot = self.slots[base + way];
            if !slot.is_empty() && slot.hash == *hash {
                self.recency[set] = touch(self.recency[set], way);
                return Some((slot.data_offset, slot.length));
            }
        }
        None
    }

    fn insert(&mut self, hash: [u8; 32], data_offset: u64, length: u32) {
        while self.sets < self.max_sets
            && (wants_growth(self.len, self.slots.len(), self.set_is_full(&hash)))
        {
            self.grow();
        }
        self.insert_slot(WindowSlot {
            hash,
            data_offset,
            length,
        });
    }

    fn set_is_full(&self, hash: &[u8; 32]) -> bool {
        let base = self.set_of(hash) * DEDUPE_WINDOW_WAYS;
        self.slots[base..base + DEDUPE_WINDOW_WAYS]
            .iter()
            .all(|slot| !slot.is_empty())
    }

    fn insert_slot(&mut self, slot: WindowSlot) {
        let hash = slot.hash;
        let set = self.set_of(&hash);
        let base = set * DEDUPE_WINDOW_WAYS;
        let way = match (0..DEDUPE_WINDOW_WAYS).find(|way| self.slots[base + way].is_empty()) {
            Some(way) => {
                self.len += 1;
                way
            }
            None => least_recent(self.recency[set]),
        };
        self.slots[base + way] = slot;
        self.recency[set] = touch(self.recency[set], way);
    }
}

#[derive(Clone, Copy)]
struct RepeatSlot {
    staged: u64,
    placed: u64,
}

const NO_STAGED_OFFSET: u64 = u64::MAX;

struct RepeatTable {
    slots: Box<[RepeatSlot]>,
    recency: Box<[u32]>,
    sets: usize,
    max_sets: usize,
    len: usize,
}

impl RepeatTable {
    fn growing(max_sets: usize) -> Self {
        Self::sized(max_sets.min(INITIAL_SETS), max_sets)
    }

    fn sized(sets: usize, max_sets: usize) -> Self {
        Self {
            slots: vec![
                RepeatSlot {
                    staged: NO_STAGED_OFFSET,
                    placed: UNPLACED,
                };
                sets * DEDUPE_WINDOW_WAYS
            ]
            .into_boxed_slice(),
            recency: vec![RECENCY_IDENTITY; sets].into_boxed_slice(),
            sets,
            max_sets,
            len: 0,
        }
    }

    fn grow(&mut self) {
        let mut next = Self::sized((self.sets * 2).min(self.max_sets), self.max_sets);
        for set in 0..self.sets {
            let base = set * DEDUPE_WINDOW_WAYS;
            for way in ways_oldest_first(self.recency[set]) {
                let slot = self.slots[base + way];
                if slot.staged != NO_STAGED_OFFSET {
                    next.place_slot(slot);
                }
            }
        }
        *self = next;
    }

    fn set_of(&self, staged: u64) -> usize {
        let key = staged.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        ((u128::from(key) * self.sets as u128) >> 64) as usize
    }

    fn mark(&mut self, staged: u64) {
        let set = self.set_of(staged);
        let base = set * DEDUPE_WINDOW_WAYS;
        for way in 0..DEDUPE_WINDOW_WAYS {
            if self.slots[base + way].staged == staged {
                self.recency[set] = touch(self.recency[set], way);
                return;
            }
        }
        while self.sets < self.max_sets
            && (wants_growth(self.len, self.slots.len(), self.set_is_full(staged)))
        {
            self.grow();
        }
        self.place_slot(RepeatSlot {
            staged,
            placed: UNPLACED,
        });
    }

    fn set_is_full(&self, staged: u64) -> bool {
        let base = self.set_of(staged) * DEDUPE_WINDOW_WAYS;
        self.slots[base..base + DEDUPE_WINDOW_WAYS]
            .iter()
            .all(|slot| slot.staged != NO_STAGED_OFFSET)
    }

    fn place_slot(&mut self, slot: RepeatSlot) {
        let set = self.set_of(slot.staged);
        let base = set * DEDUPE_WINDOW_WAYS;
        let way = match (0..DEDUPE_WINDOW_WAYS)
            .find(|way| self.slots[base + way].staged == NO_STAGED_OFFSET)
        {
            Some(way) => {
                self.len += 1;
                way
            }
            None => least_recent(self.recency[set]),
        };
        self.slots[base + way] = slot;
        self.recency[set] = touch(self.recency[set], way);
    }

    fn placement(&mut self, staged: u64) -> Option<&mut u64> {
        let set = self.set_of(staged);
        let base = set * DEDUPE_WINDOW_WAYS;
        let way = (0..DEDUPE_WINDOW_WAYS).find(|way| self.slots[base + way].staged == staged)?;
        Some(&mut self.slots[base + way].placed)
    }
}

fn dedupe_sets(budget: usize) -> usize {
    (budget / (DEDUPE_WINDOW_WAYS * DEDUPE_BYTES_PER_PAYLOAD)).max(1)
}

pub fn content_hash(bytes: &[u8]) -> [u8; 32] {
    *blake3::hash(bytes).as_bytes()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum Layout {
    #[default]
    TileId,
    Arrival,
}

#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct WriterOptions {
    pub tile_type: TileType,
    pub tile_compression: Compression,
    pub internal_compression: Compression,
    pub metadata: Metadata,
    pub bounds_degrees: [f64; 4],
    pub center_degrees: (f64, f64),
    pub center_zoom: Option<u8>,
    pub leaf_entries: usize,
    pub sort_buffer_records: usize,
    pub dedupe_memory_bytes: usize,
    pub layout: Layout,
}

impl Default for WriterOptions {
    fn default() -> Self {
        Self {
            tile_type: TileType::Unknown,
            tile_compression: Compression::None,
            internal_compression: Compression::Gzip,
            metadata: Metadata::default(),
            bounds_degrees: [-180.0, -85.051_128_7, 180.0, 85.051_128_7],
            center_degrees: (0.0, 0.0),
            center_zoom: None,
            leaf_entries: DEFAULT_LEAF_ENTRIES,
            sort_buffer_records: SORT_RUN_RECORDS,
            dedupe_memory_bytes: DEFAULT_DEDUPE_MEMORY_BYTES,
            layout: Layout::TileId,
        }
    }
}

impl WriterOptions {
    pub const MIN_DEDUPE_MEMORY_BYTES: usize = DEDUPE_WINDOW_WAYS * DEDUPE_BYTES_PER_PAYLOAD;

    pub fn with_tile_type(mut self, tile_type: TileType) -> Self {
        self.tile_type = tile_type;
        self
    }

    pub fn with_tile_compression(mut self, compression: Compression) -> Self {
        self.tile_compression = compression;
        self
    }

    pub fn with_internal_compression(mut self, compression: Compression) -> Self {
        self.internal_compression = compression;
        self
    }

    pub fn with_metadata(mut self, metadata: Metadata) -> Self {
        self.metadata = metadata;
        self
    }

    pub fn with_bounds_degrees(mut self, bounds: [f64; 4]) -> Self {
        self.bounds_degrees = bounds;
        self
    }

    pub fn with_center_degrees(mut self, lon: f64, lat: f64) -> Self {
        self.center_degrees = (lon, lat);
        self
    }

    pub fn with_center_zoom(mut self, zoom: Option<u8>) -> Self {
        self.center_zoom = zoom;
        self
    }

    pub fn with_leaf_entries(mut self, entries: usize) -> Self {
        self.leaf_entries = entries;
        self
    }

    pub fn with_sort_buffer_records(mut self, records: usize) -> Self {
        self.sort_buffer_records = records;
        self
    }

    pub fn with_dedupe_memory_bytes(mut self, bytes: usize) -> Self {
        self.dedupe_memory_bytes = bytes;
        self
    }

    pub fn with_layout(mut self, layout: Layout) -> Self {
        self.layout = layout;
        self
    }
}

#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Finish {
    pub header: Header,
    pub path: Option<PathBuf>,
}

enum Sink<W> {
    Foreign(W),
    Staged(File),
}

impl<W: Write + Seek> Sink<W> {
    fn as_write(&mut self) -> &mut dyn Write {
        match self {
            Self::Foreign(w) => w,
            Self::Staged(f) => f,
        }
    }

    fn as_seek(&mut self) -> &mut dyn Seek {
        match self {
            Self::Foreign(w) => w,
            Self::Staged(f) => f,
        }
    }

    fn seek(&mut self, to: std::io::SeekFrom) -> std::io::Result<u64> {
        self.as_seek().seek(to)
    }

    fn position(&mut self) -> std::io::Result<u64> {
        self.as_seek().stream_position()
    }

    fn sync(&mut self) -> std::io::Result<()> {
        match self {
            Self::Foreign(w) => w.flush(),
            Self::Staged(f) => {
                f.flush()?;
                sync_data(f)
            }
        }
    }
}

enum Staging {
    Real(BufWriter<File>),
    #[cfg(test)]
    FailsAfter(tests::FailAfter),
}

impl Staging {
    fn write_all(&mut self, bytes: &[u8]) -> std::io::Result<()> {
        match self {
            Self::Real(w) => w.write_all(bytes),
            #[cfg(test)]
            Self::FailsAfter(w) => w.write_all(bytes),
        }
    }

    fn sync(&mut self) -> std::io::Result<()> {
        match self {
            Self::Real(w) => {
                w.flush()?;
                sync_data(w.get_ref())
            }
            #[cfg(test)]
            Self::FailsAfter(w) => w.sync(),
        }
    }

    fn finish(self) -> std::io::Result<()> {
        match self {
            Self::Real(w) => sync_data(&w.into_inner().map_err(|e| e.into_error())?),
            #[cfg(test)]
            Self::FailsAfter(w) => w.finish(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Spill {
    tile_id: u64,
    data_offset: u64,
    length: u32,
}

impl Spill {
    fn encode(&self) -> [u8; SPILL_RECORD_BYTES] {
        let mut out = [0u8; SPILL_RECORD_BYTES];
        out[0..8].copy_from_slice(&self.tile_id.to_le_bytes());
        out[8..16].copy_from_slice(&self.data_offset.to_le_bytes());
        out[16..20].copy_from_slice(&self.length.to_le_bytes());
        out
    }

    fn decode(bytes: &[u8; SPILL_RECORD_BYTES]) -> Self {
        Self {
            tile_id: u64::from_le_bytes(bytes[0..8].try_into().expect("8 bytes")),
            data_offset: u64::from_le_bytes(bytes[8..16].try_into().expect("8 bytes")),
            length: u32::from_le_bytes(bytes[16..20].try_into().expect("4 bytes")),
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct Run {
    start: u64,
    count: u64,
}

pub struct Writer<W: Write + Seek> {
    sink: Option<Sink<W>>,
    options: WriterOptions,

    scratch: Vec<PathBuf>,
    base: PathBuf,
    destination: Option<PathBuf>,

    staged: Option<Staging>,
    log: Option<Staging>,
    log_len: u64,

    window: Option<DedupeWindow>,
    repeats: RepeatTable,
    archive_start: Option<u64>,
    staged_len: u64,
    staged_payloads: u64,
    sort_buffer: Vec<Spill>,
    runs: Vec<Run>,

    failed: Option<&'static str>,

    tile_count: u64,
    min_zoom: u8,
    max_zoom: u8,
}

impl<W: Write + Seek> std::fmt::Debug for Writer<W> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Writer")
            .field("base", &self.base)
            .field("destination", &self.destination)
            .field("tiles", &self.tile_count)
            .field("layout", &self.options.layout)
            .field("staged_payloads", &self.staged_payloads)
            .field("staged_bytes", &self.staged_len)
            .field("failed", &self.failed)
            .finish_non_exhaustive()
    }
}

impl Writer<File> {
    pub fn create(path: impl AsRef<Path>, options: WriterOptions) -> Result<Self, PmTilesError> {
        let destination = path.as_ref().to_path_buf();
        if let Some(parent) = destination.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let mut base = destination.clone().into_os_string();
        base.push(".tmp");
        let base = PathBuf::from(base);

        let mut writer = Self::open_scratch(base, options)?;
        writer.destination = Some(destination);
        writer.sink = None;
        Ok(writer)
    }
}

impl<W: Write + Seek> Writer<W> {
    pub fn new(
        out: W,
        scratch_dir: impl AsRef<Path>,
        options: WriterOptions,
    ) -> Result<Self, PmTilesError> {
        let dir = scratch_dir.as_ref();
        std::fs::create_dir_all(dir)?;
        let seq = SCRATCH_SEQ.fetch_add(1, Ordering::Relaxed);
        let base = dir.join(format!("pmtiles-{}-{seq}.tmp", std::process::id()));
        let mut writer = Self::open_scratch(base, options)?;
        writer.sink = Some(Sink::Foreign(out));
        Ok(writer)
    }

    fn open_scratch(base: PathBuf, options: WriterOptions) -> Result<Self, PmTilesError> {
        let sets = dedupe_sets(options.dedupe_memory_bytes);
        let layout = options.layout;
        let log_path = suffixed(&base, ".idx");
        let log = File::create(&log_path)?;
        let mut scratch = Vec::with_capacity(2);
        let staged = match layout {
            Layout::TileId => {
                let data_path = suffixed(&base, ".data");
                let file = File::create(&data_path)?;
                scratch.push(data_path);
                Some(Staging::Real(BufWriter::new(file)))
            }
            Layout::Arrival => None,
        };
        scratch.push(log_path);
        Ok(Self {
            sink: None,
            options,
            scratch,
            base,
            destination: None,
            archive_start: None,
            staged,
            log: Some(Staging::Real(BufWriter::new(log))),
            log_len: 0,
            window: Some(DedupeWindow::growing(sets)),
            repeats: RepeatTable::growing(match layout {
                Layout::TileId => sets,
                Layout::Arrival => 0,
            }),
            staged_len: 0,
            staged_payloads: 0,
            sort_buffer: Vec::new(),
            runs: Vec::new(),
            failed: None,
            tile_count: 0,
            min_zoom: u8::MAX,
            max_zoom: 0,
        })
    }

    pub fn add_tile(&mut self, z: u8, x: u32, y: u32, bytes: &[u8]) -> Result<(), PmTilesError> {
        self.add_tile_with_hash(z, x, y, bytes, content_hash(bytes))
    }

    pub fn add_tile_with_hash(
        &mut self,
        z: u8,
        x: u32,
        y: u32,
        bytes: &[u8],
        content_hash: [u8; 32],
    ) -> Result<(), PmTilesError> {
        if let Some(during) = self.failed {
            return Err(PmTilesError::WriterFailed { during });
        }
        let tile_id = zxy_to_tileid(z, x, y)?;
        if bytes.is_empty() {
            return Err(PmTilesError::ZeroLengthEntry {
                index: self.tile_count as usize,
            });
        }
        let length = u32::try_from(bytes.len()).map_err(|_| PmTilesError::EntryFieldTooLarge {
            index: self.tile_count as usize,
            field: "length",
            value: bytes.len() as u64,
        })?;

        let staged = self
            .window
            .as_mut()
            .expect("a live writer has its dedupe window")
            .get(&content_hash);
        let data_offset = match staged {
            Some((offset, stored)) => {
                if stored != length {
                    return Err(PmTilesError::ContentHashMismatch { length, stored });
                }
                if self.options.layout == Layout::TileId {
                    self.repeats.mark(offset);
                }
                offset
            }
            None => {
                let offset = self.staged_len;
                let written = self.stage_payload(bytes);
                self.latch("staging a payload", written)?;
                let end = offset
                    .checked_add(u64::from(length))
                    .ok_or(PmTilesError::Overflow {
                        what: "the staged payload region",
                    });
                let end = self.latch("staging a payload", end)?;
                self.staged_len = end;
                self.staged_payloads += 1;
                self.window
                    .as_mut()
                    .expect("a live writer has its dedupe window")
                    .insert(content_hash, offset, length);
                offset
            }
        };

        self.push_spill(Spill {
            tile_id,
            data_offset,
            length,
        })?;

        self.tile_count += 1;
        self.min_zoom = self.min_zoom.min(z);
        self.max_zoom = self.max_zoom.max(z);
        Ok(())
    }

    fn stage_payload(&mut self, bytes: &[u8]) -> Result<(), PmTilesError> {
        match self.options.layout {
            Layout::TileId => self
                .staged
                .as_mut()
                .expect("a live writer has its staging file")
                .write_all(bytes)?,
            Layout::Arrival => self.arrival_sink()?.as_write().write_all(bytes)?,
        }
        Ok(())
    }

    fn arrival_sink(&mut self) -> Result<&mut Sink<W>, PmTilesError> {
        if self.archive_start.is_none() {
            if self.sink.is_none() {
                let staged_archive = self.base.clone();
                self.scratch.push(staged_archive.clone());
                self.sink = Some(Sink::Staged(File::create(&staged_archive)?));
            }
            let sink = self.sink.as_mut().expect("a sink exists by now");
            let start = sink.position()?;
            let reserved = start
                .checked_add(ROOT_CEILING)
                .ok_or(PmTilesError::Overflow {
                    what: "the reserved prefix",
                })?;
            sink.seek(std::io::SeekFrom::Start(reserved))?;
            self.archive_start = Some(start);
        }
        Ok(self.sink.as_mut().expect("a sink exists by now"))
    }

    fn latch<T, E: Into<PmTilesError>>(
        &mut self,
        during: &'static str,
        result: Result<T, E>,
    ) -> Result<T, PmTilesError> {
        match result {
            Ok(value) => Ok(value),
            Err(error) => {
                self.failed.get_or_insert(during);
                Err(error.into())
            }
        }
    }

    pub fn tile_count(&self) -> u64 {
        self.tile_count
    }

    pub fn staged_payload_count(&self) -> usize {
        self.staged_payloads as usize
    }

    pub fn spilled_run_count(&self) -> usize {
        self.runs.len()
    }

    pub fn sync_pending(&mut self) -> Result<(), PmTilesError> {
        self.flush_run()?;
        if let Some(staged) = self.staged.as_mut() {
            staged.sync()?;
        }
        if self.options.layout == Layout::Arrival
            && let Some(sink) = self.sink.as_mut()
        {
            sink.sync()?;
        }
        if let Some(log) = self.log.as_mut() {
            log.sync()?;
        }
        Ok(())
    }

    fn push_spill(&mut self, record: Spill) -> Result<(), PmTilesError> {
        self.sort_buffer.push(record);
        if self.sort_buffer.len() >= self.options.sort_buffer_records.max(1) {
            self.flush_run()?;
        }
        Ok(())
    }

    fn flush_run(&mut self) -> Result<(), PmTilesError> {
        if self.sort_buffer.is_empty() {
            return Ok(());
        }
        self.sort_buffer.sort_unstable();
        let start = self.log_len;
        let count = self.sort_buffer.len() as u64;
        let written = {
            let Self {
                log, sort_buffer, ..
            } = self;
            let log = log.as_mut().expect("a live writer has its log");
            sort_buffer
                .iter()
                .try_for_each(|record| log.write_all(&record.encode()))
        };
        self.latch("appending to the index log", written)?;
        self.log_len += count * SPILL_RECORD_BYTES as u64;
        self.runs.push(Run { start, count });
        self.sort_buffer.clear();
        Ok(())
    }

    pub fn finish(mut self) -> Result<Finish, PmTilesError> {
        self.finish_inner()
    }

    fn finish_inner(&mut self) -> Result<Finish, PmTilesError> {
        if let Some(during) = self.failed {
            return Err(PmTilesError::WriterFailed { during });
        }

        self.flush_run()?;

        self.window = None;

        if let Some(staged) = self.staged.take() {
            staged.finish()?;
        }
        if let Some(log) = self.log.take() {
            log.finish()?;
        }

        let plan = self.plan_entries()?;
        let (root, leaves) = self.build_directories(&plan)?;
        let metadata = self
            .options
            .internal_compression
            .compress(&self.options.metadata.to_json()?)?;

        let header = self.assemble_header(&plan, &root, &metadata, &leaves)?;
        self.write_archive(&header, &root, &metadata, &leaves, &plan)?;
        self.publish(header)
    }
}

struct Plan {
    entries_path: PathBuf,
    entry_count: u64,
    addressed_tiles: u64,
    order_path: Option<PathBuf>,
    contents_count: u64,
    tile_data_length: u64,
    clustered: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Placement {
    data_offset: u64,
    length: u32,
}

impl Placement {
    fn encode(&self) -> [u8; ORDER_RECORD_BYTES] {
        let mut out = [0u8; ORDER_RECORD_BYTES];
        out[0..8].copy_from_slice(&self.data_offset.to_le_bytes());
        out[8..12].copy_from_slice(&self.length.to_le_bytes());
        out
    }

    fn decode(bytes: &[u8; ORDER_RECORD_BYTES]) -> Self {
        Self {
            data_offset: u64::from_le_bytes(bytes[0..8].try_into().expect("8 bytes")),
            length: u32::from_le_bytes(bytes[8..12].try_into().expect("4 bytes")),
        }
    }
}

struct Leaves {
    path: PathBuf,
    length: u64,
}

impl<W: Write + Seek> Writer<W> {
    fn plan_entries(&mut self) -> Result<Plan, PmTilesError> {
        let entries_path = suffixed(&self.base, ".ent");
        self.scratch.push(entries_path.clone());
        let mut out = BufWriter::new(File::create(&entries_path)?);

        let arrival = self.options.layout == Layout::Arrival;
        let order_path = if arrival {
            None
        } else {
            let path = suffixed(&self.base, ".ord");
            self.scratch.push(path.clone());
            Some(path)
        };
        let mut order = match &order_path {
            Some(path) => Some(BufWriter::new(File::create(path)?)),
            None => None,
        };
        let mut contents_count: u64 = 0;
        let mut next_offset: u64 = 0;

        let mut entry_count: u64 = 0;
        let mut addressed: u64 = 0;
        let mut open: Option<Entry> = None;
        let mut previous_id: Option<u64> = None;

        let mut clustered = true;
        let mut laid_down: u64 = 0;

        let (log_path, runs) = self.reduce_runs()?;
        let mut source = SortedSpill::open(&log_path, &runs)?;
        while let Some(record) = source.next_record()? {
            if previous_id == Some(record.tile_id) {
                return Err(PmTilesError::DuplicateTile {
                    tile_id: record.tile_id,
                });
            }
            previous_id = Some(record.tile_id);

            let offset = if arrival {
                record.data_offset
            } else {
                match self.repeats.placement(record.data_offset) {
                    Some(slot) if *slot != UNPLACED => *slot,
                    marked => {
                        let offset = next_offset;
                        next_offset = next_offset.checked_add(u64::from(record.length)).ok_or(
                            PmTilesError::Overflow {
                                what: "the tile data section",
                            },
                        )?;
                        if let Some(slot) = marked {
                            *slot = offset;
                        }
                        order
                            .as_mut()
                            .expect("tile id order spills a write order")
                            .write_all(
                                &Placement {
                                    data_offset: record.data_offset,
                                    length: record.length,
                                }
                                .encode(),
                            )?;
                        contents_count += 1;
                        offset
                    }
                }
            };

            let end = offset.saturating_add(u64::from(record.length));
            if offset == laid_down {
                laid_down = end;
            } else if end > laid_down {
                clustered = false;
            }

            addressed += 1;
            match open.as_mut() {
                Some(last)
                    if last.offset == offset
                        && last.length == record.length
                        && last.tile_id.checked_add(u64::from(last.run_length))
                            == Some(record.tile_id) =>
                {
                    last.run_length =
                        last.run_length
                            .checked_add(1)
                            .ok_or(PmTilesError::Overflow {
                                what: "a run length",
                            })?;
                }
                _ => {
                    if let Some(done) = open.take() {
                        out.write_all(&encode_entry(&done))?;
                        entry_count += 1;
                    }
                    open = Some(Entry {
                        tile_id: record.tile_id,
                        offset,
                        length: record.length,
                        run_length: 1,
                    });
                }
            }
        }
        if let Some(done) = open.take() {
            out.write_all(&encode_entry(&done))?;
            entry_count += 1;
        }
        out.into_inner().map_err(|e| e.into_error())?;
        if let Some(order) = order {
            order.into_inner().map_err(|e| e.into_error())?;
        }

        let (contents_count, tile_data_length) = if arrival {
            (self.staged_payloads, self.staged_len)
        } else {
            (contents_count, next_offset)
        };

        Ok(Plan {
            entries_path,
            entry_count,
            addressed_tiles: addressed,
            order_path,
            contents_count,
            tile_data_length,
            clustered,
        })
    }

    fn reduce_runs(&mut self) -> Result<(PathBuf, Vec<Run>), PmTilesError> {
        let mut path = suffixed(&self.base, ".idx");
        let mut runs = std::mem::take(&mut self.runs);
        let mut pass = 0usize;
        while runs.len() > MAX_MERGE_FANIN {
            let out_path = suffixed(
                &self.base,
                if pass.is_multiple_of(2) {
                    ".mrg0"
                } else {
                    ".mrg1"
                },
            );
            if !self.scratch.contains(&out_path) {
                self.scratch.push(out_path.clone());
            }
            let mut out = BufWriter::new(File::create(&out_path)?);
            let mut folded = Vec::with_capacity(runs.len().div_ceil(MAX_MERGE_FANIN));
            let mut at: u64 = 0;
            for group in runs.chunks(MAX_MERGE_FANIN) {
                let mut source = SortedSpill::open(&path, group)?;
                let mut count: u64 = 0;
                while let Some(record) = source.next_record()? {
                    out.write_all(&record.encode())?;
                    count += 1;
                }
                folded.push(Run { start: at, count });
                at += count * SPILL_RECORD_BYTES as u64;
            }
            out.into_inner().map_err(|e| e.into_error())?;
            path = out_path;
            runs = folded;
            pass += 1;
        }
        Ok((path, runs))
    }

    fn build_directories(
        &mut self,
        plan: &Plan,
    ) -> Result<(Vec<u8>, Option<Leaves>), PmTilesError> {
        if plan.entry_count < ROOT_ONLY_MAX_ENTRIES {
            let mut entries = Vec::with_capacity(plan.entry_count as usize);
            let mut reader = EntryReader::open(&plan.entries_path)?;
            while let Some(entry) = reader.next_entry()? {
                entries.push(entry);
            }
            let root = self
                .options
                .internal_compression
                .compress(&serialize_entries(&entries)?)?;
            if root.len() <= ROOT_BUDGET {
                return Ok((root, None));
            }
        }

        let leaf_path = suffixed(&self.base, ".leaf");
        self.scratch.push(leaf_path.clone());
        let mut leaf_entries = self.options.leaf_entries.max(1);
        loop {
            probe::leaf_attempt();
            let mut leaf_file = BufWriter::new(File::create(&leaf_path)?);
            let mut pointers: Vec<Entry> = Vec::new();
            let mut leaf_offset: u64 = 0;
            let mut reader = EntryReader::open(&plan.entries_path)?;
            let mut chunk: Vec<Entry> = Vec::with_capacity(leaf_entries);
            loop {
                chunk.clear();
                while chunk.len() < leaf_entries {
                    match reader.next_entry()? {
                        Some(entry) => chunk.push(entry),
                        None => break,
                    }
                }
                if chunk.is_empty() {
                    break;
                }
                let body = self
                    .options
                    .internal_compression
                    .compress(&serialize_entries(&chunk)?)?;
                let length =
                    u32::try_from(body.len()).map_err(|_| PmTilesError::EntryFieldTooLarge {
                        index: pointers.len(),
                        field: "leaf length",
                        value: body.len() as u64,
                    })?;
                pointers.push(Entry {
                    tile_id: chunk[0].tile_id,
                    offset: leaf_offset,
                    length,
                    run_length: 0,
                });
                leaf_file.write_all(&body)?;
                leaf_offset += body.len() as u64;
            }
            leaf_file.into_inner().map_err(|e| e.into_error())?;

            let root = self
                .options
                .internal_compression
                .compress(&serialize_entries(&pointers)?)?;
            if root.len() <= ROOT_BUDGET {
                probe::leaf_entries_used(leaf_entries);
                return Ok((
                    root,
                    Some(Leaves {
                        path: leaf_path,
                        length: leaf_offset,
                    }),
                ));
            }
            if pointers.len() <= 1 {
                return Err(PmTilesError::RootDirectoryOverBudget {
                    length: root.len(),
                    budget: ROOT_BUDGET,
                });
            }
            leaf_entries = widen_leaves(leaf_entries, root.len())?;
        }
    }

    fn assemble_header(
        &self,
        plan: &Plan,
        root: &[u8],
        metadata: &[u8],
        leaves: &Option<Leaves>,
    ) -> Result<Header, PmTilesError> {
        let root_offset = HEADER_BYTES as u64;
        let root_length = root.len() as u64;
        if root_offset + root_length > ROOT_CEILING {
            return Err(PmTilesError::RootDirectoryOverBudget {
                length: root.len(),
                budget: ROOT_BUDGET,
            });
        }
        let metadata_length = metadata.len() as u64;
        let leaf_directories_length = leaves.as_ref().map(|l| l.length).unwrap_or(0);
        let (tile_data_offset, metadata_offset, leaf_directories_offset) =
            match self.options.layout {
                Layout::TileId => {
                    let metadata_offset = root_offset + root_length;
                    let leaf_directories_offset = metadata_offset + metadata_length;
                    let tile_data_offset = leaf_directories_offset
                        .checked_add(leaf_directories_length)
                        .ok_or(PmTilesError::Overflow {
                            what: "the tile data offset",
                        })?;
                    (tile_data_offset, metadata_offset, leaf_directories_offset)
                }
                Layout::Arrival => {
                    let metadata_offset = ROOT_CEILING.checked_add(plan.tile_data_length).ok_or(
                        PmTilesError::Overflow {
                            what: "the metadata offset",
                        },
                    )?;
                    let leaf_directories_offset = metadata_offset
                        .checked_add(metadata_length)
                        .ok_or(PmTilesError::Overflow {
                            what: "the leaf directories offset",
                        })?;
                    (ROOT_CEILING, metadata_offset, leaf_directories_offset)
                }
            };

        let [west, south, east, north] = self.options.bounds_degrees;
        let center_zoom = self
            .options
            .center_zoom
            .unwrap_or_else(|| self.min_zoom + self.max_zoom.saturating_sub(self.min_zoom) / 2);

        let mut header = Header {
            root_offset,
            root_length,
            metadata_offset,
            metadata_length,
            leaf_directories_offset,
            leaf_directories_length,
            tile_data_offset,
            tile_data_length: plan.tile_data_length,
            addressed_tiles_count: plan.addressed_tiles,
            tile_entries_count: plan.entry_count,
            tile_contents_count: plan.contents_count,
            clustered: plan.clustered,
            internal_compression: self.options.internal_compression,
            tile_compression: self.options.tile_compression,
            tile_type: self.options.tile_type,
            min_zoom: self.min_zoom,
            max_zoom: self.max_zoom,
            min_lon_e7: 0,
            min_lat_e7: 0,
            max_lon_e7: 0,
            max_lat_e7: 0,
            center_zoom,
            center_lon_e7: 0,
            center_lat_e7: 0,
        };
        header.set_bounds_degrees(west, south, east, north);
        header.set_center_degrees(self.options.center_degrees.0, self.options.center_degrees.1);
        Ok(header)
    }

    fn write_archive(
        &mut self,
        header: &Header,
        root: &[u8],
        metadata: &[u8],
        leaves: &Option<Leaves>,
        plan: &Plan,
    ) -> Result<(), PmTilesError> {
        match self.options.layout {
            Layout::TileId => self.write_archive_tile_id(header, root, metadata, leaves, plan),
            Layout::Arrival => self.write_archive_arrival(header, root, metadata, leaves),
        }
    }

    fn write_archive_arrival(
        &mut self,
        header: &Header,
        root: &[u8],
        metadata: &[u8],
        leaves: &Option<Leaves>,
    ) -> Result<(), PmTilesError> {
        let start = self
            .archive_start
            .expect("an arrival writer opened its destination at the first tile");
        let mut buffer = vec![0u8; COPY_BUFFER_BYTES];
        let sink = self
            .sink
            .as_mut()
            .expect("an arrival writer opened its destination at the first tile");

        sink.seek(std::io::SeekFrom::Start(start + header.metadata_offset))?;
        let out = sink.as_write();
        out.write_all(metadata)?;
        if let Some(leaves) = leaves {
            let mut leaf_file = BufReader::new(File::open(&leaves.path)?);
            copy_exactly(&mut leaf_file, out, leaves.length, &mut buffer)?;
        }
        out.flush()?;

        sink.seek(std::io::SeekFrom::Start(start))?;
        let out = sink.as_write();
        out.write_all(&header.encode())?;
        out.write_all(root)?;
        out.flush()?;
        Ok(())
    }

    fn write_archive_tile_id(
        &mut self,
        header: &Header,
        root: &[u8],
        metadata: &[u8],
        leaves: &Option<Leaves>,
        plan: &Plan,
    ) -> Result<(), PmTilesError> {
        if self.sink.is_none() {
            let staged_archive = self.base.clone();
            self.scratch.push(staged_archive.clone());
            self.sink = Some(Sink::Staged(File::create(&staged_archive)?));
        }
        let staged_data = File::open(suffixed(&self.base, ".data"))?;
        let mut buffer = vec![0u8; COPY_BUFFER_BYTES];

        let sink = self.sink.as_mut().expect("a sink exists by now");
        let out = sink.as_write();

        out.write_all(&header.encode())?;
        out.write_all(root)?;
        out.write_all(metadata)?;
        if let Some(leaves) = leaves {
            let mut leaf_file = BufReader::new(File::open(&leaves.path)?);
            copy_exactly(&mut leaf_file, out, leaves.length, &mut buffer)?;
        }
        let mut order = OrderReader::open(
            plan.order_path
                .as_ref()
                .expect("tile id order spills a write order"),
        )?;
        while let Some(placement) = order.next_placement()? {
            copy_exactly_at(
                &staged_data,
                placement.data_offset,
                out,
                u64::from(placement.length),
                &mut buffer,
            )?;
        }
        out.flush()?;
        Ok(())
    }

    fn publish(&mut self, header: Header) -> Result<Finish, PmTilesError> {
        let sink = self.sink.take().expect("a sink exists by now");
        match (sink, self.destination.take()) {
            (Sink::Staged(mut file), Some(destination)) => {
                file.flush()?;
                sync_all(&file)?;
                drop(file);
                std::fs::rename(&self.base, &destination)?;
                Ok(Finish {
                    header,
                    path: Some(destination),
                })
            }
            (Sink::Staged(mut file), None) => {
                file.flush()?;
                Ok(Finish { header, path: None })
            }
            (Sink::Foreign(mut out), _) => {
                out.flush()?;
                Ok(Finish { header, path: None })
            }
        }
    }
}

impl<W: Write + Seek> Drop for Writer<W> {
    fn drop(&mut self) {
        self.staged = None;
        self.log = None;
        self.sink = None;
        for path in &self.scratch {
            let _ = std::fs::remove_file(path);
        }
    }
}

fn widen_leaves(leaf_entries: usize, root_len: usize) -> Result<usize, PmTilesError> {
    let over = (root_len / ROOT_BUDGET).max(1);
    let steps = (usize::BITS - 1 - over.leading_zeros()).max(1);
    let factor = 1usize.checked_shl(steps).ok_or(PmTilesError::Overflow {
        what: "a leaf size",
    })?;
    leaf_entries
        .checked_mul(factor)
        .ok_or(PmTilesError::Overflow {
            what: "a leaf size",
        })
}

fn suffixed(base: &Path, suffix: &str) -> PathBuf {
    let mut s = base.as_os_str().to_owned();
    s.push(suffix);
    PathBuf::from(s)
}

fn encode_entry(entry: &Entry) -> [u8; ENTRY_RECORD_BYTES] {
    let mut out = [0u8; ENTRY_RECORD_BYTES];
    out[0..8].copy_from_slice(&entry.tile_id.to_le_bytes());
    out[8..16].copy_from_slice(&entry.offset.to_le_bytes());
    out[16..20].copy_from_slice(&entry.length.to_le_bytes());
    out[20..24].copy_from_slice(&entry.run_length.to_le_bytes());
    out
}

fn decode_entry(bytes: &[u8; ENTRY_RECORD_BYTES]) -> Entry {
    Entry {
        tile_id: u64::from_le_bytes(bytes[0..8].try_into().expect("8 bytes")),
        offset: u64::from_le_bytes(bytes[8..16].try_into().expect("8 bytes")),
        length: u32::from_le_bytes(bytes[16..20].try_into().expect("4 bytes")),
        run_length: u32::from_le_bytes(bytes[20..24].try_into().expect("4 bytes")),
    }
}

fn copy_exactly<R: Read>(
    from: &mut R,
    to: &mut dyn Write,
    length: u64,
    buffer: &mut [u8],
) -> Result<(), PmTilesError> {
    let mut left = length;
    while left > 0 {
        let want = usize::try_from(left.min(buffer.len() as u64)).expect("bounded by the buffer");
        from.read_exact(&mut buffer[..want])?;
        to.write_all(&buffer[..want])?;
        left -= want as u64;
    }
    Ok(())
}

fn copy_exactly_at(
    from: &File,
    at: u64,
    to: &mut dyn Write,
    length: u64,
    buffer: &mut [u8],
) -> Result<(), PmTilesError> {
    let mut left = length;
    let mut at = at;
    while left > 0 {
        let want = usize::try_from(left.min(buffer.len() as u64)).expect("bounded by the buffer");
        probe::staged_read();
        read_exact_at(from, &mut buffer[..want], at)?;
        to.write_all(&buffer[..want])?;
        at += want as u64;
        left -= want as u64;
    }
    Ok(())
}

#[cfg(unix)]
fn read_exact_at(file: &File, buf: &mut [u8], at: u64) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    file.read_exact_at(buf, at)
}

#[cfg(not(unix))]
fn read_exact_at(file: &File, buf: &mut [u8], at: u64) -> std::io::Result<()> {
    let mut file = file;
    file.seek(std::io::SeekFrom::Start(at))?;
    file.read_exact(buf)
}

struct RunCursor {
    at: u64,
    left: u64,
    buffer: Vec<u8>,
    taken: usize,
    filled: usize,
    head: Option<Spill>,
}

impl RunCursor {
    fn open(file: &File, run: Run) -> Result<Self, PmTilesError> {
        let mut cursor = Self {
            at: run.start,
            left: run.count,
            buffer: vec![0u8; MERGE_CURSOR_RECORDS * SPILL_RECORD_BYTES],
            taken: 0,
            filled: 0,
            head: None,
        };
        cursor.advance(file)?;
        Ok(cursor)
    }

    fn advance(&mut self, file: &File) -> Result<(), PmTilesError> {
        if self.left == 0 {
            self.head = None;
            return Ok(());
        }
        if self.taken == self.filled {
            let records = self.left.min(MERGE_CURSOR_RECORDS as u64) as usize;
            let want = records * SPILL_RECORD_BYTES;
            read_exact_at(file, &mut self.buffer[..want], self.at)?;
            self.at += want as u64;
            self.taken = 0;
            self.filled = want;
        }
        let bytes: [u8; SPILL_RECORD_BYTES] = self.buffer
            [self.taken..self.taken + SPILL_RECORD_BYTES]
            .try_into()
            .expect("one record's worth");
        self.taken += SPILL_RECORD_BYTES;
        self.left -= 1;
        self.head = Some(Spill::decode(&bytes));
        Ok(())
    }
}

struct SortedSpill {
    file: File,
    cursors: Vec<RunCursor>,
    queue: BinaryHeap<Reverse<(u64, usize)>>,
}

impl SortedSpill {
    fn open(path: &Path, runs: &[Run]) -> Result<Self, PmTilesError> {
        if runs.len() > MAX_MERGE_FANIN {
            return Err(PmTilesError::Overflow {
                what: "the merge fan-in",
            });
        }
        let file = File::open(path)?;
        let mut cursors = Vec::with_capacity(runs.len());
        let mut queue = BinaryHeap::with_capacity(runs.len());
        for (index, run) in runs.iter().enumerate() {
            let cursor = RunCursor::open(&file, *run)?;
            if let Some(head) = cursor.head {
                queue.push(Reverse((head.tile_id, index)));
            }
            cursors.push(cursor);
        }
        Ok(Self {
            file,
            cursors,
            queue,
        })
    }

    fn next_record(&mut self) -> Result<Option<Spill>, PmTilesError> {
        let Some(Reverse((_, index))) = self.queue.pop() else {
            return Ok(None);
        };
        let record = self.cursors[index].head.expect("a queued run has a head");
        self.cursors[index].advance(&self.file)?;
        if let Some(head) = self.cursors[index].head {
            self.queue.push(Reverse((head.tile_id, index)));
        }
        Ok(Some(record))
    }
}

struct OrderReader {
    reader: BufReader<File>,
}

impl OrderReader {
    fn open(path: &Path) -> Result<Self, PmTilesError> {
        Ok(Self {
            reader: BufReader::new(File::open(path)?),
        })
    }

    fn next_placement(&mut self) -> Result<Option<Placement>, PmTilesError> {
        let mut bytes = [0u8; ORDER_RECORD_BYTES];
        match self.reader.read_exact(&mut bytes) {
            Ok(()) => Ok(Some(Placement::decode(&bytes))),
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => Ok(None),
            Err(e) => Err(e.into()),
        }
    }
}

struct EntryReader {
    reader: BufReader<File>,
}

impl EntryReader {
    fn open(path: &Path) -> Result<Self, PmTilesError> {
        Ok(Self {
            reader: BufReader::new(File::open(path)?),
        })
    }

    fn next_entry(&mut self) -> Result<Option<Entry>, PmTilesError> {
        let mut bytes = [0u8; ENTRY_RECORD_BYTES];
        match self.reader.read_exact(&mut bytes) {
            Ok(()) => Ok(Some(decode_entry(&bytes))),
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => Ok(None),
            Err(e) => Err(e.into()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir() -> tempfile::TempDir {
        tempfile::tempdir().expect("a scratch directory")
    }

    pub(super) struct FailAfter {
        into: File,
        budget: usize,
        written: usize,
    }

    impl FailAfter {
        fn over(base: &Path, suffix: &str, budget: usize) -> Self {
            let into = std::fs::OpenOptions::new()
                .write(true)
                .open(suffixed(base, suffix))
                .expect("a scratch file this writer just created");
            Self {
                into,
                budget,
                written: 0,
            }
        }

        pub(super) fn finish(self) -> std::io::Result<()> {
            sync_data(&self.into)
        }

        pub(super) fn sync(&mut self) -> std::io::Result<()> {
            sync_data(&self.into)
        }
    }

    impl Write for FailAfter {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            if self.written >= self.budget {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::StorageFull,
                    "no space left on device",
                ));
            }
            let room = (self.budget - self.written).min(buf.len());
            let n = self.into.write(&buf[..room])?;
            self.written += n;
            Ok(n)
        }

        fn flush(&mut self) -> std::io::Result<()> {
            self.into.flush()
        }
    }

    impl<W: Write + Seek> Writer<W> {
        fn stage_into_a_full_disk_after(&mut self, budget: usize) {
            self.staged = Some(Staging::FailsAfter(FailAfter::over(
                &self.base, ".data", budget,
            )));
        }

        fn log_into_a_full_disk_after(&mut self, budget: usize) {
            self.log = Some(Staging::FailsAfter(FailAfter::over(
                &self.base, ".idx", budget,
            )));
        }
    }

    #[cfg(target_os = "linux")]
    fn descriptors_on(path: &Path) -> usize {
        let want = path.canonicalize().expect("the log exists");
        std::fs::read_dir("/proc/self/fd")
            .expect("/proc is mounted")
            .filter_map(|entry| std::fs::read_link(entry.ok()?.path()).ok())
            .filter(|target| *target == want)
            .count()
    }

    #[test]
    fn the_dedupe_budget_buys_what_it_says_it_buys() {
        let per_payload = std::mem::size_of::<WindowSlot>()
            + std::mem::size_of::<RepeatSlot>()
            + 2 * std::mem::size_of::<u32>() / DEDUPE_WINDOW_WAYS;
        assert_eq!(
            per_payload, DEDUPE_BYTES_PER_PAYLOAD,
            "the slots cost {per_payload} bytes a payload and the budget is divided by \
             {DEDUPE_BYTES_PER_PAYLOAD}"
        );

        assert_eq!(dedupe_sets(0), 1, "the smallest window is still a window");
        assert_eq!(
            dedupe_sets(DEDUPE_BYTES_PER_PAYLOAD * DEDUPE_WINDOW_WAYS * 100),
            100
        );
        let sets = dedupe_sets(DEFAULT_DEDUPE_MEMORY_BYTES);
        let spent = sets * DEDUPE_WINDOW_WAYS * DEDUPE_BYTES_PER_PAYLOAD;
        assert!(
            spent <= DEFAULT_DEDUPE_MEMORY_BYTES,
            "the default window spends {spent} against a budget of {DEFAULT_DEDUPE_MEMORY_BYTES}"
        );
    }

    #[test]
    fn a_hit_renews_an_entry_and_the_oldest_way_is_the_one_that_goes() {
        let hash = |n: u8| [n; 32];
        let mut window = DedupeWindow::with_sets(1);
        for n in 0..DEDUPE_WINDOW_WAYS as u8 {
            window.insert(hash(n), u64::from(n), 1);
        }
        assert_eq!(window.get(&hash(0)), Some((0, 1)));
        window.insert(hash(100), 100, 1);
        assert_eq!(
            window.get(&hash(0)),
            Some((0, 1)),
            "a hit should have renewed the oldest entry"
        );
        assert_eq!(
            window.get(&hash(1)),
            None,
            "the entry that had gone longest without a hit should be the one evicted"
        );
        for n in 2..DEDUPE_WINDOW_WAYS as u8 {
            assert_eq!(window.get(&hash(n)), Some((u64::from(n), 1)), "way {n}");
        }
    }

    #[test]
    fn a_spill_record_round_trips_through_its_twenty_bytes() {
        let record = Spill {
            tile_id: u64::MAX - 3,
            data_offset: 1 << 40,
            length: u32::MAX,
        };
        assert_eq!(Spill::decode(&record.encode()), record);
        assert_eq!(record.encode().len(), SPILL_RECORD_BYTES);
    }

    #[test]
    fn an_order_record_round_trips_through_its_twelve_bytes() {
        let placement = Placement {
            data_offset: 1 << 40,
            length: u32::MAX,
        };
        assert_eq!(Placement::decode(&placement.encode()), placement);
        assert_eq!(placement.encode().len(), ORDER_RECORD_BYTES);
    }

    #[test]
    fn an_entry_record_round_trips_through_its_twenty_four_bytes() {
        let entry = Entry {
            tile_id: 19_078_479,
            offset: 5 * 1024 * 1024 * 1024,
            length: 4096,
            run_length: 17,
        };
        assert_eq!(decode_entry(&encode_entry(&entry)), entry);
        assert_eq!(encode_entry(&entry).len(), ENTRY_RECORD_BYTES);
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn the_external_merge_puts_interleaved_runs_back_in_order() {
        let dir = temp_dir();
        let path = dir.path().join("idx");
        let runs_in: Vec<Vec<u64>> = vec![vec![0, 3, 9], vec![1, 4, 5, 8], vec![2, 6, 7]];

        let mut file = File::create(&path).unwrap();
        let mut runs = Vec::new();
        let mut at = 0u64;
        for ids in &runs_in {
            for id in ids {
                file.write_all(
                    &Spill {
                        tile_id: *id,
                        data_offset: *id * 10,
                        length: 1,
                    }
                    .encode(),
                )
                .unwrap();
            }
            runs.push(Run {
                start: at,
                count: ids.len() as u64,
            });
            at += (ids.len() * SPILL_RECORD_BYTES) as u64;
        }
        file.sync_all().unwrap();
        drop(file);

        let mut merged = SortedSpill::open(&path, &runs).unwrap();
        let mut got = Vec::new();
        while let Some(record) = merged.next_record().unwrap() {
            got.push(record.tile_id);
        }
        assert_eq!(got, (0..10).collect::<Vec<u64>>());
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn the_external_merge_handles_one_run_and_no_runs() {
        let dir = temp_dir();
        let path = dir.path().join("idx");
        File::create(&path).unwrap().sync_all().unwrap();
        let mut empty = SortedSpill::open(&path, &[]).unwrap();
        assert!(empty.next_record().unwrap().is_none());
    }

    #[test]
    fn copying_refuses_a_source_that_runs_out() {
        let mut source = std::io::Cursor::new(vec![1u8, 2, 3]);
        let mut sink: Vec<u8> = Vec::new();
        let mut buffer = vec![0u8; 2];
        let err = copy_exactly(&mut source, &mut sink, 4, &mut buffer)
            .expect_err("four bytes are not there");
        assert!(matches!(err, PmTilesError::Io(_)), "got {err:?}");
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn two_writers_in_one_scratch_directory_get_distinct_prefixes() {
        let dir = temp_dir();
        let a: Writer<std::io::Cursor<Vec<u8>>> = Writer::new(
            std::io::Cursor::new(Vec::new()),
            dir.path(),
            WriterOptions::default(),
        )
        .unwrap();
        let b: Writer<std::io::Cursor<Vec<u8>>> = Writer::new(
            std::io::Cursor::new(Vec::new()),
            dir.path(),
            WriterOptions::default(),
        )
        .unwrap();
        assert_ne!(a.base, b.base);
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn a_partial_write_latches_and_finish_refuses_to_publish() {
        let dir = temp_dir();
        let destination = dir.path().join("pyramid.pmtiles");
        let mut w = Writer::create(&destination, WriterOptions::default()).unwrap();
        w.stage_into_a_full_disk_after(6000);

        let first = vec![1u8; 4096];
        w.add_tile(3, 0, 0, &first).expect("the first tile fits");

        let second = vec![2u8; 4096];
        let err = w
            .add_tile(3, 1, 0, &second)
            .expect_err("the second tile runs out of room");
        assert!(matches!(err, PmTilesError::Io(_)), "got {err:?}");

        let staged_path = suffixed(&w.base, ".data");
        let on_disk = std::fs::metadata(&staged_path).unwrap().len();
        assert_eq!(w.staged_len, 4096, "only the first payload is accounted");
        assert!(
            on_disk > w.staged_len,
            "the staging file is {on_disk} bytes and the writer accounts for {}, so no \
             partial write happened and this test is not testing anything",
            w.staged_len
        );

        let third = vec![3u8; 16];
        let err = w
            .add_tile(3, 2, 0, &third)
            .expect_err("a latched writer accepts nothing more");
        assert!(
            matches!(
                err,
                PmTilesError::WriterFailed {
                    during: "staging a payload"
                }
            ),
            "got {err:?}"
        );

        let err = w.finish().expect_err("a latched writer must not publish");
        assert!(
            matches!(
                err,
                PmTilesError::WriterFailed {
                    during: "staging a payload"
                }
            ),
            "got {err:?}"
        );
        assert!(
            !destination.exists(),
            "a run that could not write a tile published an archive anyway"
        );
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn a_partial_write_to_the_index_log_latches_too() {
        let dir = temp_dir();
        let destination = dir.path().join("pyramid.pmtiles");
        let mut w = Writer::create(
            &destination,
            WriterOptions::default().with_sort_buffer_records(1),
        )
        .unwrap();
        w.log_into_a_full_disk_after(30);

        let first = b"one".as_slice();
        w.add_tile(3, 0, 0, first).expect("the first tile fits");

        let second = b"two".as_slice();
        let err = w
            .add_tile(3, 1, 0, second)
            .expect_err("the log runs out of room");
        assert!(matches!(err, PmTilesError::Io(_)), "got {err:?}");

        let log_path = suffixed(&w.base, ".idx");
        let on_disk = std::fs::metadata(&log_path).unwrap().len();
        assert_eq!(
            on_disk, 30,
            "the log should hold one whole record and half of another"
        );
        assert_eq!(
            w.log_len, SPILL_RECORD_BYTES as u64,
            "and the writer should only account for the whole one"
        );

        let third = b"three".as_slice();
        let err = w
            .add_tile(3, 2, 0, third)
            .expect_err("a latched writer accepts nothing more");
        assert!(
            matches!(
                err,
                PmTilesError::WriterFailed {
                    during: "appending to the index log"
                }
            ),
            "got {err:?}"
        );

        let err = w.finish().expect_err("a latched writer must not publish");
        assert!(
            matches!(
                err,
                PmTilesError::WriterFailed {
                    during: "appending to the index log"
                }
            ),
            "got {err:?}"
        );
        assert!(!destination.exists());
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn a_refusal_before_the_write_leaves_the_writer_usable() {
        let dir = temp_dir();
        let destination = dir.path().join("pyramid.pmtiles");
        let mut w = Writer::create(&destination, WriterOptions::default()).unwrap();

        let empty: &[u8] = &[];
        assert!(w.add_tile(3, 0, 0, empty).is_err());
        let payload = b"tile".as_slice();
        assert!(w.add_tile(3, 99, 0, payload).is_err());

        w.add_tile(3, 0, 0, payload)
            .expect("the writer is still usable");
        let done = w.finish().expect("and it still publishes");
        assert_eq!(done.header.addressed_tiles_count, 1);
        assert!(destination.exists());
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn the_merge_opens_one_file_however_many_runs_it_reads() {
        let dir = temp_dir();
        let path = dir.path().join("idx");
        let mut file = File::create(&path).unwrap();
        let mut runs = Vec::new();
        let mut at = 0u64;
        for run in 0..MAX_MERGE_FANIN as u64 {
            for step in 0..4u64 {
                file.write_all(
                    &Spill {
                        tile_id: run + step * MAX_MERGE_FANIN as u64,
                        data_offset: run,
                        length: 1,
                    }
                    .encode(),
                )
                .unwrap();
            }
            runs.push(Run {
                start: at,
                count: 4,
            });
            at += 4 * SPILL_RECORD_BYTES as u64;
        }
        file.sync_all().unwrap();
        drop(file);

        #[cfg(target_os = "linux")]
        let before = descriptors_on(&path);
        let mut merged = SortedSpill::open(&path, &runs).unwrap();
        #[cfg(target_os = "linux")]
        {
            let during = descriptors_on(&path);
            assert_eq!(before, 0, "something already had the log open");
            assert_eq!(
                during,
                1,
                "{} runs cost {during} descriptors on the log",
                runs.len()
            );
        }

        let mut ids = Vec::new();
        while let Some(record) = merged.next_record().unwrap() {
            ids.push(record.tile_id);
        }
        assert_eq!(ids.len(), MAX_MERGE_FANIN * 4);
        assert!(
            ids.windows(2).all(|w| w[0] < w[1]),
            "the merge is not sorted"
        );
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn one_merge_pass_refuses_more_runs_than_its_fan_in() {
        let dir = temp_dir();
        let path = dir.path().join("idx");
        let mut file = File::create(&path).unwrap();
        let mut runs = Vec::new();
        let mut at = 0u64;
        for id in 0..=MAX_MERGE_FANIN as u64 {
            file.write_all(
                &Spill {
                    tile_id: id,
                    data_offset: id,
                    length: 1,
                }
                .encode(),
            )
            .unwrap();
            runs.push(Run {
                start: at,
                count: 1,
            });
            at += SPILL_RECORD_BYTES as u64;
        }
        file.sync_all().unwrap();
        drop(file);

        assert_eq!(runs.len(), MAX_MERGE_FANIN + 1);
        let Err(err) = SortedSpill::open(&path, &runs) else {
            panic!("one run too many was accepted");
        };
        assert!(
            matches!(
                err,
                PmTilesError::Overflow {
                    what: "the merge fan-in"
                }
            ),
            "got {err:?}"
        );
        assert!(
            SortedSpill::open(&path, &runs[..MAX_MERGE_FANIN]).is_ok(),
            "the full width should be fine"
        );
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn a_run_list_wider_than_the_fan_in_is_merged_in_passes() {
        let dir = temp_dir();
        let destination = dir.path().join("wide.pmtiles");
        let tiles = MAX_MERGE_FANIN * 2 + 45;
        let mut w = Writer::create(
            &destination,
            WriterOptions::default().with_sort_buffer_records(1),
        )
        .unwrap();
        for id in (0..tiles as u64).rev() {
            let (z, x, y) = crate::pmtiles::tileid_to_zxy(id + 5).unwrap();
            let payload = format!("tile {id}").into_bytes();
            w.add_tile(z, x, y, &payload).unwrap();
        }
        assert_eq!(
            w.spilled_run_count(),
            tiles,
            "the point of this test is a run list wider than the fan-in"
        );
        assert!(w.spilled_run_count() > MAX_MERGE_FANIN);

        let done = w.finish().expect("a wide run list still finishes");
        assert_eq!(done.header.addressed_tiles_count, tiles as u64);
        assert_eq!(done.header.tile_contents_count, tiles as u64);
        assert!(destination.exists());

        let bytes = std::fs::read(&destination).unwrap();
        let header = Header::decode(&bytes).expect("the header decodes");
        let root =
            &bytes[header.root_offset as usize..(header.root_offset + header.root_length) as usize];
        let plain = header
            .internal_compression
            .decompress(root, 1 << 20)
            .expect("the root decompresses");
        let entries =
            crate::pmtiles::directory::deserialize_entries(&plain).expect("the root parses");
        assert_eq!(
            entries.len(),
            tiles,
            "the root is not flat, adjust the test"
        );
        assert!(
            entries.windows(2).all(|w| w[0].tile_id < w[1].tile_id),
            "the entries are not in tile id order"
        );
        assert!(
            entries.iter().all(|e| e.run_length == 1),
            "distinct payloads must not collapse into runs"
        );
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn the_window_carries_every_offset_and_length() {
        let dir = temp_dir();
        let mut sink = std::io::Cursor::new(Vec::new());
        let mut w = Writer::new(&mut sink, dir.path(), WriterOptions::default()).unwrap();

        let payloads: Vec<Vec<u8>> = (1..=5u8).map(|n| vec![n; n as usize * 3]).collect();
        for (index, payload) in payloads.iter().enumerate() {
            w.add_tile(3, index as u32, 0, payload).unwrap();
        }
        w.add_tile(3, 6, 0, &payloads[2]).unwrap();

        assert_eq!(w.staged_payloads, 5);
        assert_eq!(w.staged_payload_count(), 5);
        let mut expected_offset = 0u64;
        for payload in &payloads {
            assert_eq!(
                w.window
                    .as_mut()
                    .expect("the window is live before finish")
                    .get(&content_hash(payload)),
                Some((expected_offset, payload.len() as u32)),
                "the window should know where this payload is and how long it is"
            );
            expected_offset += payload.len() as u64;
        }
        assert_eq!(w.staged_len, expected_offset);
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn a_finish_syncs_only_the_files_something_reads_back() {
        let dir = temp_dir();
        let destination = dir.path().join("barriers.pmtiles");
        let mut w = Writer::create(
            &destination,
            WriterOptions::default()
                .with_sort_buffer_records(1)
                .with_leaf_entries(1),
        )
        .unwrap();
        for id in 21u64..=320 {
            let (z, x, y) = crate::pmtiles::tileid_to_zxy(id).unwrap();
            let payload = format!("tile number {id}, distinct from every other").into_bytes();
            w.add_tile(z, x, y, &payload).unwrap();
        }
        assert!(
            w.spilled_run_count() > MAX_MERGE_FANIN,
            "this profile is supposed to reach the merge fold"
        );

        probe::reset();
        w.finish().expect("the archive finishes");

        assert_eq!(
            probe::syncs(),
            3,
            "a finish should sync the staged payloads, the index log and the archive before \
             the rename, and nothing else, however many folds and leaf attempts it ran"
        );
        assert!(destination.exists());
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn the_barrier_a_caller_asks_for_is_still_issued() {
        let dir = temp_dir();
        let mut sink = std::io::Cursor::new(Vec::new());
        let mut w = Writer::new(&mut sink, dir.path(), WriterOptions::default()).unwrap();
        let payload = b"one tile".as_slice();
        w.add_tile(3, 0, 0, payload).unwrap();

        probe::reset();
        w.sync_pending().expect("the barrier lands");
        assert_eq!(
            probe::syncs(),
            2,
            "sync_pending syncs the staged payloads and the index log"
        );
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn the_payload_copy_reads_each_payload_where_it_lies_rather_than_seeking_to_it() {
        const PAYLOADS: usize = 64;
        let dir = temp_dir();
        let mut sink = std::io::Cursor::new(Vec::new());
        let mut w = Writer::new(&mut sink, dir.path(), WriterOptions::default()).unwrap();
        for index in 0..PAYLOADS as u64 {
            let (z, x, y) = crate::pmtiles::tileid_to_zxy(21 + index).unwrap();
            let payload = format!("payload {index}").into_bytes();
            w.add_tile(z, x, y, &payload).unwrap();
        }

        probe::reset();
        w.finish().expect("the archive finishes");

        assert_eq!(
            probe::staged_reads(),
            PAYLOADS,
            "one positioned read a payload, and these payloads are far under the copy buffer"
        );
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn a_payload_the_repeat_table_forgot_is_stored_twice_and_reads_back_right() {
        const PAYLOADS: u64 = DEDUPE_WINDOW_WAYS as u64 + 1;
        let body =
            |n: u64| format!("payload {n:03}, forty-eight bytes of it or thereabouts").into_bytes();

        let write = |budget: usize| -> (Header, Vec<u8>, std::path::PathBuf, tempfile::TempDir) {
            let dir = temp_dir();
            let out = dir.path().join("repeats.pmtiles");
            let mut w = Writer::create(
                &out,
                WriterOptions::default().with_dedupe_memory_bytes(budget),
            )
            .unwrap();
            for n in 0..PAYLOADS {
                for id in [21 + n, 21 + PAYLOADS + n] {
                    let (z, x, y) = crate::pmtiles::tileid_to_zxy(id).unwrap();
                    w.add_tile(z, x, y, &body(n)).unwrap();
                }
            }
            let staged = w.staged_payload_count();
            let done = w.finish().unwrap();
            assert_eq!(
                staged as u64, PAYLOADS,
                "every payload should be staged exactly once whatever the repeat table did"
            );
            let bytes = std::fs::read(&out).unwrap();
            (done.header, bytes, out, dir)
        };

        let (header, bytes, _, _dir) = write(0);
        assert_eq!(header.addressed_tiles_count, 2 * PAYLOADS);
        assert_eq!(
            header.tile_contents_count,
            PAYLOADS + 1,
            "one payload should have been written twice, because the repeat table forgot it"
        );

        let root = crate::pmtiles::directory::deserialize_entries(
            &header
                .internal_compression
                .decompress(
                    &bytes[header.root_offset as usize
                        ..(header.root_offset + header.root_length) as usize],
                    1 << 20,
                )
                .expect("the root decompresses"),
        )
        .expect("the root parses");
        let mut checked = 0usize;
        for entry in &root {
            for k in 0..u64::from(entry.run_length) {
                let want = body((entry.tile_id + k - 21) % PAYLOADS);
                let at = (header.tile_data_offset + entry.offset) as usize;
                assert_eq!(
                    &bytes[at..at + entry.length as usize],
                    &want[..],
                    "tile {} resolved to the wrong bytes",
                    entry.tile_id + k
                );
                checked += 1;
            }
        }
        assert_eq!(checked as u64, 2 * PAYLOADS, "the sweep missed a tile");

        let (roomy, _, _, _dir) = write(1 << 20);
        assert_eq!(
            roomy.tile_contents_count, PAYLOADS,
            "a repeat table with room should catch every duplicate, so the cell above is about \
             eviction and not about something else"
        );
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn a_payload_larger_than_the_copy_buffer_is_read_in_several_pieces() {
        const BIG: usize = COPY_BUFFER_BYTES * 3 + 977;
        let dir = temp_dir();
        let out = dir.path().join("big.pmtiles");
        let mut w = Writer::create(&out, WriterOptions::default()).unwrap();

        let big: Vec<u8> = (0..BIG).map(|i| (i.wrapping_mul(31) >> 3) as u8).collect();
        let small = b"a second tile, comfortably inside one buffer".to_vec();
        w.add_tile(3, 0, 0, &big).unwrap();
        w.add_tile(3, 1, 0, &small).unwrap();

        probe::reset();
        let done = w.finish().expect("the archive finishes");

        assert_eq!(
            probe::staged_reads(),
            BIG.div_ceil(COPY_BUFFER_BYTES) + 1,
            "the big payload should take one read per buffer's worth and the small one just one"
        );
        assert!(
            probe::staged_reads() > 2,
            "this fixture is supposed to make the copy loop go round more than once"
        );

        let bytes = std::fs::read(&out).unwrap();
        let at = done.header.tile_data_offset as usize;
        assert_eq!(
            &bytes[at..at + BIG],
            &big[..],
            "the big tile came out wrong"
        );
        assert_eq!(
            &bytes[at + BIG..at + BIG + small.len()],
            &small[..],
            "the tile after the big one came out wrong"
        );
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn widening_settles_where_a_doubling_loop_settles() {
        fn root_len(entries: &[Entry], width: usize) -> usize {
            let mut pointers: Vec<Entry> = Vec::new();
            let mut offset = 0u64;
            for chunk in entries.chunks(width) {
                let body = Compression::Gzip
                    .compress(&serialize_entries(chunk).expect("a leaf serialises"))
                    .expect("a leaf compresses");
                pointers.push(Entry {
                    tile_id: chunk[0].tile_id,
                    offset,
                    length: body.len() as u32,
                    run_length: 0,
                });
                offset += body.len() as u64;
            }
            Compression::Gzip
                .compress(&serialize_entries(&pointers).expect("the root serialises"))
                .expect("the root compresses")
                .len()
        }

        fn entries(count: u64, gap_shift: u32) -> Vec<Entry> {
            let mut rng = 0x243f_6a88_85a3_08d3u64;
            let mut tile_id = 21u64;
            let mut offset = 0u64;
            (0..count)
                .map(|_| {
                    rng = rng
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let length = 32 + ((rng >> 33) % 96) as u32;
                    let entry = Entry {
                        tile_id,
                        offset,
                        length,
                        run_length: 1,
                    };
                    tile_id += 1 + (rng >> gap_shift);
                    offset += u64::from(length);
                    entry
                })
                .collect()
        }

        let mut widened_any = false;
        for (count, gap_shift, base) in
            [(40_000u64, 38u32, 1usize), (25_000, 38, 1), (40_000, 38, 2)]
        {
            let list = entries(count, gap_shift);

            let mut doubling = base;
            let mut doublings = 1usize;
            while root_len(&list, doubling) > ROOT_BUDGET {
                doubling *= 2;
                doublings += 1;
            }

            let mut widened = base;
            let mut attempts = 1usize;
            loop {
                let len = root_len(&list, widened);
                if len <= ROOT_BUDGET {
                    break;
                }
                widened = widen_leaves(widened, len).expect("a leaf size widens");
                attempts += 1;
            }

            assert_eq!(
                widened, doubling,
                "{count} entries from a base of {base}: widening settled on {widened} entries a \
                 leaf and doubling on {doubling}, so the archive's shape depends on which loop \
                 ran"
            );
            assert!(
                attempts <= doublings,
                "{count} entries from a base of {base}: widening took {attempts} attempts and \
                 doubling {doublings}"
            );
            if doublings > 2 {
                widened_any = true;
                assert!(
                    attempts < doublings,
                    "{count} entries from a base of {base}: {doublings} doublings and widening \
                     saved none of them"
                );
            }
        }
        assert!(
            widened_any,
            "no case in this sweep needed more than one doubling, so nothing here could tell \
             the two loops apart"
        );
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn the_leaf_loop_does_not_rebuild_every_leaf_once_per_doubling() {
        const ENTRIES: u64 = 40_000;
        let dir = temp_dir();
        let mut sink = std::io::Cursor::new(Vec::new());
        let mut w = Writer::new(
            &mut sink,
            dir.path(),
            WriterOptions::default().with_leaf_entries(1),
        )
        .unwrap();

        let mut id = 21u64;
        let mut rng = 0x243f_6a88_85a3_08d3u64;
        for _ in 0..ENTRIES {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let (z, x, y) = crate::pmtiles::tileid_to_zxy(id).unwrap();
            let size = 32 + (rng >> 33) as usize % 96;
            let mut payload = vec![0u8; size];
            payload[..8].copy_from_slice(&id.to_le_bytes());
            w.add_tile(z, x, y, &payload).unwrap();
            id += 1 + (rng >> 38);
        }

        probe::reset();
        w.finish().expect("the archive finishes");

        let attempts = probe::leaf_attempts();
        let settled = probe::leaf_entries();
        assert!(settled >= 1, "the leaf loop never reported a size");
        let doublings = settled.trailing_zeros() as usize + 1;
        println!("leaf loop: {attempts} attempts, settled on {settled} entries a leaf");
        assert!(
            doublings >= 4,
            "this fixture settled on {settled} entries a leaf, which is only {doublings} \
             doublings away from the start, so it cannot tell a doubling loop from anything else"
        );
        assert!(
            attempts < doublings,
            "the leaf section was built {attempts} times to settle on {settled} entries a \
             leaf, which is what plain doubling costs"
        );
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn a_writer_that_spilled_several_runs_still_sorts() {
        let dir = temp_dir();
        let mut sink = std::io::Cursor::new(Vec::new());
        let mut w = Writer::new(&mut sink, dir.path(), WriterOptions::default()).unwrap();
        for id in (21u64..=84).rev() {
            let (z, x, y) = crate::pmtiles::tileid_to_zxy(id).unwrap();
            let payload = format!("{id}").into_bytes();
            w.add_tile(z, x, y, &payload).unwrap();
        }
        w.flush_run().unwrap();
        for id in 5u64..=20 {
            let (z, x, y) = crate::pmtiles::tileid_to_zxy(id).unwrap();
            let payload = format!("{id}").into_bytes();
            w.add_tile(z, x, y, &payload).unwrap();
        }
        assert_eq!(w.runs.len(), 1, "one run should be on disk before finish");
        let done = w.finish().unwrap();
        assert_eq!(done.header.addressed_tiles_count, 80);
        assert_eq!(done.header.min_zoom, 2);
        assert_eq!(done.header.max_zoom, 3);
    }

    struct CountingSink {
        bytes: Vec<u8>,
        writes: Vec<u32>,
        pos: usize,
    }

    impl CountingSink {
        fn starting_at(preamble: usize) -> Self {
            Self {
                bytes: vec![0xAB; preamble],
                writes: vec![1; preamble],
                pos: preamble,
            }
        }

        fn writes_at(&self, at: usize) -> u32 {
            self.writes.get(at).copied().unwrap_or(0)
        }
    }

    impl Write for CountingSink {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            let end = self.pos + buf.len();
            if self.bytes.len() < end {
                self.bytes.resize(end, 0);
                self.writes.resize(end, 0);
            }
            self.bytes[self.pos..end].copy_from_slice(buf);
            for count in &mut self.writes[self.pos..end] {
                *count += 1;
            }
            self.pos = end;
            Ok(buf.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    impl Seek for CountingSink {
        fn seek(&mut self, to: std::io::SeekFrom) -> std::io::Result<u64> {
            let at = match to {
                std::io::SeekFrom::Start(at) => at as i64,
                std::io::SeekFrom::End(delta) => self.bytes.len() as i64 + delta,
                std::io::SeekFrom::Current(delta) => self.pos as i64 + delta,
            };
            if at < 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "seek before the start of the sink",
                ));
            }
            self.pos = at as usize;
            Ok(self.pos as u64)
        }
    }

    fn distinct_tiles(count: u64) -> Vec<(u64, Vec<u8>)> {
        (0..count)
            .map(|n| {
                (
                    21 + n,
                    format!("payload {n:04} and some bytes after it").into_bytes(),
                )
            })
            .collect()
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn an_arrival_layout_writes_every_tile_byte_once_and_reads_none_back() {
        const PREAMBLE: usize = 37;
        let tiles = distinct_tiles(64);
        let payload_bytes: u64 = tiles.iter().map(|(_, p)| p.len() as u64).sum();

        let dir = temp_dir();
        let mut sink = CountingSink::starting_at(PREAMBLE);
        let mut w = Writer::new(
            &mut sink,
            dir.path(),
            WriterOptions::default().with_layout(Layout::Arrival),
        )
        .unwrap();
        for (id, payload) in &tiles {
            let (z, x, y) = crate::pmtiles::tileid_to_zxy(*id).unwrap();
            w.add_tile(z, x, y, payload).unwrap();
        }

        let staged: Vec<String> = std::fs::read_dir(dir.path())
            .expect("the scratch directory exists")
            .map(|e| {
                e.expect("a scratch entry")
                    .file_name()
                    .to_string_lossy()
                    .into_owned()
            })
            .filter(|name| name.ends_with(".data"))
            .collect();
        assert!(
            staged.is_empty(),
            "arrival order still opened a staging file: {staged:?}"
        );

        probe::reset();
        let done = w.finish().expect("the archive finishes");
        assert_eq!(
            probe::staged_reads(),
            0,
            "arrival order read payload bytes back during finalize"
        );

        let h = done.header;
        assert_eq!(
            h.tile_data_length, payload_bytes,
            "the data region is not the payloads laid end to end"
        );
        let start = PREAMBLE as u64 + h.tile_data_offset;
        for at in start..start + h.tile_data_length {
            assert_eq!(
                sink.writes_at(at as usize),
                1,
                "byte {} of the tile data was written {} times",
                at - start,
                sink.writes_at(at as usize)
            );
        }
        for at in 0..PREAMBLE {
            assert_eq!(
                sink.writes_at(at),
                1,
                "the writer wrote over byte {at} of what was in the sink before it"
            );
        }

        let control_dir = temp_dir();
        let mut control = CountingSink::starting_at(PREAMBLE);
        let mut w =
            Writer::new(&mut control, control_dir.path(), WriterOptions::default()).unwrap();
        for (id, payload) in &tiles {
            let (z, x, y) = crate::pmtiles::tileid_to_zxy(*id).unwrap();
            w.add_tile(z, x, y, payload).unwrap();
        }
        probe::reset();
        w.finish().expect("the control archive finishes");
        assert_eq!(
            probe::staged_reads(),
            tiles.len(),
            "the control did not exercise the copy, so the zero above means nothing"
        );
    }

    struct FailingSink {
        inner: std::io::Cursor<Vec<u8>>,
        budget: usize,
        written: usize,
    }

    impl Write for FailingSink {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            if self.written >= self.budget {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::StorageFull,
                    "no space left on device",
                ));
            }
            let take = buf.len().min(self.budget - self.written);
            let n = self.inner.write(&buf[..take])?;
            self.written += n;
            Ok(n)
        }

        fn flush(&mut self) -> std::io::Result<()> {
            self.inner.flush()
        }
    }

    impl Seek for FailingSink {
        fn seek(&mut self, to: std::io::SeekFrom) -> std::io::Result<u64> {
            self.inner.seek(to)
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn a_failed_write_into_an_arrival_destination_latches_and_refuses_to_publish() {
        let dir = temp_dir();
        let payload =
            |id: u64| format!("payload {id:03} padded out to forty bytes!!!").into_bytes();
        assert_eq!(
            payload(21).len(),
            40,
            "the budget arithmetic below assumes 40"
        );
        let mut sink = FailingSink {
            inner: std::io::Cursor::new(Vec::new()),
            budget: 100,
            written: 0,
        };
        let mut w = Writer::new(
            &mut sink,
            dir.path(),
            WriterOptions::default().with_layout(Layout::Arrival),
        )
        .unwrap();

        let mut failed_at = None;
        for id in 21u64..=24 {
            let (z, x, y) = crate::pmtiles::tileid_to_zxy(id).unwrap();
            let bytes = payload(id);
            if let Err(error) = w.add_tile(z, x, y, &bytes) {
                failed_at = Some((id, error));
                break;
            }
        }
        let (id, error) = failed_at.expect("a 100-byte budget cannot hold four 40-byte payloads");
        assert_eq!(
            id, 23,
            "the budget should have run out on the third payload"
        );
        assert!(
            matches!(error, PmTilesError::Io(_)),
            "the write failure should surface as itself: {error:?}"
        );

        let (z, x, y) = crate::pmtiles::tileid_to_zxy(30).unwrap();
        let bytes = payload(30);
        assert!(matches!(
            w.add_tile(z, x, y, &bytes),
            Err(PmTilesError::WriterFailed {
                during: "staging a payload"
            })
        ));
        assert!(matches!(
            w.finish(),
            Err(PmTilesError::WriterFailed {
                during: "staging a payload"
            })
        ));
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn the_arrival_barrier_lands_on_the_destination_rather_than_on_nothing() {
        let dir = temp_dir();
        let out = dir.path().join("barrier.pmtiles");
        let mut w =
            Writer::create(&out, WriterOptions::default().with_layout(Layout::Arrival)).unwrap();
        let payload = b"one tile".as_slice();
        w.add_tile(3, 0, 0, payload).unwrap();

        probe::reset();
        w.sync_pending().expect("the barrier lands");
        assert_eq!(
            probe::syncs(),
            2,
            "sync_pending should sync the destination and the index log"
        );
    }

    #[test]
    fn the_exported_dedupe_floor_is_one_set() {
        let min = WriterOptions::MIN_DEDUPE_MEMORY_BYTES;
        assert_eq!(min, DEDUPE_WINDOW_WAYS * DEDUPE_BYTES_PER_PAYLOAD);
        assert_eq!(dedupe_sets(min), 1);
        assert_eq!(
            dedupe_sets(min - 1),
            1,
            "under the floor rounds up to one set"
        );
        assert_eq!(dedupe_sets(2 * min - 1), 1);
        assert_eq!(dedupe_sets(2 * min), 2);
    }
}
