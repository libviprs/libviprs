use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, RwLock};

use crate::pmtiles::directory::deserialize_entries;
use crate::pmtiles::header::HEADER_BYTES;
use crate::pmtiles::writer::DEFAULT_LEAF_ENTRIES;
use crate::pmtiles::{
    Entry, FileRangeReader, GeoTransformMetadata, Header, Metadata, PmTilesError, RangeReader,
    TileType, zxy_to_tileid,
};

pub const MAX_ROOT_SPAN: u64 = 16_384;

pub const MAX_DIRECTORY_BYTES: usize = 4 * 1024 * 1024;

pub const MAX_METADATA_BYTES: usize = 4 * 1024 * 1024;

pub const MAX_LEAF_DEPTH: u8 = 4;

pub const MAX_CACHED_LEAF_ENTRIES: usize = 256 * 1024;

pub const MAX_CACHED_LEAVES: usize = MAX_CACHED_LEAF_ENTRIES / DEFAULT_LEAF_ENTRIES;

const _: () = assert!(MAX_CACHED_LEAVES * DEFAULT_LEAF_ENTRIES <= MAX_CACHED_LEAF_ENTRIES);
const _: () = assert!(MAX_CACHED_LEAVES > 0);

type LeafKey = (u64, u32);

#[derive(Debug)]
pub struct Reader<R: RangeReader> {
    source: R,
    header: Header,
    root: Vec<Entry>,
    archive_size: Option<u64>,
    metadata: OnceLock<Metadata>,
    leaves: RwLock<Vec<Slot>>,
    clock: AtomicU64,
}

#[derive(Debug)]
struct Slot {
    key: LeafKey,
    entries: Arc<Vec<Entry>>,
    used: AtomicU64,
}

impl Reader<FileRangeReader> {
    pub fn try_open(path: impl AsRef<Path>) -> Result<Self, PmTilesError> {
        Self::try_new(FileRangeReader::try_open(path)?)
    }
}

impl<R: RangeReader> Reader<R> {
    pub fn try_new(source: R) -> Result<Self, PmTilesError> {
        let archive_size = source.size()?;
        if let Some(size) = archive_size
            && size < HEADER_BYTES as u64
        {
            return Err(PmTilesError::ShortHeader {
                got: usize::try_from(size).unwrap_or(usize::MAX),
                want: HEADER_BYTES,
            });
        }

        let header = Header::try_decode(&source.read_range(0, HEADER_BYTES)?)?;

        for (name, offset, length) in [
            ("root directory", header.root_offset, header.root_length),
            ("metadata", header.metadata_offset, header.metadata_length),
            (
                "leaf directories",
                header.leaf_directories_offset,
                header.leaf_directories_length,
            ),
            (
                "tile data",
                header.tile_data_offset,
                header.tile_data_length,
            ),
        ] {
            let end = offset
                .checked_add(length)
                .ok_or(PmTilesError::Overflow { what: name })?;
            if let Some(size) = archive_size
                && end > size
            {
                return Err(PmTilesError::SectionOutOfBounds {
                    section: name,
                    offset,
                    length,
                    archive: size,
                });
            }
        }

        let root_end =
            header
                .root_offset
                .checked_add(header.root_length)
                .ok_or(PmTilesError::Overflow {
                    what: "root directory",
                })?;
        if root_end > MAX_ROOT_SPAN {
            return Err(PmTilesError::RootDirectoryTooLarge {
                end: root_end,
                limit: MAX_ROOT_SPAN,
            });
        }

        let root = read_directory(
            &source,
            header.internal_compression,
            header.root_offset,
            header.root_length,
        )?;

        Ok(Self {
            source,
            header,
            root,
            archive_size,
            metadata: OnceLock::new(),
            leaves: RwLock::new(Vec::new()),
            clock: AtomicU64::new(0),
        })
    }

    pub fn header(&self) -> &Header {
        &self.header
    }

    pub fn source(&self) -> &R {
        &self.source
    }

    pub fn root_entries(&self) -> &[Entry] {
        &self.root
    }

    pub fn archive_size(&self) -> Option<u64> {
        self.archive_size
    }

    pub fn min_zoom(&self) -> u8 {
        self.header.min_zoom
    }

    pub fn max_zoom(&self) -> u8 {
        self.header.max_zoom
    }

    pub fn tile_format(&self) -> TileType {
        self.header.tile_type
    }

    pub fn bounds(&self) -> (f64, f64, f64, f64) {
        self.header.bounds_degrees()
    }

    pub fn metadata(&self) -> Result<&Metadata, PmTilesError> {
        if let Some(cached) = self.metadata.get() {
            return Ok(cached);
        }
        let parsed = self.load_metadata()?;
        Ok(self.metadata.get_or_init(|| parsed))
    }

    pub fn geo_transform(&self) -> Result<Option<&GeoTransformMetadata>, PmTilesError> {
        Ok(self
            .metadata()?
            .vnd_libviprs
            .as_ref()
            .and_then(|v| v.geo_transform.as_ref()))
    }

    pub fn tile_exists(&self, z: u8, x: u32, y: u32) -> Result<bool, PmTilesError> {
        Ok(self.tile_span(z, x, y)?.is_some())
    }

    pub fn tile_span(&self, z: u8, x: u32, y: u32) -> Result<Option<(u64, u32)>, PmTilesError> {
        let tile_id = zxy_to_tileid(z, x, y)?;
        self.locate(tile_id)
    }

    pub fn get_tile(&self, z: u8, x: u32, y: u32) -> Result<Option<Vec<u8>>, PmTilesError> {
        let tile_id = zxy_to_tileid(z, x, y)?;
        let Some((at, length)) = self.locate(tile_id)? else {
            return Ok(None);
        };
        let len = usize::try_from(length).map_err(|_| PmTilesError::Overflow {
            what: "a tile length",
        })?;
        Ok(Some(self.source.read_range(at, len)?))
    }

    fn locate(&self, tile_id: u64) -> Result<Option<(u64, u32)>, PmTilesError> {
        let mut depth: u8 = 0;
        let mut leaf: Option<Arc<Vec<Entry>>> = None;

        loop {
            let found = {
                let directory: &[Entry] = match leaf.as_deref() {
                    Some(entries) => entries,
                    None => &self.root,
                };
                largest_entry_at_or_below(directory, tile_id)
            };

            let Some(entry) = found else {
                return Ok(None);
            };

            if !entry.is_leaf() {
                if !entry.run_contains(tile_id) {
                    return Ok(None);
                }
                let at = self.entry_position(
                    "tile data",
                    self.header.tile_data_offset,
                    self.header.tile_data_length,
                    &entry,
                )?;
                return Ok(Some((at, entry.length)));
            }

            if depth >= MAX_LEAF_DEPTH {
                return Err(PmTilesError::LeafDepthExceeded {
                    limit: MAX_LEAF_DEPTH,
                });
            }
            let at = self.entry_position(
                "leaf directories",
                self.header.leaf_directories_offset,
                self.header.leaf_directories_length,
                &entry,
            )?;
            leaf = Some(self.leaf_directory(at, entry.length)?);
            depth += 1;
        }
    }

    fn entry_position(
        &self,
        section: &'static str,
        section_offset: u64,
        section_length: u64,
        entry: &Entry,
    ) -> Result<u64, PmTilesError> {
        let length = u64::from(entry.length);
        let end = entry
            .offset
            .checked_add(length)
            .ok_or(PmTilesError::Overflow {
                what: "an entry's extent",
            })?;
        if end > section_length {
            return Err(PmTilesError::EntryOutOfBounds {
                section,
                offset: entry.offset,
                length,
                section_length,
            });
        }
        section_offset
            .checked_add(entry.offset)
            .ok_or(PmTilesError::Overflow {
                what: "an entry's absolute position",
            })
    }

    fn leaf_directory(&self, at: u64, length: u32) -> Result<Arc<Vec<Entry>>, PmTilesError> {
        let key: LeafKey = (at, length);
        if let Some(cached) = self.cached_leaf(key) {
            return Ok(cached);
        }
        let entries = Arc::new(read_directory(
            &self.source,
            self.header.internal_compression,
            at,
            u64::from(length),
        )?);
        self.remember_leaf(key, Arc::clone(&entries));
        Ok(entries)
    }

    fn cached_leaf(&self, key: LeafKey) -> Option<Arc<Vec<Entry>>> {
        let leaves = self.read_leaves();
        #[cfg(pmtiles_lock_probe)]
        let depth = leaves.len();
        let index = leaves.iter().position(|slot| slot.key == key)?;
        #[cfg(pmtiles_lock_probe)]
        lock_probe::record_hit(depth, index);
        let slot = &leaves[index];
        slot.used.store(
            self.clock.fetch_add(1, Ordering::Relaxed) + 1,
            Ordering::Relaxed,
        );
        Some(Arc::clone(&slot.entries))
    }

    fn remember_leaf(&self, key: LeafKey, entries: Arc<Vec<Entry>>) {
        let mut leaves = self.lock_leaves();
        leaves.retain(|slot| slot.key != key);

        if entries.len() > MAX_CACHED_LEAF_ENTRIES {
            return;
        }

        let used = self.clock.fetch_add(1, Ordering::Relaxed) + 1;
        leaves.push(Slot {
            key,
            entries,
            used: AtomicU64::new(used),
        });

        let mut held: usize = leaves.iter().map(|slot| slot.entries.len()).sum();
        while leaves.len() > MAX_CACHED_LEAVES || held > MAX_CACHED_LEAF_ENTRIES {
            let Some(oldest) = leaves
                .iter()
                .enumerate()
                .min_by_key(|(_, slot)| slot.used.load(Ordering::Relaxed))
                .map(|(index, _)| index)
            else {
                break;
            };
            held -= leaves.swap_remove(oldest).entries.len();
        }
    }

    #[cfg(not(pmtiles_lock_probe))]
    fn lock_leaves(&self) -> std::sync::RwLockWriteGuard<'_, Vec<Slot>> {
        self.leaves.write().unwrap_or_else(|p| p.into_inner())
    }

    #[cfg(not(pmtiles_lock_probe))]
    fn read_leaves(&self) -> std::sync::RwLockReadGuard<'_, Vec<Slot>> {
        self.leaves.read().unwrap_or_else(|p| p.into_inner())
    }

    #[cfg(pmtiles_lock_probe)]
    fn lock_leaves(&self) -> lock_probe::TimedGuard<std::sync::RwLockWriteGuard<'_, Vec<Slot>>> {
        let before = std::time::Instant::now();
        lock_probe::TimedGuard::new(
            self.leaves.write().unwrap_or_else(|p| p.into_inner()),
            before,
        )
    }

    #[cfg(pmtiles_lock_probe)]
    fn read_leaves(&self) -> lock_probe::TimedGuard<std::sync::RwLockReadGuard<'_, Vec<Slot>>> {
        let before = std::time::Instant::now();
        lock_probe::TimedGuard::new(
            self.leaves.read().unwrap_or_else(|p| p.into_inner()),
            before,
        )
    }

    fn load_metadata(&self) -> Result<Metadata, PmTilesError> {
        Metadata::try_from_json(&self.metadata_json()?)
    }

    pub(crate) fn metadata_json(&self) -> Result<Vec<u8>, PmTilesError> {
        let stored = usize::try_from(self.header.metadata_length).unwrap_or(usize::MAX);
        if stored > MAX_METADATA_BYTES {
            return Err(PmTilesError::DecompressionLimit {
                limit: MAX_METADATA_BYTES,
            });
        }
        let raw = self
            .source
            .read_range(self.header.metadata_offset, stored)?;
        self.header
            .internal_compression
            .decompress(&raw, MAX_METADATA_BYTES)
    }
}

fn largest_entry_at_or_below(entries: &[Entry], tile_id: u64) -> Option<Entry> {
    let above = entries.partition_point(|entry| entry.tile_id <= tile_id);
    if above == 0 {
        None
    } else {
        entries.get(above - 1).copied()
    }
}

fn read_directory<R: RangeReader>(
    source: &R,
    compression: crate::pmtiles::Compression,
    offset: u64,
    length: u64,
) -> Result<Vec<Entry>, PmTilesError> {
    let stored = usize::try_from(length).unwrap_or(usize::MAX);
    if stored > MAX_DIRECTORY_BYTES {
        return Err(PmTilesError::DecompressionLimit {
            limit: MAX_DIRECTORY_BYTES,
        });
    }
    let raw = source.read_range(offset, stored)?;
    let plain = compression.decompress(&raw, MAX_DIRECTORY_BYTES)?;
    deserialize_entries(&plain)
}

#[cfg(pmtiles_lock_probe)]
pub mod lock_probe {
    use std::cell::Cell;
    use std::time::Duration;

    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct Stats {
        pub acquisitions: u64,
        pub blocked_ns: u64,
        pub held_ns: u64,
        pub blocked_max_ns: u64,
        pub held_max_ns: u64,
        pub hits: u64,
        pub scanned: u64,
        pub reordered: u64,
        pub max_depth: u64,
    }

    impl Stats {
        const ZERO: Self = Self {
            acquisitions: 0,
            blocked_ns: 0,
            held_ns: 0,
            blocked_max_ns: 0,
            held_max_ns: 0,
            hits: 0,
            scanned: 0,
            reordered: 0,
            max_depth: 0,
        };
    }

    thread_local! {
        static STATS: Cell<Stats> = const { Cell::new(Stats::ZERO) };
    }

    pub fn snapshot() -> Stats {
        STATS.with(|stats| stats.get())
    }

    pub fn reset() {
        STATS.with(|stats| stats.set(Stats::ZERO));
    }

    fn update(f: impl FnOnce(&mut Stats)) {
        STATS.with(|stats| {
            let mut current = stats.get();
            f(&mut current);
            stats.set(current);
        });
    }

    fn record(blocked: Duration, held: Duration) {
        let blocked_ns = blocked.as_nanos() as u64;
        let held_ns = held.as_nanos() as u64;
        update(|stats| {
            stats.acquisitions += 1;
            stats.blocked_ns += blocked_ns;
            stats.blocked_max_ns = stats.blocked_max_ns.max(blocked_ns);
            stats.held_ns += held_ns;
            stats.held_max_ns = stats.held_max_ns.max(held_ns);
        });
    }

    pub(super) fn record_hit(depth: usize, index: usize) {
        update(|stats| {
            stats.hits += 1;
            stats.scanned += index as u64 + 1;
            stats.max_depth = stats.max_depth.max(depth as u64);
        });
    }

    pub struct TimedGuard<G> {
        guard: G,
        asked: std::time::Instant,
        acquired: std::time::Instant,
    }

    impl<G> TimedGuard<G> {
        pub(super) fn new(guard: G, asked: std::time::Instant) -> Self {
            Self {
                guard,
                asked,
                acquired: std::time::Instant::now(),
            }
        }
    }

    impl<G: std::ops::Deref> std::ops::Deref for TimedGuard<G> {
        type Target = G::Target;

        fn deref(&self) -> &Self::Target {
            &self.guard
        }
    }

    impl<G: std::ops::DerefMut> std::ops::DerefMut for TimedGuard<G> {
        fn deref_mut(&mut self) -> &mut Self::Target {
            &mut self.guard
        }
    }

    impl<G> Drop for TimedGuard<G> {
        fn drop(&mut self) {
            let released = std::time::Instant::now();
            record(
                self.acquired.duration_since(self.asked),
                released.duration_since(self.acquired),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pmtiles::Compression;
    use crate::pmtiles::directory::serialize_entries;
    use std::io;

    struct Sized(Vec<u8>, bool);

    impl RangeReader for Sized {
        fn read_range(&self, offset: u64, len: usize) -> io::Result<Vec<u8>> {
            let start = usize::try_from(offset)
                .map_err(|_| io::Error::from(io::ErrorKind::InvalidInput))?;
            let end = start
                .checked_add(len)
                .ok_or_else(|| io::Error::from(io::ErrorKind::InvalidInput))?;
            self.0
                .get(start..end)
                .map(<[u8]>::to_vec)
                .ok_or_else(|| io::Error::from(io::ErrorKind::UnexpectedEof))
        }

        fn size(&self) -> io::Result<Option<u64>> {
            Ok(self.1.then_some(self.0.len() as u64))
        }
    }

    fn archive(entries: &[Entry], tiles: &[u8]) -> Vec<u8> {
        let root = Compression::Gzip
            .compress(&serialize_entries(entries).expect("the root serialises"))
            .expect("gzip");
        let metadata = Compression::Gzip.compress(b"{}").expect("gzip");
        let metadata_offset = 127 + root.len() as u64;
        let tile_data_offset = metadata_offset + metadata.len() as u64;
        let header = Header {
            root_offset: 127,
            root_length: root.len() as u64,
            metadata_offset,
            metadata_length: metadata.len() as u64,
            leaf_directories_offset: tile_data_offset,
            leaf_directories_length: 0,
            tile_data_offset,
            tile_data_length: tiles.len() as u64,
            ..Header::default()
        };
        let mut out = Vec::new();
        out.extend_from_slice(&header.encode());
        out.extend_from_slice(&root);
        out.extend_from_slice(&metadata);
        out.extend_from_slice(tiles);
        out
    }

    #[test]
    fn the_search_takes_the_largest_entry_at_or_below_and_never_an_exact_match() {
        let entries = [
            Entry {
                tile_id: 5,
                offset: 0,
                length: 1,
                run_length: 3,
            },
            Entry {
                tile_id: 21,
                offset: 1,
                length: 1,
                run_length: 1,
            },
        ];

        assert_eq!(largest_entry_at_or_below(&entries, 4), None);
        assert_eq!(largest_entry_at_or_below(&entries, 5), Some(entries[0]));
        assert_eq!(largest_entry_at_or_below(&entries, 7), Some(entries[0]));
        assert_eq!(largest_entry_at_or_below(&entries, 9), Some(entries[0]));
        assert!(!entries[0].run_contains(9));
        assert_eq!(
            largest_entry_at_or_below(&entries, u64::MAX),
            Some(entries[1])
        );
        assert_eq!(largest_entry_at_or_below(&[], 5), None);
    }

    #[test]
    fn a_backend_that_does_not_know_its_size_still_opens_and_still_bounds_entries() {
        let entries = [Entry {
            tile_id: 0,
            offset: 0,
            length: 4,
            run_length: 1,
        }];
        let bytes = archive(&entries, b"TILE");

        for knows_its_size in [true, false] {
            let reader =
                Reader::try_new(Sized(bytes.clone(), knows_its_size)).expect("the archive opens");
            assert_eq!(reader.archive_size().is_some(), knows_its_size);
            assert_eq!(
                reader.get_tile(0, 0, 0).expect("a lookup").as_deref(),
                Some(&b"TILE"[..])
            );
        }
    }

    #[test]
    fn an_entry_reaching_past_its_section_is_refused_even_without_an_archive_size() {
        let entries = [Entry {
            tile_id: 0,
            offset: 0,
            length: 4,
            run_length: 1,
        }];
        let mut bytes = archive(&entries, b"TILE");
        bytes[64..72].copy_from_slice(&2u64.to_le_bytes());

        let reader = Reader::try_new(Sized(bytes, false)).expect("the archive opens");
        assert!(matches!(
            reader.get_tile(0, 0, 0),
            Err(PmTilesError::EntryOutOfBounds { .. })
        ));
    }

    fn at(offset: u64) -> LeafKey {
        (offset, 64)
    }

    #[test]
    fn the_leaf_cache_keeps_the_most_recent_and_forgets_the_oldest() {
        let entries = [Entry {
            tile_id: 0,
            offset: 0,
            length: 4,
            run_length: 1,
        }];
        let reader = Reader::try_new(Sized(archive(&entries, b"TILE"), true)).expect("opens");

        for offset in 0..(MAX_CACHED_LEAVES as u64 + 2) {
            reader.remember_leaf(at(offset), Arc::new(Vec::new()));
        }
        assert_eq!(reader.lock_leaves().len(), MAX_CACHED_LEAVES);
        assert!(reader.cached_leaf(at(0)).is_none());
        assert!(reader.cached_leaf(at(1)).is_none());
        assert!(
            reader
                .cached_leaf(at(MAX_CACHED_LEAVES as u64 + 1))
                .is_some()
        );
    }

    #[test]
    fn two_leaves_at_one_offset_with_two_lengths_do_not_collide() {
        let entries = [Entry {
            tile_id: 0,
            offset: 0,
            length: 4,
            run_length: 1,
        }];
        let reader = Reader::try_new(Sized(archive(&entries, b"TILE"), true)).expect("opens");

        let short = Arc::new(vec![Entry::default(); 1]);
        let long = Arc::new(vec![Entry::default(); 2]);
        reader.remember_leaf((4096, 100), Arc::clone(&short));
        reader.remember_leaf((4096, 200), Arc::clone(&long));

        assert_eq!(
            reader.cached_leaf((4096, 100)).map(|leaf| leaf.len()),
            Some(1),
            "the short range should still answer with the short leaf"
        );
        assert_eq!(
            reader.cached_leaf((4096, 200)).map(|leaf| leaf.len()),
            Some(2),
            "the long range should answer with the long leaf"
        );
        assert!(
            reader.cached_leaf((4096, 300)).is_none(),
            "a range nothing decoded is a miss, not the nearest offset"
        );
    }

    #[test]
    fn the_leaf_cache_evicts_on_its_entry_budget_before_its_leaf_count() {
        let entries = [Entry {
            tile_id: 0,
            offset: 0,
            length: 4,
            run_length: 1,
        }];
        let reader = Reader::try_new(Sized(archive(&entries, b"TILE"), true)).expect("opens");

        let big = MAX_CACHED_LEAF_ENTRIES * 2 / 5;
        let leaf = || Arc::new(vec![Entry::default(); big]);
        for offset in 0..3u64 {
            reader.remember_leaf(at(offset), leaf());
        }
        assert!(
            reader.lock_leaves().len() < 3,
            "three leaves at 40% of the budget each should not all be held"
        );
        assert!(
            reader.cached_leaf(at(2)).is_some(),
            "the leaf just decoded is still held while it fits the budget"
        );
        assert!(
            held_entries(&reader) <= MAX_CACHED_LEAF_ENTRIES,
            "the cache held {} entries over a budget of {MAX_CACHED_LEAF_ENTRIES}",
            held_entries(&reader)
        );

        reader.remember_leaf(
            at(9),
            Arc::new(vec![Entry::default(); MAX_CACHED_LEAF_ENTRIES + 1]),
        );
        assert!(
            reader.cached_leaf(at(9)).is_none(),
            "a leaf over the whole budget should not take a cache slot"
        );
        assert!(
            held_entries(&reader) <= MAX_CACHED_LEAF_ENTRIES,
            "an over-budget leaf left {} entries in the cache",
            held_entries(&reader)
        );

        let fresh = Reader::try_new(Sized(archive(&entries, b"TILE"), true)).expect("opens");
        for offset in 0..MAX_CACHED_LEAVES as u64 {
            fresh.remember_leaf(at(offset), Arc::new(vec![Entry::default(); 4096]));
        }
        assert_eq!(fresh.lock_leaves().len(), MAX_CACHED_LEAVES);
    }

    fn held_entries<R: RangeReader>(reader: &Reader<R>) -> usize {
        reader
            .lock_leaves()
            .iter()
            .map(|slot| slot.entries.len())
            .sum()
    }

    #[test]
    fn a_lookup_hit_moves_its_leaf_back_to_the_front() {
        let entries = [Entry {
            tile_id: 0,
            offset: 0,
            length: 4,
            run_length: 1,
        }];
        let reader = Reader::try_new(Sized(archive(&entries, b"TILE"), true)).expect("opens");

        for offset in 0..MAX_CACHED_LEAVES as u64 {
            reader.remember_leaf(at(offset), Arc::new(Vec::new()));
        }
        assert!(reader.cached_leaf(at(0)).is_some());
        reader.remember_leaf(at(9999), Arc::new(Vec::new()));
        assert!(reader.cached_leaf(at(0)).is_some());
        assert!(reader.cached_leaf(at(1)).is_none());
    }

    #[test]
    fn a_leaf_hit_does_not_wait_for_a_shared_holder_1854() {
        use std::sync::mpsc;
        use std::time::Duration;

        let entries = [Entry {
            tile_id: 0,
            offset: 0,
            length: 4,
            run_length: 1,
        }];
        let reader =
            Arc::new(Reader::try_new(Sized(archive(&entries, b"TILE"), true)).expect("opens"));
        reader.remember_leaf(at(0), Arc::new(Vec::new()));

        let held = reader.read_leaves();
        let (tx, rx) = mpsc::channel();
        let other = Arc::clone(&reader);
        let worker = std::thread::spawn(move || {
            tx.send(other.cached_leaf(at(0)).is_some()).unwrap();
        });
        let got = rx.recv_timeout(Duration::from_millis(1000));
        drop(held);
        worker.join().unwrap();
        assert_eq!(got, Ok(true));
    }
}
