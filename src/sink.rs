use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::MutexGuard;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::planner::{PyramidPlan, TileCoord};
use crate::raster::Raster;
use thiserror::Error;

pub use crate::dedupe::DedupeStrategy;
pub use crate::retry::{FailurePolicy, RetryPolicy, RetryingSink};

#[cfg(feature = "object-store-sink")]
pub use crate::sink_object_store::{ObjectStore, ObjectStoreConfig, ObjectStoreSink};

#[cfg(feature = "packfile")]
pub use crate::sink_packfile::{PackfileFormat, PackfileSink, ZipSink};

#[derive(Debug, Error)]
#[non_exhaustive]
pub enum SinkError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("image encode error: {0}")]
    EncodeMsg(String),
    #[error("encoding tile to {format:?} failed: {source}")]
    Encode {
        format: String,
        #[source]
        source: image::ImageError,
    },
    #[error("encoding tile to {format} failed: {source}")]
    EncodeCodec {
        format: &'static str,
        #[source]
        source: crate::codec::EncodeError,
    },
    #[error("sink error: {0}")]
    Other(String),
    #[error("unsupported sink operation: {0}")]
    Unsupported(String),
    #[error("tile coord {coord:?} is outside level bounds")]
    InvalidCoord { coord: TileCoord },
    #[error("engine config not available on sink (construct via with_engine_config)")]
    MissingEngineConfig,
    #[error("checksum mismatch for {tile_rel_path}: expected {expected}, got {got}")]
    ChecksumMismatch {
        tile_rel_path: String,
        expected: String,
        got: String,
    },
    #[error("required builder field not set: {0}")]
    MissingField(&'static str),
    #[error("recorded tile missing from disk: {tile_rel_path}")]
    MissingTile { tile_rel_path: String },
    #[error("checkpoint write failed: {0}")]
    Checkpoint(#[source] crate::resume::ResumeError),
    #[error("pmtiles error: {0}")]
    PmTiles(#[source] crate::pmtiles::PmTilesError),
    #[error("{mode:?} is not a resume mode this sink can honour")]
    UnsupportedResumeMode { mode: crate::resume::ResumeMode },
    #[error("pyramid read: {0}")]
    PyramidRead(#[from] crate::pyramid_reader::PyramidReadError),
    #[error("run lock: {0}")]
    RunLock(#[source] crate::resume::ResumeError),
}

pub const BLANK_TILE_MARKER: u8 = 0x00;

pub(crate) const DEFAULT_BACKGROUND_RGB: [u8; 3] = [255, 255, 255];

#[derive(Debug)]
pub struct Tile {
    pub coord: TileCoord,
    pub raster: Raster,
    pub blank: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum EmissionOrder {
    #[default]
    Cascade,
    TileId,
}

pub trait TileSink: Send + Sync {
    fn write_tile(&self, tile: &Tile) -> Result<(), SinkError>;
    fn finish(&self) -> Result<(), SinkError> {
        Ok(())
    }

    fn inner_sink(&self) -> Option<&dyn TileSink> {
        None
    }

    fn record_engine_config(&self, config: &crate::engine::EngineConfig) {
        if let Some(inner) = self.inner_sink() {
            inner.record_engine_config(config);
        }
    }

    fn sink_retry_count(&self) -> u64 {
        self.inner_sink()
            .map_or(0, |inner| inner.sink_retry_count())
    }

    fn sink_skipped_due_to_failure(&self) -> u64 {
        self.inner_sink()
            .map_or(0, |inner| inner.sink_skipped_due_to_failure())
    }

    fn note_sink_skipped(&self) {
        if let Some(inner) = self.inner_sink() {
            inner.note_sink_skipped();
        }
    }

    fn checkpoint_root(&self) -> Option<&Path> {
        self.inner_sink().and_then(|inner| inner.checkpoint_root())
    }

    fn arm_durability_tracking(&self) {
        if let Some(inner) = self.inner_sink() {
            inner.arm_durability_tracking();
        }
    }

    fn sync_pending(&self) -> Result<(), SinkError> {
        match self.inner_sink() {
            Some(inner) => inner.sync_pending(),
            None => Ok(()),
        }
    }

    fn init_level_count(&self, levels: usize) {
        if let Some(inner) = self.inner_sink() {
            inner.init_level_count(levels);
        }
    }

    fn content_format(&self) -> Option<TileFormat> {
        self.inner_sink().and_then(|inner| inner.content_format())
    }

    fn applies_retry_policy(&self) -> bool {
        self.inner_sink()
            .is_some_and(|inner| inner.applies_retry_policy())
    }

    fn check_resume_mode(&self, mode: crate::resume::ResumeMode) -> Result<(), SinkError> {
        match self.inner_sink() {
            Some(inner) => inner.check_resume_mode(mode),
            None => Ok(()),
        }
    }

    fn seed_completed_tile(&self, tile: &Tile) -> Result<(), SinkError> {
        match self.inner_sink() {
            Some(inner) => inner.seed_completed_tile(tile),
            None => Ok(()),
        }
    }

    fn seed_records(&self, completed: &[TileCoord]) -> Vec<crate::seed_log::SeedRecord> {
        match self.inner_sink() {
            Some(inner) => inner.seed_records(completed),
            None => Vec::new(),
        }
    }

    fn load_seed_records(&self, records: Vec<crate::seed_log::SeedRecord>) {
        if let Some(inner) = self.inner_sink() {
            inner.load_seed_records(records);
        }
    }

    fn open_pyramid_reader(
        &self,
    ) -> Result<Option<Box<dyn crate::pyramid_reader::PyramidReader>>, SinkError> {
        match self.inner_sink() {
            Some(inner) => inner.open_pyramid_reader(),
            None => Ok(None),
        }
    }

    fn emission_order(&self) -> EmissionOrder {
        self.inner_sink()
            .map_or(EmissionOrder::default(), |inner| inner.emission_order())
    }
}

macro_rules! forward_tile_sink {
    ($ty:ty) => {
        impl<T: TileSink + ?Sized> TileSink for $ty {
            fn write_tile(&self, tile: &Tile) -> Result<(), SinkError> {
                (**self).write_tile(tile)
            }
            fn finish(&self) -> Result<(), SinkError> {
                (**self).finish()
            }
            fn inner_sink(&self) -> Option<&dyn TileSink> {
                (**self).inner_sink()
            }
            fn record_engine_config(&self, config: &crate::engine::EngineConfig) {
                (**self).record_engine_config(config)
            }
            fn sink_retry_count(&self) -> u64 {
                (**self).sink_retry_count()
            }
            fn sink_skipped_due_to_failure(&self) -> u64 {
                (**self).sink_skipped_due_to_failure()
            }
            fn note_sink_skipped(&self) {
                (**self).note_sink_skipped()
            }
            fn checkpoint_root(&self) -> Option<&Path> {
                (**self).checkpoint_root()
            }
            fn arm_durability_tracking(&self) {
                (**self).arm_durability_tracking()
            }
            fn sync_pending(&self) -> Result<(), SinkError> {
                (**self).sync_pending()
            }
            fn init_level_count(&self, levels: usize) {
                (**self).init_level_count(levels)
            }
            fn content_format(&self) -> Option<TileFormat> {
                (**self).content_format()
            }
            fn applies_retry_policy(&self) -> bool {
                (**self).applies_retry_policy()
            }
            fn check_resume_mode(&self, mode: crate::resume::ResumeMode) -> Result<(), SinkError> {
                (**self).check_resume_mode(mode)
            }
            fn seed_completed_tile(&self, tile: &Tile) -> Result<(), SinkError> {
                (**self).seed_completed_tile(tile)
            }
            fn seed_records(&self, completed: &[TileCoord]) -> Vec<crate::seed_log::SeedRecord> {
                (**self).seed_records(completed)
            }
            fn load_seed_records(&self, records: Vec<crate::seed_log::SeedRecord>) {
                (**self).load_seed_records(records)
            }
            fn open_pyramid_reader(
                &self,
            ) -> Result<Option<Box<dyn crate::pyramid_reader::PyramidReader>>, SinkError> {
                (**self).open_pyramid_reader()
            }
            fn emission_order(&self) -> EmissionOrder {
                (**self).emission_order()
            }
        }
    };
}

forward_tile_sink!(Box<T>);

forward_tile_sink!(&T);

forward_tile_sink!(Arc<T>);

#[derive(Debug)]
pub struct MemorySink {
    tiles: std::sync::Mutex<Vec<CollectedTile>>,
}

#[derive(Debug, Clone)]
pub struct CollectedTile {
    pub coord: TileCoord,
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
    pub raster: Raster,
}

impl MemorySink {
    pub fn new() -> Self {
        Self {
            tiles: std::sync::Mutex::new(Vec::new()),
        }
    }

    pub fn tiles(&self) -> Vec<CollectedTile> {
        crate::poison::recover(&self.tiles).clone()
    }

    pub fn with_tiles<R>(&self, f: impl FnOnce(&[CollectedTile]) -> R) -> R {
        f(&crate::poison::recover(&self.tiles))
    }

    pub fn tile_count(&self) -> usize {
        crate::poison::recover(&self.tiles).len()
    }
}

impl Default for MemorySink {
    fn default() -> Self {
        Self::new()
    }
}

impl TileSink for MemorySink {
    fn write_tile(&self, tile: &Tile) -> Result<(), SinkError> {
        crate::poison::recover(&self.tiles).push(CollectedTile {
            coord: tile.coord,
            width: tile.raster.width(),
            height: tile.raster.height(),
            data: tile.raster.data().to_vec(),
            raster: tile.raster.clone(),
        });
        Ok(())
    }
}

#[cfg(any(test, feature = "test-util"))]
#[cfg_attr(docsrs, doc(cfg(feature = "test-util")))]
#[derive(Debug)]
pub struct SlowSink {
    inner: MemorySink,
    delay: std::time::Duration,
}

#[cfg(any(test, feature = "test-util"))]
impl SlowSink {
    pub fn new(delay: std::time::Duration) -> Self {
        Self {
            inner: MemorySink::new(),
            delay,
        }
    }

    pub fn tile_count(&self) -> usize {
        self.inner.tile_count()
    }

    pub fn tiles(&self) -> Vec<CollectedTile> {
        self.inner.tiles()
    }
}

#[cfg(any(test, feature = "test-util"))]
impl TileSink for SlowSink {
    fn write_tile(&self, tile: &Tile) -> Result<(), SinkError> {
        std::thread::sleep(self.delay);
        self.inner.write_tile(tile)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum TileFormat {
    Png,
    Jpeg { quality: u8 },
    Raw,
    Webp,
}

impl TileFormat {
    pub fn extension(&self) -> &'static str {
        match self {
            Self::Png => "png",
            Self::Jpeg { .. } => "jpeg",
            Self::Raw => "raw",
            Self::Webp => "webp",
        }
    }

    pub fn extensions(&self) -> &'static [&'static str] {
        match self {
            Self::Png => &["png"],
            Self::Jpeg { .. } => &["jpeg", "jpg"],
            Self::Raw => &["raw"],
            Self::Webp => &["webp"],
        }
    }

    pub const ALL: &'static [TileFormat] = &[
        TileFormat::Raw,
        TileFormat::Png,
        TileFormat::Jpeg { quality: 0 },
        TileFormat::Webp,
    ];

    pub fn candidate_extensions() -> Vec<&'static str> {
        let mut out = Vec::new();
        for fmt in Self::ALL {
            out.extend_from_slice(fmt.extensions());
        }
        out
    }
}

pub struct FsSink {
    base_dir: PathBuf,
    plan: PyramidPlan,
    format: TileFormat,
    manifest_builder: Option<crate::manifest::ManifestBuilder>,
    checksums: crate::checksum::ChecksumMode,
    checksum_algo: Option<crate::manifest::ChecksumAlgo>,
    dedupe: Option<crate::dedupe::DedupeStrategy>,
    dedupe_index: Option<crate::dedupe::DedupeIndex>,
    dedupe_promote: [Mutex<()>; DEDUPE_PROMOTE_SHARDS],
    validated_shared: Mutex<HashSet<String>>,
    durability_tracking: AtomicBool,
    tile_digests: Mutex<BTreeMap<String, [u8; 32]>>,
    manifest_refs: Mutex<HashMap<String, String>>,
    seed_preloaded: Mutex<HashSet<TileCoord>>,
    unrecorded: Mutex<Vec<TileCoord>>,
    dedupe_decisions: Mutex<HashMap<TileCoord, (String, bool)>>,
    pending_first: Mutex<HashMap<String, PendingFirst>>,
    dedupe_groups: Mutex<BTreeMap<String, DedupeGroup>>,
    per_level_counts: Vec<[AtomicU64; 2]>,
    pixel_format: OnceLock<crate::pixel::PixelFormat>,
    unsynced_tiles: Mutex<Vec<PathBuf>>,
    durability: Arc<dyn crate::resume::Durability + Send + Sync>,
    saw_blank: AtomicBool,
    engine_config: Mutex<Option<crate::engine::EngineConfig>>,
}

const DEDUPE_PROMOTE_SHARDS: usize = 64;

#[cfg(debug_assertions)]
thread_local! {
    static FS_SINK_LEAF_DEPTH: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

struct LeafGuard<'a, T> {
    inner: MutexGuard<'a, T>,
}

impl<'a, T> LeafGuard<'a, T> {
    #[track_caller]
    fn new(m: &'a Mutex<T>) -> Self {
        #[cfg(debug_assertions)]
        FS_SINK_LEAF_DEPTH.with(|d| {
            assert_eq!(
                d.get(),
                0,
                "FsSink leaf mutex acquired while another leaf lock is held — \
                 violates the at-most-one-leaf-lock invariant (see the type's \
                 `# Lock discipline`, issue #112)"
            );
            d.set(1);
        });
        LeafGuard {
            inner: crate::poison::recover(m),
        }
    }
}

impl<T> Drop for LeafGuard<'_, T> {
    fn drop(&mut self) {
        #[cfg(debug_assertions)]
        FS_SINK_LEAF_DEPTH.with(|d| d.set(0));
    }
}

impl<T> std::ops::Deref for LeafGuard<'_, T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.inner
    }
}

impl<T> std::ops::DerefMut for LeafGuard<'_, T> {
    fn deref_mut(&mut self) -> &mut T {
        &mut self.inner
    }
}

#[derive(Debug, Clone)]
struct PendingFirst {
    tile_abs_path: PathBuf,
    tile_rel_path: String,
    #[allow(dead_code)]
    shared_abs_path: PathBuf,
    #[allow(dead_code)]
    shared_rel_path: String,
    bytes: Vec<u8>,
}

#[derive(Debug)]
struct DedupeGroup {
    shared_rel: String,
    shared_abs: PathBuf,
    occurrence_count: usize,
    min_occurrence: (TileCoord, String),
    holder_rel: Option<String>,
}

impl std::fmt::Debug for FsSink {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FsSink")
            .field("base_dir", &self.base_dir)
            .field("format", &self.format)
            .field("checksums", &self.checksums)
            .field("checksum_algo", &self.checksum_algo)
            .field("dedupe", &self.dedupe)
            .field(
                "durability_tracking",
                &self.durability_tracking.load(Ordering::Relaxed),
            )
            .finish()
    }
}

impl FsSink {
    #[track_caller]
    fn lock_leaf<'a, T>(&self, m: &'a Mutex<T>) -> LeafGuard<'a, T> {
        LeafGuard::new(m)
    }

    pub fn new(base_dir: impl Into<PathBuf>, plan: PyramidPlan) -> Self {
        let format = TileFormat::Png;
        let base_dir = base_dir.into();
        let level_slots = plan.levels.len().max(1);
        let mut per_level_counts: Vec<[AtomicU64; 2]> = Vec::with_capacity(level_slots);
        for _ in 0..level_slots {
            per_level_counts.push([AtomicU64::new(0), AtomicU64::new(0)]);
        }
        Self {
            base_dir,
            plan,
            format,
            manifest_builder: None,
            checksums: crate::checksum::ChecksumMode::None,
            checksum_algo: None,
            dedupe: None,
            dedupe_index: None,
            dedupe_promote: std::array::from_fn(|_| Mutex::new(())),
            validated_shared: Mutex::new(HashSet::new()),
            durability_tracking: AtomicBool::new(false),
            tile_digests: Mutex::new(BTreeMap::new()),
            manifest_refs: Mutex::new(HashMap::new()),
            seed_preloaded: Mutex::new(HashSet::new()),
            unrecorded: Mutex::new(Vec::new()),
            dedupe_decisions: Mutex::new(HashMap::new()),
            pending_first: Mutex::new(HashMap::new()),
            dedupe_groups: Mutex::new(BTreeMap::new()),
            per_level_counts,
            pixel_format: OnceLock::new(),
            unsynced_tiles: Mutex::new(Vec::new()),
            durability: Arc::new(crate::resume::RealDurability),
            saw_blank: AtomicBool::new(false),
            engine_config: Mutex::new(None),
        }
    }

    #[cfg(test)]
    pub(crate) fn with_durability(
        mut self,
        durability: Arc<dyn crate::resume::Durability + Send + Sync>,
    ) -> Self {
        self.durability = durability;
        self
    }

    pub fn with_manifest(mut self, builder: crate::manifest::ManifestBuilder) -> Self {
        if let Some(algo) = builder.checksum_algo() {
            self.checksum_algo = Some(algo);
            if self.checksums == crate::checksum::ChecksumMode::None {
                self.checksums = crate::checksum::ChecksumMode::EmitOnly;
            }
        }
        self.manifest_builder = Some(builder);
        self
    }

    pub fn with_checksums(
        mut self,
        mode: crate::checksum::ChecksumMode,
        algo: crate::manifest::ChecksumAlgo,
    ) -> Self {
        self.checksum_algo = Some(algo);
        self.checksums = mode;
        self
    }

    pub fn with_checksum_mode(mut self, mode: crate::checksum::ChecksumMode) -> Self {
        self.checksums = mode;
        self
    }

    pub fn with_dedupe(mut self, strategy: crate::dedupe::DedupeStrategy) -> Self {
        if strategy != crate::dedupe::DedupeStrategy::None {
            self.dedupe_index = Some(crate::dedupe::DedupeIndex::new(strategy));
        } else {
            self.dedupe_index = None;
        }
        self.dedupe = Some(strategy);
        self
    }

    pub fn with_resume(self, enabled: bool) -> Self {
        self.durability_tracking.store(enabled, Ordering::Relaxed);
        self
    }

    pub fn with_format(mut self, format: TileFormat) -> Self {
        self.format = format;
        self
    }

    pub fn base_dir(&self) -> &Path {
        &self.base_dir
    }

    #[allow(dead_code)]
    fn tile_path(&self, coord: TileCoord) -> Option<PathBuf> {
        let rel = self.plan.tile_path(coord, self.format.extension())?;
        Some(self.base_dir.join(rel))
    }

    fn background_rgb(&self) -> [u8; 3] {
        self.lock_leaf(&self.engine_config)
            .as_ref()
            .map_or(DEFAULT_BACKGROUND_RGB, |c| c.background_rgb)
    }

    fn encode_tile(&self, raster: &Raster) -> Result<Vec<u8>, SinkError> {
        match self.format {
            TileFormat::Raw => Ok(raster.data().to_vec()),
            TileFormat::Png => encode_png(raster),
            TileFormat::Jpeg { quality } => encode_jpeg(raster, quality, self.background_rgb()),
            TileFormat::Webp => encode_webp(raster),
        }
    }

    fn dedupe_active(&self) -> bool {
        matches!(
            self.dedupe,
            Some(crate::dedupe::DedupeStrategy::Blanks)
                | Some(crate::dedupe::DedupeStrategy::All { .. })
        )
    }

    fn should_dedupe_tile(&self, tile: &Tile) -> bool {
        match self.dedupe {
            None | Some(crate::dedupe::DedupeStrategy::None) => false,
            Some(crate::dedupe::DedupeStrategy::Blanks) => {
                tile.blank || crate::engine::is_blank_tile(&tile.raster)
            }
            Some(crate::dedupe::DedupeStrategy::All { .. }) => {
                tile.blank || crate::engine::is_blank_tile(&tile.raster)
            }
        }
    }
}

impl TileSink for FsSink {
    fn write_tile(&self, tile: &Tile) -> Result<(), SinkError> {
        let rel_string = self
            .plan
            .tile_path(tile.coord, self.format.extension())
            .ok_or(SinkError::InvalidCoord { coord: tile.coord })?;
        let abs_path = self.base_dir.join(&rel_string);

        if let Some(parent) = abs_path.parent() {
            std::fs::create_dir_all(parent)?;
        }

        let bytes: Vec<u8> = if tile.blank {
            vec![BLANK_TILE_MARKER]
        } else {
            self.encode_tile(&tile.raster)?
        };

        let _ = self.pixel_format.set(tile.raster.format());

        if tile.blank {
            self.saw_blank.store(true, Ordering::Relaxed);
        }

        let dedup_used = if self.should_dedupe_tile(tile) {
            self.saw_blank.store(true, Ordering::Relaxed);
            self.dedupe_write(tile.coord, &rel_string, &abs_path, &bytes)?;
            true
        } else {
            std::fs::write(&abs_path, &bytes)?;
            self.record_tile_digest(&rel_string, &bytes);
            self.track_unsynced(&abs_path);
            false
        };

        if let Some(slot) = self.per_level_counts.get(tile.coord.level as usize) {
            slot[0].fetch_add(1, Ordering::Relaxed);
            if tile.blank || dedup_used {
                slot[1].fetch_add(1, Ordering::Relaxed);
            }
        }

        Ok(())
    }

    fn finish(&self) -> Result<(), SinkError> {
        if self.dedupe_active() {
            self.canonicalize_dedupe_layout()?;
        }

        if let Some(manifest) = self.plan.dzi_manifest(self.format.extension()) {
            let dzi_path = self.base_dir.with_extension("dzi");
            std::fs::write(&dzi_path, manifest)?;
        }

        if let Some((rel_path, content)) = self.plan.properties_sidecar(self.format.extension()) {
            std::fs::create_dir_all(&self.base_dir)?;
            std::fs::write(self.base_dir.join(rel_path), content)?;
        }

        if self.checksums == crate::checksum::ChecksumMode::Verify {
            self.verify_digests_on_disk()?;
        }

        if self.manifest_builder.is_some() || self.dedupe_active() {
            self.write_manifest_json()?;
        }

        Ok(())
    }

    fn record_engine_config(&self, config: &crate::engine::EngineConfig) {
        match config.blank_tile_strategy {
            crate::engine::BlankTileStrategy::Placeholder
            | crate::engine::BlankTileStrategy::PlaceholderWithTolerance { .. } => {
                self.saw_blank.store(true, Ordering::Relaxed);
            }
            crate::engine::BlankTileStrategy::Emit => {}
        }
        *self.lock_leaf(&self.engine_config) = Some(config.clone());
    }

    fn checkpoint_root(&self) -> Option<&Path> {
        Some(&self.base_dir)
    }

    fn open_pyramid_reader(
        &self,
    ) -> Result<Option<Box<dyn crate::pyramid_reader::PyramidReader>>, SinkError> {
        Ok(None)
    }

    fn arm_durability_tracking(&self) {
        self.durability_tracking.store(true, Ordering::Relaxed);
    }

    fn sync_pending(&self) -> Result<(), SinkError> {
        let to_sync: Vec<PathBuf> = {
            let mut guard = self.lock_leaf(&self.unsynced_tiles);
            std::mem::take(&mut *guard)
        };
        let mut seen = std::collections::HashSet::new();
        for path in &to_sync {
            if !seen.insert(path.clone()) {
                continue;
            }
            match self.durability.sync_file(path) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => return Err(SinkError::Io(e)),
            }
        }
        Ok(())
    }

    fn content_format(&self) -> Option<TileFormat> {
        Some(self.format)
    }

    fn seed_completed_tile(&self, tile: &Tile) -> Result<(), SinkError> {
        if !self.seed_needed() {
            return Ok(());
        }
        if self.lock_leaf(&self.seed_preloaded).remove(&tile.coord) {
            let dedupe_recorded = self.lock_leaf(&self.dedupe_decisions).contains_key(&tile.coord);
            if dedupe_recorded != self.should_dedupe_tile(tile) {
                return Err(SinkError::Other(format!(
                    "seed log disagrees with the rendered tile at {:?}",
                    tile.coord
                )));
            }
            let _ = self.pixel_format.set(tile.raster.format());
            if tile.blank || dedupe_recorded {
                self.saw_blank.store(true, Ordering::Relaxed);
            }
            if let Some(slot) = self.per_level_counts.get(tile.coord.level as usize) {
                slot[0].fetch_add(1, Ordering::Relaxed);
                if tile.blank || dedupe_recorded {
                    slot[1].fetch_add(1, Ordering::Relaxed);
                }
            }
            return Ok(());
        }
        self.write_tile(tile)?;
        self.lock_leaf(&self.unrecorded).push(tile.coord);
        Ok(())
    }

    fn seed_records(&self, completed: &[TileCoord]) -> Vec<crate::seed_log::SeedRecord> {
        if !self.seed_needed() {
            return Vec::new();
        }
        let mut coords: Vec<TileCoord> = completed.to_vec();
        coords.append(&mut self.lock_leaf(&self.unrecorded));
        let ext = self.format.extension();
        let rels: Vec<Option<String>> = coords
            .iter()
            .map(|c| self.plan.tile_path(*c, ext))
            .collect();
        let digests: Vec<Option<[u8; 32]>> = {
            let map = self.lock_leaf(&self.tile_digests);
            rels.iter()
                .map(|r| r.as_ref().and_then(|r| map.get(r).copied()))
                .collect()
        };
        let refs: Vec<Option<String>> = {
            let map = self.lock_leaf(&self.manifest_refs);
            rels.iter()
                .map(|r| r.as_ref().and_then(|r| map.get(r).cloned()))
                .collect()
        };
        let decisions = self.lock_leaf(&self.dedupe_decisions);
        coords
            .iter()
            .zip(rels)
            .zip(digests.into_iter().zip(refs))
            .filter(|((_, rel), _)| rel.is_some())
            .map(
                |((coord, _), (digest, manifest_ref))| crate::seed_log::SeedRecord {
                    coord: *coord,
                    digest,
                    manifest_ref,
                    dedupe: decisions.get(coord).map(|(key, holder)| {
                        crate::seed_log::SeedDedupe {
                            shared_key: key.clone(),
                            holder: *holder,
                        }
                    }),
                },
            )
            .collect()
    }

    fn load_seed_records(&self, records: Vec<crate::seed_log::SeedRecord>) {
        if !self.seed_needed() {
            return;
        }
        self.restore_seed_records(records);
    }
}

impl FsSink {
    fn seed_needed(&self) -> bool {
        self.dedupe_active()
            || self.checksums != crate::checksum::ChecksumMode::None
            || self.manifest_builder.is_some()
    }

    fn restore_seed_records(&self, records: Vec<crate::seed_log::SeedRecord>) {
        use crate::dedupe::DedupeIndex;
        use std::collections::BTreeMap as Map;

        let ext = self.format.extension();
        let mut by_coord: Map<(u32, u32, u32), crate::seed_log::SeedRecord> = Map::new();
        for r in records {
            let on_disk = self
                .plan
                .tile_path(r.coord, ext)
                .is_some_and(|rel| self.base_dir.join(rel).symlink_metadata().is_ok());
            if on_disk {
                by_coord.insert((r.coord.level, r.coord.col, r.coord.row), r);
            }
        }

        let mut groups: Map<String, Vec<crate::seed_log::SeedRecord>> = Map::new();
        let mut plain = Vec::new();
        for r in by_coord.into_values() {
            match &r.dedupe {
                Some(d) => groups.entry(d.shared_key.clone()).or_default().push(r),
                None => plain.push(r),
            }
        }

        let mut accepted = plain;
        for (key, members) in groups {
            let Some(index) = self.dedupe_index.as_ref() else {
                continue;
            };
            if DedupeIndex::digest_from_shared_key(&key).is_none() {
                continue;
            }
            let holders: Vec<&crate::seed_log::SeedRecord> = members
                .iter()
                .filter(|m| m.dedupe.as_ref().is_some_and(|d| d.holder))
                .collect();
            if holders.len() != 1 {
                continue;
            }
            let Some(holder_rel) = self.plan.tile_path(holders[0].coord, ext) else {
                continue;
            };
            let holder_abs = self.base_dir.join(&holder_rel);
            let shared_path = DedupeIndex::shared_path(&key, ext);
            let shared_rel = shared_path.to_string_lossy().replace('\\', "/");
            let shared_abs = self.base_dir.join(&shared_path);
            let promoted = self.shared_blob_valid(&shared_abs);
            let holder_len = std::fs::metadata(&holder_abs).map(|m| m.len()).unwrap_or(0);
            if promoted {
                if holder_len <= 1 {
                    continue;
                }
                self.mark_shared_validated(&key);
            } else {
                if members.len() != 1 {
                    continue;
                }
                let Ok(bytes) = std::fs::read(&holder_abs) else {
                    continue;
                };
                let (_, digest) = index.content_digest(&bytes);
                if Some(digest) != DedupeIndex::digest_from_shared_key(&key) {
                    continue;
                }
                self.lock_leaf(&self.pending_first).insert(
                    key.clone(),
                    PendingFirst {
                        tile_abs_path: holder_abs.clone(),
                        tile_rel_path: holder_rel.clone(),
                        shared_abs_path: shared_abs.clone(),
                        shared_rel_path: shared_rel.clone(),
                        bytes,
                    },
                );
            }
            for m in &members {
                let Some(rel) = self.plan.tile_path(m.coord, ext) else {
                    continue;
                };
                let holder = m.dedupe.as_ref().is_some_and(|d| d.holder);
                index.seed_entry(&rel, &key, shared_path.clone(), holder);
                self.note_dedupe_group(
                    m.coord,
                    &rel,
                    key.clone(),
                    shared_rel.clone(),
                    shared_abs.clone(),
                    holder,
                );
                self.lock_leaf(&self.dedupe_decisions)
                    .insert(m.coord, (key.clone(), holder));
            }
            accepted.extend(members);
        }

        for r in accepted {
            let Some(rel) = self.plan.tile_path(r.coord, ext) else {
                continue;
            };
            if let Some(d) = r.digest {
                self.lock_leaf(&self.tile_digests).insert(rel.clone(), d);
            }
            if let Some(m) = r.manifest_ref {
                self.lock_leaf(&self.manifest_refs).insert(rel, m);
            }
            self.lock_leaf(&self.seed_preloaded).insert(r.coord);
        }
    }

    fn note_dedupe_group(
        &self,
        coord: TileCoord,
        rel_string: &str,
        shared_key: String,
        shared_rel: String,
        shared_abs: PathBuf,
        is_write_new: bool,
    ) {
        let mut groups = self.lock_leaf(&self.dedupe_groups);
        let group = groups.entry(shared_key).or_insert_with(|| DedupeGroup {
            shared_rel,
            shared_abs,
            occurrence_count: 0,
            min_occurrence: (coord, rel_string.to_string()),
            holder_rel: None,
        });
        group.occurrence_count += 1;
        let incoming = (coord.level, coord.row, coord.col);
        let current = {
            let c = &group.min_occurrence.0;
            (c.level, c.row, c.col)
        };
        if incoming < current {
            group.min_occurrence = (coord, rel_string.to_string());
        }
        if is_write_new {
            group.holder_rel = Some(rel_string.to_string());
        }
    }

    fn track_unsynced(&self, abs_path: &Path) {
        if !self.durability_tracking.load(Ordering::Relaxed) {
            return;
        }
        self.lock_leaf(&self.unsynced_tiles)
            .push(abs_path.to_path_buf());
    }

    fn dedupe_algo(&self) -> crate::manifest::ChecksumAlgo {
        match self.dedupe_index.as_ref().map(|i| i.strategy()) {
            Some(crate::dedupe::DedupeStrategy::All { algo }) => algo,
            _ => crate::manifest::ChecksumAlgo::Blake3,
        }
    }

    fn shared_blob_valid(&self, shared_abs_path: &Path) -> bool {
        let Some(expected_hex) = shared_abs_path
            .file_stem()
            .and_then(|s| s.to_str())
            .and_then(|stem| stem.strip_prefix("blank_"))
        else {
            return false;
        };
        if expected_hex.len() != 64 {
            return false;
        }
        let Ok(bytes) = std::fs::read(shared_abs_path) else {
            return false;
        };
        let got = crate::hex::hex_lower(&hash_tile_raw(&bytes, self.dedupe_algo()));
        got.eq_ignore_ascii_case(expected_hex)
    }

    fn promote_shard(&self, bytes: &[u8]) -> &Mutex<()> {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        bytes.hash(&mut hasher);
        let idx = (hasher.finish() as usize) & (DEDUPE_PROMOTE_SHARDS - 1);
        &self.dedupe_promote[idx]
    }

    fn shared_blob_cached_valid(&self, shared_key: &str, shared_abs_path: &Path) -> bool {
        if self.lock_leaf(&self.validated_shared).contains(shared_key) {
            return true;
        }
        if self.shared_blob_valid(shared_abs_path) {
            self.mark_shared_validated(shared_key);
            true
        } else {
            false
        }
    }

    fn mark_shared_validated(&self, shared_key: &str) {
        self.lock_leaf(&self.validated_shared)
            .insert(shared_key.to_string());
    }

    #[cfg(test)]
    fn dedupe_group_retained_occurrences(&self) -> usize {
        self.lock_leaf(&self.dedupe_groups)
            .values()
            .map(|g| 1 + usize::from(g.holder_rel.is_some()))
            .sum()
    }

    fn record_tile_digest(&self, rel: &str, materialized: &[u8]) {
        if self.checksums == crate::checksum::ChecksumMode::None {
            return;
        }
        if let Some(algo) = self.checksum_algo {
            let digest = hash_tile_raw(materialized, algo);
            self.lock_leaf(&self.tile_digests)
                .insert(rel.to_string(), digest);
        }
    }

    fn dedupe_write(
        &self,
        coord: TileCoord,
        rel_string: &str,
        abs_path: &Path,
        bytes: &[u8],
    ) -> Result<(), SinkError> {
        use crate::dedupe::DedupeDecision;

        let idx = self
            .dedupe_index
            .as_ref()
            .expect("dedupe_write called without a dedupe index");

        let _promote = crate::poison::recover(self.promote_shard(bytes));

        let decision = idx.record(rel_string, bytes);

        {
            let is_write_new = matches!(decision, DedupeDecision::WriteNew { .. });
            let (shared_key, shared_rel, shared_abs) = match &decision {
                DedupeDecision::WriteNew {
                    shared_key,
                    shared_path,
                }
                | DedupeDecision::Reference {
                    shared_key,
                    shared_path,
                } => (
                    shared_key.clone(),
                    shared_path.to_string_lossy().replace('\\', "/"),
                    self.base_dir.join(shared_path),
                ),
            };
            self.lock_leaf(&self.dedupe_decisions)
                .insert(coord, (shared_key.clone(), is_write_new));
            self.note_dedupe_group(
                coord,
                rel_string,
                shared_key,
                shared_rel,
                shared_abs,
                is_write_new,
            );
        }

        match decision {
            DedupeDecision::WriteNew {
                shared_key,
                shared_path,
            } => {
                std::fs::write(abs_path, bytes)?;
                self.record_tile_digest(rel_string, bytes);
                self.track_unsynced(abs_path);

                let shared_rel_string = shared_path.to_string_lossy().replace('\\', "/");
                let shared_abs_path = self.base_dir.join(&shared_path);

                idx.forget_reference(rel_string);

                self.lock_leaf(&self.pending_first).insert(
                    shared_key,
                    PendingFirst {
                        tile_abs_path: abs_path.to_path_buf(),
                        tile_rel_path: rel_string.to_string(),
                        shared_abs_path,
                        shared_rel_path: shared_rel_string,
                        bytes: bytes.to_vec(),
                    },
                );
            }
            DedupeDecision::Reference {
                shared_key,
                shared_path,
            } => {
                let shared_abs_path = self.base_dir.join(&shared_path);
                let shared_rel_string = shared_path.to_string_lossy().replace('\\', "/");

                let pending = self.lock_leaf(&self.pending_first).remove(&shared_key);
                if let Some(p) = pending {
                    if let Some(parent) = shared_abs_path.parent() {
                        std::fs::create_dir_all(parent)?;
                    }
                    if !self.shared_blob_valid(&shared_abs_path) {
                        if std::fs::rename(&p.tile_abs_path, &shared_abs_path).is_err() {
                            atomic_write(&shared_abs_path, &p.bytes)?;
                        }
                    } else if p.tile_abs_path.exists() {
                        let _ = std::fs::remove_file(&p.tile_abs_path);
                    }

                    if p.tile_abs_path.exists() || p.tile_abs_path.is_symlink() {
                        let _ = std::fs::remove_file(&p.tile_abs_path);
                    }
                    match std::fs::hard_link(&shared_abs_path, &p.tile_abs_path) {
                        Ok(()) => {
                            self.record_tile_digest(&p.tile_rel_path, &p.bytes);
                        }
                        Err(_) => {
                            std::fs::write(&p.tile_abs_path, [0u8])?;
                            self.record_tile_digest(&p.tile_rel_path, &[0u8]);
                            self.lock_leaf(&self.manifest_refs)
                                .insert(p.tile_rel_path, shared_rel_string.clone());
                        }
                    }

                    self.mark_shared_validated(&shared_key);
                }

                if !self.shared_blob_cached_valid(&shared_key, &shared_abs_path) {
                    if let Some(parent) = shared_abs_path.parent() {
                        std::fs::create_dir_all(parent)?;
                    }
                    atomic_write(&shared_abs_path, bytes)?;
                    self.mark_shared_validated(&shared_key);
                }

                if let Some(parent) = abs_path.parent() {
                    std::fs::create_dir_all(parent)?;
                }
                if abs_path.exists() || abs_path.is_symlink() {
                    let _ = std::fs::remove_file(abs_path);
                }
                std::fs::write(abs_path, [0u8])?;
                self.record_tile_digest(rel_string, &[0u8]);
                self.track_unsynced(abs_path);
                self.track_unsynced(&shared_abs_path);
                self.lock_leaf(&self.manifest_refs)
                    .insert(rel_string.to_string(), shared_rel_string);
            }
        }
        Ok(())
    }

    fn canonicalize_dedupe_layout(&self) -> Result<(), SinkError> {
        let groups: Vec<DedupeGroup> = {
            let mut g = self.lock_leaf(&self.dedupe_groups);
            std::mem::take(&mut *g).into_values().collect()
        };

        let need_digests =
            self.checksums != crate::checksum::ChecksumMode::None && self.checksum_algo.is_some();

        let refs = self.lock_leaf(&self.manifest_refs).clone();

        for group in groups {
            if group.occurrence_count < 2 {
                continue;
            }
            if !self.shared_blob_valid(&group.shared_abs) {
                continue;
            }

            let target_rel = group.min_occurrence.1;

            let current_rel = match group.holder_rel {
                Some(h) if !refs.contains_key(&h) => h,
                _ => continue,
            };
            if current_rel == target_rel {
                continue;
            }

            let target_abs = self.base_dir.join(&target_rel);
            let current_abs = self.base_dir.join(&current_rel);

            if target_abs.exists() || target_abs.is_symlink() {
                let _ = std::fs::remove_file(&target_abs);
            }
            if std::fs::hard_link(&group.shared_abs, &target_abs).is_err() {
                continue;
            }

            self.lock_leaf(&self.manifest_refs).remove(&target_rel);
            self.track_unsynced(&target_abs);

            if current_abs.exists() || current_abs.is_symlink() {
                let _ = std::fs::remove_file(&current_abs);
            }
            std::fs::write(&current_abs, [0u8])?;
            self.lock_leaf(&self.manifest_refs)
                .insert(current_rel.clone(), group.shared_rel.clone());
            self.track_unsynced(&current_abs);

            if need_digests {
                let shared_bytes = std::fs::read(&group.shared_abs)?;
                self.record_tile_digest(&target_rel, &shared_bytes);
                self.record_tile_digest(&current_rel, &[0u8]);
            }
        }
        Ok(())
    }

    fn verify_digests_on_disk(&self) -> Result<(), SinkError> {
        let snapshot = self.lock_leaf(&self.tile_digests).clone();
        let Some(algo) = self.checksum_algo else {
            return Ok(());
        };
        for (rel, expected_bytes) in &snapshot {
            let abs = self.base_dir.join(rel);
            let bytes = match std::fs::read(&abs) {
                Ok(b) => b,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    if self.lock_leaf(&self.manifest_refs).contains_key(rel) {
                        continue;
                    }
                    return Err(SinkError::MissingTile {
                        tile_rel_path: rel.clone(),
                    });
                }
                Err(e) => return Err(SinkError::Io(e)),
            };
            let got_bytes = hash_tile_raw(&bytes, algo);
            if got_bytes != *expected_bytes {
                return Err(SinkError::ChecksumMismatch {
                    tile_rel_path: rel.clone(),
                    expected: crate::hex::hex_lower(expected_bytes),
                    got: crate::hex::hex_lower(&got_bytes),
                });
            }
        }
        Ok(())
    }

    fn write_manifest_json(&self) -> Result<(), SinkError> {
        use crate::manifest::{
            Checksums, GenerationSettings, LevelMetadata, ManifestV1, SourceMetadata, SparsePolicy,
        };

        let builder = self.manifest_builder.clone();

        let eng_cfg = self.lock_leaf(&self.engine_config).clone();

        let generation = GenerationSettings {
            tile_size: self.plan.tile_size,
            overlap: self.plan.overlap,
            layout: self.plan.layout,
            format: self.format,
            concurrency: eng_cfg.as_ref().map(|c| c.concurrency).unwrap_or(0),
            background_rgb: eng_cfg
                .as_ref()
                .map(|c| c.background_rgb)
                .unwrap_or([255, 255, 255]),
            blank_strategy: eng_cfg
                .as_ref()
                .map(|c| c.blank_tile_strategy)
                .unwrap_or(crate::engine::BlankTileStrategy::Emit),
            centre: self.plan.centre,
            skip_blanks: eng_cfg.as_ref().is_some_and(|c| c.skip_blanks),
        };

        let pixel_format = self
            .pixel_format
            .get()
            .copied()
            .unwrap_or(crate::pixel::PixelFormat::Rgb8);
        let bytes_hash = match builder.as_ref() {
            Some(b) if b.wants_source_hash() => b
                .source_hash()
                .map(str::to_owned)
                .or_else(|| eng_cfg.as_ref().and_then(|c| c.source_content_hash.clone())),
            _ => None,
        };
        let source = SourceMetadata {
            width: self.plan.image_width,
            height: self.plan.image_height,
            pixel_format,
            bytes_hash,
        };

        let levels: Vec<LevelMetadata> = self
            .plan
            .levels
            .iter()
            .map(|lp| {
                let (produced_raw, skipped_raw) = self
                    .per_level_counts
                    .get(lp.level as usize)
                    .map(|slot| {
                        (
                            slot[0].load(Ordering::Relaxed),
                            slot[1].load(Ordering::Relaxed),
                        )
                    })
                    .unwrap_or((0, 0));
                let level_total = (lp.cols as u64) * (lp.rows as u64);
                let skipped = skipped_raw.min(produced_raw);
                let produced = produced_raw.saturating_sub(skipped);
                let accounted = produced + skipped;
                let skipped = if accounted < level_total {
                    skipped + (level_total - accounted)
                } else {
                    skipped
                };
                LevelMetadata {
                    level_index: lp.level,
                    width: lp.width,
                    height: lp.height,
                    tiles_produced: produced,
                    tiles_skipped: skipped,
                }
            })
            .collect();

        let sparse_dedupe = builder
            .as_ref()
            .and_then(|b| b.dedupe_override())
            .unwrap_or_else(|| self.saw_blank.load(Ordering::Relaxed));
        let tolerance = builder
            .as_ref()
            .and_then(|b| b.tolerance_override())
            .unwrap_or(0);
        let sparse_policy = SparsePolicy {
            tolerance,
            dedupe: sparse_dedupe,
        };

        let emit_checksums =
            self.checksum_algo.is_some() && self.checksums != crate::checksum::ChecksumMode::None;
        let checksums = if emit_checksums {
            let raw = self.lock_leaf(&self.tile_digests);
            let per_tile: BTreeMap<String, String> = raw
                .iter()
                .map(|(k, v)| (k.clone(), crate::hex::hex_lower(v)))
                .collect();
            self.checksum_algo.map(|algo| Checksums { algo, per_tile })
        } else {
            None
        };

        let blank_references: std::collections::BTreeMap<String, String> = self
            .lock_leaf(&self.manifest_refs)
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();

        let manifest_v1 = ManifestV1 {
            generation,
            source,
            levels,
            sparse_policy,
            checksums,
            created_at: now_rfc3339(),
            blank_references,
        };

        let json = serde_json::to_vec(&manifest_v1.into_manifest())
            .expect("Manifest serialization must not fail");

        let mut paths = crate::manifest::Manifest::locations(&self.base_dir);
        let inside_path = paths.remove(0);
        for sibling_path in paths {
            if let Some(parent) = sibling_path.parent() {
                std::fs::create_dir_all(parent)?;
            }
            atomic_write(&sibling_path, &json)?;
        }
        atomic_write(&inside_path, &json)?;

        Ok(())
    }
}

pub(crate) fn now_rfc3339() -> String {
    use std::time::{SystemTime, UNIX_EPOCH};
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let (year, month, day, hour, minute, second) = secs_to_ymd_hms(secs as i64);
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}Z")
}

fn secs_to_ymd_hms(secs: i64) -> (i32, u32, u32, u32, u32, u32) {
    let mut z = secs.div_euclid(86_400);
    let time_of_day = secs.rem_euclid(86_400);
    let second = (time_of_day % 60) as u32;
    let minute = ((time_of_day / 60) % 60) as u32;
    let hour = (time_of_day / 3600) as u32;

    z += 719_468;
    let era = if z >= 0 {
        z / 146_097
    } else {
        (z - 146_096) / 146_097
    };
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let month = (if mp < 10 { mp + 3 } else { mp - 9 }) as u32;
    let year = (y + if month <= 2 { 1 } else { 0 }) as i32;
    (year, month, day, hour, minute, second)
}

fn atomic_write(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    crate::resume::atomic_write(path, bytes)
}

fn hash_tile_raw(bytes: &[u8], algo: crate::manifest::ChecksumAlgo) -> [u8; 32] {
    use crate::manifest::ChecksumAlgo;
    match algo {
        ChecksumAlgo::Blake3 => *blake3::hash(bytes).as_bytes(),
        ChecksumAlgo::Sha256 => {
            use sha2::Digest;
            let mut hasher = sha2::Sha256::new();
            hasher.update(bytes);
            let out = hasher.finalize();
            let mut buf = [0u8; 32];
            buf.copy_from_slice(&out);
            buf
        }
    }
}

/// Same refusal as `encode.rs`, whose doc carries the measured oracle (issue #952).
pub(crate) fn color_type_for_format(
    fmt: crate::pixel::PixelFormat,
) -> Result<image::ColorType, SinkError> {
    use crate::pixel::ColorTypeRefusal;
    crate::pixel::image_color_type(fmt).map_err(|refusal| {
        SinkError::EncodeMsg(match refusal {
            ColorTypeRefusal::Multiband(bands) => {
                format!("multiband raster ({bands} bands) cannot be encoded as an image tile")
            }
            ColorTypeRefusal::Float => format!(
                "float raster ({fmt:?}) cannot be encoded as an image tile; \
                 cast to an unsigned 8/16-bit format first"
            ),
            ColorTypeRefusal::Uint32 => format!(
                "32-bit unsigned raster ({fmt:?}) cannot be encoded as an image tile; \
                 cast to an unsigned 8/16-bit format first"
            ),
            ColorTypeRefusal::Signed => format!(
                "signed raster ({fmt:?}) cannot be encoded as an image tile; \
                 the image colour types are all unsigned, so cast first"
            ),
        })
    })
}

pub fn encode_png(raster: &Raster) -> Result<Vec<u8>, SinkError> {
    let mut buf = Vec::new();
    let encoder = image::codecs::png::PngEncoder::new(std::io::Cursor::new(&mut buf));
    let ct = color_type_for_format(raster.format())?;
    image::ImageEncoder::write_image(
        encoder,
        raster.data(),
        raster.width(),
        raster.height(),
        ct.into(),
    )
    .map_err(|e| SinkError::Encode {
        format: "png".to_string(),
        source: e,
    })?;
    Ok(buf)
}

pub(crate) fn encode_webp(raster: &Raster) -> Result<Vec<u8>, SinkError> {
    raster
        .encode_webp(crate::webp::SaveOptions::default())
        .map_err(|source| SinkError::EncodeCodec {
            format: "webp",
            source,
        })
}

pub(crate) fn flatten_alpha(
    raster: &Raster,
    background: [u8; 3],
) -> Result<Option<Raster>, crate::conversion::ConversionError> {
    if raster.format() != crate::pixel::PixelFormat::Rgba8 {
        return Ok(None);
    }
    let bg = background.map(f64::from);
    raster.try_flatten(Some(&bg)).map(Some)
}

pub(crate) fn background_from(config: &Mutex<Option<crate::engine::EngineConfig>>) -> [u8; 3] {
    crate::poison::recover(config)
        .as_ref()
        .map_or(DEFAULT_BACKGROUND_RGB, |c| c.background_rgb)
}

pub(crate) fn encode_jpeg(
    raster: &Raster,
    quality: u8,
    background: [u8; 3],
) -> Result<Vec<u8>, SinkError> {
    let flattened = flatten_alpha(raster, background).map_err(|e| {
        SinkError::EncodeMsg(format!("flattening a tile's alpha for JPEG failed: {e}"))
    })?;
    let raster = flattened.as_ref().unwrap_or(raster);
    let ct = color_type_for_format(raster.format())?;
    crate::encode_jpeg::encode(
        raster.data(),
        raster.width(),
        raster.height(),
        ct,
        quality,
        crate::codec::JpegSubsample::Auto,
    )
    .map_err(|source| SinkError::EncodeCodec {
        format: "jpeg",
        source,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pixel::PixelFormat;
    use crate::planner::{Layout, PyramidPlanner};

    fn fns_at(block: &str, indent: &str) -> Vec<(String, String)> {
        let head = format!("{indent}fn ");
        let mut out: Vec<(String, String)> = Vec::new();
        for line in block.lines() {
            if let Some(rest) = line.strip_prefix(&head) {
                let name = rest
                    .chars()
                    .take_while(|c| c.is_alphanumeric() || *c == '_')
                    .collect();
                out.push((name, String::new()));
            } else if let Some((_, body)) = out.last_mut() {
                body.push_str(line);
                body.push('\n');
            }
        }
        out
    }

    #[test]
    fn no_forwarding_hook_is_left_out_of_the_macro_or_the_list() {
        const SRC: &str = include_str!("sink.rs");

        let code: String = SRC
            .lines()
            .filter(|line| !line.trim_start().starts_with("//"))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(
            code.len() > 40_000,
            "the positive control: every assertion below is vacuous if the \
             include picked up a truncated file ({} bytes of code)",
            code.len()
        );

        let block = |from: &str| -> String {
            let start = code.find(from).unwrap_or_else(|| panic!("{from} is gone"));
            let end = code[start..]
                .find("\n}\n")
                .unwrap_or_else(|| panic!("{from} has no closing brace"));
            code[start..start + end].to_string()
        };

        let forwarding: Vec<String> = fns_at(&block("pub trait TileSink"), "    ")
            .into_iter()
            .filter(|(_, body)| body.contains("inner_sink()"))
            .map(|(name, _)| name)
            .collect();
        assert!(
            forwarding.len() >= 14,
            "the positive control: the trait had fourteen forwarding hooks when this \
             was written and a parser that finds fewer has stopped parsing, not found \
             a shrinking trait; got {forwarding:?}"
        );

        let forwarded: Vec<String> =
            fns_at(&block("macro_rules! forward_tile_sink"), "            ")
                .into_iter()
                .map(|(name, _)| name)
                .collect();
        for hook in &forwarding {
            assert!(
                forwarded.contains(hook),
                "`{hook}` forwards through `inner_sink` but `forward_tile_sink!` does not \
                 repeat it, so every wrapped sink silently answers the terminal default"
            );
        }

        let opens = "Every engine-bookkeeping method below";
        let closes = "default that forwards through this hook";
        let from = SRC.find(opens).expect("the forwarded-method list is gone");
        let to = SRC[from..].find(closes).expect("the list has no end") + from;
        let listed: Vec<String> = SRC[from..to]
            .split('`')
            .skip(1)
            .step_by(2)
            .map(str::to_string)
            .collect();
        assert_eq!(
            listed, forwarding,
            "the list says it is the whole set in declaration order, so it has to be \
             both: same names, same order"
        );
    }

    fn make_tile(level: u32, col: u32, row: u32) -> Tile {
        Tile {
            coord: TileCoord::new(level, col, row),
            raster: Raster::zeroed(8, 8, PixelFormat::Rgb8).unwrap(),
            blank: false,
        }
    }

    #[test]
    fn poisoned_memory_sink_recovers_without_cascade() {
        let sink = MemorySink::new();
        sink.write_tile(&make_tile(0, 0, 0)).unwrap();

        let poisoned = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = sink.tiles.lock().unwrap();
            panic!("worker panic while holding the MemorySink buffer lock");
        }));
        assert!(poisoned.is_err());
        assert!(sink.tiles.is_poisoned());

        assert_eq!(sink.tile_count(), 1);
        assert_eq!(sink.tiles().len(), 1);
        sink.write_tile(&make_tile(0, 1, 0)).unwrap();
        assert_eq!(sink.tile_count(), 2);
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn poisoned_fs_sink_leaf_recovers_without_cascade() {
        let planner = PyramidPlanner::new(8, 8, 256, 0, Layout::DeepZoom).unwrap();
        let plan = planner.plan();
        let dir = tempfile::tempdir().unwrap();
        let sink = FsSink::new(dir.path().join("out_files"), plan).with_resume(true);

        sink.write_tile(&make_tile(0, 0, 0)).unwrap();

        let poisoned = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = sink.unsynced_tiles.lock().unwrap();
            panic!("worker panic while holding an FsSink leaf lock");
        }));
        assert!(poisoned.is_err());
        assert!(sink.unsynced_tiles.is_poisoned());

        sink.write_tile(&make_tile(0, 0, 0)).unwrap();
        let recorded = crate::poison::recover(&sink.unsynced_tiles).len();
        assert_eq!(
            recorded, 2,
            "recovered leaf must retain the pre-poison bookkeeping and accept new writes"
        );
    }

    fn run_plan_through_fs_sink(plan: PyramidPlan, base: PathBuf) {
        let sink = FsSink::new(base, plan.clone());
        for coord in plan.tile_coords() {
            sink.write_tile(&make_tile(coord.level, coord.col, coord.row))
                .unwrap();
        }
        sink.finish().unwrap();
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn zoomify_run_writes_tilegroup_and_image_properties() {
        let plan = PyramidPlanner::new(300, 200, 128, 0, Layout::Zoomify)
            .unwrap()
            .plan();
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().join("zoomify_out");
        run_plan_through_fs_sink(plan, base.clone());

        assert!(
            base.join("TileGroup0").is_dir(),
            "Zoomify must produce a TileGroup0 directory"
        );
        let props = base.join("ImageProperties.xml");
        assert!(props.exists(), "ImageProperties.xml sidecar must exist");
        let xml = std::fs::read_to_string(&props).unwrap();
        assert!(xml.contains("WIDTH=\"300\""), "got: {xml}");
        assert!(xml.contains("HEIGHT=\"200\""), "got: {xml}");
        assert!(!dir.path().join("zoomify_out.dzi").exists());
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn iiif_run_writes_info_json() {
        let plan = PyramidPlanner::new(512, 512, 256, 0, Layout::Iiif)
            .unwrap()
            .plan();
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().join("iiif_out");
        run_plan_through_fs_sink(plan, base.clone());

        let info = base.join("info.json");
        assert!(info.exists(), "info.json sidecar must exist");
        let json = std::fs::read_to_string(&info).unwrap();
        assert!(json.contains("\"width\": 512"), "got: {json}");
        assert!(json.contains("\"height\": 512"), "got: {json}");
        assert!(
            base.join("0,0,256,256").is_dir(),
            "IIIF region directory must exist"
        );
        assert!(!dir.path().join("iiif_out.dzi").exists());
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn deepzoom_run_still_writes_sibling_dzi_only() {
        let plan = PyramidPlanner::new(300, 200, 128, 0, Layout::DeepZoom)
            .unwrap()
            .plan();
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().join("deepzoom_out");
        run_plan_through_fs_sink(plan, base.clone());

        let dzi = dir.path().join("deepzoom_out.dzi");
        assert!(dzi.exists(), "DeepZoom must keep its sibling .dzi manifest");
        let manifest = std::fs::read_to_string(&dzi).unwrap();
        assert!(manifest.contains("Width=\"300\""), "got: {manifest}");
        assert!(manifest.contains("Height=\"200\""), "got: {manifest}");
        assert!(!base.join("ImageProperties.xml").exists());
        assert!(!base.join("info.json").exists());
    }

    struct BookkeepingLeaf {
        root: PathBuf,
        skips: std::sync::atomic::AtomicU64,
        levels_seen: std::sync::atomic::AtomicU64,
        config_seen: std::sync::atomic::AtomicBool,
    }

    impl BookkeepingLeaf {
        fn new(root: PathBuf) -> Self {
            Self {
                root,
                skips: std::sync::atomic::AtomicU64::new(0),
                levels_seen: std::sync::atomic::AtomicU64::new(0),
                config_seen: std::sync::atomic::AtomicBool::new(false),
            }
        }
    }

    impl TileSink for BookkeepingLeaf {
        fn write_tile(&self, _tile: &Tile) -> Result<(), SinkError> {
            Ok(())
        }
        fn record_engine_config(&self, _config: &crate::engine::EngineConfig) {
            self.config_seen
                .store(true, std::sync::atomic::Ordering::Relaxed);
        }
        fn sink_retry_count(&self) -> u64 {
            7
        }
        fn sink_skipped_due_to_failure(&self) -> u64 {
            3
        }
        fn note_sink_skipped(&self) {
            self.skips
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        fn checkpoint_root(&self) -> Option<&Path> {
            Some(&self.root)
        }
        fn init_level_count(&self, levels: usize) {
            self.levels_seen
                .store(levels as u64, std::sync::atomic::Ordering::Relaxed);
        }
        fn content_format(&self) -> Option<TileFormat> {
            Some(TileFormat::Jpeg { quality: 80 })
        }
        fn applies_retry_policy(&self) -> bool {
            true
        }
    }

    struct PassThrough<S: TileSink> {
        inner: S,
    }

    impl<S: TileSink> TileSink for PassThrough<S> {
        fn write_tile(&self, tile: &Tile) -> Result<(), SinkError> {
            self.inner.write_tile(tile)
        }
        fn inner_sink(&self) -> Option<&dyn TileSink> {
            Some(&self.inner)
        }
    }

    #[test]
    fn decorator_forwards_all_bookkeeping_through_inner_sink() {
        use std::sync::atomic::Ordering;

        let root = PathBuf::from("/tmp/libviprs-137-checkpoint");
        let leaf = BookkeepingLeaf::new(root.clone());
        let wrapper = PassThrough { inner: leaf };

        assert_eq!(wrapper.sink_retry_count(), 7, "retry count must forward");
        assert_eq!(
            wrapper.sink_skipped_due_to_failure(),
            3,
            "skip count must forward"
        );
        assert_eq!(
            wrapper.checkpoint_root(),
            Some(root.as_path()),
            "checkpoint root must forward — else resume silently breaks"
        );
        assert_eq!(
            wrapper.content_format(),
            Some(TileFormat::Jpeg { quality: 80 }),
            "content format must forward — else resume plan-hash mixes formats"
        );
        assert!(
            wrapper.applies_retry_policy(),
            "applies_retry_policy must forward — else the builder double-wraps"
        );

        wrapper.record_engine_config(&crate::engine::EngineConfig::default());
        assert!(
            wrapper.inner.config_seen.load(Ordering::Relaxed),
            "record_engine_config must forward — else the manifest loses settings"
        );
        wrapper.init_level_count(5);
        assert_eq!(
            wrapper.inner.levels_seen.load(Ordering::Relaxed),
            5,
            "init_level_count must forward — else per-level counters mis-size"
        );
        wrapper.note_sink_skipped();
        wrapper.note_sink_skipped();
        assert_eq!(
            wrapper.inner.skips.load(Ordering::Relaxed),
            2,
            "note_sink_skipped must forward — else skip totals under-count"
        );
    }

    #[test]
    fn terminal_sink_keeps_noop_bookkeeping_defaults() {
        let sink = MemorySink::new();
        assert!(sink.inner_sink().is_none());
        assert_eq!(sink.sink_retry_count(), 0);
        assert_eq!(sink.sink_skipped_due_to_failure(), 0);
        assert!(sink.checkpoint_root().is_none());
        assert!(sink.content_format().is_none());
        assert!(!sink.applies_retry_policy());
    }

    #[test]
    fn memory_sink_collects_tiles() {
        let sink = MemorySink::new();
        sink.write_tile(&make_tile(0, 0, 0)).unwrap();
        sink.write_tile(&make_tile(1, 0, 0)).unwrap();
        sink.write_tile(&make_tile(1, 1, 0)).unwrap();
        assert_eq!(sink.tile_count(), 3);
    }

    #[test]
    fn memory_sink_preserves_coords() {
        let sink = MemorySink::new();
        sink.write_tile(&make_tile(3, 2, 5)).unwrap();
        let tiles = sink.tiles();
        assert_eq!(tiles[0].coord, TileCoord::new(3, 2, 5));
    }

    #[test]
    fn memory_sink_is_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<MemorySink>();
    }

    #[test]
    fn fs_sink_is_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<FsSink>();
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn fs_sink_writes_tile_to_disk() {
        let planner = PyramidPlanner::new(8, 8, 256, 0, Layout::DeepZoom).unwrap();
        let plan = planner.plan();
        let top = plan.levels.last().unwrap();

        let rel = plan
            .tile_path(TileCoord::new(top.level, 0, 0), "raw")
            .unwrap();
        assert!(rel.ends_with("0_0.raw"), "unexpected path: {rel}");
        let raster = Raster::zeroed(8, 8, PixelFormat::Rgb8).unwrap();
        assert_eq!(raster.data().len(), 8 * 8 * 3);

        #[cfg(not(miri))]
        {
            let dir = tempfile::tempdir().unwrap();
            let sink = FsSink::new(dir.path().join("output_files"), plan.clone())
                .with_format(TileFormat::Raw);
            let tile = Tile {
                coord: TileCoord::new(top.level, 0, 0),
                raster,
                blank: false,
            };
            sink.write_tile(&tile).unwrap();

            let expected_path = dir.path().join("output_files").join(&rel);
            assert!(
                expected_path.exists(),
                "Tile file not found at {expected_path:?}"
            );
            let contents = std::fs::read(&expected_path).unwrap();
            assert_eq!(contents.len(), 8 * 8 * 3);
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn fs_sink_creates_directory_structure() {
        let planner = PyramidPlanner::new(512, 512, 256, 0, Layout::DeepZoom).unwrap();
        let plan = planner.plan();
        let top = plan.levels.last().unwrap();

        for col in 0..top.cols {
            for row in 0..top.rows {
                let path = plan.tile_path(TileCoord::new(top.level, col, row), "raw");
                assert!(path.is_some(), "tile_path returned None for ({col}, {row})");
            }
        }

        #[cfg(not(miri))]
        {
            let dir = tempfile::tempdir().unwrap();
            let sink =
                FsSink::new(dir.path().join("tiles"), plan.clone()).with_format(TileFormat::Raw);

            for col in 0..top.cols {
                for row in 0..top.rows {
                    let rect = plan.tile_rect(TileCoord::new(top.level, col, row)).unwrap();
                    let tile = Tile {
                        coord: TileCoord::new(top.level, col, row),
                        raster: Raster::zeroed(rect.width, rect.height, PixelFormat::Rgb8).unwrap(),
                        blank: false,
                    };
                    sink.write_tile(&tile).unwrap();
                }
            }

            assert!(dir.path().join(format!("tiles/{}", top.level)).is_dir());
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn fs_sink_writes_dzi_manifest() {
        let planner = PyramidPlanner::new(1024, 768, 256, 1, Layout::DeepZoom).unwrap();
        let plan = planner.plan();

        let manifest = plan
            .dzi_manifest("png")
            .expect("DeepZoom should produce a DZI manifest");
        assert!(manifest.contains("Format=\"png\""));
        assert!(manifest.contains("TileSize=\"256\""));
        assert!(manifest.contains("Overlap=\"1\""));
        assert!(manifest.contains("Width=\"1024\""));
        assert!(manifest.contains("Height=\"768\""));

        #[cfg(not(miri))]
        {
            let dir = tempfile::tempdir().unwrap();
            let sink = FsSink::new(dir.path().join("output_files"), plan);
            sink.finish().unwrap();

            let dzi_path = dir.path().join("output_files.dzi");
            assert!(dzi_path.exists(), "DZI manifest not found");

            let on_disk = std::fs::read_to_string(&dzi_path).unwrap();
            assert_eq!(on_disk, manifest);
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn fs_sink_manifest_records_centring_and_skip_blanks() {
        use crate::manifest::ManifestBuilder;

        let mut data = vec![0u8; 500 * 300 * 3];
        for i in 0..500 * 300 {
            data[i * 3] = (i % 251) as u8;
            data[i * 3 + 1] = (i / 500 % 241) as u8;
            data[i * 3 + 2] = 7;
        }
        let src = crate::raster::Raster::new(500, 300, PixelFormat::Rgb8, data).unwrap();

        let run = |centre: bool, skip: bool| {
            let dir = tempfile::tempdir().unwrap();
            let out = dir.path().join("tiles");
            let plan = PyramidPlanner::new(500, 300, 256, 0, Layout::DeepZoom)
                .unwrap()
                .with_centre(centre)
                .plan();
            let sink = FsSink::new(&out, plan.clone())
                .with_format(TileFormat::Raw)
                .with_manifest(ManifestBuilder::new());
            crate::EngineBuilder::new(&src, plan, sink)
                .with_skip_blanks(skip)
                .run()
                .unwrap();
            let bytes = std::fs::read(out.join("manifest.json")).unwrap();
            let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
            let flag = |key: &str| v["generation"][key].as_bool().unwrap_or(false);
            (flag("centre"), flag("skip_blanks"))
        };

        assert_eq!(
            run(true, true),
            (true, true),
            "a centred skip_blanks run must say so in its manifest"
        );
        assert_eq!(
            run(false, false),
            (false, false),
            "the control: an uncentred run that emits every tile records neither"
        );
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn fs_sink_manifest_records_the_source_digest_when_asked() {
        use crate::manifest::ManifestBuilder;

        let src =
            crate::raster::Raster::new(8, 8, PixelFormat::Rgb8, vec![9u8; 8 * 8 * 3]).unwrap();
        let plan = PyramidPlanner::new(8, 8, 4, 0, Layout::DeepZoom)
            .unwrap()
            .plan();
        let config = crate::engine::EngineConfig::default().with_source_content_hash("abc123");

        let bytes_hash = |builder: ManifestBuilder| {
            let dir = tempfile::tempdir().unwrap();
            let out = dir.path().join("tiles");
            let sink = FsSink::new(&out, plan.clone())
                .with_format(TileFormat::Raw)
                .with_manifest(builder);
            crate::engine::generate_pyramid_observed(
                &src,
                &plan,
                &sink,
                &config,
                &crate::observe::NoopObserver,
            )
            .unwrap();
            let mut seen = Vec::new();
            let sibling = dir.path().join("tiles.manifest.json");
            for path in [out.join("manifest.json"), sibling] {
                let bytes = std::fs::read(&path).unwrap();
                let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
                seen.push(v["source"]["bytes_hash"].as_str().map(str::to_owned));
            }
            assert_eq!(seen[0], seen[1], "both manifest copies must agree");
            seen.remove(0)
        };

        assert_eq!(
            bytes_hash(ManifestBuilder::new().include_source_hash(true)).as_deref(),
            Some("abc123"),
            "include_source_hash(true) must record the run's source digest"
        );
        assert_eq!(
            bytes_hash(ManifestBuilder::new()),
            None,
            "the control: without the flag the manifest records no digest"
        );
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn fs_sink_manifest_prefers_the_builders_own_source_digest() {
        use crate::manifest::{Manifest, ManifestBuilder};

        let src =
            crate::raster::Raster::new(8, 8, PixelFormat::Rgb8, vec![9u8; 8 * 8 * 3]).unwrap();
        let plan = PyramidPlanner::new(8, 8, 4, 0, Layout::DeepZoom)
            .unwrap()
            .plan();
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("tiles");
        let sink = FsSink::new(&out, plan.clone())
            .with_format(TileFormat::Raw)
            .with_manifest(ManifestBuilder::new().with_source_hash("from-the-builder"));
        crate::engine::generate_pyramid_observed(
            &src,
            &plan,
            &sink,
            &crate::engine::EngineConfig::default().with_source_content_hash("from-the-run"),
            &crate::observe::NoopObserver,
        )
        .unwrap();
        let m = Manifest::read_from(&out.join("manifest.json"))
            .unwrap()
            .into_v1();
        assert_eq!(m.source.bytes_hash.as_deref(), Some("from-the-builder"));
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn manifest_locations_are_where_the_sink_writes() {
        use crate::manifest::{Manifest, ManifestBuilder};

        let src =
            crate::raster::Raster::new(8, 8, PixelFormat::Rgb8, vec![9u8; 8 * 8 * 3]).unwrap();
        let plan = PyramidPlanner::new(8, 8, 4, 0, Layout::DeepZoom)
            .unwrap()
            .plan();
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("tiles");
        let sink = FsSink::new(&out, plan.clone())
            .with_format(TileFormat::Raw)
            .with_manifest(ManifestBuilder::new());
        crate::EngineBuilder::new(&src, plan, sink).run().unwrap();

        let inside = out.join("manifest.json");
        let sibling = dir.path().join("tiles.manifest.json");
        assert!(
            inside.is_file() && sibling.is_file(),
            "the control: both copies exist"
        );
        assert_eq!(
            Manifest::locations(&out),
            vec![inside.clone(), sibling.clone()]
        );

        assert_eq!(Manifest::locate(&out), Some(inside.clone()));
        std::fs::remove_file(&inside).unwrap();
        assert_eq!(Manifest::locate(&out), Some(sibling.clone()));
        std::fs::remove_file(&sibling).unwrap();
        assert_eq!(Manifest::locate(&out), None);
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn fs_sink_no_dzi_for_xyz() {
        let planner = PyramidPlanner::new(256, 256, 256, 0, Layout::Xyz).unwrap();
        let plan = planner.plan();

        assert!(
            plan.dzi_manifest("raw").is_none(),
            "DZI should not exist for XYZ layout"
        );

        #[cfg(not(miri))]
        {
            let dir = tempfile::tempdir().unwrap();
            let sink = FsSink::new(dir.path().join("tiles"), plan).with_format(TileFormat::Raw);
            sink.finish().unwrap();

            let dzi_path = dir.path().join("tiles.dzi");
            assert!(
                !dzi_path.exists(),
                "DZI should not be written for XYZ layout"
            );
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn fs_sink_xyz_path_structure() {
        let planner = PyramidPlanner::new(512, 512, 256, 0, Layout::Xyz).unwrap();
        let plan = planner.plan();
        let top = plan.levels.last().unwrap();

        let rel = plan
            .tile_path(TileCoord::new(top.level, 1, 0), "raw")
            .unwrap();
        let expected_suffix = format!("{}/1/0.raw", top.level);
        assert!(
            rel.ends_with(&expected_suffix),
            "expected XYZ path ending with {expected_suffix}, got {rel}"
        );

        #[cfg(not(miri))]
        {
            let dir = tempfile::tempdir().unwrap();
            let sink =
                FsSink::new(dir.path().join("tiles"), plan.clone()).with_format(TileFormat::Raw);

            let rect = plan.tile_rect(TileCoord::new(top.level, 1, 0)).unwrap();
            let tile = Tile {
                coord: TileCoord::new(top.level, 1, 0),
                raster: Raster::zeroed(rect.width, rect.height, PixelFormat::Rgb8).unwrap(),
                blank: false,
            };
            sink.write_tile(&tile).unwrap();

            let expected = dir.path().join("tiles").join(&rel);
            assert!(expected.exists(), "XYZ tile not found at {expected:?}");
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn fs_sink_encodes_png() {
        let raster = Raster::zeroed(8, 8, PixelFormat::Rgb8).unwrap();

        let bytes = encode_png(&raster).unwrap();
        assert_eq!(&bytes[..4], &[0x89, b'P', b'N', b'G']);

        #[cfg(not(miri))]
        {
            let dir = tempfile::tempdir().unwrap();
            let planner = PyramidPlanner::new(8, 8, 256, 0, Layout::DeepZoom).unwrap();
            let plan = planner.plan();
            let top_level = plan.levels.last().unwrap().level;

            let sink = FsSink::new(dir.path().join("out"), plan);
            let tile = Tile {
                coord: TileCoord::new(top_level, 0, 0),
                raster,
                blank: false,
            };
            sink.write_tile(&tile).unwrap();

            let path = dir.path().join(format!("out/{top_level}/0_0.png"));
            let on_disk = std::fs::read(&path).unwrap();
            assert_eq!(&on_disk[..4], &[0x89, b'P', b'N', b'G']);
        }
    }

    #[test]
    fn the_standalone_background_is_the_engine_default() {
        assert_eq!(
            DEFAULT_BACKGROUND_RGB,
            crate::engine::EngineConfig::default().background_rgb
        );
    }

    #[test]
    fn a_jpeg_tile_flattens_its_alpha_onto_the_background() {
        let mut data = vec![0u8; 16 * 16 * 4];
        for (i, px) in data.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            *px = [0, 0, 0, if i % 16 < 8 { 255 } else { 0 }];
        }
        let raster = Raster::new(16, 16, PixelFormat::Rgba8, data).unwrap();

        let refused = encode_jpeg(&raster, 90, DEFAULT_BACKGROUND_RGB);
        assert!(
            refused.is_ok(),
            "an RGBA tile still cannot be encoded as JPEG: {:?}",
            refused.err()
        );

        let flat = flatten_alpha(&raster, [206, 17, 38])
            .unwrap()
            .expect("an Rgba8 raster has alpha to flatten");
        assert_eq!(flat.format(), PixelFormat::Rgb8);
        assert_eq!(&flat.data()[..3], &[0, 0, 0], "the opaque half is black");
        let clear = (8 * 3) as usize;
        assert_eq!(
            &flat.data()[clear..clear + 3],
            &[206, 17, 38],
            "the transparent half is the background"
        );

        assert!(
            flatten_alpha(&Raster::zeroed(4, 4, PixelFormat::Rgb8).unwrap(), [1, 2, 3])
                .unwrap()
                .is_none(),
            "a raster with no alpha has nothing to flatten"
        );
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn fs_sink_encodes_jpeg() {
        let raster = Raster::zeroed(8, 8, PixelFormat::Rgb8).unwrap();

        let bytes = encode_jpeg(&raster, 85, DEFAULT_BACKGROUND_RGB).unwrap();
        assert_eq!(&bytes[..2], &[0xFF, 0xD8]);

        #[cfg(not(miri))]
        {
            let dir = tempfile::tempdir().unwrap();
            let planner = PyramidPlanner::new(8, 8, 256, 0, Layout::DeepZoom).unwrap();
            let plan = planner.plan();
            let top_level = plan.levels.last().unwrap().level;

            let sink = FsSink::new(dir.path().join("out"), plan)
                .with_format(TileFormat::Jpeg { quality: 85 });
            let tile = Tile {
                coord: TileCoord::new(top_level, 0, 0),
                raster,
                blank: false,
            };
            sink.write_tile(&tile).unwrap();

            let path = dir.path().join(format!("out/{top_level}/0_0.jpeg"));
            let on_disk = std::fs::read(&path).unwrap();
            assert_eq!(&on_disk[..2], &[0xFF, 0xD8]);
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn fs_sink_deterministic_paths() {
        let data = vec![42u8; 256 * 256 * 3];
        let raster = Raster::new(256, 256, PixelFormat::Rgb8, data).unwrap();

        let enc1 = encode_png(&raster).unwrap();
        let enc2 = encode_png(&raster).unwrap();
        assert_eq!(enc1, enc2);

        #[cfg(not(miri))]
        {
            let planner = PyramidPlanner::new(512, 512, 256, 0, Layout::DeepZoom).unwrap();
            let plan = planner.plan();
            let top = plan.levels.last().unwrap();

            let dir1 = tempfile::tempdir().unwrap();
            let dir2 = tempfile::tempdir().unwrap();
            let sink1 =
                FsSink::new(dir1.path().join("out"), plan.clone()).with_format(TileFormat::Raw);
            let sink2 =
                FsSink::new(dir2.path().join("out"), plan.clone()).with_format(TileFormat::Raw);

            let tile = Tile {
                coord: TileCoord::new(top.level, 0, 0),
                raster,
                blank: false,
            };

            sink1.write_tile(&tile).unwrap();
            sink2.write_tile(&tile).unwrap();

            let bytes1 =
                std::fs::read(dir1.path().join(format!("out/{}/0_0.raw", top.level))).unwrap();
            let bytes2 =
                std::fs::read(dir2.path().join(format!("out/{}/0_0.raw", top.level))).unwrap();
            assert_eq!(bytes1, bytes2);
        }
    }

    #[test]
    fn encode_png_gray8() {
        let raster = Raster::zeroed(4, 4, PixelFormat::Gray8).unwrap();
        let bytes = encode_png(&raster).unwrap();
        assert_eq!(&bytes[..4], &[0x89, b'P', b'N', b'G']);
    }

    #[test]
    fn encode_png_rgba8() {
        let raster = Raster::zeroed(4, 4, PixelFormat::Rgba8).unwrap();
        let bytes = encode_png(&raster).unwrap();
        assert_eq!(&bytes[..4], &[0x89, b'P', b'N', b'G']);
    }

    #[test]
    fn encode_jpeg_rgb8() {
        let raster = Raster::zeroed(4, 4, PixelFormat::Rgb8).unwrap();
        let bytes = encode_jpeg(&raster, 90, DEFAULT_BACKGROUND_RGB).unwrap();
        assert_eq!(&bytes[..2], &[0xFF, 0xD8]);
    }

    #[test]
    fn encode_rejects_float_with_typed_error() {
        let rgba = Raster::zeroed(4, 4, PixelFormat::RgbaF32).unwrap();
        let f1 = Raster::zeroed(4, 4, PixelFormat::with_channels(1, 4).unwrap()).unwrap();
        for raster in [&rgba, &f1] {
            match encode_png(raster) {
                Err(SinkError::EncodeMsg(msg)) => {
                    assert!(msg.contains("float raster"), "unexpected message: {msg}")
                }
                other => panic!("expected EncodeMsg for float PNG, got {other:?}"),
            }
            match encode_jpeg(raster, 90, DEFAULT_BACKGROUND_RGB) {
                Err(SinkError::EncodeMsg(msg)) => {
                    assert!(msg.contains("float raster"), "unexpected message: {msg}")
                }
                other => panic!("expected EncodeMsg for float JPEG, got {other:?}"),
            }
        }
    }

    #[cfg(not(miri))]
    #[test]
    #[cfg_attr(miri, ignore)]
    fn verify_dedupe_emit_uniform_tiles_digests_match_disk() {
        use crate::checksum::ChecksumMode;
        use crate::dedupe::DedupeStrategy;
        use crate::manifest::ChecksumAlgo;

        let planner = PyramidPlanner::new(16, 8, 8, 0, Layout::DeepZoom).unwrap();
        let plan = planner.plan();
        let top = plan.levels.last().unwrap();
        assert!(
            top.cols >= 2,
            "test needs a level with at least two tiles, got cols={}",
            top.cols
        );

        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().join("output_files");
        let sink = FsSink::new(base.clone(), plan.clone())
            .with_format(TileFormat::Png)
            .with_checksums(ChecksumMode::Verify, ChecksumAlgo::Blake3)
            .with_dedupe(DedupeStrategy::Blanks);

        for col in 0..2 {
            let rect = plan.tile_rect(TileCoord::new(top.level, col, 0)).unwrap();
            let tile = Tile {
                coord: TileCoord::new(top.level, col, 0),
                raster: Raster::zeroed(rect.width, rect.height, PixelFormat::Rgb8).unwrap(),
                blank: false,
            };
            sink.write_tile(&tile).unwrap();
        }

        sink.finish()
            .expect("Verify + dedupe over identical uniform tiles must pass");

        let report = crate::checksum::verify_output(&base).unwrap();
        assert!(
            report.tiles_mismatched.is_empty(),
            "unexpected mismatches: {:?}",
            report.tiles_mismatched
        );
    }

    #[cfg(not(miri))]
    fn find_shared_blob(base: &Path) -> PathBuf {
        let shared_dir = base.join("_shared");
        let mut found = None;
        for entry in std::fs::read_dir(&shared_dir)
            .unwrap_or_else(|e| panic!("no _shared/ dir at {shared_dir:?}: {e}"))
        {
            let path = entry.unwrap().path();
            if path
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("blank_"))
            {
                assert!(found.is_none(), "expected exactly one shared blob");
                found = Some(path);
            }
        }
        found.expect("no _shared/blank_* blob was emitted")
    }

    #[cfg(not(miri))]
    #[test]
    #[cfg_attr(miri, ignore)]
    fn resume_revalidates_corrupt_shared_blob() {
        use crate::dedupe::DedupeStrategy;

        let planner = PyramidPlanner::new(16, 8, 8, 0, Layout::DeepZoom).unwrap();
        let plan = planner.plan();
        let top = plan.levels.last().unwrap();
        assert!(top.cols >= 2, "test needs a level with >=2 tiles");

        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().join("output_files");

        let write_two_dupes = |base: &Path| {
            let sink = FsSink::new(base.to_path_buf(), plan.clone())
                .with_format(TileFormat::Png)
                .with_dedupe(DedupeStrategy::Blanks);
            for col in 0..2 {
                let rect = plan.tile_rect(TileCoord::new(top.level, col, 0)).unwrap();
                let tile = Tile {
                    coord: TileCoord::new(top.level, col, 0),
                    raster: Raster::zeroed(rect.width, rect.height, PixelFormat::Rgb8).unwrap(),
                    blank: false,
                };
                sink.write_tile(&tile).unwrap();
            }
            sink.finish().unwrap();
        };

        write_two_dupes(&base);
        let shared_blob = find_shared_blob(&base);
        let good_bytes = std::fs::read(&shared_blob).unwrap();
        assert!(!good_bytes.is_empty(), "run 1 must emit non-empty payload");

        std::fs::write(&shared_blob, b"").unwrap();
        assert_eq!(std::fs::read(&shared_blob).unwrap().len(), 0);
        for col in 0..2 {
            let tile_path = base.join(format!("{}/{col}_0.png", top.level));
            let _ = std::fs::remove_file(&tile_path);
        }

        write_two_dupes(&base);

        let after = std::fs::read(&shared_blob).unwrap();
        assert_eq!(
            after, good_bytes,
            "resume must re-materialize the corrupt shared blob to its full payload"
        );

        let sink = FsSink::new(base.clone(), plan.clone())
            .with_format(TileFormat::Png)
            .with_dedupe(DedupeStrategy::Blanks);
        assert!(
            sink.shared_blob_valid(&shared_blob),
            "restored shared blob must validate against its filename digest"
        );
    }

    #[cfg(not(miri))]
    #[test]
    #[cfg_attr(miri, ignore)]
    fn verify_recorded_tile_deleted_from_disk_fails() {
        use crate::checksum::ChecksumMode;
        use crate::manifest::ChecksumAlgo;

        let planner = PyramidPlanner::new(8, 8, 8, 0, Layout::DeepZoom).unwrap();
        let plan = planner.plan();
        let top = plan.levels.last().unwrap();
        let coord = TileCoord::new(top.level, 0, 0);

        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().join("output_files");
        let sink = FsSink::new(base.clone(), plan.clone())
            .with_format(TileFormat::Png)
            .with_checksums(ChecksumMode::Verify, ChecksumAlgo::Blake3);

        let rect = plan.tile_rect(coord).unwrap();
        let tile = Tile {
            coord,
            raster: Raster::zeroed(rect.width, rect.height, PixelFormat::Rgb8).unwrap(),
            blank: false,
        };
        sink.write_tile(&tile).unwrap();

        sink.verify_digests_on_disk()
            .expect("verify must pass while the recorded tile is present");

        let rel = plan.tile_path(coord, TileFormat::Png.extension()).unwrap();
        let abs = base.join(&rel);
        assert!(abs.exists(), "recorded tile should exist before deletion");
        std::fs::remove_file(&abs).unwrap();

        let err = sink
            .verify_digests_on_disk()
            .expect_err("verify must fail when a recorded tile is missing");
        match err {
            SinkError::MissingTile { tile_rel_path } => {
                assert_eq!(tile_rel_path, rel);
            }
            other => panic!("expected MissingTile, got {other:?}"),
        }

        sink.manifest_refs
            .lock()
            .unwrap()
            .insert(rel.clone(), "_shared/deadbeef.png".to_string());
        sink.verify_digests_on_disk()
            .expect("manifest-referenced blank may be absent");
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    enum DurEvent {
        File(PathBuf),
        Dir(PathBuf),
    }

    struct RecordingDurability {
        events: Mutex<Vec<DurEvent>>,
    }

    impl crate::resume::Durability for RecordingDurability {
        fn sync_file(&self, path: &Path) -> std::io::Result<()> {
            self.events
                .lock()
                .unwrap()
                .push(DurEvent::File(path.to_path_buf()));
            let f = std::fs::File::open(path)?;
            f.sync_all()
        }

        fn sync_dir(&self, path: &Path) -> std::io::Result<()> {
            self.events
                .lock()
                .unwrap()
                .push(DurEvent::Dir(path.to_path_buf()));
            #[cfg(unix)]
            {
                let f = std::fs::File::open(path)?;
                f.sync_all()
            }
            #[cfg(not(unix))]
            {
                Ok(())
            }
        }
    }

    #[test]
    #[cfg(not(miri))]
    #[cfg_attr(miri, ignore)]
    fn sync_pending_fsyncs_every_written_tile() {
        let planner = PyramidPlanner::new(8, 8, 256, 0, Layout::DeepZoom).unwrap();
        let plan = planner.plan();

        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().join("out_files");

        let recorder = Arc::new(RecordingDurability {
            events: Mutex::new(Vec::new()),
        });

        let sink = FsSink::new(base.clone(), plan.clone())
            .with_format(TileFormat::Raw)
            .with_durability(recorder.clone());
        sink.arm_durability_tracking();

        let mut written = 0usize;
        for lp in &plan.levels {
            for col in 0..lp.cols {
                for row in 0..lp.rows {
                    let tile = Tile {
                        coord: TileCoord::new(lp.level, col, row),
                        raster: Raster::zeroed(8, 8, PixelFormat::Rgb8).unwrap(),
                        blank: false,
                    };
                    sink.write_tile(&tile).unwrap();
                    written += 1;
                }
            }
        }
        assert!(written > 0, "plan should produce at least one tile");

        sink.sync_pending().unwrap();

        let events = recorder.events.lock().unwrap().clone();

        assert!(
            events.iter().all(|e| matches!(e, DurEvent::File(_))),
            "sync_pending must only fsync tile files, never publish a checkpoint \
             directory; got events: {events:?}"
        );

        let file_events: Vec<&PathBuf> = events
            .iter()
            .filter_map(|e| match e {
                DurEvent::File(p) => Some(p),
                DurEvent::Dir(_) => None,
            })
            .collect();
        assert_eq!(
            file_events.len(),
            written,
            "expected one tile-data fsync per written tile, got {events:?}"
        );
        for lp in &plan.levels {
            for col in 0..lp.cols {
                for row in 0..lp.rows {
                    let rel = plan
                        .tile_path(TileCoord::new(lp.level, col, row), "raw")
                        .unwrap();
                    let abs = base.join(&rel);
                    assert!(
                        file_events.iter().any(|p| **p == abs),
                        "tile {abs:?} was never fsynced by the durability barrier"
                    );
                }
            }
        }

        recorder.events.lock().unwrap().clear();
        sink.sync_pending().unwrap();
        assert!(
            recorder.events.lock().unwrap().is_empty(),
            "a barrier with no new writes must fsync nothing"
        );
    }

    #[cfg(all(not(miri), unix))]
    #[test]
    #[cfg_attr(miri, ignore)]
    fn dedupe_concurrent_promote_keeps_shared_hardlink() {
        use crate::dedupe::DedupeStrategy;
        use std::os::unix::fs::MetadataExt;
        use std::sync::Barrier;

        let planner = PyramidPlanner::new(16, 8, 8, 0, Layout::DeepZoom).unwrap();
        let plan = planner.plan();
        let top = plan.levels.last().unwrap();
        assert!(
            top.cols >= 2,
            "test needs a level with at least two tiles, got cols={}",
            top.cols
        );

        for iter in 0..128 {
            let dir = tempfile::tempdir().unwrap();
            let base = dir.path().join("output_files");
            let sink = FsSink::new(base.clone(), plan.clone())
                .with_format(TileFormat::Png)
                .with_dedupe(DedupeStrategy::Blanks);

            let make = |col: u32| {
                let rect = plan.tile_rect(TileCoord::new(top.level, col, 0)).unwrap();
                Tile {
                    coord: TileCoord::new(top.level, col, 0),
                    raster: Raster::zeroed(rect.width, rect.height, PixelFormat::Rgb8).unwrap(),
                    blank: false,
                }
            };
            let tile_a = make(0);
            let tile_b = make(1);

            let barrier = Barrier::new(2);
            std::thread::scope(|s| {
                s.spawn(|| {
                    barrier.wait();
                    sink.write_tile(&tile_a).unwrap();
                });
                s.spawn(|| {
                    barrier.wait();
                    sink.write_tile(&tile_b).unwrap();
                });
            });

            let shared_dir = base.join("_shared");
            let shared_files: Vec<_> = std::fs::read_dir(&shared_dir)
                .unwrap_or_else(|e| panic!("iter {iter}: _shared unreadable: {e}"))
                .map(|e| e.unwrap().path())
                .collect();
            assert_eq!(
                shared_files.len(),
                1,
                "iter {iter}: expected exactly one shared file, got {shared_files:?}"
            );
            let shared = &shared_files[0];
            let shared_meta = std::fs::metadata(shared).unwrap();
            assert!(
                shared_meta.nlink() >= 2,
                "iter {iter}: shared file {shared:?} has nlink={}, so no tile is \
                 hardlinked to it (promotion was skipped)",
                shared_meta.nlink()
            );

            let shared_ino = shared_meta.ino();
            let shared_dev = shared_meta.dev();
            let mut linked = false;
            for col in 0..2 {
                let rel = plan
                    .tile_path(TileCoord::new(top.level, col, 0), "png")
                    .unwrap();
                let tile_meta = std::fs::metadata(base.join(&rel)).unwrap();
                if tile_meta.ino() == shared_ino && tile_meta.dev() == shared_dev {
                    linked = true;
                }
            }
            assert!(
                linked,
                "iter {iter}: neither tile path is hardlinked to the shared inode"
            );
        }
    }

    fn dedupe_sink_for_promote_tests() -> (tempfile::TempDir, PathBuf, FsSink) {
        use crate::dedupe::DedupeStrategy;
        use crate::manifest::ChecksumAlgo;
        let planner = PyramidPlanner::new(8, 8, 8, 0, Layout::DeepZoom).unwrap();
        let plan = planner.plan();
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().join("out_files");
        std::fs::create_dir_all(base.join("0")).unwrap();
        let sink = FsSink::new(base.clone(), plan)
            .with_format(TileFormat::Png)
            .with_dedupe(DedupeStrategy::All {
                algo: ChecksumAlgo::Blake3,
            });
        (dir, base, sink)
    }

    #[cfg(not(miri))]
    #[test]
    #[cfg_attr(miri, ignore)]
    fn dedupe_distinct_content_promotes_without_serialising() {
        use std::time::Duration;

        let (_dir, base, sink) = dedupe_sink_for_promote_tests();

        let bytes_a = b"promote-shard-content-A".to_vec();
        let shard_a = sink.promote_shard(&bytes_a);

        let mut bytes_b = None;
        for n in 0..4096u32 {
            let cand = format!("promote-shard-content-B-{n}").into_bytes();
            if !std::ptr::eq(sink.promote_shard(&cand), shard_a) {
                bytes_b = Some(cand);
                break;
            }
        }
        let bytes_b = bytes_b.expect("a content mapping to a different shard must exist");

        let abs_b1 = base.join("0/0_0.png");
        let abs_b2 = base.join("0/0_1.png");
        let sink_ref = &sink;
        let held = crate::poison::recover(sink_ref.promote_shard(&bytes_a));
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::scope(|s| {
            s.spawn(move || {
                sink_ref
                    .dedupe_write(TileCoord::new(0, 0, 0), "0/0_0.png", &abs_b1, &bytes_b)
                    .unwrap();
                sink_ref
                    .dedupe_write(TileCoord::new(0, 1, 0), "0/0_1.png", &abs_b2, &bytes_b)
                    .unwrap();
                tx.send(()).unwrap();
            });
            rx.recv_timeout(Duration::from_secs(10)).expect(
                "a distinct-content writer must not be serialised behind an \
                 unrelated content's held promote shard (issue #296)",
            );
        });
        drop(held);
    }

    #[cfg(not(miri))]
    #[test]
    #[cfg_attr(miri, ignore)]
    fn dedupe_same_content_serialises_on_promote_shard() {
        use std::time::Duration;

        let (_dir, base, sink) = dedupe_sink_for_promote_tests();

        let bytes_a = b"same-content-serialisation-probe".to_vec();
        let abs_a = base.join("0/0_0.png");
        let sink_ref = &sink;
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::scope(|s| {
            let held = crate::poison::recover(sink_ref.promote_shard(&bytes_a));
            s.spawn(move || {
                sink_ref
                    .dedupe_write(TileCoord::new(0, 0, 0), "0/0_0.png", &abs_a, &bytes_a)
                    .unwrap();
                tx.send(()).unwrap();
            });
            assert!(
                rx.recv_timeout(Duration::from_millis(500)).is_err(),
                "a same-content writer must block on the held promote shard \
                 (issue #111 atomicity)"
            );
            drop(held);
            rx.recv_timeout(Duration::from_secs(10))
                .expect("writer must proceed once the promote shard is released");
        });
    }

    #[cfg(not(miri))]
    #[test]
    #[cfg_attr(miri, ignore)]
    fn dedupe_shared_blob_validated_once_per_key() {
        let (_dir, base, sink) = dedupe_sink_for_promote_tests();

        let bytes = b"validate-once-per-key-content".to_vec();
        for (col, rel) in [
            (0u32, "0/0_0.png"),
            (1, "0/0_1.png"),
            (2, "0/0_2.png"),
            (3, "0/0_3.png"),
        ] {
            let abs = base.join(rel);
            sink.dedupe_write(TileCoord::new(0, col, 0), rel, &abs, &bytes)
                .unwrap();
        }

        let cached = crate::poison::recover(&sink.validated_shared);
        assert_eq!(
            cached.len(),
            1,
            "exactly one shared key should be cached as validated, got {cached:?}"
        );

        let shared_dir = base.join("_shared");
        let shared_files: Vec<_> = std::fs::read_dir(&shared_dir)
            .unwrap()
            .map(|e| e.unwrap().path())
            .collect();
        assert_eq!(
            shared_files.len(),
            1,
            "expected exactly one shared blob, got {shared_files:?}"
        );
        assert!(
            sink.shared_blob_valid(&shared_files[0]),
            "the materialised shared blob must be valid"
        );
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "at-most-one-leaf-lock invariant")]
    fn fs_sink_leaf_locks_may_not_nest() {
        let planner = PyramidPlanner::new(8, 8, 256, 0, Layout::DeepZoom).unwrap();
        let sink = FsSink::new(std::path::PathBuf::from("unused-no-io"), planner.plan());
        let _outer = sink.lock_leaf(&sink.tile_digests);
        let _inner = sink.lock_leaf(&sink.manifest_refs);
    }

    #[cfg(not(miri))]
    #[test]
    #[cfg_attr(miri, ignore)]
    fn fs_sink_run_never_nests_leaf_locks() {
        use crate::checksum::ChecksumMode;
        use crate::dedupe::DedupeStrategy;
        use crate::manifest::ChecksumAlgo;

        let planner = PyramidPlanner::new(16, 8, 8, 0, Layout::DeepZoom).unwrap();
        let plan = planner.plan();
        let top = plan.levels.last().unwrap();
        assert!(top.cols >= 2, "test needs a level with >=2 tiles");

        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().join("output_files");
        let sink = FsSink::new(base, plan.clone())
            .with_format(TileFormat::Png)
            .with_checksums(ChecksumMode::Verify, ChecksumAlgo::Blake3)
            .with_dedupe(DedupeStrategy::Blanks)
            .with_resume(true);

        sink.record_engine_config(&crate::engine::EngineConfig::default());
        for col in 0..2 {
            let rect = plan.tile_rect(TileCoord::new(top.level, col, 0)).unwrap();
            let tile = Tile {
                coord: TileCoord::new(top.level, col, 0),
                raster: Raster::zeroed(rect.width, rect.height, PixelFormat::Rgb8).unwrap(),
                blank: false,
            };
            sink.write_tile(&tile).unwrap();
        }
        sink.finish()
            .expect("full dedupe+checksum+resume run must finish without nesting leaf locks");
    }

    #[cfg(not(miri))]
    #[test]
    #[cfg_attr(miri, ignore)]
    fn dedupe_full_payload_holder_is_coordinate_minimal_regardless_of_arrival() {
        use crate::dedupe::DedupeStrategy;

        let planner = PyramidPlanner::new(24, 8, 8, 0, Layout::DeepZoom).unwrap();
        let plan = planner.plan();
        let top = plan.levels.last().unwrap();
        assert!(top.cols >= 3, "test needs a level with >=3 tiles");
        let level = top.level;

        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().join("output_files");
        let sink = FsSink::new(base.clone(), plan.clone())
            .with_format(TileFormat::Png)
            .with_dedupe(DedupeStrategy::Blanks);

        for col in [2u32, 1, 0] {
            let rect = plan.tile_rect(TileCoord::new(level, col, 0)).unwrap();
            let tile = Tile {
                coord: TileCoord::new(level, col, 0),
                raster: Raster::zeroed(rect.width, rect.height, PixelFormat::Rgb8).unwrap(),
                blank: false,
            };
            sink.write_tile(&tile).unwrap();
        }
        sink.finish().unwrap();

        let tile_len = |col: u32| -> u64 {
            let rel = plan
                .tile_path(TileCoord::new(level, col, 0), "png")
                .unwrap();
            std::fs::metadata(base.join(rel)).unwrap().len()
        };
        assert!(
            tile_len(0) > 1,
            "coordinate-minimal tile (col 0) must hold the full payload; got {} bytes \
             (the first tile to arrive under reverse feed was col 2)",
            tile_len(0)
        );
        assert_eq!(tile_len(1), 1, "col 1 must be a 1-byte placeholder");
        assert_eq!(tile_len(2), 1, "col 2 must be a 1-byte placeholder");

        let shared: Vec<_> = std::fs::read_dir(base.join("_shared"))
            .unwrap()
            .map(|e| e.unwrap().path())
            .collect();
        assert_eq!(shared.len(), 1, "expected exactly one shared blob");
    }

    #[cfg(not(miri))]
    #[test]
    #[cfg_attr(miri, ignore)]
    fn dedupe_layout_identical_across_arrival_orders() {
        use crate::dedupe::DedupeStrategy;

        let planner = PyramidPlanner::new(24, 8, 8, 0, Layout::DeepZoom).unwrap();
        let plan = planner.plan();
        let level = plan.levels.last().unwrap().level;

        let run = |base: &Path, cols: &[u32]| {
            let sink = FsSink::new(base.to_path_buf(), plan.clone())
                .with_format(TileFormat::Png)
                .with_dedupe(DedupeStrategy::Blanks);
            for &col in cols {
                let rect = plan.tile_rect(TileCoord::new(level, col, 0)).unwrap();
                let tile = Tile {
                    coord: TileCoord::new(level, col, 0),
                    raster: Raster::zeroed(rect.width, rect.height, PixelFormat::Rgb8).unwrap(),
                    blank: false,
                };
                sink.write_tile(&tile).unwrap();
            }
            sink.finish().unwrap();
        };

        let dir_fwd = tempfile::tempdir().unwrap();
        let dir_rev = tempfile::tempdir().unwrap();
        let base_fwd = dir_fwd.path().join("out");
        let base_rev = dir_rev.path().join("out");
        run(&base_fwd, &[0, 1, 2]);
        run(&base_rev, &[2, 1, 0]);

        for col in 0..3u32 {
            let rel = plan
                .tile_path(TileCoord::new(level, col, 0), "png")
                .unwrap();
            let len_fwd = std::fs::metadata(base_fwd.join(&rel)).unwrap().len();
            let len_rev = std::fs::metadata(base_rev.join(&rel)).unwrap().len();
            assert_eq!(
                len_fwd, len_rev,
                "tile col {col} differs in size between arrival orders \
                 ({len_fwd} vs {len_rev}) — dedupe placement is order-dependent"
            );
        }

        let read_shared = |base: &Path| -> Vec<(String, Vec<u8>)> {
            let mut out: Vec<(String, Vec<u8>)> = std::fs::read_dir(base.join("_shared"))
                .unwrap()
                .map(|e| {
                    let p = e.unwrap().path();
                    (
                        p.file_name().unwrap().to_string_lossy().into_owned(),
                        std::fs::read(&p).unwrap(),
                    )
                })
                .collect();
            out.sort_by(|a, b| a.0.cmp(&b.0));
            out
        };
        assert_eq!(
            read_shared(&base_fwd),
            read_shared(&base_rev),
            "shared blobs differ between arrival orders"
        );
    }

    #[cfg(not(miri))]
    #[test]
    #[cfg_attr(miri, ignore)]
    fn dedupe_groups_retention_is_occurrence_independent() {
        let drive = |dups: u32| -> usize {
            let (_dir, base, sink) = dedupe_sink_for_promote_tests();
            let bytes = b"sparse-blueprint-blank-content".to_vec();
            for col in 0..dups {
                let rel = format!("0/0_{col}.png");
                let abs = base.join(&rel);
                sink.dedupe_write(TileCoord::new(0, col, 0), &rel, &abs, &bytes)
                    .unwrap();
            }
            assert_eq!(
                crate::poison::recover(&sink.dedupe_groups).len(),
                1,
                "all {dups} duplicates must collapse onto a single shared key"
            );
            sink.dedupe_group_retained_occurrences()
        };

        let small = drive(8);
        let large = drive(64);
        assert_eq!(
            small, large,
            "dedupe_groups retained {small} records for 8 duplicates but {large} \
             for 64 — retention scales with the duplicate count instead of \
             staying bounded per shared key (issue #452)"
        );
        assert!(
            large <= 2,
            "a single shared key must retain at most the coordinate-minimal \
             occurrence plus the WriteNew holder; retained {large}"
        );
    }

    #[test]
    fn the_tile_sinks_refuse_the_uint_carrier_by_name() {
        let n = |v: u16| core::num::NonZeroU16::new(v).unwrap();
        let u = crate::pixel::PixelFormat::Uint32(n(1));
        let msg = color_type_for_format(u)
            .expect_err("a uint raster is not an image tile")
            .to_string();
        assert!(
            msg.contains("32-bit unsigned") && msg.contains("Uint32"),
            "the refusal does not name the carrier: {msg}"
        );
        let f = crate::pixel::PixelFormat::FloatF32(n(1));
        let fmsg = color_type_for_format(f)
            .expect_err("a float raster is not an image tile")
            .to_string();
        assert!(fmsg.contains("float"), "{fmsg}");
        assert_ne!(msg, fmsg);
    }

    #[test]
    fn the_civil_calendar_conversion_pins_known_instants() {
        assert_eq!(secs_to_ymd_hms(0), (1970, 1, 1, 0, 0, 0));
        assert_eq!(secs_to_ymd_hms(-1), (1969, 12, 31, 23, 59, 59));
        assert_eq!(secs_to_ymd_hms(951_782_400), (2000, 2, 29, 0, 0, 0));
        assert_eq!(secs_to_ymd_hms(1_700_000_000), (2023, 11, 14, 22, 13, 20));
        assert_eq!(secs_to_ymd_hms(4_102_444_800), (2100, 1, 1, 0, 0, 0));
    }

    #[test]
    fn the_stamp_has_the_fixed_utc_shape() {
        let stamp = now_rfc3339();
        assert_eq!(stamp.len(), 20, "{stamp}");
        assert_eq!(&stamp[10..11], "T");
        assert!(stamp.ends_with('Z'));
    }
}
