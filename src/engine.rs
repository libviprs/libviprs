use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use thiserror::Error;

#[cfg(test)]
use crate::observe::NoopObserver;
use crate::observe::{EngineEvent, EngineObserver, MemoryTracker};
use crate::planner::{PyramidPlan, TileCoord};
use crate::raster::{Raster, RasterError};
use crate::resize;
use crate::resume::{JobCheckpoint, JobMetadata, ResumeError, SCHEMA_VERSION, compute_plan_hash};
use crate::retry::FailurePolicy;
use crate::sink::{EmissionOrder, SinkError, Tile, TileSink};

#[derive(Debug, Error)]
#[non_exhaustive]
pub enum EngineError {
    #[error("raster error: {0}")]
    Raster(#[from] RasterError),
    #[error("sink error: {0}")]
    Sink(#[from] SinkError),
    #[error("source error: {0}")]
    Source(#[source] Box<dyn std::error::Error + Send + Sync + 'static>),
    #[error("engine cancelled")]
    Cancelled,
    #[error("worker panicked")]
    WorkerPanic,
    #[error("checksum mismatch for tile {tile:?} (expected {expected}, got {got})")]
    ChecksumMismatch {
        tile: TileCoord,
        expected: String,
        got: String,
    },
    #[error(
        "plan hash mismatch: current plan hashes to {expected}, \
         but the checkpoint on disk recorded {actual}"
    )]
    PlanHashMismatch { expected: String, actual: String },
    #[error("resume failed: {0}")]
    ResumeFailed(#[from] ResumeError),
    #[error("Verify mode requires an on-disk sink or EngineConfig::checkpoint_root")]
    VerifyRequiresOnDiskSink,
    #[error(
        "budget exceeded: worst-case allocation {strip_bytes} bytes (a strip, or what a source holds resident) > budget {budget_bytes} bytes"
    )]
    BudgetExceeded { strip_bytes: u64, budget_bytes: u64 },
    #[error("engine kind {kind:?} incompatible with supplied source: {reason}")]
    IncompatibleSource {
        kind: crate::EngineKind,
        reason: &'static str,
    },
    #[error("engine kind {kind:?} cannot emit tiles in {order:?} order")]
    UnsupportedEmissionOrder {
        kind: crate::EngineKind,
        order: crate::sink::EmissionOrder,
    },
    #[error(
        "plan/source dimension mismatch: plan describes {plan_width}x{plan_height} \
         but source is {source_width}x{source_height}"
    )]
    PlanSourceMismatch {
        plan_width: u32,
        plan_height: u32,
        source_width: u32,
        source_height: u32,
    },
    #[error("invalid plan: {reason}")]
    InvalidPlan { reason: &'static str },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum BlankTileStrategy {
    Emit,
    Placeholder,
    PlaceholderWithTolerance { max_channel_delta: u8 },
}

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct EngineConfig {
    pub concurrency: usize,
    pub buffer_size: usize,
    pub background_rgb: [u8; 3],
    pub blank_tile_strategy: BlankTileStrategy,
    pub skip_blanks: bool,
    pub failure_policy: FailurePolicy,
    pub checkpoint_every: u64,
    pub dedupe_strategy: Option<crate::dedupe::DedupeStrategy>,
    pub checkpoint_root: Option<PathBuf>,
    pub source_content_hash: Option<String>,
    #[cfg_attr(feature = "serde", serde(skip))]
    pub cancel: Option<crate::cancel::CancelToken>,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            concurrency: 0,
            buffer_size: 0,
            background_rgb: [255, 255, 255],
            blank_tile_strategy: BlankTileStrategy::Emit,
            skip_blanks: false,
            failure_policy: FailurePolicy::default(),
            checkpoint_every: 0,
            dedupe_strategy: None,
            checkpoint_root: None,
            source_content_hash: None,
            cancel: None,
        }
    }
}

impl EngineConfig {
    pub fn with_concurrency(mut self, n: usize) -> Self {
        self.concurrency = n;
        self
    }

    pub fn with_buffer_size(mut self, n: usize) -> Self {
        self.buffer_size = n;
        self
    }

    pub fn with_blank_tile_strategy(mut self, strategy: BlankTileStrategy) -> Self {
        self.blank_tile_strategy = strategy;
        self
    }

    pub fn skip_blanks(mut self, skip: bool) -> Self {
        self.skip_blanks = skip;
        self
    }

    pub fn with_failure_policy(mut self, policy: FailurePolicy) -> Self {
        self.failure_policy = policy;
        self
    }

    pub fn with_checkpoint_every(mut self, n: u64) -> Self {
        self.checkpoint_every = n;
        self
    }

    pub fn with_dedupe_strategy(mut self, strategy: crate::dedupe::DedupeStrategy) -> Self {
        self.dedupe_strategy = Some(strategy);
        self
    }

    pub fn with_checkpoint_root(mut self, root: PathBuf) -> Self {
        self.checkpoint_root = Some(root);
        self
    }

    pub fn with_source_content_hash(mut self, digest: impl Into<String>) -> Self {
        self.source_content_hash = Some(digest.into());
        self
    }

    pub fn with_cancel(mut self, token: crate::cancel::CancelToken) -> Self {
        self.cancel = Some(token);
        self
    }

    #[inline]
    pub(crate) fn check_cancelled(&self) -> Result<(), EngineError> {
        match &self.cancel {
            Some(token) if token.is_cancelled() => Err(EngineError::Cancelled),
            _ => Ok(()),
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct StageDurations {
    pub planning: Duration,
    pub decode: Duration,
    pub resize: Duration,
    pub extract: Duration,
    pub encode: Duration,
    pub sink: Duration,
}

#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct EngineResult {
    pub tiles_produced: u64,
    pub tiles_skipped: u64,
    pub levels_processed: u32,
    pub peak_memory_bytes: u64,
    pub bytes_read: u64,
    pub bytes_written: u64,
    pub retry_count: u64,
    pub queue_pressure_peak: u32,
    pub duration: Duration,
    pub stage_durations: StageDurations,
    pub skipped_due_to_failure: u64,
    pub tile_evidence: Option<crate::verify::TileEvidence>,
}

pub(crate) fn generate_pyramid_observed(
    source: &Raster,
    plan: &PyramidPlan,
    sink: &dyn TileSink,
    config: &EngineConfig,
    observer: &dyn EngineObserver,
) -> Result<EngineResult, EngineError> {
    run_pyramid(source, plan, sink, config, observer)
}

#[allow(clippy::too_many_arguments)]
pub fn generate_pyramid_region(
    src: &Raster,
    plan: &PyramidPlan,
    sink: &dyn TileSink,
    config: &EngineConfig,
    left: u32,
    top: u32,
    width: u32,
    height: u32,
) -> Result<EngineResult, EngineError> {
    if plan.image_width != width || plan.image_height != height {
        return Err(EngineError::PlanSourceMismatch {
            plan_width: plan.image_width,
            plan_height: plan.image_height,
            source_width: width,
            source_height: height,
        });
    }
    let cropped = src.extract(left, top, width, height)?;
    generate_pyramid_observed(&cropped, plan, sink, config, &crate::observe::NoopObserver)
}

fn run_pyramid(
    source: &Raster,
    plan: &PyramidPlan,
    sink: &dyn TileSink,
    config: &EngineConfig,
    observer: &dyn EngineObserver,
) -> Result<EngineResult, EngineError> {
    let started = Instant::now();
    #[cfg(feature = "tracing")]
    let _pipeline_span = tracing::info_span!(target: "libviprs", "pipeline").entered();

    sink.record_engine_config(config);

    sink.init_level_count(plan.levels.len());

    let mut tiles_produced: u64 = 0;
    let mut tiles_skipped: u64 = 0;
    let bytes_read = source.data().len() as u64;
    let tracker = MemoryTracker::new();
    let bytes_written = AtomicU64::new(0);
    let queue_pressure_peak = AtomicU32::new(0);
    let stage_planning = Duration::ZERO;
    let stage_decode_start = Instant::now();

    let stage_resize = AtomicU64::new(0);
    let stage_extract = AtomicU64::new(0);
    let stage_sink = AtomicU64::new(0);

    let current = if plan.centre && (plan.centre_offset_x > 0 || plan.centre_offset_y > 0) {
        let canvas = embed_in_canvas(source, plan, config.background_rgb)?;
        let canvas_bytes = canvas.data().len() as u64;
        tracker.alloc(canvas_bytes);
        canvas
    } else {
        let source_bytes = source.data().len() as u64;
        tracker.alloc(source_bytes);
        source.clone()
    };
    let stage_decode_done: Instant = Instant::now();

    let ctx = EmitContext {
        bytes_written: &bytes_written,
        queue_pressure_peak: &queue_pressure_peak,
        stage_extract: &stage_extract,
        stage_sink: &stage_sink,
    };

    match sink.emission_order() {
        EmissionOrder::TileId => {
            let (produced, skipped) = run_levels_tile_id_order(
                current,
                plan,
                sink,
                config,
                observer,
                &ctx,
                &tracker,
                &stage_resize,
            )?;
            tiles_produced += produced;
            tiles_skipped += skipped;
        }
        EmissionOrder::Cascade => {
            let current = crate::level_walk::walk_levels_down::<EngineError, _, _, _, _>(
                current,
                plan.levels.len(),
                |level_idx| {
                    config.check_cancelled()?;
                    let level = &plan.levels[level_idx];
                    #[cfg(feature = "tracing")]
                    let level_span = tracing::info_span!(
                        target: "libviprs",
                        "level",
                        level_index = level.level
                    )
                    .entered();

                    observer.on_event(EngineEvent::LevelStarted {
                        level: level.level,
                        width: level.width,
                        height: level.height,
                        tile_count: level.tile_count(),
                    });
                    #[cfg(feature = "tracing")]
                    return Ok(level_span);
                    #[cfg(not(feature = "tracing"))]
                    Ok(())
                },
                |_, prev| {
                    let old_bytes = prev.data().len() as u64;
                    let resize_start = Instant::now();
                    let next = resize::downscale_half(&prev)?;
                    stage_resize
                        .fetch_add(resize_start.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    let new_bytes = next.data().len() as u64;
                    tracker.dealloc(old_bytes);
                    tracker.alloc(new_bytes);
                    Ok(next)
                },
                |level_idx, current| {
                    let (level_tiles, level_skipped) = extract_and_emit_level(
                        current,
                        plan,
                        level_idx as u32,
                        sink,
                        config,
                        observer,
                        &ctx,
                    )?;
                    tiles_produced += level_tiles;
                    tiles_skipped += level_skipped;

                    observer.on_event(EngineEvent::LevelCompleted {
                        level: plan.levels[level_idx].level,
                        tiles_produced: level_tiles,
                    });
                    Ok(())
                },
            )?;

            tracker.dealloc(current.data().len() as u64);
        }
    }

    let sink_finish_start = Instant::now();
    match sink.finish() {
        Ok(()) => {}
        Err(e) => return Err(promote_sink_error(e)),
    }
    stage_sink.fetch_add(
        sink_finish_start.elapsed().as_nanos() as u64,
        Ordering::Relaxed,
    );

    observer.on_event(EngineEvent::Finished {
        total_tiles: tiles_produced,
        levels: plan.levels.len() as u32,
    });

    let decode_elapsed = stage_decode_done.saturating_duration_since(stage_decode_start);
    let stage_durations = StageDurations {
        planning: stage_planning,
        decode: decode_elapsed,
        resize: Duration::from_nanos(stage_resize.load(Ordering::Relaxed)),
        extract: Duration::from_nanos(stage_extract.load(Ordering::Relaxed)),
        encode: Duration::ZERO,
        sink: Duration::from_nanos(stage_sink.load(Ordering::Relaxed)),
    };

    let retry_count = sink.sink_retry_count();
    let skipped_due_to_failure = sink.sink_skipped_due_to_failure();

    Ok(EngineResult {
        tiles_produced,
        tiles_skipped,
        levels_processed: plan.levels.len() as u32,
        peak_memory_bytes: tracker.peak_bytes(),
        bytes_read,
        bytes_written: bytes_written.load(Ordering::Relaxed),
        retry_count,
        queue_pressure_peak: queue_pressure_peak.load(Ordering::Relaxed),
        duration: started.elapsed(),
        stage_durations,
        skipped_due_to_failure,
        tile_evidence: None,
    })
}

struct EmitContext<'a> {
    bytes_written: &'a AtomicU64,
    queue_pressure_peak: &'a AtomicU32,
    stage_extract: &'a AtomicU64,
    stage_sink: &'a AtomicU64,
}

pub(crate) struct CheckpointState<'a> {
    root: std::path::PathBuf,
    sink: &'a dyn TileSink,
    meta: std::sync::Mutex<JobMetadata>,
    inline_start: usize,
    inline_end: usize,
    seg_cursor: std::sync::Mutex<usize>,
    completed_counter: std::sync::atomic::AtomicU64,
    checkpoint_every: u64,
}

impl<'a> CheckpointState<'a> {
    fn new(
        root: std::path::PathBuf,
        meta: JobMetadata,
        _plan: &PyramidPlan,
        checkpoint_every: u64,
        sink: &'a dyn TileSink,
    ) -> Self {
        let segment_frames = crate::resume::count_segment_frames(
            &crate::resume::JobCheckpoint::segments_path(&root),
        )
        .unwrap_or(0);
        let total = meta.completed_tiles.len();
        let inline_start = segment_frames.min(total);
        let inline_end = total;
        Self {
            root,
            sink,
            meta: std::sync::Mutex::new(meta),
            inline_start,
            inline_end,
            seg_cursor: std::sync::Mutex::new(inline_end),
            completed_counter: AtomicU64::new(0),
            checkpoint_every,
        }
    }

    pub(crate) fn mark_tile_completed(&self, coord: TileCoord) -> Result<(), ResumeError> {
        {
            let mut meta = crate::poison::recover(&self.meta);
            meta.completed_tiles.push(coord);
        }
        if self.cadence_reached() {
            self.flush()?;
        }
        Ok(())
    }

    fn cadence_reached(&self) -> bool {
        if self.checkpoint_every == 0 {
            return false;
        }
        let n = self.completed_counter.fetch_add(1, Ordering::Relaxed) + 1;
        n.is_multiple_of(self.checkpoint_every)
    }

    pub(crate) fn mark_level_completed(&self, level: u32, expected_tiles: u64) {
        let mut meta = crate::poison::recover(&self.meta);
        let recorded = meta
            .completed_tiles
            .iter()
            .filter(|c| c.level == level)
            .count() as u64;
        if recorded < expected_tiles {
            return;
        }
        if !meta.levels_completed.contains(&level) {
            meta.levels_completed.push(level);
        }
    }

    pub(crate) fn flush(&self) -> Result<(), ResumeError> {
        let mut cursor = crate::poison::recover(&self.seg_cursor);

        let (header_meta, delta, new_cursor) = {
            let mut meta = crate::poison::recover(&self.meta);
            meta.last_checkpoint_at = crate::sink::now_rfc3339();
            let len = meta.completed_tiles.len();
            let inline_end = self.inline_end.min(len);
            let inline_start = self.inline_start.min(inline_end);
            let inline = meta.completed_tiles[inline_start..inline_end].to_vec();
            let delta = meta.completed_tiles[(*cursor).min(len)..len].to_vec();
            let header_meta = JobMetadata {
                schema_version: meta.schema_version.clone(),
                plan_hash: meta.plan_hash.clone(),
                completed_tiles: inline,
                levels_completed: meta.levels_completed.clone(),
                started_at: meta.started_at.clone(),
                last_checkpoint_at: meta.last_checkpoint_at.clone(),
                content_format: meta.content_format,
            };
            (header_meta, delta, len)
        };

        self.sink.sync_pending().map_err(sink_err_to_resume)?;

        let records = self.sink.seed_records(&delta);
        crate::seed_log::append(
            &self.root,
            &header_meta.plan_hash,
            &records,
            &crate::resume::RealDurability,
        )
        .map_err(ResumeError::from)?;
        crate::resume::append_segments(&self.root, &delta, &crate::resume::RealDurability)
            .map_err(ResumeError::from)?;
        JobCheckpoint::save(&self.root, &header_meta).map_err(ResumeError::from)?;
        *cursor = new_cursor;
        Ok(())
    }
}

fn sink_err_to_resume(err: SinkError) -> ResumeError {
    match err {
        SinkError::Io(io) => ResumeError::Io(io),
        other => ResumeError::Io(std::io::Error::other(other.to_string())),
    }
}

pub(crate) fn promote_sink_error(err: SinkError) -> EngineError {
    match err {
        SinkError::ChecksumMismatch {
            tile_rel_path,
            expected,
            got,
        } => {
            let tile =
                parse_tile_rel_path(&tile_rel_path).unwrap_or_else(|| TileCoord::new(0, 0, 0));
            EngineError::ChecksumMismatch {
                tile,
                expected,
                got,
            }
        }
        SinkError::Checkpoint(e) => EngineError::ResumeFailed(e),
        other => EngineError::Sink(other),
    }
}

pub(crate) fn catch_worker_panic<T>(
    body: impl FnOnce() -> Result<T, EngineError>,
) -> Result<T, EngineError> {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(body)) {
        Ok(result) => result,
        Err(_) => Err(EngineError::WorkerPanic),
    }
}

fn parse_tile_rel_path(rel: &str) -> Option<TileCoord> {
    let normalized = rel.replace('\\', "/");
    let no_ext = normalized
        .rsplit_once('.')
        .map(|(s, _)| s)
        .unwrap_or(&normalized);
    let parts: Vec<&str> = no_ext.split('/').collect();
    match parts.as_slice() {
        [level, last] => {
            let level: u32 = level.parse().ok()?;
            let (col, row) = last.split_once('_')?;
            let col: u32 = col.parse().ok()?;
            let row: u32 = row.parse().ok()?;
            Some(TileCoord::new(level, col, row))
        }
        [level, col, row] => {
            let level: u32 = level.parse().ok()?;
            let col: u32 = col.parse().ok()?;
            let row: u32 = row.parse().ok()?;
            Some(TileCoord::new(level, col, row))
        }
        _ => None,
    }
}

fn coord_for_manifest_rel(plan: &PyramidPlan, rel: &str) -> TileCoord {
    let normalized = rel.replace('\\', "/");
    let exts = crate::sink::TileFormat::candidate_extensions();
    for coord in plan.tile_coords() {
        for ext in &exts {
            if plan.tile_path(coord, ext).is_some_and(|p| p == normalized) {
                return coord;
            }
        }
    }
    parse_tile_rel_path(rel).unwrap_or_else(|| TileCoord::new(0, 0, 0))
}

pub(crate) fn resolve_checkpoint_root(cfg: &EngineConfig, sink: &dyn TileSink) -> Option<PathBuf> {
    cfg.checkpoint_root
        .clone()
        .or_else(|| sink.checkpoint_root().map(|p| p.to_path_buf()))
}

pub(crate) fn cp_for_sink<'a>(
    sink: &'a dyn TileSink,
    plan: &PyramidPlan,
    config: &EngineConfig,
    completed_tiles: Vec<TileCoord>,
    levels_completed: Vec<u32>,
) -> Option<CheckpointState<'a>> {
    let root = resolve_checkpoint_root(config, sink)?;
    let now = crate::sink::now_rfc3339();
    let contract = crate::resume::PlanContract::from_engine(config, sink);
    let meta = JobMetadata {
        schema_version: SCHEMA_VERSION.to_string(),
        plan_hash: compute_plan_hash(plan, &contract),
        completed_tiles,
        levels_completed,
        started_at: now.clone(),
        last_checkpoint_at: now,
        content_format: contract.format,
    };
    Some(CheckpointState::new(
        root,
        meta,
        plan,
        config.checkpoint_every,
        sink,
    ))
}

pub fn raster_verify(
    source: &Raster,
    plan: &PyramidPlan,
    sink: &dyn TileSink,
    config: &EngineConfig,
    observer: &dyn EngineObserver,
) -> Result<EngineResult, EngineError> {
    let started = Instant::now();
    let root_buf =
        resolve_checkpoint_root(config, sink).ok_or(EngineError::VerifyRequiresOnDiskSink)?;
    let root = root_buf.as_path();

    if let Some(meta) = JobCheckpoint::load(root)?
        && let Err(current) = crate::resume::verify_checkpoint_contract(&meta, plan, config, sink)
    {
        return Err(EngineError::PlanHashMismatch {
            expected: current,
            actual: meta.plan_hash,
        });
    }

    let candidate_exts: Vec<&'static str> = match sink.content_format() {
        Some(fmt) => fmt.extensions().to_vec(),
        None => crate::sink::TileFormat::candidate_extensions(),
    };

    for coord in plan.tile_coords() {
        let mut found: Option<std::path::PathBuf> = None;
        for ext in &candidate_exts {
            if let Some(rel) = plan.tile_path(coord, ext) {
                let abs = root.join(&rel);
                if abs.is_file() {
                    found = Some(abs);
                    break;
                }
            }
        }
        match found {
            Some(_abs) => {}
            None => {
                return Err(EngineError::Sink(SinkError::Other(format!(
                    "Verify: missing tile for coord {:?}",
                    coord
                ))));
            }
        }
    }

    if let Some(manifest) = read_manifest(root)
        && let Some(checksums) = manifest.get("checksums")
        && let (Some(algo_str), Some(per_tile)) = (
            checksums.get("algo").and_then(|v| v.as_str()),
            checksums.get("per_tile").and_then(|v| v.as_object()),
        )
    {
        let algo = crate::manifest::ChecksumAlgo::from_manifest_str(algo_str).ok_or_else(|| {
            EngineError::Sink(SinkError::Other(format!(
                "Verify: unknown checksum algorithm {algo_str:?} in manifest"
            )))
        })?;
        {
            let blank_refs = manifest.get("blank_references").and_then(|v| v.as_object());
            for (rel, expected) in per_tile {
                let expected_s = match expected.as_str() {
                    Some(s) => s,
                    None => continue,
                };
                let abs = match crate::checksum::safe_manifest_join(root, rel) {
                    Some(p) => p,
                    None => {
                        return Err(EngineError::Sink(SinkError::Other(format!(
                            "Verify: manifest tile path escapes checkpoint root: {rel}"
                        ))));
                    }
                };
                let got = match crate::checksum::hash_file(&abs, algo) {
                    Ok(g) => g,
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                        if blank_refs.is_some_and(|m| m.contains_key(rel)) {
                            continue;
                        }
                        return Err(EngineError::Sink(SinkError::MissingTile {
                            tile_rel_path: rel.clone(),
                        }));
                    }
                    Err(e) => return Err(EngineError::Sink(SinkError::Io(e))),
                };
                if !got.eq_ignore_ascii_case(expected_s) {
                    return Err(EngineError::ChecksumMismatch {
                        tile: coord_for_manifest_rel(plan, rel),
                        expected: expected_s.to_string(),
                        got,
                    });
                }
            }
        }
    }

    let bg = config.background_rgb;

    let blank_ref_paths: std::collections::HashSet<String> = read_manifest(root)
        .and_then(|m| {
            m.get("blank_references")
                .and_then(|v| v.as_object())
                .map(|o| o.keys().cloned().collect())
        })
        .unwrap_or_default();

    let current = if plan.centre && (plan.centre_offset_x > 0 || plan.centre_offset_y > 0) {
        embed_in_canvas(source, plan, bg)?
    } else {
        source.clone()
    };

    crate::level_walk::walk_levels_down::<EngineError, _, _, _, _>(
        current,
        plan.levels.len(),
        |_| Ok(()),
        |_, prev| Ok(resize::downscale_half(&prev)?),
        |level_idx, current| {
            let level = &plan.levels[level_idx];
            observer.on_event(EngineEvent::LevelStarted {
                level: level.level,
                width: level.width,
                height: level.height,
                tile_count: level.tile_count(),
            });
            for row in 0..level.rows {
                for col in 0..level.cols {
                    let coord = TileCoord::new(level_idx as u32, col, row);
                    observer.on_event(EngineEvent::tile_completed(coord));
                    let expected = extract_tile(current, plan, coord, bg)?;
                    let expected_bytes = expected.data();

                    let mut found: Option<(std::path::PathBuf, String)> = None;
                    for ext in &candidate_exts {
                        if let Some(rel) = plan.tile_path(coord, ext) {
                            let abs = root.join(&rel);
                            if abs.is_file() {
                                found = Some((abs, (*ext).to_string()));
                                break;
                            }
                        }
                    }
                    let (abs, ext) = match found {
                        Some(f) => f,
                        None => {
                            return Err(EngineError::Sink(SinkError::Other(format!(
                                "Verify: missing tile for coord {:?}",
                                coord
                            ))));
                        }
                    };

                    let on_disk =
                        std::fs::read(&abs).map_err(|e| EngineError::Sink(SinkError::Io(e)))?;

                    if ext == "raw" {
                        if on_disk.len() == 1 && on_disk[0] == crate::sink::BLANK_TILE_MARKER {
                            let is_dedupe_ref = plan
                                .tile_path(coord, &ext)
                                .is_some_and(|rel| blank_ref_paths.contains(&rel));
                            if !is_dedupe_ref && !regenerated_tile_matches_marker(&expected, config)
                            {
                                return Err(EngineError::ChecksumMismatch {
                                    tile: coord,
                                    expected: "blank tile (placeholder marker)".to_string(),
                                    got: "regenerated tile is not blank".to_string(),
                                });
                            }
                        } else if on_disk != expected_bytes {
                            return Err(EngineError::ChecksumMismatch {
                                tile: coord,
                                expected: format!("{} bytes (raw)", expected_bytes.len()),
                                got: format!(
                                    "{} bytes on disk differ from regenerated tile",
                                    on_disk.len()
                                ),
                            });
                        }
                    }
                }
            }
            observer.on_event(EngineEvent::LevelCompleted {
                level: level.level,
                tiles_produced: level.tile_count(),
            });
            Ok(())
        },
    )?;

    observer.on_event(EngineEvent::Finished {
        total_tiles: plan.total_tile_count(),
        levels: plan.levels.len() as u32,
    });

    Ok(EngineResult {
        tiles_produced: 0,
        tiles_skipped: 0,
        levels_processed: plan.levels.len() as u32,
        peak_memory_bytes: 0,
        bytes_read: 0,
        bytes_written: 0,
        retry_count: 0,
        queue_pressure_peak: 0,
        duration: started.elapsed(),
        stage_durations: StageDurations::default(),
        skipped_due_to_failure: 0,
        tile_evidence: None,
    })
}

fn read_manifest(root: &std::path::Path) -> Option<serde_json::Value> {
    if let (Some(parent), Some(stem)) = (root.parent(), root.file_name()) {
        let mut name = stem.to_os_string();
        name.push(".manifest.json");
        let sibling = parent.join(name);
        if let Ok(bytes) = std::fs::read(&sibling)
            && let Ok(v) = serde_json::from_slice::<serde_json::Value>(&bytes)
        {
            return Some(v);
        }
    }
    let inside = root.join("manifest.json");
    if let Ok(bytes) = std::fs::read(&inside) {
        return serde_json::from_slice::<serde_json::Value>(&bytes).ok();
    }
    None
}

pub(crate) fn wipe_directory(dir: &std::path::Path) -> std::io::Result<()> {
    if !dir.exists() {
        std::fs::create_dir_all(dir)?;
        return Ok(());
    }
    if !dir.is_dir() {
        return Ok(());
    }

    let mut has_foreign = false;
    let mut owned = false;
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        if entry.file_name() == crate::resume::LOCK_FILENAME {
            continue;
        }
        has_foreign = true;
        if entry.file_name() == crate::resume::CHECKPOINT_FILENAME {
            owned = true;
            break;
        }
    }
    if has_foreign && !owned {
        return Err(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            format!(
                "refusing to Overwrite-wipe {}: directory is not empty and holds no {} marker",
                dir.display(),
                crate::resume::CHECKPOINT_FILENAME
            ),
        ));
    }

    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        if entry.file_name() == crate::resume::LOCK_FILENAME {
            continue;
        }
        let p = entry.path();
        if p.is_dir() {
            let _ = std::fs::remove_dir_all(&p);
        } else {
            let _ = std::fs::remove_file(&p);
        }
    }
    Ok(())
}

fn embed_in_canvas(
    source: &Raster,
    plan: &PyramidPlan,
    background_rgb: [u8; 3],
) -> Result<Raster, RasterError> {
    let cw = plan.canvas_width;
    let ch = plan.canvas_height;
    let bpp = source.format().bytes_per_pixel();
    let mut canvas = make_background_tile(cw, ch, bpp, background_rgb);

    let ox = plan.centre_offset_x as usize;
    let oy = plan.centre_offset_y as usize;
    let iw = source.width() as usize;
    let src_stride = iw * bpp;
    let dst_stride = cw as usize * bpp;

    for row in 0..source.height() as usize {
        let src_start = row * src_stride;
        let dst_start = (row + oy) * dst_stride + ox * bpp;
        canvas[dst_start..dst_start + src_stride]
            .copy_from_slice(&source.data()[src_start..src_start + src_stride]);
    }

    Raster::new(cw, ch, source.format(), canvas)
}

fn extract_and_emit_level(
    raster: &Raster,
    plan: &PyramidPlan,
    level: u32,
    sink: &dyn TileSink,
    config: &EngineConfig,
    observer: &dyn EngineObserver,
    ctx: &EmitContext,
) -> Result<(u64, u64), EngineError> {
    let level_plan = &plan.levels[level as usize];
    let blank_strategy = config.blank_tile_strategy;

    if config.concurrency == 0 {
        let mut count = 0u64;
        let mut skipped = 0u64;
        for row in 0..level_plan.rows {
            for col in 0..level_plan.cols {
                config.check_cancelled()?;
                let coord = TileCoord::new(level, col, row);
                let extract_start = Instant::now();
                let tile_raster = extract_tile(raster, plan, coord, config.background_rgb)?;
                ctx.stage_extract
                    .fetch_add(extract_start.elapsed().as_nanos() as u64, Ordering::Relaxed);
                if config.skip_blanks && is_blank_tile(&tile_raster) {
                    skipped += 1;
                    continue;
                }
                let blank = blank_for_output(&tile_raster, blank_strategy, config.dedupe_strategy);
                if blank {
                    skipped += 1;
                }
                let tile_bytes = tile_raster.data().len() as u64;
                let tile = Tile {
                    coord,
                    raster: tile_raster,
                    blank,
                };
                #[cfg(feature = "tracing")]
                let _tile_span = tracing::info_span!(
                    target: "libviprs",
                    "tile",
                    x = coord.col,
                    y = coord.row,
                    level = coord.level,
                )
                .entered();
                let sink_start = Instant::now();
                match sink.write_tile(&tile) {
                    Ok(()) => {
                        ctx.stage_sink
                            .fetch_add(sink_start.elapsed().as_nanos() as u64, Ordering::Relaxed);
                        ctx.bytes_written.fetch_add(tile_bytes, Ordering::Relaxed);
                    }
                    Err(e) => {
                        ctx.stage_sink
                            .fetch_add(sink_start.elapsed().as_nanos() as u64, Ordering::Relaxed);
                        config.check_cancelled()?;
                        match &config.failure_policy {
                            FailurePolicy::RetryThenSkip(_) => {
                                sink.note_sink_skipped();
                                observer.on_event(EngineEvent::tile_failed(coord, e.to_string()));
                                continue;
                            }
                            _ => return Err(promote_sink_error(e)),
                        }
                    }
                }
                observer.on_event(EngineEvent::tile_completed(coord));
                count += 1;
            }
        }
        let _ = ctx.queue_pressure_peak.fetch_max(1, Ordering::Relaxed);
        Ok((count, skipped))
    } else {
        extract_and_emit_parallel(raster, plan, level, sink, config, observer, ctx)
    }
}

#[allow(clippy::too_many_arguments)]
fn run_levels_tile_id_order(
    top: Raster,
    plan: &PyramidPlan,
    sink: &dyn TileSink,
    config: &EngineConfig,
    observer: &dyn EngineObserver,
    ctx: &EmitContext,
    tracker: &MemoryTracker,
    stage_resize: &AtomicU64,
) -> Result<(u64, u64), EngineError> {
    let levels = plan.levels.len();
    if levels == 0 {
        tracker.dealloc(top.data().len() as u64);
        return Ok((0, 0));
    }

    let mut rasters: Vec<Option<Raster>> = (0..levels).map(|_| None).collect();
    let last = crate::level_walk::walk_levels_down::<EngineError, _, _, _, _>(
        top,
        levels,
        |_| {
            config.check_cancelled()?;
            Ok(())
        },
        |level_idx, prev| {
            let resize_start = Instant::now();
            let next = resize::downscale_half(&prev)?;
            stage_resize.fetch_add(resize_start.elapsed().as_nanos() as u64, Ordering::Relaxed);
            tracker.alloc(next.data().len() as u64);
            rasters[level_idx + 1] = Some(prev);
            Ok(next)
        },
        |_, _| Ok(()),
    )?;
    rasters[0] = Some(last);

    let mut tiles_produced = 0u64;
    let mut tiles_skipped = 0u64;
    for (level_idx, slot) in rasters.iter_mut().enumerate() {
        config.check_cancelled()?;
        let level = &plan.levels[level_idx];
        #[cfg(feature = "tracing")]
        let _level_span = tracing::info_span!(
            target: "libviprs",
            "level",
            level_index = level.level
        )
        .entered();
        observer.on_event(EngineEvent::LevelStarted {
            level: level.level,
            width: level.width,
            height: level.height,
            tile_count: level.tile_count(),
        });

        let raster = slot
            .take()
            .expect("the cascade fills every level exactly once");
        let (level_tiles, level_skipped) = extract_and_emit_level_ordered(
            &raster,
            plan,
            level_idx as u32,
            sink,
            config,
            observer,
            ctx,
        )?;
        tiles_produced += level_tiles;
        tiles_skipped += level_skipped;

        let freed = raster.data().len() as u64;
        drop(raster);
        tracker.dealloc(freed);

        observer.on_event(EngineEvent::LevelCompleted {
            level: level.level,
            tiles_produced: level_tiles,
        });
    }
    Ok((tiles_produced, tiles_skipped))
}

fn tile_id_order_key(coord: TileCoord) -> u64 {
    u8::try_from(coord.level)
        .ok()
        .and_then(|z| crate::pmtiles::zxy_to_tileid(z, coord.col, coord.row).ok())
        .unwrap_or(u64::MAX)
}

fn extract_and_emit_level_ordered(
    raster: &Raster,
    plan: &PyramidPlan,
    level: u32,
    sink: &dyn TileSink,
    config: &EngineConfig,
    observer: &dyn EngineObserver,
    ctx: &EmitContext,
) -> Result<(u64, u64), EngineError> {
    let level_plan = &plan.levels[level as usize];
    let mut coords: Vec<TileCoord> = (0..level_plan.rows)
        .flat_map(|row| (0..level_plan.cols).map(move |col| TileCoord::new(level, col, row)))
        .collect();
    if coords.is_empty() {
        return Ok((0, 0));
    }
    coords.sort_by_key(|coord| tile_id_order_key(*coord));

    let blank_strategy = config.blank_tile_strategy;
    let dedupe_strategy = config.dedupe_strategy;
    let concurrency = config.concurrency.max(1).min(coords.len());
    let per_worker = config.buffer_size.div_ceil(concurrency).max(1);

    let mut senders = Vec::with_capacity(concurrency);
    let mut receivers = Vec::with_capacity(concurrency);
    for _ in 0..concurrency {
        let (tx, rx) = crate::sync_queue::bounded::<Result<Tile, EngineError>>(per_worker);
        senders.push(tx);
        receivers.push(rx);
    }

    let in_flight = Arc::new(AtomicU32::new(0));
    let stage_extract: &AtomicU64 = ctx.stage_extract;
    let queue_peak: &AtomicU32 = ctx.queue_pressure_peak;
    let coords = &coords;

    std::thread::scope(|s| {
        for (worker, tx) in senders.into_iter().enumerate() {
            let in_flight = Arc::clone(&in_flight);
            let bg = config.background_rgb;
            s.spawn(move || {
                for coord in coords.iter().skip(worker).step_by(concurrency).copied() {
                    if config.check_cancelled().is_err() {
                        break;
                    }
                    let extract_start = Instant::now();
                    let result = catch_worker_panic(|| {
                        extract_tile(raster, plan, coord, bg)
                            .map(|tile_raster| {
                                let blank =
                                    blank_for_output(&tile_raster, blank_strategy, dedupe_strategy);
                                Tile {
                                    coord,
                                    raster: tile_raster,
                                    blank,
                                }
                            })
                            .map_err(EngineError::from)
                    });
                    stage_extract
                        .fetch_add(extract_start.elapsed().as_nanos() as u64, Ordering::Relaxed);

                    let cur = in_flight.fetch_add(1, Ordering::Relaxed) + 1;
                    let _ = queue_peak.fetch_max(cur, Ordering::Relaxed);

                    if tx.send(result).is_err() {
                        in_flight.fetch_sub(1, Ordering::Relaxed);
                        break;
                    }
                }
            });
        }

        let mut count = 0u64;
        let mut skipped = 0u64;
        for index in 0..coords.len() {
            config.check_cancelled()?;
            let Some(result) = receivers[index % concurrency].recv() else {
                break;
            };
            in_flight.fetch_sub(1, Ordering::Relaxed);
            let consumed = consume_one_tile(result?, sink, config, observer, ctx)?;
            count += u64::from(consumed.counted);
            skipped += u64::from(consumed.skipped);
        }
        Ok((count, skipped))
    })
}

pub(crate) fn is_blank_for_strategy(raster: &Raster, strategy: BlankTileStrategy) -> bool {
    match strategy {
        BlankTileStrategy::Emit => false,
        BlankTileStrategy::Placeholder => is_blank_tile(raster),
        BlankTileStrategy::PlaceholderWithTolerance { max_channel_delta } => {
            is_blank_tile_with_tolerance(raster, max_channel_delta)
        }
    }
}

fn blank_for_output(
    raster: &Raster,
    blank_strategy: BlankTileStrategy,
    dedupe: Option<crate::dedupe::DedupeStrategy>,
) -> bool {
    if is_blank_for_strategy(raster, blank_strategy) {
        return true;
    }
    let dedupe_collapses_blanks = matches!(
        dedupe,
        Some(crate::dedupe::DedupeStrategy::Blanks)
            | Some(crate::dedupe::DedupeStrategy::All { .. })
    );
    dedupe_collapses_blanks && is_blank_tile(raster)
}

fn extract_and_emit_parallel(
    raster: &Raster,
    plan: &PyramidPlan,
    level: u32,
    sink: &dyn TileSink,
    config: &EngineConfig,
    observer: &dyn EngineObserver,
    ctx: &EmitContext,
) -> Result<(u64, u64), EngineError> {
    let level_plan = &plan.levels[level as usize];
    let total_tiles = level_plan.tile_count();

    if total_tiles == 0 {
        return Ok((0, 0));
    }

    let blank_strategy = config.blank_tile_strategy;
    let dedupe_strategy = config.dedupe_strategy;

    let (tx, rx) = crate::sync_queue::bounded::<Result<Tile, EngineError>>(config.buffer_size);
    let in_flight = Arc::new(AtomicU32::new(0));

    let coords: Vec<TileCoord> = (0..level_plan.rows)
        .flat_map(|row| (0..level_plan.cols).map(move |col| TileCoord::new(level, col, row)))
        .collect();

    if coords.is_empty() {
        return Ok((0, 0));
    }

    let concurrency = config.concurrency.min(coords.len());
    let chunk_size = coords.len().div_ceil(concurrency);

    let stage_extract: &AtomicU64 = ctx.stage_extract;
    let queue_peak: &AtomicU32 = ctx.queue_pressure_peak;

    std::thread::scope(|s| {
        for chunk in coords.chunks(chunk_size) {
            let tx = tx.clone();
            let in_flight = Arc::clone(&in_flight);
            let chunk = chunk.to_vec();
            let bg = config.background_rgb;

            s.spawn(move || {
                for coord in chunk {
                    if config.check_cancelled().is_err() {
                        break;
                    }
                    let extract_start = Instant::now();
                    let result = catch_worker_panic(|| {
                        extract_tile(raster, plan, coord, bg)
                            .map(|tile_raster| {
                                let blank =
                                    blank_for_output(&tile_raster, blank_strategy, dedupe_strategy);
                                Tile {
                                    coord,
                                    raster: tile_raster,
                                    blank,
                                }
                            })
                            .map_err(EngineError::from)
                    });
                    stage_extract
                        .fetch_add(extract_start.elapsed().as_nanos() as u64, Ordering::Relaxed);

                    let cur = in_flight.fetch_add(1, Ordering::Relaxed) + 1;
                    let _ = queue_peak.fetch_max(cur, Ordering::Relaxed);

                    let send_failed = tx.send(result).is_err();
                    if send_failed {
                        in_flight.fetch_sub(1, Ordering::Relaxed);
                        break;
                    }
                }
            });
        }
        drop(tx);

        let mut count = 0u64;
        let mut skipped = 0u64;
        for result in rx {
            in_flight.fetch_sub(1, Ordering::Relaxed);
            config.check_cancelled()?;
            let consumed = consume_one_tile(result?, sink, config, observer, ctx)?;
            count += u64::from(consumed.counted);
            skipped += u64::from(consumed.skipped);
        }
        Ok((count, skipped))
    })
}

struct Consumed {
    counted: bool,
    skipped: bool,
}

fn consume_one_tile(
    tile: Tile,
    sink: &dyn TileSink,
    config: &EngineConfig,
    observer: &dyn EngineObserver,
    ctx: &EmitContext,
) -> Result<Consumed, EngineError> {
    let coord = tile.coord;
    if config.skip_blanks && is_blank_tile(&tile.raster) {
        return Ok(Consumed {
            counted: false,
            skipped: true,
        });
    }
    let blank = tile.blank;
    let tile_bytes = tile.raster.data().len() as u64;
    #[cfg(feature = "tracing")]
    let _tile_span = tracing::info_span!(
        target: "libviprs",
        "tile",
        x = coord.col,
        y = coord.row,
        level = coord.level,
    )
    .entered();
    let sink_start = Instant::now();
    match sink.write_tile(&tile) {
        Ok(()) => {
            ctx.stage_sink
                .fetch_add(sink_start.elapsed().as_nanos() as u64, Ordering::Relaxed);
            ctx.bytes_written.fetch_add(tile_bytes, Ordering::Relaxed);
        }
        Err(e) => {
            ctx.stage_sink
                .fetch_add(sink_start.elapsed().as_nanos() as u64, Ordering::Relaxed);
            config.check_cancelled()?;
            match &config.failure_policy {
                FailurePolicy::RetryThenSkip(_) => {
                    sink.note_sink_skipped();
                    observer.on_event(EngineEvent::tile_failed(coord, e.to_string()));
                    return Ok(Consumed {
                        counted: false,
                        skipped: blank,
                    });
                }
                _ => return Err(promote_sink_error(e)),
            }
        }
    }
    observer.on_event(EngineEvent::tile_completed(coord));
    Ok(Consumed {
        counted: true,
        skipped: blank,
    })
}

fn make_background_tile(width: u32, height: u32, bpp: usize, background_rgb: [u8; 3]) -> Vec<u8> {
    let mut padded = vec![0u8; width as usize * height as usize * bpp];
    let bg_pixel: Vec<u8> = match bpp {
        1 => vec![background_rgb[0]],
        3 => background_rgb.to_vec(),
        4 => vec![background_rgb[0], background_rgb[1], background_rgb[2], 255],
        _ => vec![background_rgb[0]; bpp],
    };
    for pixel in padded.chunks_exact_mut(bpp) {
        pixel.copy_from_slice(&bg_pixel);
    }
    padded
}

fn extract_tile(
    raster: &Raster,
    plan: &PyramidPlan,
    coord: TileCoord,
    background_rgb: [u8; 3],
) -> Result<Raster, RasterError> {
    let rect = plan
        .tile_rect(coord)
        .expect("tile_rect returned None for valid coord");

    let ts = plan.tile_size;
    let bpp = raster.format().bytes_per_pixel();

    if plan.layout == crate::planner::Layout::Google {
        let rw = raster.width();
        let rh = raster.height();

        let inter_right = (rect.x + rect.width).min(rw);
        let inter_bottom = (rect.y + rect.height).min(rh);

        if rect.x >= rw || rect.y >= rh {
            let padded = make_background_tile(ts, ts, bpp, background_rgb);
            let mut tile = Raster::new(ts, ts, raster.format(), padded)?;
            tile.carry_meta_from(raster);
            return Ok(tile);
        }

        let inter_w = inter_right - rect.x;
        let inter_h = inter_bottom - rect.y;

        if inter_w == ts && inter_h == ts {
            return raster.extract(rect.x, rect.y, ts, ts);
        }

        let content = raster.extract(rect.x, rect.y, inter_w, inter_h)?;
        let mut padded = make_background_tile(ts, ts, bpp, background_rgb);
        let src_stride = inter_w as usize * bpp;
        let dst_stride = ts as usize * bpp;
        for row in 0..inter_h as usize {
            let src_start = row * src_stride;
            let dst_start = row * dst_stride;
            padded[dst_start..dst_start + src_stride]
                .copy_from_slice(&content.data()[src_start..src_start + src_stride]);
        }
        let mut tile = Raster::new(ts, ts, raster.format(), padded)?;
        tile.carry_meta_from(raster);
        return Ok(tile);
    }

    let content = raster.extract(rect.x, rect.y, rect.width, rect.height)?;

    if plan.overlap == 0 && (content.width() < ts || content.height() < ts) {
        let mut padded = make_background_tile(ts, ts, bpp, background_rgb);

        let src_stride = content.width() as usize * bpp;
        let dst_stride = ts as usize * bpp;
        for row in 0..content.height() as usize {
            let src_start = row * src_stride;
            let dst_start = row * dst_stride;
            padded[dst_start..dst_start + src_stride]
                .copy_from_slice(&content.data()[src_start..src_start + src_stride]);
        }

        let mut tile = Raster::new(ts, ts, content.format(), padded)?;
        tile.carry_meta_from(&content);
        Ok(tile)
    } else {
        Ok(content)
    }
}

pub fn is_blank_tile(raster: &Raster) -> bool {
    let data = raster.data();
    let bpp = raster.format().bytes_per_pixel();
    if data.len() <= bpp {
        return true;
    }
    let first_pixel = &data[..bpp];
    data.chunks(bpp).all(|px| px == first_pixel)
}

pub fn is_blank_tile_with_tolerance(raster: &Raster, max_channel_delta: u8) -> bool {
    if max_channel_delta == 0 {
        return is_blank_tile(raster);
    }
    let data = raster.data();
    let bpp = raster.format().bytes_per_pixel();
    if data.len() <= bpp {
        return true;
    }
    let first_pixel = &data[..bpp];
    data.chunks(bpp).all(|px| {
        px.iter().zip(first_pixel.iter()).all(|(a, b)| {
            let d = a.abs_diff(*b);
            d <= max_channel_delta
        })
    })
}

pub(crate) fn regenerated_tile_matches_marker(expected: &Raster, config: &EngineConfig) -> bool {
    match config.blank_tile_strategy {
        BlankTileStrategy::Placeholder | BlankTileStrategy::Emit => is_blank_tile(expected),
        BlankTileStrategy::PlaceholderWithTolerance { max_channel_delta } => {
            is_blank_tile_with_tolerance(expected, max_channel_delta)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::observe::CollectingObserver;
    use crate::pixel::PixelFormat;
    use crate::planner::{Layout, PyramidPlanner};
    use crate::sink::MemorySink;

    #[test]
    #[cfg_attr(miri, ignore)]
    fn checkpoint_flush_io_is_bounded_per_flush() {
        use crate::resume::{CHECKPOINT_FILENAME, JobCheckpoint, JobMetadata};

        let dir = tempfile::tempdir().unwrap();
        let plan = PyramidPlanner::new(64, 64, 32, 0, Layout::DeepZoom)
            .unwrap()
            .plan();
        let meta = JobMetadata::new("deadbeef".to_string(), "1970-01-01T00:00:00Z".into());
        let sink = MemorySink::new();
        let cp = CheckpointState::new(dir.path().to_path_buf(), meta, &plan, 1, &sink);

        let header = dir.path().join(CHECKPOINT_FILENAME);

        cp.mark_tile_completed(TileCoord::new(0, 0, 0)).unwrap();
        let size_after_few = std::fs::metadata(&header).unwrap().len();

        for i in 0..5_000u32 {
            cp.mark_tile_completed(TileCoord::new(0, i % 2, i / 2))
                .unwrap();
        }
        let size_after_many = std::fs::metadata(&header).unwrap().len();

        assert!(
            size_after_many <= size_after_few + 512,
            "per-flush checkpoint I/O is unbounded: header grew from {size_after_few} to \
             {size_after_many} bytes as completed-tile count increased"
        );

        let loaded = JobCheckpoint::load(dir.path()).unwrap().unwrap();
        assert!(loaded.completed_tiles.len() >= 5_000);
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn flush_syncs_sink_before_certifying_delta() {
        use crate::resume::{JobCheckpoint, JobMetadata};
        use crate::sink::{SinkError, Tile, TileSink};
        use std::sync::Mutex;

        struct FrameProbeSink {
            segments_path: std::path::PathBuf,
            observed: Mutex<Vec<usize>>,
        }
        impl TileSink for FrameProbeSink {
            fn write_tile(&self, _tile: &Tile) -> Result<(), SinkError> {
                Ok(())
            }
            fn sync_pending(&self) -> Result<(), SinkError> {
                let frames = crate::resume::count_segment_frames(&self.segments_path).unwrap_or(0);
                self.observed.lock().unwrap().push(frames);
                Ok(())
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let plan = PyramidPlanner::new(64, 64, 32, 0, Layout::DeepZoom)
            .unwrap()
            .plan();
        let meta = JobMetadata::new("deadbeef".to_string(), "1970-01-01T00:00:00Z".into());
        let sink = FrameProbeSink {
            segments_path: JobCheckpoint::segments_path(dir.path()),
            observed: Mutex::new(Vec::new()),
        };
        let cp = CheckpointState::new(dir.path().to_path_buf(), meta, &plan, 1, &sink);

        cp.mark_tile_completed(TileCoord::new(0, 0, 0)).unwrap();
        cp.mark_tile_completed(TileCoord::new(0, 1, 0)).unwrap();
        cp.mark_tile_completed(TileCoord::new(0, 0, 1)).unwrap();

        let observed = sink.observed.lock().unwrap().clone();
        assert!(
            !observed.is_empty(),
            "the durability barrier was never invoked during flush (issue #273)"
        );
        assert_eq!(
            observed,
            vec![0, 1, 2],
            "each durability barrier must run before its delta is appended to the \
             segment log; observed frame counts at barrier time: {observed:?}"
        );

        let loaded = JobCheckpoint::load(dir.path()).unwrap().unwrap();
        assert_eq!(loaded.completed_tiles.len(), 3);
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn poisoned_checkpoint_meta_recovers_without_cascade() {
        use crate::resume::JobMetadata;

        let dir = tempfile::tempdir().unwrap();
        let plan = PyramidPlanner::new(64, 64, 32, 0, Layout::DeepZoom)
            .unwrap()
            .plan();
        let meta = JobMetadata::new("deadbeef".to_string(), "1970-01-01T00:00:00Z".into());
        let sink = MemorySink::new();
        let cp = CheckpointState::new(dir.path().to_path_buf(), meta, &plan, 0, &sink);

        cp.mark_tile_completed(TileCoord::new(0, 0, 0)).unwrap();

        let poisoned = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = cp.meta.lock().unwrap();
            panic!("worker panic while holding the checkpoint meta lock");
        }));
        assert!(poisoned.is_err());
        assert!(cp.meta.is_poisoned());

        cp.mark_tile_completed(TileCoord::new(0, 1, 0)).unwrap();
        cp.mark_level_completed(0, 1);
        let recorded = crate::poison::recover(&cp.meta).completed_tiles.len();
        assert_eq!(
            recorded, 2,
            "recovered meta must retain the pre-poison completion and accept new ones"
        );
    }

    #[test]
    fn checkpoint_failure_unifies_to_resume_failed() {
        let resume = || ResumeError::SchemaMismatch {
            expected: "1",
            found: "99".to_string(),
        };

        let monolithic: EngineError = EngineError::from(resume());
        assert!(matches!(monolithic, EngineError::ResumeFailed(_)));

        let via_sink = promote_sink_error(SinkError::Checkpoint(resume()));
        assert!(
            matches!(via_sink, EngineError::ResumeFailed(_)),
            "checkpoint failure via the sink path must promote to the same \
             EngineError::ResumeFailed variant as the monolithic path, got {via_sink:?}"
        );
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn partial_level_is_not_recorded_completed() {
        use crate::resume::JobMetadata;

        let dir = tempfile::tempdir().unwrap();
        let plan = PyramidPlanner::new(64, 64, 32, 0, Layout::DeepZoom)
            .unwrap()
            .plan();

        let level = plan
            .levels
            .iter()
            .find(|l| l.tile_count() >= 2)
            .expect("plan must contain a multi-tile level");
        let level_id = level.level;
        let total = level.tile_count();

        let meta = JobMetadata::new("deadbeef".to_string(), "1970-01-01T00:00:00Z".into());
        let sink = MemorySink::new();
        let cp = CheckpointState::new(dir.path().to_path_buf(), meta, &plan, 0, &sink);

        let mut coords = Vec::new();
        for row in 0..level.rows {
            for col in 0..level.cols {
                coords.push(TileCoord::new(level_id, col, row));
            }
        }
        let dropped = coords.pop().unwrap();
        for c in &coords {
            cp.mark_tile_completed(*c).unwrap();
        }
        assert_eq!(coords.len() as u64, total - 1);

        cp.mark_level_completed(level_id, total);
        assert!(
            !cp.meta.lock().unwrap().levels_completed.contains(&level_id),
            "level {level_id} was recorded completed while tile {dropped:?} is \
             still missing from completed_tiles — violates the levels_completed \
             invariant (issue #125)"
        );

        cp.mark_tile_completed(dropped).unwrap();
        cp.mark_level_completed(level_id, total);
        assert!(
            cp.meta.lock().unwrap().levels_completed.contains(&level_id),
            "level {level_id} has all {total} tiles recorded but was not marked completed"
        );
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn checkpoint_cadence_preserved_under_concurrency() {
        use crate::resume::JobMetadata;
        use std::sync::Barrier;
        use std::sync::atomic::AtomicU64;

        let dir = tempfile::tempdir().unwrap();
        let plan = PyramidPlanner::new(64, 64, 32, 0, Layout::DeepZoom)
            .unwrap()
            .plan();
        let meta = JobMetadata::new("deadbeef".to_string(), "1970-01-01T00:00:00Z".into());

        const EVERY: u64 = 4;
        const THREADS: u64 = 8;
        const PER_THREAD: u64 = 250_000;
        let total = THREADS * PER_THREAD;
        let expected = total / EVERY;

        let sink = MemorySink::new();
        let cp = CheckpointState::new(dir.path().to_path_buf(), meta, &plan, EVERY, &sink);
        let boundaries = AtomicU64::new(0);
        let barrier = Barrier::new(THREADS as usize);

        std::thread::scope(|s| {
            for _ in 0..THREADS {
                s.spawn(|| {
                    barrier.wait();
                    for _ in 0..PER_THREAD {
                        if cp.cadence_reached() {
                            boundaries.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                });
            }
        });

        let hit = boundaries.load(Ordering::Relaxed);
        assert_eq!(
            hit, expected,
            "flush cadence lost or duplicated under concurrent marking (issue #113): \
             {total} tiles at every={EVERY} must hit exactly {expected} flush boundaries, got {hit}"
        );
    }

    fn gradient_raster(w: u32, h: u32) -> Raster {
        let bpp = PixelFormat::Rgb8.bytes_per_pixel();
        let mut data = vec![0u8; w as usize * h as usize * bpp];
        for y in 0..h {
            for x in 0..w {
                let off = (y as usize * w as usize + x as usize) * bpp;
                data[off] = (x % 256) as u8;
                data[off + 1] = (y % 256) as u8;
                data[off + 2] = ((x + y) % 256) as u8;
            }
        }
        Raster::new(w, h, PixelFormat::Rgb8, data).unwrap()
    }

    fn solid_raster(w: u32, h: u32, val: u8) -> Raster {
        let data = vec![val; w as usize * h as usize * 3];
        Raster::new(w, h, PixelFormat::Rgb8, data).unwrap()
    }

    fn mostly_blank_raster(w: u32, h: u32, patch: u32) -> Raster {
        let bpp = PixelFormat::Rgb8.bytes_per_pixel();
        let mut data = vec![255u8; w as usize * h as usize * bpp];
        for y in 0..patch.min(h) {
            for x in 0..patch.min(w) {
                let off = (y as usize * w as usize + x as usize) * bpp;
                data[off] = (x % 256) as u8;
                data[off + 1] = (y % 256) as u8;
                data[off + 2] = ((x + y) % 256) as u8;
            }
        }
        Raster::new(w, h, PixelFormat::Rgb8, data).unwrap()
    }

    #[test]
    fn skip_blanks_emits_strictly_fewer_tiles() {
        let src = mostly_blank_raster(512, 512, 256);
        let plan = PyramidPlanner::new(512, 512, 256, 0, Layout::DeepZoom)
            .unwrap()
            .plan();

        let full_sink = MemorySink::new();
        let full = generate_pyramid_observed(
            &src,
            &plan,
            &full_sink,
            &EngineConfig::default(),
            &NoopObserver,
        )
        .unwrap();

        let skip_sink = MemorySink::new();
        let skipped = generate_pyramid_observed(
            &src,
            &plan,
            &skip_sink,
            &EngineConfig::default().skip_blanks(true),
            &NoopObserver,
        )
        .unwrap();

        assert!(
            skipped.tiles_produced < full.tiles_produced,
            "skip_blanks(true) must emit fewer tiles: got {} vs full {}",
            skipped.tiles_produced,
            full.tiles_produced,
        );
        assert!(
            skipped.tiles_skipped > 0,
            "at least one blank tile must be reported as skipped"
        );
        assert_eq!(
            skip_sink.tile_count() as u64,
            skipped.tiles_produced,
            "every produced tile must correspond to exactly one sink file under skip_blanks"
        );
        assert!(
            (skip_sink.tile_count() as u64) < full_sink.tile_count() as u64,
            "the sink must hold strictly fewer files with skip_blanks on"
        );
    }

    #[test]
    fn generate_pyramid_region_matches_direct_crop() {
        let src = gradient_raster(256, 256);
        let (left, top, width, height) = (0u32, 0u32, 100u32, 100u32);
        let plan = PyramidPlanner::new(width, height, 64, 0, Layout::DeepZoom)
            .unwrap()
            .plan();
        let config = EngineConfig::default();

        let region_sink = MemorySink::new();
        let region =
            generate_pyramid_region(&src, &plan, &region_sink, &config, left, top, width, height)
                .unwrap();

        let cropped = src.extract(left, top, width, height).unwrap();
        let direct_sink = MemorySink::new();
        let direct =
            generate_pyramid_observed(&cropped, &plan, &direct_sink, &config, &NoopObserver)
                .unwrap();

        assert_eq!(
            region.tiles_produced, direct.tiles_produced,
            "region generation must produce the same tile budget as the crop"
        );
        assert_eq!(region.tiles_produced, plan.total_tile_count());

        let region_tiles = region_sink.tiles();
        let direct_tiles = direct_sink.tiles();
        assert_eq!(region_tiles.len(), direct_tiles.len());
        for (r, d) in region_tiles.iter().zip(direct_tiles.iter()) {
            assert_eq!(r.coord, d.coord, "tile coordinates must line up");
            assert_eq!(r.width, d.width, "tile width must match the crop");
            assert_eq!(r.height, d.height, "tile height must match the crop");
            assert_eq!(r.data, d.data, "tile pixels must be identical to the crop");
        }

        let top_plan = plan.levels.last().unwrap();
        assert!(top_plan.width <= width && top_plan.height <= height);
    }

    #[test]
    fn dedupe_strategy_drives_blank_tile_collapse() {
        use crate::dedupe::DedupeStrategy;

        let src = solid_raster(512, 512, 255);
        let plan = PyramidPlanner::new(512, 512, 256, 0, Layout::DeepZoom)
            .unwrap()
            .plan();
        let total = plan.total_tile_count();
        assert!(total > 1, "need multiple tiles to demonstrate a collapse");

        for concurrency in [0usize, 4] {
            let run = |dedupe: Option<DedupeStrategy>| {
                let mut config = EngineConfig::default().with_concurrency(concurrency);
                if let Some(ds) = dedupe {
                    config = config.with_dedupe_strategy(ds);
                }
                let sink = MemorySink::new();
                let result =
                    generate_pyramid_observed(&src, &plan, &sink, &config, &NoopObserver).unwrap();
                assert_eq!(result.tiles_produced, total);
                assert_eq!(sink.tile_count() as u64, total);
                result.tiles_skipped
            };

            let skipped_none = run(None);
            assert_eq!(
                skipped_none, 0,
                "concurrency={concurrency}: without a dedupe strategy no tile should be collapsed"
            );

            let skipped_blanks = run(Some(DedupeStrategy::Blanks));
            assert_eq!(
                skipped_blanks, total,
                "concurrency={concurrency}: DedupeStrategy::Blanks must collapse every uniform tile"
            );
            assert_ne!(
                skipped_blanks, skipped_none,
                "concurrency={concurrency}: DedupeStrategy::Blanks must differ from no dedupe"
            );

            let skipped_all = run(Some(DedupeStrategy::All {
                algo: crate::manifest::ChecksumAlgo::Blake3,
            }));
            assert_eq!(
                skipped_all, total,
                "concurrency={concurrency}: DedupeStrategy::All must collapse every uniform tile"
            );
            assert_ne!(
                skipped_all, skipped_none,
                "concurrency={concurrency}: DedupeStrategy::All must differ from no dedupe"
            );
        }
    }

    #[test]
    fn retry_then_skip_emits_tile_failed_not_completed() {
        use crate::retry::{FailurePolicy, RetryPolicy};

        struct FailCoordSink {
            target: TileCoord,
        }
        impl TileSink for FailCoordSink {
            fn write_tile(&self, tile: &Tile) -> Result<(), SinkError> {
                if tile.coord == self.target {
                    Err(SinkError::Other(
                        "simulated terminal write failure".to_string(),
                    ))
                } else {
                    Ok(())
                }
            }
        }

        let src = gradient_raster(512, 512);
        let plan = PyramidPlanner::new(512, 512, 256, 0, Layout::DeepZoom)
            .unwrap()
            .plan();
        let top = (plan.levels.len() - 1) as u32;
        let target = TileCoord::new(top, 1, 1);

        for concurrency in [0usize, 4] {
            let config = EngineConfig::default()
                .with_concurrency(concurrency)
                .with_failure_policy(FailurePolicy::RetryThenSkip(RetryPolicy::fail_fast()));
            let sink = FailCoordSink { target };
            let obs = CollectingObserver::new();

            generate_pyramid_observed(&src, &plan, &sink, &config, &obs).unwrap();
            let events = obs.events();

            assert!(
                !events.iter().any(|e| matches!(
                    e,
                    EngineEvent::TileCompleted { coord, .. } if *coord == target
                )),
                "concurrency={concurrency}: dropped tile {target:?} was emitted as \
                 TileCompleted — violates issue #128"
            );

            let failed: Vec<String> = events
                .iter()
                .filter_map(|e| match e {
                    EngineEvent::TileFailed { coord, error, .. } if *coord == target => {
                        Some(error.clone())
                    }
                    _ => None,
                })
                .collect();
            assert_eq!(
                failed.len(),
                1,
                "concurrency={concurrency}: expected exactly one TileFailed for {target:?}, \
                 got {failed:?}"
            );
            assert!(
                !failed[0].is_empty(),
                "concurrency={concurrency}: TileFailed must carry a non-empty error description"
            );

            assert!(
                events.iter().any(|e| matches!(
                    e,
                    EngineEvent::TileCompleted { coord, .. }
                        if coord.level == top && *coord != target
                )),
                "concurrency={concurrency}: sibling tiles should still emit TileCompleted"
            );
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn dedupe_strategy_writes_placeholder_markers_on_disk() {
        use crate::dedupe::DedupeStrategy;
        use crate::sink::{BLANK_TILE_MARKER, FsSink, TileFormat};

        let src = solid_raster(256, 256, 255);
        let plan = PyramidPlanner::new(256, 256, 128, 0, Layout::DeepZoom)
            .unwrap()
            .plan();

        let count_marker_files = |dir: &std::path::Path| -> (usize, usize) {
            let mut markers = 0usize;
            let mut full = 0usize;
            for entry in walkdir(dir) {
                if entry.extension().and_then(|e| e.to_str()) == Some("raw") {
                    let len = std::fs::metadata(&entry).unwrap().len();
                    if len == 1 {
                        let byte = std::fs::read(&entry).unwrap()[0];
                        assert_eq!(byte, BLANK_TILE_MARKER, "1-byte tile must be the marker");
                        markers += 1;
                    } else {
                        full += 1;
                    }
                }
            }
            (markers, full)
        };

        let base = tempfile::tempdir().unwrap();
        let sink = FsSink::new(base.path().join("out"), plan.clone()).with_format(TileFormat::Raw);
        let config = EngineConfig::default();
        generate_pyramid_observed(&src, &plan, &sink, &config, &NoopObserver).unwrap();
        sink.finish().unwrap();
        let (base_markers, base_full) = count_marker_files(&base.path().join("out"));
        assert_eq!(
            base_markers, 0,
            "no dedupe must not write any 1-byte markers"
        );
        assert!(base_full > 0, "expected full raw tiles without dedupe");

        let dd = tempfile::tempdir().unwrap();
        let sink = FsSink::new(dd.path().join("out"), plan.clone()).with_format(TileFormat::Raw);
        let config = EngineConfig::default().with_dedupe_strategy(DedupeStrategy::Blanks);
        generate_pyramid_observed(&src, &plan, &sink, &config, &NoopObserver).unwrap();
        sink.finish().unwrap();
        let (dd_markers, dd_full) = count_marker_files(&dd.path().join("out"));
        assert!(
            dd_markers > 0,
            "dedupe strategy must materialise placeholder markers on disk"
        );
        assert_eq!(
            dd_full, 0,
            "every uniform tile of a solid raster must collapse to a marker under dedupe"
        );
        assert_ne!(
            dd_markers, base_markers,
            "dedupe strategy must change on-disk output versus no dedupe"
        );
    }

    fn walkdir(dir: &std::path::Path) -> Vec<std::path::PathBuf> {
        let mut out = Vec::new();
        let mut stack = vec![dir.to_path_buf()];
        while let Some(d) = stack.pop() {
            let Ok(rd) = std::fs::read_dir(&d) else {
                continue;
            };
            for entry in rd.flatten() {
                let p = entry.path();
                if p.is_dir() {
                    stack.push(p);
                } else {
                    out.push(p);
                }
            }
        }
        out
    }

    #[test]
    fn single_threaded_produces_all_tiles() {
        let src = gradient_raster(512, 512);
        let planner = PyramidPlanner::new(512, 512, 256, 0, Layout::DeepZoom).unwrap();
        let plan = planner.plan();
        let sink = MemorySink::new();
        let config = EngineConfig::default();

        let result = generate_pyramid_observed(&src, &plan, &sink, &config, &NoopObserver).unwrap();

        assert_eq!(result.tiles_produced, plan.total_tile_count());
        assert_eq!(sink.tile_count() as u64, plan.total_tile_count());
    }

    #[test]
    fn parallel_produces_all_tiles() {
        let src = gradient_raster(512, 512);
        let planner = PyramidPlanner::new(512, 512, 256, 0, Layout::DeepZoom).unwrap();
        let plan = planner.plan();
        let sink = MemorySink::new();
        let config = EngineConfig::default().with_concurrency(4);

        let result = generate_pyramid_observed(&src, &plan, &sink, &config, &NoopObserver).unwrap();

        assert_eq!(result.tiles_produced, plan.total_tile_count());
        assert_eq!(sink.tile_count() as u64, plan.total_tile_count());
    }

    #[test]
    fn all_tile_coords_present() {
        let src = gradient_raster(600, 400);
        let planner = PyramidPlanner::new(600, 400, 256, 0, Layout::DeepZoom).unwrap();
        let plan = planner.plan();
        let sink = MemorySink::new();
        let config = EngineConfig::default().with_concurrency(2);

        generate_pyramid_observed(&src, &plan, &sink, &config, &NoopObserver).unwrap();

        let tiles = sink.tiles();
        let mut coords: Vec<_> = tiles.iter().map(|t| t.coord).collect();
        coords.sort_by_key(|c| (c.level, c.row, c.col));

        let mut expected: Vec<_> = plan.tile_coords().collect();
        expected.sort_by_key(|c| (c.level, c.row, c.col));

        assert_eq!(coords, expected);
    }

    #[test]
    fn tile_dimensions_match_plan() {
        let src = gradient_raster(500, 300);
        let planner = PyramidPlanner::new(500, 300, 256, 0, Layout::DeepZoom).unwrap();
        let plan = planner.plan();
        let sink = MemorySink::new();
        let config = EngineConfig::default();

        generate_pyramid_observed(&src, &plan, &sink, &config, &NoopObserver).unwrap();

        for tile in sink.tiles() {
            let rect = plan.tile_rect(tile.coord).unwrap();
            let expected_w = if rect.width < 256 { 256 } else { rect.width };
            let expected_h = if rect.height < 256 { 256 } else { rect.height };
            assert_eq!(tile.width, expected_w, "Width mismatch at {:?}", tile.coord);
            assert_eq!(
                tile.height, expected_h,
                "Height mismatch at {:?}",
                tile.coord
            );
        }
    }

    #[test]
    fn deterministic_across_concurrency_levels() {
        let src = gradient_raster(256, 256);
        let planner = PyramidPlanner::new(256, 256, 64, 0, Layout::DeepZoom).unwrap();
        let plan = planner.plan();

        let ref_sink = MemorySink::new();
        generate_pyramid_observed(
            &src,
            &plan,
            &ref_sink,
            &EngineConfig::default(),
            &NoopObserver,
        )
        .unwrap();

        let mut ref_tiles = ref_sink.tiles();
        ref_tiles.sort_by_key(|t| (t.coord.level, t.coord.row, t.coord.col));

        for concurrency in [1, 2, 4, 8, 16] {
            let sink = MemorySink::new();
            let config = EngineConfig::default().with_concurrency(concurrency);
            generate_pyramid_observed(&src, &plan, &sink, &config, &NoopObserver).unwrap();

            let mut tiles = sink.tiles();
            tiles.sort_by_key(|t| (t.coord.level, t.coord.row, t.coord.col));

            assert_eq!(
                tiles.len(),
                ref_tiles.len(),
                "Tile count mismatch at concurrency={concurrency}"
            );

            for (ref_t, t) in ref_tiles.iter().zip(tiles.iter()) {
                assert_eq!(ref_t.coord, t.coord);
                assert_eq!(
                    ref_t.data, t.data,
                    "Tile data diverged at {:?} with concurrency={concurrency}",
                    t.coord
                );
            }
        }
    }

    #[test]
    fn levels_processed_matches_plan() {
        let src = gradient_raster(64, 64);
        let planner = PyramidPlanner::new(64, 64, 256, 0, Layout::DeepZoom).unwrap();
        let plan = planner.plan();
        let sink = MemorySink::new();

        let result =
            generate_pyramid_observed(&src, &plan, &sink, &EngineConfig::default(), &NoopObserver)
                .unwrap();
        assert_eq!(result.levels_processed, plan.level_count() as u32);
    }

    #[test]
    fn small_image_single_tile() {
        let src = gradient_raster(10, 10);
        let planner = PyramidPlanner::new(10, 10, 256, 0, Layout::DeepZoom).unwrap();
        let plan = planner.plan();
        let sink = MemorySink::new();

        let result =
            generate_pyramid_observed(&src, &plan, &sink, &EngineConfig::default(), &NoopObserver)
                .unwrap();
        assert_eq!(result.tiles_produced, plan.level_count() as u64);
    }

    #[test]
    fn backpressure_small_buffer() {
        let src = gradient_raster(512, 512);
        let planner = PyramidPlanner::new(512, 512, 128, 0, Layout::DeepZoom).unwrap();
        let plan = planner.plan();
        let sink = MemorySink::new();
        let config = EngineConfig::default()
            .with_concurrency(4)
            .with_buffer_size(1);

        let result = generate_pyramid_observed(&src, &plan, &sink, &config, &NoopObserver).unwrap();
        assert_eq!(result.tiles_produced, plan.total_tile_count());
    }

    #[test]
    fn is_blank_tile_solid() {
        let r = solid_raster(8, 8, 128);
        assert!(is_blank_tile(&r));
    }

    #[test]
    fn is_blank_tile_not_blank() {
        let mut data = vec![128u8; 8 * 8 * 3];
        data[0] = 0;
        let r = Raster::new(8, 8, PixelFormat::Rgb8, data).unwrap();
        assert!(!is_blank_tile(&r));
    }

    #[test]
    fn is_blank_tile_single_pixel() {
        let r = Raster::new(1, 1, PixelFormat::Rgb8, vec![1, 2, 3]).unwrap();
        assert!(is_blank_tile(&r));
    }

    #[test]
    fn overlap_tiles_have_correct_size() {
        let src = gradient_raster(600, 400);
        let planner = PyramidPlanner::new(600, 400, 256, 2, Layout::DeepZoom).unwrap();
        let plan = planner.plan();
        let sink = MemorySink::new();
        let config = EngineConfig::default();

        generate_pyramid_observed(&src, &plan, &sink, &config, &NoopObserver).unwrap();

        for tile in sink.tiles() {
            let rect = plan.tile_rect(tile.coord).unwrap();
            assert_eq!(tile.width, rect.width);
            assert_eq!(tile.height, rect.height);
        }
    }

    #[test]
    fn concurrent_with_slow_sink() {
        use crate::sink::SlowSink;
        use std::time::Duration;

        let src = gradient_raster(128, 128);
        let planner = PyramidPlanner::new(128, 128, 64, 0, Layout::DeepZoom).unwrap();
        let plan = planner.plan();
        let sink = SlowSink::new(Duration::from_millis(1));
        let config = EngineConfig::default()
            .with_concurrency(4)
            .with_buffer_size(2);

        let result = generate_pyramid_observed(&src, &plan, &sink, &config, &NoopObserver).unwrap();
        assert_eq!(result.tiles_produced, plan.total_tile_count());
        assert_eq!(sink.tile_count() as u64, plan.total_tile_count());
    }

    #[test]
    fn observer_receives_all_tile_events() {
        let src = gradient_raster(128, 128);
        let planner = PyramidPlanner::new(128, 128, 64, 0, Layout::DeepZoom).unwrap();
        let plan = planner.plan();
        let sink = MemorySink::new();
        let obs = CollectingObserver::new();

        generate_pyramid_observed(&src, &plan, &sink, &EngineConfig::default(), &obs).unwrap();

        let tile_events = obs
            .events()
            .iter()
            .filter(|e| matches!(e, EngineEvent::TileCompleted { .. }))
            .count();

        assert_eq!(tile_events as u64, plan.total_tile_count());
    }

    #[test]
    fn observer_receives_level_events_in_order() {
        let src = gradient_raster(64, 64);
        let planner = PyramidPlanner::new(64, 64, 256, 0, Layout::DeepZoom).unwrap();
        let plan = planner.plan();
        let sink = MemorySink::new();
        let obs = CollectingObserver::new();

        generate_pyramid_observed(&src, &plan, &sink, &EngineConfig::default(), &obs).unwrap();

        let events = obs.events();

        let level_starts: Vec<u32> = events
            .iter()
            .filter_map(|e| match e {
                EngineEvent::LevelStarted { level, .. } => Some(*level),
                _ => None,
            })
            .collect();

        let expected_levels: Vec<u32> = (0..plan.level_count() as u32).rev().collect();
        assert_eq!(level_starts, expected_levels);

        assert!(matches!(events.last(), Some(EngineEvent::Finished { .. })));
    }

    #[test]
    fn observer_finished_event_has_correct_totals() {
        let src = gradient_raster(256, 256);
        let planner = PyramidPlanner::new(256, 256, 128, 0, Layout::DeepZoom).unwrap();
        let plan = planner.plan();
        let sink = MemorySink::new();
        let obs = CollectingObserver::new();

        generate_pyramid_observed(&src, &plan, &sink, &EngineConfig::default(), &obs).unwrap();

        let events = obs.events();
        let finished = events.last().unwrap();
        match finished {
            EngineEvent::Finished {
                total_tiles,
                levels,
            } => {
                assert_eq!(*total_tiles, plan.total_tile_count());
                assert_eq!(*levels, plan.level_count() as u32);
            }
            _ => panic!("Last event should be Finished"),
        }
    }

    #[test]
    fn observer_works_with_concurrency() {
        let src = gradient_raster(256, 256);
        let planner = PyramidPlanner::new(256, 256, 64, 0, Layout::DeepZoom).unwrap();
        let plan = planner.plan();
        let sink = MemorySink::new();
        let obs = CollectingObserver::new();

        generate_pyramid_observed(
            &src,
            &plan,
            &sink,
            &EngineConfig::default().with_concurrency(4),
            &obs,
        )
        .unwrap();

        let tile_events = obs
            .events()
            .iter()
            .filter(|e| matches!(e, EngineEvent::TileCompleted { .. }))
            .count();

        assert_eq!(tile_events as u64, plan.total_tile_count());
    }

    #[test]
    fn peak_memory_is_reported() {
        let src = gradient_raster(512, 512);
        let planner = PyramidPlanner::new(512, 512, 256, 0, Layout::DeepZoom).unwrap();
        let plan = planner.plan();
        let sink = MemorySink::new();

        let result =
            generate_pyramid_observed(&src, &plan, &sink, &EngineConfig::default(), &NoopObserver)
                .unwrap();

        let source_bytes = 512 * 512 * 3;
        assert!(
            result.peak_memory_bytes >= source_bytes,
            "Peak {} < source {source_bytes}",
            result.peak_memory_bytes
        );
    }

    #[test]
    fn peak_memory_is_bounded() {
        let src = gradient_raster(1024, 1024);
        let planner = PyramidPlanner::new(1024, 1024, 256, 0, Layout::DeepZoom).unwrap();
        let plan = planner.plan();
        let sink = MemorySink::new();

        let result =
            generate_pyramid_observed(&src, &plan, &sink, &EngineConfig::default(), &NoopObserver)
                .unwrap();

        let source_bytes = 1024u64 * 1024 * 3;
        assert!(
            result.peak_memory_bytes < source_bytes * 2,
            "Peak {} >= 2x source {source_bytes}",
            result.peak_memory_bytes
        );
    }

    #[test]
    fn google_centre_produces_all_tiles() {
        let src = gradient_raster(500, 300);
        let planner = PyramidPlanner::new(500, 300, 256, 0, Layout::Google)
            .unwrap()
            .with_centre(true);
        let plan = planner.plan();
        let sink = MemorySink::new();
        let config = EngineConfig::default();

        let result = generate_pyramid_observed(&src, &plan, &sink, &config, &NoopObserver).unwrap();
        assert_eq!(result.tiles_produced, plan.total_tile_count());
        assert_eq!(sink.tile_count() as u64, plan.total_tile_count());
    }

    #[test]
    fn google_centre_all_tiles_full_size() {
        let src = gradient_raster(500, 300);
        let planner = PyramidPlanner::new(500, 300, 256, 0, Layout::Google)
            .unwrap()
            .with_centre(true);
        let plan = planner.plan();
        let sink = MemorySink::new();

        generate_pyramid_observed(&src, &plan, &sink, &EngineConfig::default(), &NoopObserver)
            .unwrap();

        for tile in sink.tiles() {
            assert_eq!(tile.width, 256, "Width mismatch at {:?}", tile.coord);
            assert_eq!(tile.height, 256, "Height mismatch at {:?}", tile.coord);
        }
    }

    #[test]
    fn google_centre_edge_tiles_have_background() {
        let src = solid_raster(10, 10, 200);
        let planner = PyramidPlanner::new(10, 10, 256, 0, Layout::Google)
            .unwrap()
            .with_centre(true);
        let plan = planner.plan();
        let sink = MemorySink::new();

        generate_pyramid_observed(&src, &plan, &sink, &EngineConfig::default(), &NoopObserver)
            .unwrap();

        let tiles = sink.tiles();
        let level0: Vec<_> = tiles.iter().filter(|t| t.coord.level == 0).collect();
        assert_eq!(level0.len(), 1);
        let tile = &level0[0];
        assert_eq!(tile.width, 256);
        assert_eq!(tile.height, 256);
        assert!(
            !is_blank_tile(
                &Raster::new(
                    tile.width,
                    tile.height,
                    PixelFormat::Rgb8,
                    tile.data.clone()
                )
                .unwrap()
            ) || tile.data.chunks(3).all(|px| px == [255, 255, 255])
        );
    }

    #[test]
    fn google_centre_deterministic_across_concurrency() {
        let src = gradient_raster(400, 300);
        let planner = PyramidPlanner::new(400, 300, 128, 0, Layout::Google)
            .unwrap()
            .with_centre(true);
        let plan = planner.plan();

        let ref_sink = MemorySink::new();
        generate_pyramid_observed(
            &src,
            &plan,
            &ref_sink,
            &EngineConfig::default(),
            &NoopObserver,
        )
        .unwrap();

        let mut ref_tiles = ref_sink.tiles();
        ref_tiles.sort_by_key(|t| (t.coord.level, t.coord.row, t.coord.col));

        for concurrency in [1, 2, 4] {
            let sink = MemorySink::new();
            let config = EngineConfig::default().with_concurrency(concurrency);
            generate_pyramid_observed(&src, &plan, &sink, &config, &NoopObserver).unwrap();

            let mut tiles = sink.tiles();
            tiles.sort_by_key(|t| (t.coord.level, t.coord.row, t.coord.col));

            assert_eq!(tiles.len(), ref_tiles.len());
            for (ref_t, t) in ref_tiles.iter().zip(tiles.iter()) {
                assert_eq!(ref_t.coord, t.coord);
                assert_eq!(
                    ref_t.data, t.data,
                    "Tile {:?} diverged at concurrency={concurrency}",
                    t.coord
                );
            }
        }
    }

    #[test]
    fn google_no_centre_produces_all_tiles() {
        let src = gradient_raster(500, 300);
        let planner = PyramidPlanner::new(500, 300, 256, 0, Layout::Google).unwrap();
        let plan = planner.plan();
        let sink = MemorySink::new();

        let result =
            generate_pyramid_observed(&src, &plan, &sink, &EngineConfig::default(), &NoopObserver)
                .unwrap();
        assert_eq!(result.tiles_produced, plan.total_tile_count());
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn resumable_emits_observer_events() {
        use std::sync::Arc;

        use crate::observe::CollectingObserver;
        use crate::resume::ResumePolicy;
        use crate::{EngineBuilder, EngineKind};
        use tempfile::tempdir;

        let src = gradient_raster(128, 96);
        let planner = PyramidPlanner::new(128, 96, 64, 0, Layout::DeepZoom).unwrap();
        let plan = planner.plan();
        let dir = tempdir().unwrap();
        let sink = crate::sink::FsSink::new(dir.path().join("tiles"), plan.clone())
            .with_format(crate::sink::TileFormat::Raw);

        let obs = Arc::new(CollectingObserver::new());
        EngineBuilder::new(&src, plan.clone(), &sink)
            .with_engine(EngineKind::Monolithic)
            .with_resume(ResumePolicy::overwrite())
            .with_observer_arc(obs.clone())
            .run()
            .unwrap();
        let events = obs.events();
        let tile_events = events
            .iter()
            .filter(|e| matches!(e, EngineEvent::TileCompleted { .. }))
            .count();
        let finished = events
            .iter()
            .filter(|e| matches!(e, EngineEvent::Finished { .. }))
            .count();
        assert_eq!(
            tile_events as u64,
            plan.total_tile_count(),
            "Overwrite: tile events"
        );
        assert_eq!(finished, 1, "Overwrite: finished event");

        let obs = Arc::new(CollectingObserver::new());
        EngineBuilder::new(&src, plan.clone(), &sink)
            .with_engine(EngineKind::Monolithic)
            .with_resume(ResumePolicy::resume())
            .with_observer_arc(obs.clone())
            .run()
            .unwrap();
        assert!(
            !obs.events().is_empty(),
            "Resume mode produced no observer events"
        );

        let obs = Arc::new(CollectingObserver::new());
        EngineBuilder::new(&src, plan.clone(), &sink)
            .with_engine(EngineKind::Monolithic)
            .with_resume(ResumePolicy::verify())
            .with_observer_arc(obs.clone())
            .run()
            .unwrap();
        let events = obs.events();
        let tile_events = events
            .iter()
            .filter(|e| matches!(e, EngineEvent::TileCompleted { .. }))
            .count();
        let finished = events
            .iter()
            .filter(|e| matches!(e, EngineEvent::Finished { .. }))
            .count();
        assert_eq!(
            tile_events as u64,
            plan.total_tile_count(),
            "Verify: tile events"
        );
        assert_eq!(finished, 1, "Verify: finished event");
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn overwrite_clears_sink_not_user_checkpoint_root() {
        use crate::resume::{CHECKPOINT_FILENAME, ResumePolicy};
        use crate::{EngineBuilder, EngineKind};
        use tempfile::tempdir;

        let src = gradient_raster(128, 96);
        let planner = PyramidPlanner::new(128, 96, 64, 0, Layout::DeepZoom).unwrap();
        let plan = planner.plan();

        let out = tempdir().unwrap();
        let out_dir = out.path().join("tiles");
        std::fs::create_dir_all(&out_dir).unwrap();
        std::fs::write(out_dir.join(CHECKPOINT_FILENAME), b"{}").unwrap();
        let stale = out_dir.join("stale_tile.raw");
        std::fs::write(&stale, b"old bytes").unwrap();

        let ckpt = tempdir().unwrap();
        let ckpt_dir = ckpt.path().to_path_buf();
        let sentinel = ckpt_dir.join("keep-me.txt");
        std::fs::write(&sentinel, b"precious").unwrap();

        let sink = crate::sink::FsSink::new(out_dir.clone(), plan.clone())
            .with_format(crate::sink::TileFormat::Raw);

        let policy = ResumePolicy::overwrite().with_checkpoint_root(ckpt_dir.clone());
        EngineBuilder::new(&src, plan.clone(), &sink)
            .with_engine(EngineKind::Monolithic)
            .with_resume(policy)
            .run()
            .unwrap();

        assert!(
            sentinel.exists(),
            "Overwrite wiped an unrelated file in the user's checkpoint_root"
        );
        assert!(
            !stale.exists(),
            "Overwrite left a stale tile in the sink's own output directory"
        );
        assert!(
            out_dir.read_dir().unwrap().next().is_some(),
            "Overwrite produced no output in the sink dir"
        );
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn with_config_does_not_fabricate_destructive_overwrite() {
        use crate::{EngineBuilder, EngineKind};
        use tempfile::tempdir;

        let src = gradient_raster(128, 96);
        let planner = PyramidPlanner::new(128, 96, 64, 0, Layout::DeepZoom).unwrap();
        let plan = planner.plan();

        let out = tempdir().unwrap();
        let out_dir = out.path().join("tiles");

        let ckpt = tempdir().unwrap();
        let sentinel = ckpt.path().join("keep-me.txt");
        std::fs::write(&sentinel, b"precious").unwrap();

        let cfg = EngineConfig {
            checkpoint_every: 4,
            checkpoint_root: Some(ckpt.path().to_path_buf()),
            ..EngineConfig::default()
        };

        let sink = crate::sink::FsSink::new(out_dir.clone(), plan.clone())
            .with_format(crate::sink::TileFormat::Raw);

        EngineBuilder::new(&src, plan.clone(), &sink)
            .with_engine(EngineKind::Monolithic)
            .with_config(cfg)
            .run()
            .unwrap();

        assert!(
            sentinel.exists(),
            "with_config implicitly enabled a destructive Overwrite and wiped the checkpoint_root"
        );
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn wipe_directory_refuses_non_owned_dir() {
        use tempfile::tempdir;

        let d = tempdir().unwrap();
        let foreign = d.path().join("not-ours.txt");
        std::fs::write(&foreign, b"data").unwrap();

        let res = wipe_directory(d.path());
        assert!(
            res.is_err(),
            "wipe_directory must refuse a directory it does not own"
        );
        assert!(
            foreign.exists(),
            "wipe_directory deleted a file in a non-owned directory"
        );
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn wipe_directory_clears_owned_dir() {
        use crate::resume::CHECKPOINT_FILENAME;
        use tempfile::tempdir;

        let d = tempdir().unwrap();
        std::fs::write(d.path().join(CHECKPOINT_FILENAME), b"{}").unwrap();
        std::fs::write(d.path().join("0_0.raw"), b"tile").unwrap();
        std::fs::create_dir(d.path().join("1")).unwrap();
        std::fs::write(d.path().join("1").join("0_0.raw"), b"tile").unwrap();

        wipe_directory(d.path()).unwrap();
        assert!(d.path().exists(), "the directory itself must be retained");
        assert_eq!(
            d.path().read_dir().unwrap().count(),
            0,
            "an owned directory must be fully cleared"
        );
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn resume_rejects_tile_format_change() {
        use crate::resume::ResumePolicy;
        use crate::sink::{FsSink, TileFormat};
        use crate::{EngineBuilder, EngineKind};
        use tempfile::tempdir;

        let src = gradient_raster(128, 96);
        let plan = PyramidPlanner::new(128, 96, 64, 0, Layout::DeepZoom)
            .unwrap()
            .plan();
        let dir = tempdir().unwrap();
        let root = dir.path().join("tiles");

        let sink_png = FsSink::new(root.clone(), plan.clone()).with_format(TileFormat::Png);
        EngineBuilder::new(&src, plan.clone(), &sink_png)
            .with_engine(EngineKind::Monolithic)
            .with_resume(ResumePolicy::overwrite())
            .run()
            .unwrap();

        let sink_jpeg =
            FsSink::new(root.clone(), plan.clone()).with_format(TileFormat::Jpeg { quality: 80 });
        let err = EngineBuilder::new(&src, plan.clone(), &sink_jpeg)
            .with_engine(EngineKind::Monolithic)
            .with_resume(ResumePolicy::resume())
            .run()
            .expect_err("resume with a changed tile format must be rejected");
        assert!(
            matches!(err, EngineError::PlanHashMismatch { .. }),
            "expected PlanHashMismatch on tile-format change, got {err:?}"
        );
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn plan_hash_mismatch_names_current_expected_and_checkpoint_actual() {
        use crate::resume::{JobCheckpoint, PlanContract, ResumePolicy, compute_plan_hash};
        use crate::sink::{FsSink, TileFormat};
        use crate::{EngineBuilder, EngineKind};
        use tempfile::tempdir;

        let src = gradient_raster(96, 96);
        let plan = PyramidPlanner::new(96, 96, 64, 0, Layout::DeepZoom)
            .unwrap()
            .plan();
        let dir = tempdir().unwrap();
        let root = dir.path().join("tiles");

        let cfg1 = EngineConfig {
            background_rgb: [255, 255, 255],
            ..EngineConfig::default()
        };
        let sink1 = FsSink::new(root.clone(), plan.clone()).with_format(TileFormat::Raw);
        EngineBuilder::new(&src, plan.clone(), &sink1)
            .with_engine(EngineKind::Monolithic)
            .with_config(cfg1)
            .with_resume(ResumePolicy::overwrite())
            .run()
            .unwrap();

        let checkpoint_hash = JobCheckpoint::load(&root)
            .unwrap()
            .expect("run 1 must have written a checkpoint")
            .plan_hash;

        let cfg2 = EngineConfig {
            background_rgb: [0, 0, 0],
            ..EngineConfig::default()
        };
        let sink2 = FsSink::new(root.clone(), plan.clone()).with_format(TileFormat::Raw);
        let current_hash = compute_plan_hash(&plan, &PlanContract::from_engine(&cfg2, &sink2));

        let err = EngineBuilder::new(&src, plan.clone(), &sink2)
            .with_engine(EngineKind::Monolithic)
            .with_config(cfg2)
            .with_resume(ResumePolicy::resume())
            .run()
            .expect_err("resume with a changed background must be rejected");

        let (expected, actual) = match &err {
            EngineError::PlanHashMismatch { expected, actual } => {
                (expected.clone(), actual.clone())
            }
            other => panic!("expected PlanHashMismatch, got {other:?}"),
        };
        assert_ne!(
            expected, actual,
            "a genuine mismatch must carry two different hashes"
        );
        assert_eq!(
            actual, checkpoint_hash,
            "`actual` must be the hash the on-disk checkpoint recorded"
        );
        assert_eq!(
            expected, current_hash,
            "`expected` must be the hash the current run computes for its plan"
        );

        let msg = err.to_string();
        assert!(
            msg.contains(&format!("current plan hashes to {current_hash}")),
            "message must name the current plan hash as expected: {msg}"
        );
        assert!(
            msg.contains(&format!("checkpoint on disk recorded {checkpoint_hash}")),
            "message must name the checkpoint hash as actual: {msg}"
        );
    }

    #[test]
    fn catch_worker_panic_maps_panic_and_passes_through() {
        let ok: Result<u32, EngineError> = catch_worker_panic(|| Ok(7));
        assert!(matches!(ok, Ok(7)));
        let err: Result<u32, EngineError> = catch_worker_panic(|| Err(EngineError::Cancelled));
        assert!(matches!(err, Err(EngineError::Cancelled)));

        let prev = std::panic::take_hook();
        std::panic::set_hook(Box::new(|_| {}));
        let panicked: Result<u32, EngineError> =
            catch_worker_panic(|| panic!("simulated broken tiling invariant"));
        std::panic::set_hook(prev);
        assert!(
            matches!(panicked, Err(EngineError::WorkerPanic)),
            "a panicking worker body must map to EngineError::WorkerPanic, got {panicked:?}"
        );
    }

    #[test]
    fn contained_worker_panic_surfaces_as_error_without_poisoning() {
        use std::sync::Mutex;

        let (tx, rx) = crate::sync_queue::bounded::<Result<u32, EngineError>>(4);
        let sink: Mutex<Vec<u32>> = Mutex::new(Vec::new());

        let prev = std::panic::take_hook();
        std::panic::set_hook(Box::new(|_| {}));
        let outcome: Result<(), EngineError> = std::thread::scope(|s| {
            for wid in 0..4u32 {
                let tx = tx.clone();
                s.spawn(move || {
                    let r = catch_worker_panic(|| {
                        if wid == 2 {
                            panic!("worker {wid} hit a broken invariant");
                        }
                        Ok(wid)
                    });
                    let _ = tx.send(r);
                });
            }
            drop(tx);
            for msg in rx {
                let v = msg?;
                sink.lock().unwrap().push(v);
            }
            Ok(())
        });
        std::panic::set_hook(prev);

        assert!(
            matches!(outcome, Err(EngineError::WorkerPanic)),
            "a contained worker panic must surface as WorkerPanic, got {outcome:?}"
        );
        assert!(
            sink.lock().is_ok(),
            "the sink mutex was poisoned by a contained worker fault"
        );
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn verify_uses_active_format_and_rejects_stale_sibling() {
        use crate::sink::{FsSink, TileFormat};

        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("tiles");
        let src = gradient_raster(128, 128);
        let plan = PyramidPlanner::new(128, 128, 64, 0, Layout::DeepZoom)
            .unwrap()
            .plan();
        let sink = FsSink::new(&root, plan.clone()).with_format(TileFormat::Raw);
        let cfg = EngineConfig::default();
        generate_pyramid_observed(&src, &plan, &sink, &cfg, &NoopObserver).unwrap();

        raster_verify(&src, &plan, &sink, &cfg, &NoopObserver)
            .expect("a clean raw pyramid must verify");

        let coord = plan.tile_coords().next().unwrap();
        let raw_rel = plan.tile_path(coord, "raw").unwrap();
        let png_rel = plan.tile_path(coord, "png").unwrap();
        std::fs::remove_file(root.join(&raw_rel)).unwrap();
        std::fs::write(root.join(&png_rel), b"\x89PNG stale bytes from an old run").unwrap();

        let err = raster_verify(&src, &plan, &sink, &cfg, &NoopObserver).expect_err(
            "a missing active-format tile must fail Verify even when a stale sibling exists",
        );
        assert!(
            err.to_string().contains("missing tile"),
            "expected a missing-tile error for the absent .raw tile, got {err:?}"
        );
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn verify_attributes_google_checksum_mismatch_to_correct_tile() {
        use crate::manifest::ChecksumAlgo;
        use crate::sink::{FsSink, TileFormat};

        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("tiles");
        let src = gradient_raster(300, 300);
        let plan = PyramidPlanner::new(300, 300, 64, 0, Layout::Google)
            .unwrap()
            .plan();
        let sink = FsSink::new(&root, plan.clone()).with_format(TileFormat::Raw);
        let cfg = EngineConfig::default();
        generate_pyramid_observed(&src, &plan, &sink, &cfg, &NoopObserver).unwrap();

        let target = plan
            .tile_coords()
            .find(|c| c.col != c.row)
            .expect("Google plan must contain a col != row tile");
        let transposed = TileCoord::new(target.level, target.row, target.col);
        assert_ne!(target, transposed);

        let mut per_tile = serde_json::Map::new();
        for coord in plan.tile_coords() {
            let rel = plan.tile_path(coord, "raw").unwrap();
            let digest =
                crate::checksum::hash_file(&root.join(&rel), ChecksumAlgo::Blake3).unwrap();
            per_tile.insert(rel, serde_json::Value::String(digest));
        }
        let manifest = serde_json::json!({
            "checksums": { "algo": "blake3", "per_tile": serde_json::Value::Object(per_tile) }
        });
        std::fs::write(
            root.join("manifest.json"),
            serde_json::to_vec(&manifest).unwrap(),
        )
        .unwrap();

        let target_abs = root.join(plan.tile_path(target, "raw").unwrap());
        let mut bytes = std::fs::read(&target_abs).unwrap();
        bytes[0] ^= 0xFF;
        std::fs::write(&target_abs, &bytes).unwrap();

        let err = raster_verify(&src, &plan, &sink, &cfg, &NoopObserver)
            .expect_err("a corrupted tile must fail manifest verification");
        match err {
            EngineError::ChecksumMismatch { tile, .. } => {
                assert_eq!(
                    tile, target,
                    "mismatch must be attributed to the corrupted tile, not its transpose"
                );
                assert_ne!(tile, transposed);
            }
            other => panic!("expected ChecksumMismatch, got {other:?}"),
        }
    }

    #[test]
    fn centred_non_square_canvas_renders() {
        let src = gradient_raster(1000, 200);
        let plan = PyramidPlanner::new(1000, 200, 256, 0, Layout::DeepZoom)
            .unwrap()
            .with_centre(true)
            .plan();

        assert_ne!(
            plan.canvas_width, plan.canvas_height,
            "expected a non-square canvas"
        );
        assert!(plan.centre_offset_x > 0 && plan.centre_offset_y > 0);

        let canvas = embed_in_canvas(&src, &plan, EngineConfig::default().background_rgb).unwrap();
        assert_eq!(canvas.width(), plan.canvas_width);
        assert_eq!(canvas.height(), plan.canvas_height);

        let bpp = src.format().bytes_per_pixel();
        let ox = plan.centre_offset_x as usize;
        let oy = plan.centre_offset_y as usize;
        let dst_stride = plan.canvas_width as usize * bpp;
        let embedded = &canvas.data()[oy * dst_stride + ox * bpp..oy * dst_stride + ox * bpp + bpp];
        let src_first = &src.data()[..bpp];
        assert_eq!(embedded, src_first, "source pixel lost at centre offset");

        let sink = MemorySink::new();
        let config = EngineConfig::default();
        let result = generate_pyramid_observed(&src, &plan, &sink, &config, &NoopObserver).unwrap();
        assert_eq!(result.tiles_produced, plan.total_tile_count());
        assert_eq!(sink.tile_count() as u64, plan.total_tile_count());
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn raster_verify_accepts_raw_placeholder_markers() {
        use crate::sink::{FsSink, TileFormat};

        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path().join("tiles");
        let (w, h, ts) = (256u32, 256u32, 128u32);
        let bpp = PixelFormat::Rgb8.bytes_per_pixel();
        let data = vec![7u8; w as usize * h as usize * bpp];
        let src = Raster::new(w, h, PixelFormat::Rgb8, data).unwrap();
        let plan = PyramidPlanner::new(w, h, ts, 0, Layout::DeepZoom)
            .unwrap()
            .plan();

        let sink = FsSink::new(&out, plan.clone()).with_format(TileFormat::Raw);
        let mut cfg =
            EngineConfig::default().with_blank_tile_strategy(BlankTileStrategy::Placeholder);
        cfg.background_rgb = [7, 7, 7];
        generate_pyramid_observed(&src, &plan, &sink, &cfg, &NoopObserver).unwrap();

        let first = plan.tile_coords().next().unwrap();
        let rel = plan.tile_path(first, "raw").unwrap();
        let on_disk = std::fs::read(out.join(&rel)).unwrap();
        assert_eq!(
            on_disk,
            vec![crate::sink::BLANK_TILE_MARKER],
            "placeholder run should write a 1-byte marker on disk"
        );

        raster_verify(&src, &plan, &sink, &cfg, &NoopObserver)
            .expect("raw placeholder pyramid must verify");
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn raster_verify_rejects_unknown_algo() {
        use crate::checksum::ChecksumMode;
        use crate::manifest::{ChecksumAlgo, ManifestBuilder};
        use crate::sink::{FsSink, TileFormat};
        use tempfile::tempdir;

        let src = gradient_raster(256, 256);
        let plan = PyramidPlanner::new(256, 256, 128, 0, Layout::DeepZoom)
            .unwrap()
            .plan();

        let out = tempdir().unwrap();
        let out_dir = out.path().join("tiles");
        let sink = FsSink::new(out_dir.clone(), plan.clone())
            .with_format(TileFormat::Raw)
            .with_manifest(ManifestBuilder::new())
            .with_checksums(ChecksumMode::EmitOnly, ChecksumAlgo::Blake3);

        let cfg = EngineConfig::default();
        generate_pyramid_observed(&src, &plan, &sink, &cfg, &NoopObserver).unwrap();

        for path in [
            out.path().join("tiles.manifest.json"),
            out_dir.join("manifest.json"),
        ] {
            let Ok(bytes) = std::fs::read(&path) else {
                continue;
            };
            let mut v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
            v.get_mut("checksums")
                .and_then(|c| c.as_object_mut())
                .expect("manifest must record a checksums table")
                .insert("algo".into(), serde_json::json!("totally-bogus-algo"));
            std::fs::write(&path, serde_json::to_vec(&v).unwrap()).unwrap();
        }

        let err = raster_verify(&src, &plan, &sink, &cfg, &NoopObserver)
            .expect_err("verify must reject a manifest with an unknown checksum algorithm");
        match err {
            EngineError::Sink(SinkError::Other(msg)) => assert!(
                msg.contains("unknown checksum algorithm"),
                "unexpected error message: {msg}"
            ),
            other => panic!("expected SinkError::Other for unknown algo, got {other:?}"),
        }
    }

    #[test]
    fn extraction_time_is_booked_into_extract_not_encode() {
        let src = gradient_raster(512, 512);
        let plan = PyramidPlanner::new(512, 512, 128, 0, Layout::DeepZoom)
            .unwrap()
            .plan();
        assert!(
            plan.total_tile_count() > 1,
            "need several tiles so extraction takes measurable time"
        );

        for concurrency in [0usize, 4] {
            let config = EngineConfig::default().with_concurrency(concurrency);
            let sink = MemorySink::new();
            let result =
                generate_pyramid_observed(&src, &plan, &sink, &config, &NoopObserver).unwrap();
            let stages = &result.stage_durations;

            assert!(
                stages.extract > Duration::ZERO,
                "concurrency={concurrency}: extraction time must be recorded in the `extract` \
                 stage, got {:?}",
                stages.extract
            );
            assert_eq!(
                stages.encode,
                Duration::ZERO,
                "concurrency={concurrency}: `encode` is sink-side PNG/JPEG time and must not be \
                 fed by tile extraction (issue #115); got {:?}",
                stages.encode
            );
        }
    }

    #[test]
    fn queue_pressure_peak_tracks_buffer_occupancy_not_worker_count() {
        use std::sync::atomic::AtomicU64;

        struct SlowSink {
            writes: AtomicU64,
        }
        impl TileSink for SlowSink {
            fn write_tile(&self, _tile: &Tile) -> Result<(), SinkError> {
                self.writes.fetch_add(1, Ordering::Relaxed);
                std::thread::sleep(Duration::from_millis(2));
                Ok(())
            }
        }

        let concurrency = 2usize;
        let buffer_size = 16usize;

        let src = gradient_raster(1024, 32);
        let plan = PyramidPlanner::new(1024, 32, 32, 0, Layout::DeepZoom)
            .unwrap()
            .plan();
        let total = plan.total_tile_count();
        assert!(
            total > (buffer_size as u64 + concurrency as u64),
            "need more tiles than the buffer can hold to force it to saturate"
        );

        let config = EngineConfig::default()
            .with_concurrency(concurrency)
            .with_buffer_size(buffer_size);
        let sink = SlowSink {
            writes: AtomicU64::new(0),
        };
        let result = generate_pyramid_observed(&src, &plan, &sink, &config, &NoopObserver).unwrap();

        assert!(
            result.queue_pressure_peak > concurrency as u32,
            "queue_pressure_peak must track buffered tiles, not be capped at the worker count \
             ({concurrency}); got {}",
            result.queue_pressure_peak
        );
        assert!(
            result.queue_pressure_peak <= (buffer_size + concurrency + 1) as u32,
            "queue_pressure_peak {} exceeds the maximum possible occupancy {}",
            result.queue_pressure_peak,
            buffer_size + concurrency + 1
        );
    }

    #[test]
    fn queue_pressure_peak_bounded_by_concurrency_default_config() {
        let src = gradient_raster(1024, 1024);
        let plan = PyramidPlanner::new(1024, 1024, 128, 0, Layout::DeepZoom)
            .unwrap()
            .plan();

        let concurrency = 4usize;
        let config = EngineConfig::default().with_concurrency(concurrency);

        for pass in 0..16 {
            let sink = MemorySink::new();
            let result =
                generate_pyramid_observed(&src, &plan, &sink, &config, &NoopObserver).unwrap();

            let fudge = 2u32;
            assert!(
                result.queue_pressure_peak <= concurrency as u32 + fudge,
                "pass {pass}: queue_pressure_peak {} exceeds concurrency {concurrency} + fudge {fudge}",
                result.queue_pressure_peak,
            );
            assert!(
                result.queue_pressure_peak > 0,
                "pass {pass}: queue_pressure_peak should be > 0 after a real run",
            );
            assert_eq!(
                result.tiles_produced,
                plan.total_tile_count(),
                "pass {pass}: every tile must still be produced under the tighter buffer",
            );
        }
    }
    #[test]
    fn a_webp_manifest_key_resolves_to_the_right_coord() {
        let plan = PyramidPlanner::new(512, 512, 256, 0, Layout::Google)
            .unwrap()
            .plan();

        let coord = plan
            .tile_coords()
            .find(|c| c.col != c.row)
            .expect("a Google plan over 512x512 has an off-diagonal tile");
        let rel = plan.tile_path(coord, "webp").expect("the coord is in plan");

        assert_eq!(
            coord_for_manifest_rel(&plan, &rel),
            coord,
            "a .webp key resolved to the wrong tile; the transposed answer is \
             what the layout-blind fallback gives when the plan scan misses"
        );

        let png = plan.tile_path(coord, "png").expect("the coord is in plan");
        assert_eq!(coord_for_manifest_rel(&plan, &png), coord);
    }
}
