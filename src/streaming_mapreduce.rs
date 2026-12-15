use crate::engine::{
    BlankTileStrategy, EngineConfig, EngineError, EngineResult, is_blank_for_strategy,
};
use crate::observe::{EngineEvent, EngineObserver, MemoryTracker};
use crate::pixel::PixelFormat;
use crate::planner::{Layout, PyramidPlan, TileCoord};
use crate::raster::Raster;
use crate::sink::{Tile, TileSink};
#[cfg(test)]
use crate::streaming::RasterStripSource;
use crate::streaming::{
    StripSource, compute_strip_height, downscale_strip_tracked, emit_strip_tiles,
    find_monolithic_threshold, flush_monolithic_levels, flush_unpaired_accumulators,
    obtain_canvas_strip, propagate_down,
};

#[derive(Debug, Clone)]
pub struct MapReduceConfig {
    pub memory_budget_bytes: u64,
    pub tile_concurrency: usize,
    pub buffer_size: usize,
    pub background_rgb: [u8; 3],
    pub blank_tile_strategy: BlankTileStrategy,
    pub cancel: Option<crate::cancel::CancelToken>,
    pub failure_policy: crate::retry::FailurePolicy,
}

impl Default for MapReduceConfig {
    fn default() -> Self {
        Self {
            memory_budget_bytes: 64 * 1024 * 1024,
            tile_concurrency: 0,
            buffer_size: 64,
            background_rgb: [255, 255, 255],
            blank_tile_strategy: BlankTileStrategy::Emit,
            cancel: None,
            failure_policy: crate::retry::FailurePolicy::default(),
        }
    }
}

impl MapReduceConfig {
    pub(crate) fn engine_config(&self) -> EngineConfig {
        EngineConfig {
            concurrency: self.tile_concurrency,
            buffer_size: self.buffer_size,
            background_rgb: self.background_rgb,
            blank_tile_strategy: self.blank_tile_strategy,
            skip_blanks: false,
            failure_policy: self.failure_policy.clone(),
            checkpoint_every: 0,
            dedupe_strategy: None,
            checkpoint_root: None,
            source_content_hash: None,
            cancel: self.cancel.clone(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StripWorkUnit {
    pub canvas_y: u32,
    pub height: u32,
    pub level: u32,
}

#[derive(Clone, Copy)]
pub struct WorkContext<'a> {
    pub source: &'a dyn StripSource,
    pub plan: &'a PyramidPlan,
    pub config: &'a EngineConfig,
}

impl std::fmt::Debug for WorkContext<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WorkContext")
            .field("plan", &self.plan)
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

pub trait WorkExecutor: Send + Sync {
    fn execute(&self, spec: StripWorkUnit, ctx: WorkContext<'_>) -> Result<Raster, EngineError>;

    fn worker_id(&self) -> Option<crate::observe::WorkerId> {
        None
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct LocalWorkExecutor;

impl WorkExecutor for LocalWorkExecutor {
    fn execute(&self, spec: StripWorkUnit, ctx: WorkContext<'_>) -> Result<Raster, EngineError> {
        obtain_canvas_strip(ctx.source, ctx.plan, spec.canvas_y, spec.height, ctx.config)
    }
}

fn estimate_accumulator_cost(plan: &PyramidPlan, format: PixelFormat, strip_height: u32) -> u64 {
    let bpp = format.bytes_per_pixel() as u64;
    let threshold = find_monolithic_threshold(plan, format, strip_height);
    let mut total: u64 = 0;
    let mut w = plan.canvas_width as u64;
    let mut h = strip_height as u64;

    for level_idx in (0..plan.levels.len()).rev() {
        if level_idx <= threshold {
            break;
        }
        total += w * h.div_ceil(2) * bpp;
        w = w.div_ceil(2);
        h = h.div_ceil(2);
    }
    total
}

fn estimate_mono_buffer_cost(plan: &PyramidPlan, format: PixelFormat) -> u64 {
    let bpp = format.bytes_per_pixel() as u64;
    let strip_budget = plan.canvas_width as u64 * plan.tile_size as u64 * 2 * bpp;
    for level_idx in (0..plan.levels.len()).rev() {
        let (lw, lh) = if plan.layout == Layout::Google {
            plan.canvas_size_at_level(plan.levels[level_idx].level)
        } else {
            (plan.levels[level_idx].width, plan.levels[level_idx].height)
        };
        let level_bytes = lw as u64 * lh as u64 * bpp;
        if level_bytes <= strip_budget {
            return level_bytes;
        }
    }
    0
}

pub fn compute_inflight_strips(
    plan: &PyramidPlan,
    format: PixelFormat,
    strip_height: u32,
    channel_bytes: u64,
    memory_budget_bytes: u64,
) -> u32 {
    let bpp = format.bytes_per_pixel() as u64;
    let strip_cost = plan.canvas_width as u64 * strip_height as u64 * bpp;
    if strip_cost == 0 {
        return 1;
    }
    let fixed_cost = estimate_accumulator_cost(plan, format, strip_height)
        + estimate_mono_buffer_cost(plan, format)
        + channel_bytes;
    let available = memory_budget_bytes.saturating_sub(fixed_cost);
    let k = available / strip_cost;
    let total_strips = (plan.canvas_height.div_ceil(strip_height) as u64).max(1);
    k.clamp(1, total_strips) as u32
}

pub fn estimate_mapreduce_peak_memory(
    plan: &PyramidPlan,
    format: PixelFormat,
    strip_height: u32,
    inflight_strips: u32,
    channel_bytes: u64,
) -> u64 {
    let bpp = format.bytes_per_pixel() as u64;
    let strip_cost = plan.canvas_width as u64 * strip_height as u64 * bpp;
    let fixed_cost = estimate_accumulator_cost(plan, format, strip_height)
        + estimate_mono_buffer_cost(plan, format)
        + channel_bytes;
    let peak = inflight_strips as u64 * strip_cost + fixed_cost;
    peak + peak / 10
}

fn emit_strip_tiles_parallel(
    strip: &Raster,
    plan: &PyramidPlan,
    level: u32,
    strip_canvas_y: u32,
    sink: &dyn TileSink,
    config: &MapReduceConfig,
    observer: &dyn EngineObserver,
) -> Result<(u64, u64), EngineError> {
    let level_plan = &plan.levels[level as usize];
    let ts = plan.tile_size;
    let blank_strategy = config.blank_tile_strategy;

    let first_row = strip_canvas_y / ts;
    let last_row = (strip_canvas_y + strip.height())
        .div_ceil(ts)
        .min(level_plan.rows);

    if first_row >= last_row {
        return Ok((0, 0));
    }

    let coords: Vec<TileCoord> = (first_row..last_row)
        .flat_map(|row| (0..level_plan.cols).map(move |col| TileCoord::new(level, col, row)))
        .collect();

    if coords.is_empty() {
        return Ok((0, 0));
    }

    let (tx, rx) = crate::sync_queue::bounded::<Result<Tile, EngineError>>(config.buffer_size);

    let concurrency = config.tile_concurrency.min(coords.len());
    let chunk_size = coords.len().div_ceil(concurrency);

    std::thread::scope(|s| {
        for chunk in coords.chunks(chunk_size) {
            let tx = tx.clone();
            let chunk = chunk.to_vec();
            let bg = config.background_rgb;

            s.spawn(move || {
                for coord in chunk {
                    let result = crate::engine::catch_worker_panic(|| {
                        crate::streaming::extract_tile_from_strip(
                            strip,
                            plan,
                            coord,
                            strip_canvas_y,
                            bg,
                        )
                        .map(|tile_raster| {
                            let blank = is_blank_for_strategy(&tile_raster, blank_strategy);
                            Tile {
                                coord,
                                raster: tile_raster,
                                blank,
                            }
                        })
                        .map_err(EngineError::from)
                    });
                    if tx.send(result).is_err() {
                        break;
                    }
                }
            });
        }
        drop(tx);

        let mut count = 0u64;
        let mut skipped = 0u64;
        for result in rx {
            let tile = result?;
            let coord = tile.coord;
            if tile.blank {
                skipped += 1;
            }
            if let Err(e) = sink.write_tile(&tile) {
                if let Some(token) = &config.cancel
                    && token.is_cancelled()
                {
                    return Err(EngineError::Cancelled);
                }
                match &config.failure_policy {
                    crate::retry::FailurePolicy::RetryThenSkip(_) => {
                        sink.note_sink_skipped();
                        observer.on_event(EngineEvent::tile_completed(coord));
                        continue;
                    }
                    _ => return Err(crate::engine::promote_sink_error(e)),
                }
            }
            observer.on_event(EngineEvent::tile_completed(coord));
            count += 1;
        }
        Ok((count, skipped))
    })
}

pub(crate) fn generate_pyramid_mapreduce(
    source: &dyn StripSource,
    plan: &PyramidPlan,
    sink: &dyn TileSink,
    config: &MapReduceConfig,
    observer: &dyn EngineObserver,
    executor: &dyn WorkExecutor,
) -> Result<EngineResult, EngineError> {
    let format = source.format();
    let bpp = format.bytes_per_pixel();
    let engine_cfg = config.engine_config();

    sink.record_engine_config(&engine_cfg);

    let min_strip_height = 2 * plan.tile_size;
    let worst_case_strip_bytes = plan.canvas_width as u64 * min_strip_height as u64 * bpp as u64;
    if worst_case_strip_bytes > config.memory_budget_bytes {
        return Err(EngineError::BudgetExceeded {
            strip_bytes: worst_case_strip_bytes,
            budget_bytes: config.memory_budget_bytes,
        });
    }

    let strip_height =
        compute_strip_height(plan, format, config.memory_budget_bytes).unwrap_or(min_strip_height);

    let channel_bytes = if config.tile_concurrency > 0 {
        let tile_bytes = plan.tile_size as u64 * plan.tile_size as u64 * bpp as u64;
        (config.buffer_size as u64 + config.tile_concurrency as u64) * tile_bytes
    } else {
        0
    };
    let inflight = compute_inflight_strips(
        plan,
        format,
        strip_height,
        channel_bytes,
        config.memory_budget_bytes,
    );

    let ch = plan.canvas_height;
    let top_level = plan.levels.len() - 1;
    let tracker = MemoryTracker::new();

    let mut tiles_produced: u64 = 0;
    let mut tiles_skipped: u64 = 0;

    let mut accumulators: Vec<Option<Raster>> = vec![None; plan.levels.len()];
    let monolithic_threshold = find_monolithic_threshold(plan, format, strip_height);
    let mut mono_accumulators: Vec<Vec<u8>> = plan.levels.iter().map(|_| Vec::new()).collect();

    for level_idx in (0..plan.levels.len()).rev() {
        let level = &plan.levels[level_idx];
        observer.on_event(EngineEvent::LevelStarted {
            level: level.level,
            width: level.width,
            height: level.height,
            tile_count: level.tile_count(),
        });
    }

    let total_strips = ch.div_ceil(strip_height);
    let strip_specs: Vec<(u32, u32)> = (0..total_strips)
        .map(|i| {
            let y = i * strip_height;
            let h = strip_height.min(ch - y);
            (y, h)
        })
        .collect();

    let total_batches = strip_specs.len().div_ceil(inflight as usize) as u32;

    let mut strip_index_offset: u32 = 0;
    for (batch_idx, batch_specs) in strip_specs.chunks(inflight as usize).enumerate() {
        engine_cfg.check_cancelled()?;
        observer.on_event(EngineEvent::BatchStarted {
            batch_index: batch_idx as u32,
            strips_in_batch: batch_specs.len() as u32,
            total_batches,
        });

        let mut batch_tiles: u64 = 0;

        let work_context = WorkContext {
            source,
            plan,
            config: &engine_cfg,
        };

        let exec_worker_id = executor.worker_id();
        for &(y, sh) in batch_specs {
            observer.on_event(EngineEvent::StripDispatched {
                worker_id: exec_worker_id.clone(),
                spec: StripWorkUnit {
                    canvas_y: y,
                    height: sh,
                    level: top_level as u32,
                },
            });
        }

        let timed_strips: Vec<(Raster, std::time::Duration)> = if config.tile_concurrency > 0
            && batch_specs.len() > 1
            && source.permits_concurrent_strips()
        {
            let mut strips: Vec<Option<(Raster, std::time::Duration)>> =
                vec![None; batch_specs.len()];
            std::thread::scope(|s| -> Result<(), EngineError> {
                let mut handles = Vec::with_capacity(batch_specs.len());
                for &(y, sh) in batch_specs {
                    handles.push(s.spawn(
                        move || -> Result<(Raster, std::time::Duration), EngineError> {
                            let started = std::time::Instant::now();
                            let strip = executor.execute(
                                StripWorkUnit {
                                    canvas_y: y,
                                    height: sh,
                                    level: top_level as u32,
                                },
                                work_context,
                            )?;
                            Ok((strip, started.elapsed()))
                        },
                    ));
                }
                for (i, handle) in handles.into_iter().enumerate() {
                    let strip = handle.join().map_err(|_| EngineError::WorkerPanic)??;
                    strips[i] = Some(strip);
                }
                Ok(())
            })?;
            strips.into_iter().map(|s| s.unwrap()).collect::<Vec<_>>()
        } else {
            batch_specs
                .iter()
                .map(|&(y, sh)| {
                    let started = std::time::Instant::now();
                    let strip = executor.execute(
                        StripWorkUnit {
                            canvas_y: y,
                            height: sh,
                            level: top_level as u32,
                        },
                        work_context,
                    )?;
                    Ok((strip, started.elapsed()))
                })
                .collect::<Result<Vec<_>, EngineError>>()?
        };

        let rendered_strips: Vec<Raster> = timed_strips
            .into_iter()
            .enumerate()
            .map(|(i, (strip, duration))| {
                let (y, sh) = batch_specs[i];
                observer.on_event(EngineEvent::StripExecutorDone {
                    worker_id: exec_worker_id.clone(),
                    spec: StripWorkUnit {
                        canvas_y: y,
                        height: sh,
                        level: top_level as u32,
                    },
                    duration,
                });
                strip
            })
            .collect();

        for strip in &rendered_strips {
            tracker.alloc(strip.data().len() as u64);
        }

        for (i, strip) in rendered_strips.into_iter().enumerate() {
            let &(y, _) = &batch_specs[i];
            let strip_idx = strip_index_offset + i as u32;

            observer.on_event(EngineEvent::StripRendered {
                strip_index: strip_idx,
                total_strips,
            });

            let (tp, ts_skip) = if config.tile_concurrency > 0 {
                emit_strip_tiles_parallel(
                    &strip,
                    plan,
                    top_level as u32,
                    y,
                    sink,
                    config,
                    observer,
                )?
            } else {
                emit_strip_tiles(
                    &strip,
                    plan,
                    top_level as u32,
                    y,
                    sink,
                    &engine_cfg,
                    observer,
                )?
            };
            tiles_produced += tp;
            tiles_skipped += ts_skip;
            batch_tiles += tp;

            let half = downscale_strip_tracked(&strip, &tracker)?;

            if top_level > 0 {
                propagate_down(
                    half,
                    top_level - 1,
                    y / 2,
                    &mut accumulators,
                    &mut mono_accumulators,
                    monolithic_threshold,
                    plan,
                    sink,
                    &engine_cfg,
                    observer,
                    &tracker,
                    &mut tiles_produced,
                    &mut tiles_skipped,
                )?;
            }
        }

        strip_index_offset += batch_specs.len() as u32;

        observer.on_event(EngineEvent::BatchCompleted {
            batch_index: batch_idx as u32,
            tiles_produced: batch_tiles,
        });
    }

    flush_unpaired_accumulators(
        &mut accumulators,
        &mut mono_accumulators,
        monolithic_threshold,
        plan,
        sink,
        &engine_cfg,
        observer,
        &tracker,
        &mut tiles_produced,
        &mut tiles_skipped,
    )?;

    flush_monolithic_levels(
        &mut mono_accumulators,
        monolithic_threshold,
        plan,
        format,
        sink,
        &engine_cfg,
        observer,
        &mut tiles_produced,
        &mut tiles_skipped,
    )?;

    for level in &plan.levels {
        observer.on_event(EngineEvent::LevelCompleted {
            level: level.level,
            tiles_produced: level.tile_count(),
        });
    }

    sink.finish()?;

    observer.on_event(EngineEvent::Finished {
        total_tiles: tiles_produced,
        levels: plan.levels.len() as u32,
    });

    Ok(EngineResult {
        tiles_produced,
        tiles_skipped,
        levels_processed: plan.levels.len() as u32,
        peak_memory_bytes: tracker.peak_bytes(),
        bytes_read: 0,
        bytes_written: 0,
        retry_count: 0,
        queue_pressure_peak: 0,
        duration: std::time::Duration::ZERO,
        stage_durations: crate::engine::StageDurations::default(),
        skipped_due_to_failure: sink.sink_skipped_due_to_failure(),
        tile_evidence: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::observe::NoopObserver;
    use crate::planner::{Layout, PyramidPlanner};
    use crate::sink::MemorySink;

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

    #[test]
    fn compute_inflight_strips_at_least_one() {
        let planner = PyramidPlanner::new(512, 512, 256, 0, Layout::DeepZoom).unwrap();
        let plan = planner.plan();
        let k = compute_inflight_strips(&plan, PixelFormat::Rgb8, 512, 0, 1);
        assert!(k >= 1);
    }

    #[test]
    fn compute_inflight_strips_huge_budget_no_chunks_zero_panic() {
        let planner = PyramidPlanner::new(2048, 2048, 256, 0, Layout::DeepZoom).unwrap();
        let plan = planner.plan();
        let strip_height = 512u32;
        let total_strips = plan.canvas_height.div_ceil(strip_height);

        for budget in [1u64 << 32, 2u64 << 32, u64::MAX] {
            let inflight =
                compute_inflight_strips(&plan, PixelFormat::Rgb8, strip_height, 0, budget);
            assert!(
                inflight >= 1,
                "budget {budget}: inflight must be >= 1 to avoid chunks(0), got {inflight}",
            );
            assert!(
                inflight <= total_strips,
                "budget {budget}: inflight {inflight} must not exceed total strips {total_strips}",
            );

            let strip_specs: Vec<u32> = (0..total_strips).collect();
            let batches = strip_specs.chunks(inflight as usize).count();
            assert!(
                batches >= 1,
                "budget {budget}: chunking produced no batches"
            );
        }
    }

    #[test]
    fn compute_inflight_strips_grows_with_budget() {
        let planner = PyramidPlanner::new(4096, 4096, 256, 0, Layout::DeepZoom).unwrap();
        let plan = planner.plan();
        let small = compute_inflight_strips(&plan, PixelFormat::Rgb8, 512, 0, 1_000_000);
        let large = compute_inflight_strips(&plan, PixelFormat::Rgb8, 512, 0, 100_000_000);
        assert!(large >= small);
    }

    #[test]
    fn estimate_mapreduce_peak_monotonic() {
        let planner = PyramidPlanner::new(2048, 2048, 256, 0, Layout::DeepZoom).unwrap();
        let plan = planner.plan();
        let est_1 = estimate_mapreduce_peak_memory(&plan, PixelFormat::Rgb8, 512, 1, 0);
        let est_4 = estimate_mapreduce_peak_memory(&plan, PixelFormat::Rgb8, 512, 4, 0);
        assert!(est_4 > est_1);
    }

    #[test]
    fn mapreduce_basic_parity() {
        let src = gradient_raster(256, 256);
        let planner = PyramidPlanner::new(256, 256, 128, 0, Layout::DeepZoom).unwrap();
        let plan = planner.plan();

        let ref_sink = MemorySink::new();
        crate::engine::generate_pyramid_observed(
            &src,
            &plan,
            &ref_sink,
            &EngineConfig::default(),
            &NoopObserver,
        )
        .unwrap();
        let mut ref_tiles = ref_sink.tiles();
        ref_tiles.sort_by_key(|t| (t.coord.level, t.coord.row, t.coord.col));

        let mr_sink = MemorySink::new();
        let config = MapReduceConfig {
            memory_budget_bytes: 1_000_000,
            ..MapReduceConfig::default()
        };
        let strip_src = RasterStripSource::new(&src);
        generate_pyramid_mapreduce(
            &strip_src,
            &plan,
            &mr_sink,
            &config,
            &NoopObserver,
            &LocalWorkExecutor,
        )
        .unwrap();
        let mut mr_tiles = mr_sink.tiles();
        mr_tiles.sort_by_key(|t| (t.coord.level, t.coord.row, t.coord.col));

        assert_eq!(ref_tiles.len(), mr_tiles.len());
        for (r, m) in ref_tiles.iter().zip(mr_tiles.iter()) {
            assert_eq!(r.coord, m.coord);
            assert_eq!(r.data, m.data, "tile data diverged at {:?}", m.coord);
        }
    }

    #[test]
    fn mapreduce_rejects_budget_too_small_for_strip() {
        let src = gradient_raster(512, 512);
        let plan = PyramidPlanner::new(512, 512, 256, 0, Layout::DeepZoom)
            .unwrap()
            .plan();
        let config = MapReduceConfig {
            memory_budget_bytes: 100_000,
            ..MapReduceConfig::default()
        };
        let sink = MemorySink::new();
        let err = generate_pyramid_mapreduce(
            &RasterStripSource::new(&src),
            &plan,
            &sink,
            &config,
            &NoopObserver,
            &LocalWorkExecutor,
        )
        .unwrap_err();
        assert!(
            matches!(err, EngineError::BudgetExceeded { .. }),
            "expected BudgetExceeded, got {err:?}",
        );
    }

    #[test]
    fn estimate_accounts_for_channel_backlog() {
        let plan = PyramidPlanner::new(2048, 2048, 256, 0, Layout::DeepZoom)
            .unwrap()
            .plan();
        let without = estimate_mapreduce_peak_memory(&plan, PixelFormat::Rgb8, 512, 2, 0);
        let with = estimate_mapreduce_peak_memory(&plan, PixelFormat::Rgb8, 512, 2, 4_000_000);
        assert!(with > without);
        assert!(with - without >= 4_000_000);
    }

    #[test]
    fn inflight_strips_shrink_when_channel_charged() {
        let plan = PyramidPlanner::new(8192, 8192, 256, 0, Layout::DeepZoom)
            .unwrap()
            .plan();
        let budget = 200_000_000u64;
        let k_no_channel = compute_inflight_strips(&plan, PixelFormat::Rgb8, 512, 0, budget);
        let k_big_channel =
            compute_inflight_strips(&plan, PixelFormat::Rgb8, 512, 100_000_000, budget);
        assert!(
            k_no_channel > 1,
            "test needs a case where several strips fit"
        );
        assert!(k_big_channel <= k_no_channel);
        assert!(k_big_channel >= 1);
    }

    #[test]
    fn mapreduce_real_peak_within_budget() {
        let src = gradient_raster(1024, 1024);
        let plan = PyramidPlanner::new(1024, 1024, 256, 0, Layout::DeepZoom)
            .unwrap()
            .plan();
        let budget = 12_000_000u64;
        let sink = MemorySink::new();
        let config = MapReduceConfig {
            memory_budget_bytes: budget,
            ..MapReduceConfig::default()
        };
        let result = generate_pyramid_mapreduce(
            &RasterStripSource::new(&src),
            &plan,
            &sink,
            &config,
            &NoopObserver,
            &LocalWorkExecutor,
        )
        .unwrap();
        assert!(
            result.peak_memory_bytes > 0,
            "tracker should record the in-flight strips"
        );
        assert!(
            result.peak_memory_bytes <= budget,
            "real peak {} exceeded budget {budget}",
            result.peak_memory_bytes,
        );
    }

    fn near_uniform_raster(w: u32, h: u32, base: u8, delta: u8) -> Raster {
        let bpp = PixelFormat::Rgb8.bytes_per_pixel();
        let mut data = vec![0u8; w as usize * h as usize * bpp];
        for y in 0..h {
            for x in 0..w {
                let off = (y as usize * w as usize + x as usize) * bpp;
                let wobble = ((x + y) % (delta as u32 + 1)) as u8;
                data[off] = base + wobble;
                data[off + 1] = base + wobble;
                data[off + 2] = base + wobble;
            }
        }
        Raster::new(w, h, PixelFormat::Rgb8, data).unwrap()
    }

    #[test]
    fn placeholder_with_tolerance_identical_across_tile_concurrency() {
        let src = near_uniform_raster(256, 256, 100, 2);
        let plan = PyramidPlanner::new(256, 256, 128, 0, Layout::DeepZoom)
            .unwrap()
            .plan();

        let run = |tile_concurrency: usize| {
            let sink = MemorySink::new();
            let config = MapReduceConfig {
                memory_budget_bytes: 1_000_000,
                tile_concurrency,
                blank_tile_strategy: BlankTileStrategy::PlaceholderWithTolerance {
                    max_channel_delta: 2,
                },
                ..MapReduceConfig::default()
            };
            let result = generate_pyramid_mapreduce(
                &RasterStripSource::new(&src),
                &plan,
                &sink,
                &config,
                &NoopObserver,
                &LocalWorkExecutor,
            )
            .unwrap();
            let mut tiles = sink.tiles();
            tiles.sort_by_key(|t| (t.coord.level, t.coord.row, t.coord.col));
            (result.tiles_skipped, tiles)
        };

        let (seq_skipped, seq_tiles) = run(0);
        let (par_skipped, par_tiles) = run(4);

        assert!(
            seq_skipped > 0,
            "sequential path must skip near-uniform tiles under the tolerance"
        );
        assert_eq!(
            seq_skipped, par_skipped,
            "tiles_skipped must be identical at tile_concurrency 0 and >= 2 \
             (parallel path ignored PlaceholderWithTolerance, issue #107)"
        );

        assert_eq!(seq_tiles.len(), par_tiles.len());
        for (s, p) in seq_tiles.iter().zip(par_tiles.iter()) {
            assert_eq!(s.coord, p.coord);
            assert_eq!(
                s.data, p.data,
                "tile bytes diverged between concurrency settings at {:?}",
                p.coord
            );
        }
    }

    #[test]
    fn mapreduce_order_independent_parity_at_concurrency() {
        let src = gradient_raster(1024, 1024);
        let plan = PyramidPlanner::new(1024, 1024, 256, 0, Layout::DeepZoom)
            .unwrap()
            .plan();

        let ref_sink = MemorySink::new();
        crate::engine::generate_pyramid_observed(
            &src,
            &plan,
            &ref_sink,
            &EngineConfig::default(),
            &NoopObserver,
        )
        .unwrap();
        let mut ref_tiles = ref_sink.tiles();
        ref_tiles.sort_by_key(|t| (t.coord.level, t.coord.row, t.coord.col));

        let budget = 6_000_000u64;
        let tile_concurrency = 4usize;

        let strip_height = compute_strip_height(&plan, PixelFormat::Rgb8, budget).unwrap();
        let total_strips = plan.canvas_height.div_ceil(strip_height);
        assert!(
            total_strips >= 2,
            "test needs multiple strips to exercise the multi-strip reduce, got {total_strips}"
        );
        let top = &plan.levels[plan.levels.len() - 1];
        assert!(
            top.cols * top.rows > tile_concurrency as u32,
            "test needs more top-level tiles than workers so the strip is split \
             and writes can reorder (got {} tiles, {tile_concurrency} workers)",
            top.cols * top.rows
        );

        let run = || {
            let sink = MemorySink::new();
            let config = MapReduceConfig {
                memory_budget_bytes: budget,
                tile_concurrency,
                ..MapReduceConfig::default()
            };
            let result = generate_pyramid_mapreduce(
                &RasterStripSource::new(&src),
                &plan,
                &sink,
                &config,
                &NoopObserver,
                &LocalWorkExecutor,
            )
            .unwrap();
            let arrival: Vec<TileCoord> = sink.tiles().into_iter().map(|t| t.coord).collect();
            let mut sorted = sink.tiles();
            sorted.sort_by_key(|t| (t.coord.level, t.coord.row, t.coord.col));
            (result, arrival, sorted)
        };

        let row_major: Vec<TileCoord> = ref_tiles.iter().map(|t| t.coord).collect();
        let mut observed_reorder = false;

        for iteration in 0..8 {
            let (result, arrival, sorted) = run();

            assert_eq!(
                result.tiles_produced,
                plan.total_tile_count(),
                "iteration {iteration}: tile count diverged from the plan"
            );
            assert_eq!(
                ref_tiles.len(),
                sorted.len(),
                "iteration {iteration}: tile count diverged from the sequential reference"
            );
            for (r, m) in ref_tiles.iter().zip(sorted.iter()) {
                assert_eq!(r.coord, m.coord, "iteration {iteration}: coord diverged");
                assert_eq!(
                    r.data, m.data,
                    "iteration {iteration}: tile bytes diverged from reference at {:?}",
                    m.coord
                );
            }

            if arrival != row_major {
                observed_reorder = true;
            }
        }

        if !observed_reorder {
            eprintln!(
                "note: all runs delivered tiles in row-major order; \
                 order-independence still held but no reordering was sampled"
            );
        }
    }

    #[test]
    fn mapreduce_auto_selects_monolithic_for_large_budget() {
        let src = gradient_raster(256, 256);
        let planner = PyramidPlanner::new(256, 256, 128, 0, Layout::DeepZoom).unwrap();
        let plan = planner.plan();
        let config = MapReduceConfig {
            memory_budget_bytes: u64::MAX,
            ..MapReduceConfig::default()
        };
        let sink = MemorySink::new();
        let result = generate_pyramid_mapreduce(
            &RasterStripSource::new(&src),
            &plan,
            &sink,
            &config,
            &NoopObserver,
            &LocalWorkExecutor,
        )
        .unwrap();
        assert_eq!(result.tiles_produced, plan.total_tile_count());
    }
}

#[cfg(test)]
mod single_level_tests {
    use super::*;
    use crate::observe::NoopObserver;
    use crate::pixel::PixelFormat;
    use crate::planner::{Layout, PyramidPlan, PyramidPlanner};
    use crate::raster::Raster;
    use crate::sink::MemorySink;

    fn gradient(w: u32, h: u32) -> Raster {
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

    fn run(plan: &PyramidPlan, src: &Raster) -> MemorySink {
        let sink = MemorySink::new();
        let config = MapReduceConfig {
            memory_budget_bytes: 1_000_000,
            ..MapReduceConfig::default()
        };
        generate_pyramid_mapreduce(
            &RasterStripSource::new(src),
            plan,
            &sink,
            &config,
            &NoopObserver,
            &LocalWorkExecutor,
        )
        .expect("single-level plan must run to completion without underflow panic");
        sink
    }

    #[test]
    fn google_single_tile_image_runs_to_completion() {
        let src = gradient(256, 256);
        let plan = PyramidPlanner::new(256, 256, 256, 0, Layout::Google)
            .unwrap()
            .plan();
        assert_eq!(plan.levels.len(), 1, "expected a single-level plan");
        let sink = run(&plan, &src);
        assert!(
            !sink.tiles().is_empty(),
            "single-level plan should still emit its top-level tile(s)"
        );
    }

    #[test]
    fn deepzoom_one_by_one_source_runs_to_completion() {
        let src = gradient(1, 1);
        let plan = PyramidPlanner::new(1, 1, 256, 0, Layout::DeepZoom)
            .unwrap()
            .plan();
        assert_eq!(plan.levels.len(), 1, "expected a single-level plan");
        let sink = run(&plan, &src);
        assert!(
            !sink.tiles().is_empty(),
            "single-level plan should still emit its top-level tile(s)"
        );
    }
}
