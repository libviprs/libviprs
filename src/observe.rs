use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::SystemTime;

use crate::planner::TileCoord;

#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct WorkerId(pub String);

impl WorkerId {
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl std::fmt::Display for WorkerId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum EngineEvent {
    SourceLoadStarted {
        source_description: String,
    },

    SourceLoaded {
        width: u32,
        height: u32,
        format: crate::pixel::PixelFormat,
        size_bytes: u64,
    },

    PlanCreated {
        levels: u32,
        total_tiles: u64,
        canvas_width: u32,
        canvas_height: u32,
    },

    LevelStarted {
        level: u32,
        width: u32,
        height: u32,
        tile_count: u64,
    },
    TileCompleted {
        coord: TileCoord,
        worker_id: Option<WorkerId>,
        timestamp: Option<SystemTime>,
    },
    TileFailed {
        coord: TileCoord,
        error: String,
        worker_id: Option<WorkerId>,
        timestamp: Option<SystemTime>,
    },
    TileSkippedOnResume {
        coord: TileCoord,
        worker_id: Option<WorkerId>,
        timestamp: Option<SystemTime>,
    },
    RetryAttempted {
        coord: TileCoord,
        attempt: u32,
        worker_id: Option<WorkerId>,
        timestamp: Option<SystemTime>,
    },
    LevelCompleted {
        level: u32,
        tiles_produced: u64,
    },

    StripRendered {
        strip_index: u32,
        total_strips: u32,
    },

    BatchStarted {
        batch_index: u32,
        strips_in_batch: u32,
        total_batches: u32,
    },

    BatchCompleted {
        batch_index: u32,
        tiles_produced: u64,
    },

    StripDispatched {
        worker_id: Option<WorkerId>,
        spec: crate::streaming_mapreduce::StripWorkUnit,
    },

    StripExecutorDone {
        worker_id: Option<WorkerId>,
        spec: crate::streaming_mapreduce::StripWorkUnit,
        duration: std::time::Duration,
    },

    WorkerJoined {
        worker_id: WorkerId,
    },

    WorkerLeft {
        worker_id: WorkerId,
        reason: String,
    },

    MemorySnapshot {
        worker_id: Option<WorkerId>,
        current_bytes: u64,
        peak_bytes: u64,
    },

    CheckpointFlushed {
        tiles: u64,
    },

    Finished {
        total_tiles: u64,
        levels: u32,
    },

    ConversionSourceOpened {
        provider: String,
    },

    ConversionViewResolved {
        included: u64,
        excluded: u64,
    },

    ConversionBatchNormalized {
        entities: u64,
    },

    ConversionArtifactWritten {
        entities: u64,
        bytes: u64,
    },

    ConversionChunkWritten {
        chunk: u64,
        entities: u64,
        bytes: u64,
    },

    ConversionSpoolSpilled {
        bytes: u64,
    },

    ConversionPublished,

    ConversionSheetStarted {
        index: u32,
        total: u32,
        layout: String,
    },

    ConversionSheetFinished {
        index: u32,
        total: u32,
        layout: String,
        status: String,
        code: Option<String>,
    },

    ConversionDiagnostic {
        code: String,
        severity: String,
        message_id: String,
        handle: Option<u64>,
        class: Option<String>,
        block_path: Option<String>,
        layer: Option<String>,
    },

    PipelineComplete,
}

impl EngineEvent {
    pub fn tile_completed(coord: TileCoord) -> Self {
        Self::TileCompleted {
            coord,
            worker_id: None,
            timestamp: Some(SystemTime::now()),
        }
    }

    pub fn tile_failed(coord: TileCoord, error: String) -> Self {
        Self::TileFailed {
            coord,
            error,
            worker_id: None,
            timestamp: Some(SystemTime::now()),
        }
    }

    pub const NAMES_VERSION: u32 = 1;

    pub fn name(&self) -> &'static str {
        match self {
            Self::SourceLoadStarted { .. } => "source_load_started",
            Self::SourceLoaded { .. } => "source_loaded",
            Self::PlanCreated { .. } => "plan_created",
            Self::LevelStarted { .. } => "level_started",
            Self::TileCompleted { .. } => "tile_completed",
            Self::TileFailed { .. } => "tile_failed",
            Self::TileSkippedOnResume { .. } => "tile_skipped_on_resume",
            Self::RetryAttempted { .. } => "retry_attempted",
            Self::LevelCompleted { .. } => "level_completed",
            Self::StripRendered { .. } => "strip_rendered",
            Self::BatchStarted { .. } => "batch_started",
            Self::BatchCompleted { .. } => "batch_completed",
            Self::StripDispatched { .. } => "strip_dispatched",
            Self::StripExecutorDone { .. } => "strip_executor_done",
            Self::WorkerJoined { .. } => "worker_joined",
            Self::WorkerLeft { .. } => "worker_left",
            Self::MemorySnapshot { .. } => "memory_snapshot",
            Self::CheckpointFlushed { .. } => "checkpoint_flushed",
            Self::Finished { .. } => "finished",
            Self::ConversionSourceOpened { .. } => "conversion_source_opened",
            Self::ConversionViewResolved { .. } => "conversion_view_resolved",
            Self::ConversionBatchNormalized { .. } => "conversion_batch_normalized",
            Self::ConversionArtifactWritten { .. } => "conversion_artifact_written",
            Self::ConversionChunkWritten { .. } => "conversion_chunk_written",
            Self::ConversionSpoolSpilled { .. } => "conversion_spool_spilled",
            Self::ConversionPublished => "conversion_published",
            Self::ConversionSheetStarted { .. } => "conversion_sheet_started",
            Self::ConversionSheetFinished { .. } => "conversion_sheet_finished",
            Self::ConversionDiagnostic { .. } => "conversion_diagnostic",
            Self::PipelineComplete => "pipeline_complete",
        }
    }

    pub fn tile_skipped_on_resume(coord: TileCoord) -> Self {
        Self::TileSkippedOnResume {
            coord,
            worker_id: None,
            timestamp: Some(SystemTime::now()),
        }
    }

    pub fn retry_attempted(coord: TileCoord, attempt: u32) -> Self {
        Self::RetryAttempted {
            coord,
            attempt,
            worker_id: None,
            timestamp: Some(SystemTime::now()),
        }
    }
}

pub trait EngineObserver: Send + Sync {
    fn on_event(&self, event: EngineEvent);

    fn on_extensions(&self, _extensions: &crate::extensions::Extensions) {}
}

pub struct NoopObserver;

impl EngineObserver for NoopObserver {
    fn on_event(&self, _event: EngineEvent) {}
}

#[derive(Debug)]
pub struct CollectingObserver {
    events: std::sync::Mutex<Vec<EngineEvent>>,
}

impl CollectingObserver {
    pub fn new() -> Self {
        Self {
            events: std::sync::Mutex::new(Vec::new()),
        }
    }

    pub fn events(&self) -> Vec<EngineEvent> {
        crate::poison::recover(&self.events).clone()
    }

    pub fn event_count(&self) -> usize {
        crate::poison::recover(&self.events).len()
    }
}

impl Default for CollectingObserver {
    fn default() -> Self {
        Self::new()
    }
}

impl EngineObserver for CollectingObserver {
    fn on_event(&self, event: EngineEvent) {
        crate::poison::recover(&self.events).push(event);
    }
}

pub struct FanOutObserver {
    observers: Vec<Arc<dyn EngineObserver>>,
}

impl FanOutObserver {
    pub fn new(observers: Vec<Arc<dyn EngineObserver>>) -> Self {
        Self { observers }
    }

    pub fn push(&mut self, observer: Arc<dyn EngineObserver>) {
        self.observers.push(observer);
    }

    pub fn len(&self) -> usize {
        self.observers.len()
    }

    pub fn is_empty(&self) -> bool {
        self.observers.is_empty()
    }
}

impl std::fmt::Debug for FanOutObserver {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FanOutObserver")
            .field("observers", &self.observers.len())
            .finish()
    }
}

impl EngineObserver for FanOutObserver {
    fn on_event(&self, event: EngineEvent) {
        if let Some((last, rest)) = self.observers.split_last() {
            for obs in rest {
                obs.on_event(event.clone());
            }
            last.on_event(event);
        }
    }

    fn on_extensions(&self, extensions: &crate::extensions::Extensions) {
        for obs in &self.observers {
            obs.on_extensions(extensions);
        }
    }
}

#[derive(Debug, Clone)]
pub struct MemoryTracker {
    current: Arc<AtomicU64>,
    peak: Arc<AtomicU64>,
}

impl MemoryTracker {
    pub fn new() -> Self {
        Self {
            current: Arc::new(AtomicU64::new(0)),
            peak: Arc::new(AtomicU64::new(0)),
        }
    }

    pub fn alloc(&self, bytes: u64) {
        let previous = self
            .current
            .update(Ordering::Relaxed, Ordering::Relaxed, |current| {
                current.saturating_add(bytes)
            });
        self.peak
            .fetch_max(previous.saturating_add(bytes), Ordering::Relaxed);
    }

    pub fn dealloc(&self, bytes: u64) {
        self.current
            .update(Ordering::Relaxed, Ordering::Relaxed, |current| {
                current.saturating_sub(bytes)
            });
    }

    pub fn current_bytes(&self) -> u64 {
        self.current.load(Ordering::Relaxed)
    }

    pub fn peak_bytes(&self) -> u64 {
        self.peak.load(Ordering::Relaxed)
    }

    pub fn reset(&self) {
        self.current.store(0, Ordering::Relaxed);
        self.peak.store(0, Ordering::Relaxed);
    }
}

impl Default for MemoryTracker {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn collecting_observer_captures_events() {
        let obs = CollectingObserver::new();
        obs.on_event(EngineEvent::LevelStarted {
            level: 0,
            width: 1,
            height: 1,
            tile_count: 1,
        });
        obs.on_event(EngineEvent::tile_completed(TileCoord::new(0, 0, 0)));
        obs.on_event(EngineEvent::LevelCompleted {
            level: 0,
            tiles_produced: 1,
        });
        assert_eq!(obs.event_count(), 3);
    }

    #[test]
    fn collecting_observer_preserves_order() {
        let obs = CollectingObserver::new();
        obs.on_event(EngineEvent::LevelStarted {
            level: 5,
            width: 100,
            height: 100,
            tile_count: 4,
        });
        obs.on_event(EngineEvent::Finished {
            total_tiles: 10,
            levels: 6,
        });
        let events = obs.events();
        assert!(matches!(
            events[0],
            EngineEvent::LevelStarted { level: 5, .. }
        ));
        assert!(matches!(
            events[1],
            EngineEvent::Finished {
                total_tiles: 10,
                ..
            }
        ));
    }

    #[test]
    fn poisoned_events_lock_recovers_without_cascade() {
        let obs = CollectingObserver::new();
        obs.on_event(EngineEvent::tile_completed(TileCoord::new(0, 0, 0)));

        let poisoned = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = obs.events.lock().unwrap();
            panic!("worker panic while holding the events lock");
        }));
        assert!(poisoned.is_err(), "the injected panic must unwind");
        assert!(obs.events.is_poisoned(), "the lock must now be poisoned");

        assert_eq!(obs.event_count(), 1);
        assert_eq!(obs.events().len(), 1);
        obs.on_event(EngineEvent::Finished {
            total_tiles: 1,
            levels: 1,
        });
        assert_eq!(obs.event_count(), 2);
    }

    #[test]
    fn every_event_name_is_pinned() {
        use crate::streaming_mapreduce::StripWorkUnit;
        let coord = TileCoord::new(1, 2, 3);
        let spec = StripWorkUnit {
            canvas_y: 0,
            height: 1,
            level: 0,
        };
        let w = || WorkerId("w".to_string());
        let table: Vec<(EngineEvent, &str)> = vec![
            (
                EngineEvent::SourceLoadStarted {
                    source_description: String::new(),
                },
                "source_load_started",
            ),
            (
                EngineEvent::SourceLoaded {
                    width: 1,
                    height: 1,
                    format: crate::pixel::PixelFormat::Rgb8,
                    size_bytes: 3,
                },
                "source_loaded",
            ),
            (
                EngineEvent::PlanCreated {
                    levels: 1,
                    total_tiles: 1,
                    canvas_width: 1,
                    canvas_height: 1,
                },
                "plan_created",
            ),
            (
                EngineEvent::LevelStarted {
                    level: 0,
                    width: 1,
                    height: 1,
                    tile_count: 1,
                },
                "level_started",
            ),
            (EngineEvent::tile_completed(coord), "tile_completed"),
            (
                EngineEvent::tile_failed(coord, String::new()),
                "tile_failed",
            ),
            (
                EngineEvent::tile_skipped_on_resume(coord),
                "tile_skipped_on_resume",
            ),
            (EngineEvent::retry_attempted(coord, 1), "retry_attempted"),
            (
                EngineEvent::LevelCompleted {
                    level: 0,
                    tiles_produced: 1,
                },
                "level_completed",
            ),
            (
                EngineEvent::StripRendered {
                    strip_index: 0,
                    total_strips: 1,
                },
                "strip_rendered",
            ),
            (
                EngineEvent::BatchStarted {
                    batch_index: 0,
                    strips_in_batch: 1,
                    total_batches: 1,
                },
                "batch_started",
            ),
            (
                EngineEvent::BatchCompleted {
                    batch_index: 0,
                    tiles_produced: 1,
                },
                "batch_completed",
            ),
            (
                EngineEvent::StripDispatched {
                    worker_id: Some(w()),
                    spec,
                },
                "strip_dispatched",
            ),
            (
                EngineEvent::StripExecutorDone {
                    worker_id: None,
                    spec,
                    duration: std::time::Duration::ZERO,
                },
                "strip_executor_done",
            ),
            (
                EngineEvent::WorkerJoined { worker_id: w() },
                "worker_joined",
            ),
            (
                EngineEvent::WorkerLeft {
                    worker_id: w(),
                    reason: String::new(),
                },
                "worker_left",
            ),
            (
                EngineEvent::MemorySnapshot {
                    worker_id: None,
                    current_bytes: 0,
                    peak_bytes: 0,
                },
                "memory_snapshot",
            ),
            (
                EngineEvent::CheckpointFlushed { tiles: 1 },
                "checkpoint_flushed",
            ),
            (
                EngineEvent::Finished {
                    total_tiles: 1,
                    levels: 1,
                },
                "finished",
            ),
            (EngineEvent::PipelineComplete, "pipeline_complete"),
        ];
        for (event, want) in &table {
            assert_eq!(event.name(), *want, "{event:?}");
        }
        let mut names: Vec<&str> = table.iter().map(|(e, _)| e.name()).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), table.len(), "two events share a name");
        assert_eq!(EngineEvent::NAMES_VERSION, 1);
    }

    #[test]
    fn failed_and_skipped_tiles_are_not_reported_as_completed() {
        let obs = CollectingObserver::new();
        let failed = TileCoord::new(2, 3, 4);
        let skipped = TileCoord::new(0, 1, 1);
        obs.on_event(EngineEvent::tile_failed(
            failed,
            "sink write failed after retries".to_string(),
        ));
        obs.on_event(EngineEvent::tile_skipped_on_resume(skipped));

        let events = obs.events();
        assert_eq!(events.len(), 2);

        assert!(!matches!(events[0], EngineEvent::TileCompleted { .. }));
        match &events[0] {
            EngineEvent::TileFailed { coord, error, .. } => {
                assert_eq!(*coord, failed);
                assert_eq!(error, "sink write failed after retries");
            }
            other => panic!("expected TileFailed, got {other:?}"),
        }

        assert!(!matches!(events[1], EngineEvent::TileCompleted { .. }));
        assert!(matches!(
            events[1],
            EngineEvent::TileSkippedOnResume { coord, .. } if coord == skipped
        ));
    }

    #[test]
    fn retry_and_checkpoint_events_round_trip() {
        let obs = CollectingObserver::new();
        let coord = TileCoord::new(1, 2, 3);
        obs.on_event(EngineEvent::retry_attempted(coord, 2));
        obs.on_event(EngineEvent::CheckpointFlushed { tiles: 7 });
        let events = obs.events();
        assert!(matches!(
            events[0],
            EngineEvent::RetryAttempted { attempt: 2, .. }
        ));
        assert!(matches!(
            events[1],
            EngineEvent::CheckpointFlushed { tiles: 7 }
        ));
    }

    #[test]
    fn noop_observer_compiles() {
        let obs = NoopObserver;
        obs.on_event(EngineEvent::Finished {
            total_tiles: 0,
            levels: 0,
        });
    }

    #[test]
    fn noop_observer_is_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<NoopObserver>();
    }

    #[test]
    fn collecting_observer_is_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<CollectingObserver>();
    }

    #[test]
    fn memory_tracker_basic() {
        let t = MemoryTracker::new();
        assert_eq!(t.current_bytes(), 0);
        assert_eq!(t.peak_bytes(), 0);

        t.alloc(100);
        assert_eq!(t.current_bytes(), 100);
        assert_eq!(t.peak_bytes(), 100);

        t.alloc(200);
        assert_eq!(t.current_bytes(), 300);
        assert_eq!(t.peak_bytes(), 300);

        t.dealloc(150);
        assert_eq!(t.current_bytes(), 150);
        assert_eq!(t.peak_bytes(), 300);

        t.dealloc(150);
        assert_eq!(t.current_bytes(), 0);
        assert_eq!(t.peak_bytes(), 300);
    }

    #[test]
    fn memory_tracker_reset() {
        let t = MemoryTracker::new();
        t.alloc(500);
        t.reset();
        assert_eq!(t.current_bytes(), 0);
        assert_eq!(t.peak_bytes(), 0);
    }

    #[test]
    fn dealloc_saturates_and_does_not_corrupt_peak() {
        let t = MemoryTracker::new();
        t.alloc(100);
        assert_eq!(t.current_bytes(), 100);

        t.dealloc(150);
        assert_eq!(
            t.current_bytes(),
            0,
            "dealloc must saturate at zero rather than underflow"
        );

        t.alloc(10);
        assert_eq!(t.current_bytes(), 10);
        assert_eq!(
            t.peak_bytes(),
            100,
            "peak must remain the true high-water mark, uncorrupted by underflow"
        );
        assert!(
            t.peak_bytes() < u64::MAX / 2,
            "peak must never be ratcheted to a wrapped garbage value"
        );
    }

    #[test]
    fn alloc_saturates_and_does_not_overflow() {
        let t = MemoryTracker::new();
        t.alloc(u64::MAX - 10);
        assert_eq!(t.current_bytes(), u64::MAX - 10);

        t.alloc(100);
        assert_eq!(
            t.current_bytes(),
            u64::MAX,
            "alloc must saturate at u64::MAX rather than wrap"
        );
        assert_eq!(
            t.peak_bytes(),
            u64::MAX,
            "peak must agree with the saturated current, not with a wrapped one"
        );

        assert!(
            t.current_bytes() > u64::MAX / 2,
            "current must never wrap back around to a small value"
        );
    }

    #[test]
    fn memory_tracker_concurrent() {
        use std::thread;

        let t = MemoryTracker::new();
        let handles: Vec<_> = (0..8)
            .map(|_| {
                let t = t.clone();
                thread::spawn(move || {
                    for _ in 0..100 {
                        t.alloc(10);
                    }
                    for _ in 0..100 {
                        t.dealloc(10);
                    }
                })
            })
            .collect();

        for h in handles {
            h.join().unwrap();
        }

        assert_eq!(t.current_bytes(), 0);
        assert!(t.peak_bytes() > 0);
    }
}
