#![cfg(feature = "serde")]

use libviprs::streaming_mapreduce::StripWorkUnit;
use libviprs::wire::{JobDescriptor, TileBatch};
use libviprs::{
    EngineConfig, EngineEvent, Layout, PixelFormat, PyramidPlanner, TileCoord, WorkerId,
};
use std::time::{Duration, SystemTime};

fn round_trip(event: EngineEvent) {
    let json = serde_json::to_string(&event).expect("serialize EngineEvent");
    let back: EngineEvent = serde_json::from_str(&json).expect("deserialize EngineEvent");
    assert_eq!(back, event, "{json}");
}

#[test]
fn engine_event_round_trips_through_json() {
    let coord = TileCoord {
        level: 3,
        col: 2,
        row: 1,
    };
    let worker = Some(WorkerId::new("pool-1/agent-4"));
    let at = Some(SystemTime::UNIX_EPOCH + Duration::from_millis(1_700_000_000_123));
    let events = vec![
        EngineEvent::SourceLoadStarted {
            source_description: "stdin".into(),
        },
        EngineEvent::SourceLoaded {
            width: 4096,
            height: 2048,
            format: PixelFormat::Rgba8,
            size_bytes: 33_554_432,
        },
        EngineEvent::PlanCreated {
            levels: 5,
            total_tiles: 85,
            canvas_width: 4096,
            canvas_height: 2048,
        },
        EngineEvent::LevelStarted {
            level: 4,
            width: 4096,
            height: 2048,
            tile_count: 64,
        },
        EngineEvent::TileCompleted {
            coord,
            worker_id: worker.clone(),
            timestamp: at,
        },
        EngineEvent::TileFailed {
            coord,
            error: "disk full".into(),
            worker_id: None,
            timestamp: None,
        },
        EngineEvent::TileSkippedOnResume {
            coord,
            worker_id: None,
            timestamp: at,
        },
        EngineEvent::RetryAttempted {
            coord,
            attempt: 2,
            worker_id: worker.clone(),
            timestamp: at,
        },
        EngineEvent::LevelCompleted {
            level: 4,
            tiles_produced: 64,
        },
        EngineEvent::StripRendered {
            strip_index: 1,
            total_strips: 8,
        },
        EngineEvent::BatchStarted {
            batch_index: 0,
            strips_in_batch: 4,
            total_batches: 2,
        },
        EngineEvent::BatchCompleted {
            batch_index: 0,
            tiles_produced: 32,
        },
        EngineEvent::StripDispatched {
            worker_id: worker.clone(),
            spec: StripWorkUnit {
                canvas_y: 512,
                height: 256,
                level: 4,
            },
        },
        EngineEvent::StripExecutorDone {
            worker_id: worker.clone(),
            spec: StripWorkUnit {
                canvas_y: 512,
                height: 256,
                level: 4,
            },
            duration: Duration::from_micros(1_500),
        },
        EngineEvent::WorkerJoined {
            worker_id: WorkerId::new("w"),
        },
        EngineEvent::WorkerLeft {
            worker_id: WorkerId::new("w"),
            reason: "drained".into(),
        },
        EngineEvent::MemorySnapshot {
            worker_id: None,
            current_bytes: 10,
            peak_bytes: 20,
        },
        EngineEvent::CheckpointFlushed { tiles: 40 },
        EngineEvent::Finished {
            total_tiles: 85,
            levels: 5,
        },
        EngineEvent::ConversionSourceOpened {
            provider: "acadrust".into(),
        },
        EngineEvent::ConversionPublished,
        EngineEvent::ConversionSheetFinished {
            index: 2,
            total: 3,
            layout: "A1".into(),
            status: "failed".into(),
            code: Some("E_TIMEOUT".into()),
        },
        EngineEvent::ConversionDiagnostic {
            code: "UnsupportedEntity".into(),
            severity: "warning".into(),
            message_id: "m1".into(),
            handle: Some(0x2f),
            class: None,
            block_path: Some("a/b".into()),
            layer: None,
        },
        EngineEvent::PipelineComplete,
    ];
    for event in events {
        round_trip(event);
    }
}

#[test]
fn the_default_stamped_tile_event_round_trips() {
    round_trip(EngineEvent::tile_completed(TileCoord {
        level: 0,
        col: 0,
        row: 0,
    }));
}

#[test]
fn a_job_envelope_executes_without_the_plan_in_process() {
    let plan = PyramidPlanner::new(2048, 1024, 256, 0, Layout::DeepZoom)
        .expect("valid planner parameters")
        .plan();
    let job = JobDescriptor {
        job_id: "job-7".into(),
        plan: plan.clone(),
        config: EngineConfig::default().with_concurrency(2),
        source: "s3://bucket/source.png".into(),
    };
    let batch = TileBatch {
        job_id: "job-7".into(),
        batch_index: 3,
        tiles: vec![
            TileCoord {
                level: plan.levels.len() as u32 - 1,
                col: 0,
                row: 0,
            },
            TileCoord {
                level: plan.levels.len() as u32 - 1,
                col: 1,
                row: 0,
            },
        ],
    };

    let job_json = serde_json::to_string(&job).expect("serialize JobDescriptor");
    let batch_json = serde_json::to_string(&batch).expect("serialize TileBatch");

    let job_back: JobDescriptor = serde_json::from_str(&job_json).expect("deserialize job");
    let batch_back: TileBatch = serde_json::from_str(&batch_json).expect("deserialize batch");

    assert_eq!(job_back.job_id, batch_back.job_id);
    assert_eq!(job_back.plan, plan);
    assert_eq!(job_back.config.concurrency, 2);
    assert_eq!(job_back.source, "s3://bucket/source.png");
    assert_eq!(batch_back, batch);
    for tile in &batch_back.tiles {
        assert!((tile.level as usize) < job_back.plan.levels.len());
    }
}
