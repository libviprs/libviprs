#![cfg(feature = "pvec-raster")]

use std::alloc::{GlobalAlloc, Layout as AllocLayout, System};
use std::sync::atomic::{AtomicU64, Ordering};

use libviprs::raster_pvec::pyramid::{RasterPlacement, RasterPyramidOptions, prepare_raster};
use libviprs::sink_pmtiles::PmTilesSink;
use libviprs::sink_pvec::PvecSink;
use libviprs::{EngineBuilder, EngineKind, Layout, PixelFormat, PyramidPlanner, Raster};
use pvec_facade::{Bounds2, Curve, EntityId, Manifest, PvecWriter};
use pvec_geometry::{Point2, Polyline};

struct Counting;

static LIVE: AtomicU64 = AtomicU64::new(0);
static PEAK: AtomicU64 = AtomicU64::new(0);

// SAFETY: every method forwards to `System` and only adds to atomic counters.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: AllocLayout) -> *mut u8 {
        let p = unsafe { System.alloc(l) };
        if !p.is_null() {
            let now = LIVE.fetch_add(l.size() as u64, Ordering::Relaxed) + l.size() as u64;
            PEAK.fetch_max(now, Ordering::Relaxed);
        }
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: AllocLayout) {
        unsafe { System.dealloc(p, l) };
        LIVE.fetch_sub(l.size() as u64, Ordering::Relaxed);
    }
    unsafe fn alloc_zeroed(&self, l: AllocLayout) -> *mut u8 {
        let p = unsafe { System.alloc_zeroed(l) };
        if !p.is_null() {
            let now = LIVE.fetch_add(l.size() as u64, Ordering::Relaxed) + l.size() as u64;
            PEAK.fetch_max(now, Ordering::Relaxed);
        }
        p
    }
    unsafe fn realloc(&self, p: *mut u8, l: AllocLayout, new: usize) -> *mut u8 {
        let q = unsafe { System.realloc(p, l, new) };
        if !q.is_null() {
            let now = if new >= l.size() {
                LIVE.fetch_add((new - l.size()) as u64, Ordering::Relaxed) + (new - l.size()) as u64
            } else {
                LIVE.fetch_sub((l.size() - new) as u64, Ordering::Relaxed) - (l.size() - new) as u64
            };
            PEAK.fetch_max(now, Ordering::Relaxed);
        }
        q
    }
}

#[global_allocator]
static ALLOC: Counting = Counting;

fn scan(w: u32, h: u32) -> Raster {
    let mut data = vec![255u8; w as usize * h as usize];
    for y in 0..h {
        let row = &mut data[y as usize * w as usize..][..w as usize];
        if y % 512 < 3 {
            row.fill(20);
        } else {
            for x in (0..w).step_by(512) {
                for dx in 0..3 {
                    if let Some(p) = row.get_mut((x + dx) as usize) {
                        *p = 20;
                    }
                }
            }
            let d = (y as usize * 7 / 5) % w as usize;
            row[d] = 30;
        }
        for (x, p) in row.iter_mut().enumerate().take(w as usize / 3) {
            let hash = (x as u32).wrapping_mul(2_654_435_761) ^ y.wrapping_mul(40_503);
            *p = ((hash >> 11) & 0xF0) as u8 | 0x08;
        }
    }
    Raster::new(w, h, PixelFormat::Gray8, data).unwrap()
}

fn writer(w: u32, h: u32, spill: &std::path::Path, budget: u64) -> PvecWriter {
    let mut pw = PvecWriter::new(Manifest {
        metres_per_unit: 1.0,
        bounds: Bounds2 {
            min: [0.0, 0.0],
            max: [f64::from(w), f64::from(h)],
        },
        capabilities: Vec::new(),
        producer_id: "libviprs-1331".into(),
        producer_version: "1".into(),
    })
    .unwrap()
    .with_spill(spill, budget)
    .unwrap();
    let ring = Polyline::new(vec![
        Point2 { x: 0.0, y: 0.0 },
        Point2 {
            x: f64::from(w),
            y: 0.0,
        },
        Point2 {
            x: f64::from(w),
            y: f64::from(h),
        },
        Point2 { x: 0.0, y: 0.0 },
    ])
    .unwrap();
    pw.push(EntityId::new(0).unwrap(), &Curve::Polyline(ring))
        .unwrap();
    pw
}

fn peak_above_baseline<T>(f: impl FnOnce() -> T) -> (u64, T) {
    let base = LIVE.load(Ordering::Relaxed);
    PEAK.store(base, Ordering::Relaxed);
    let out = f();
    (PEAK.load(Ordering::Relaxed).saturating_sub(base), out)
}

fn entries(dir: &std::path::Path) -> usize {
    std::fs::read_dir(dir).unwrap().count()
}

#[test]
#[cfg_attr(miri, ignore)]
#[ignore = "memory gate: run with --release --ignored"]
fn the_pvec_sink_peak_stays_flat_with_a_spilling_writer_1850() {
    let (w, h) = match std::env::var("LIBVIPRS_1331_SCAN").as_deref() {
        Ok("a0") => (18_720, 13_240),
        _ => (9_360, 6_620),
    };
    let raster = scan(w, h);
    let plan = PyramidPlanner::new(w, h, 512, 0, Layout::Google)
        .unwrap()
        .plan();
    let budget: u64 = 512 * 1024 * 1024;
    let dir = tempfile::tempdir().unwrap();
    let spill = tempfile::tempdir().unwrap();
    let staging = tempfile::tempdir().unwrap();

    let (pm_peak, _) = peak_above_baseline(|| {
        let out = dir.path().join("scan.pmtiles");
        let sink = PmTilesSink::builder(&out)
            .plan(plan.clone())
            .build()
            .unwrap();
        EngineBuilder::new(&raster, plan.clone(), sink)
            .with_engine(EngineKind::Streaming)
            .with_memory_budget(budget)
            .run()
            .unwrap();
    });

    let options = RasterPyramidOptions::new(RasterPlacement::Explicit([
        1.0,
        0.0,
        0.0,
        -1.0,
        0.0,
        f64::from(h),
    ]));
    let job = prepare_raster(&raster, &plan, &options).unwrap();
    let (pv_peak, sink) = peak_above_baseline(|| {
        let writer = writer(w, h, spill.path(), 4 << 20);
        let sink = PvecSink::new(writer, &job.pyramid, &options).unwrap();
        EngineBuilder::new(job.source.as_ref(), job.pyramid.plan.clone(), &sink)
            .with_engine(EngineKind::Streaming)
            .with_memory_budget(budget)
            .run()
            .unwrap();
        sink
    });
    let tiles = sink.stored_tiles();
    let out = dir.path().join("scan.pvec");
    let (finish_peak, ()) = peak_above_baseline(|| sink.finish_to(&out, staging.path()).unwrap());
    let artifact = std::fs::metadata(&out).unwrap().len();

    eprintln!(
        "1850 scan {w}x{h}, {}: pmtiles peak {} MiB, pvec engine peak {} MiB, pvec finish peak {} MiB (artifact {} MiB, {tiles} tiles)",
        std::env::consts::ARCH,
        pm_peak >> 20,
        pv_peak >> 20,
        finish_peak >> 20,
        artifact >> 20,
    );
    assert!(
        tiles > 0 && artifact > (16 << 20),
        "the artifact has to be big enough to tell"
    );
    assert!(
        pv_peak <= pm_peak + (12 << 20),
        "pvec engine peak {pv_peak} against pmtiles {pm_peak}"
    );
    assert!(
        finish_peak <= artifact + (8 << 20),
        "finishing took {finish_peak} bytes on top of what was live, the artifact is {artifact}: a second copy of it is held"
    );
    assert_eq!(
        entries(staging.path()),
        0,
        "nothing is left in the staging root"
    );
    assert_eq!(
        entries(spill.path()),
        0,
        "nothing is left in the spill root"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn a_failed_publish_leaves_nothing_in_staging_or_spill_1850() {
    let (w, h) = (1_024, 1_024);
    let raster = scan(w, h);
    let plan = PyramidPlanner::new(w, h, 256, 0, Layout::Google)
        .unwrap()
        .plan();
    let options = RasterPyramidOptions::new(RasterPlacement::Explicit([
        1.0,
        0.0,
        0.0,
        -1.0,
        0.0,
        f64::from(h),
    ]));
    let spill = tempfile::tempdir().unwrap();
    let staging = tempfile::tempdir().unwrap();
    let dest = tempfile::tempdir().unwrap();
    let job = prepare_raster(&raster, &plan, &options).unwrap();
    let pw = writer(w, h, spill.path(), 1 << 20);
    let sink = PvecSink::new(pw, &job.pyramid, &options).unwrap();
    EngineBuilder::new(job.source.as_ref(), job.pyramid.plan.clone(), &sink)
        .with_engine(EngineKind::Streaming)
        .run()
        .unwrap();
    let missing = dest.path().join("no-such-dir").join("scan.pvec");
    assert!(sink.finish_to(&missing, staging.path()).is_err());
    assert_eq!(entries(staging.path()), 0);
    assert_eq!(entries(spill.path()), 0);
}
