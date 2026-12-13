use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};

use libviprs::checksum::ChecksumMode;
use libviprs::dedupe::DedupeStrategy;
use libviprs::engine::EngineConfig;
use libviprs::engine_builder::{EngineBuilder, EngineKind};
use libviprs::manifest::{ChecksumAlgo, ManifestBuilder};
use libviprs::pixel::PixelFormat;
use libviprs::planner::{Layout, PyramidPlan, PyramidPlanner};
use libviprs::raster::Raster;
use libviprs::resume::{JobCheckpoint, ResumePolicy};
use libviprs::sink::{FsSink, SinkError, Tile, TileSink};

const SEED_LOG: &str = ".libviprs-job.refs";
const SENTINEL: &[u8] = b"not a tile";

fn source() -> Raster {
    let (w, h) = (128u32, 128u32);
    let bpp = PixelFormat::Rgb8.bytes_per_pixel();
    let mut data = vec![0xFFu8; w as usize * h as usize * bpp];
    for y in 56..72 {
        for x in 56..72 {
            let off = (y * w as usize + x) * bpp;
            data[off] = 0x10;
            data[off + 1] = 0x20;
            data[off + 2] = 0xF0;
        }
    }
    Raster::new(w, h, PixelFormat::Rgb8, data).unwrap()
}

fn plan() -> PyramidPlan {
    PyramidPlanner::new(128, 128, 32, 0, Layout::DeepZoom)
        .unwrap()
        .plan()
}

fn sink(base: &Path, plan: &PyramidPlan) -> FsSink {
    FsSink::new(base.to_path_buf(), plan.clone())
        .with_dedupe(DedupeStrategy::Blanks)
        .with_manifest(ManifestBuilder::new())
        .with_checksums(ChecksumMode::EmitOnly, ChecksumAlgo::Blake3)
}

struct CrashAfter<S: TileSink> {
    inner: S,
    ok_left: AtomicU32,
}

impl<S: TileSink> TileSink for CrashAfter<S> {
    fn write_tile(&self, tile: &Tile) -> Result<(), SinkError> {
        if self.ok_left.load(Ordering::SeqCst) == 0 {
            return Err(SinkError::Other("deliberate mid-run failure".into()));
        }
        self.ok_left.fetch_sub(1, Ordering::SeqCst);
        self.inner.write_tile(tile)
    }
    fn finish(&self) -> Result<(), SinkError> {
        self.inner.finish()
    }
    fn inner_sink(&self) -> Option<&dyn TileSink> {
        Some(&self.inner)
    }
}

fn builder<'a, S: TileSink + 'a>(
    src: &'a Raster,
    plan: &PyramidPlan,
    s: S,
) -> EngineBuilder<'a, S> {
    EngineBuilder::new(src, plan.clone(), s)
        .with_engine(EngineKind::Monolithic)
        .with_resume(ResumePolicy::resume().with_checkpoint_every(2))
        .with_config(EngineConfig::default().with_concurrency(1))
}

fn manifest(base: &Path) -> serde_json::Value {
    let mut v: serde_json::Value =
        serde_json::from_slice(&std::fs::read(base.join("manifest.json")).unwrap()).unwrap();
    v.as_object_mut().unwrap().remove("created_at");
    v
}

fn crash(src: &Raster, plan: &PyramidPlan, base: &Path) {
    let crashing = CrashAfter {
        inner: sink(base, plan),
        ok_left: AtomicU32::new(plan.total_tile_count() as u32 / 2),
    };
    assert!(builder(src, plan, &crashing).run().is_err());
}

fn reference(src: &Raster, plan: &PyramidPlan) -> serde_json::Value {
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("out");
    builder(src, plan, sink(&base, plan)).run().unwrap();
    manifest(&base)
}

fn finished_plain_tile(base: &Path, plan: &PyramidPlan) -> PathBuf {
    let meta = JobCheckpoint::load(base).unwrap().expect("checkpoint");
    meta.completed_tiles
        .iter()
        .filter(|c| (1..=2).contains(&c.col) && (1..=2).contains(&c.row))
        .filter_map(|c| plan.tile_path(*c, "png"))
        .map(|rel| base.join(rel))
        .find(|p| std::fs::metadata(p).map(|m| m.len() > 1).unwrap_or(false))
        .expect("a finished non-blank tile")
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1859_a_crashed_dedupe_run_leaves_a_seed_log_next_to_the_segments() {
    let (src, plan) = (source(), plan());
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("out");
    crash(&src, &plan, &base);
    assert!(base.join(SEED_LOG).exists(), "no seed log written");
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1859_a_resumed_dedupe_run_does_not_re_render_a_finished_tile() {
    let (src, plan) = (source(), plan());
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("out");
    crash(&src, &plan, &base);
    let finished = finished_plain_tile(&base, &plan);
    std::fs::write(&finished, SENTINEL).unwrap();
    builder(&src, &plan, sink(&base, &plan)).run().unwrap();
    assert_eq!(
        std::fs::read(&finished).unwrap(),
        SENTINEL,
        "the finished tile was written again on resume"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1859_a_resumed_dedupe_run_writes_the_uninterrupted_manifest() {
    let (src, plan) = (source(), plan());
    let expected = reference(&src, &plan);
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("out");
    crash(&src, &plan, &base);
    builder(&src, &plan, sink(&base, &plan)).run().unwrap();
    assert_eq!(manifest(&base), expected);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1859_a_resume_with_the_seed_log_still_matches_after_a_second_crash() {
    let (src, plan) = (source(), plan());
    let expected = reference(&src, &plan);
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("out");
    crash(&src, &plan, &base);
    let again = CrashAfter {
        inner: sink(&base, &plan),
        ok_left: AtomicU32::new(3),
    };
    assert!(builder(&src, &plan, &again).run().is_err());
    builder(&src, &plan, sink(&base, &plan)).run().unwrap();
    assert_eq!(manifest(&base), expected);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1859_a_legacy_checkpoint_without_a_seed_log_still_resumes() {
    let (src, plan) = (source(), plan());
    let expected = reference(&src, &plan);
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("out");
    crash(&src, &plan, &base);
    let _ = std::fs::remove_file(base.join(SEED_LOG));
    let finished = finished_plain_tile(&base, &plan);
    std::fs::write(&finished, SENTINEL).unwrap();
    builder(&src, &plan, sink(&base, &plan)).run().unwrap();
    assert_eq!(manifest(&base), expected);
    assert_ne!(std::fs::read(&finished).unwrap(), SENTINEL);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1859_a_short_seed_log_falls_back_to_rendering_the_rest() {
    let (src, plan) = (source(), plan());
    let expected = reference(&src, &plan);
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("out");
    crash(&src, &plan, &base);
    let log = base.join(SEED_LOG);
    let len = std::fs::metadata(&log).map(|m| m.len()).unwrap_or(0);
    assert!(len > 40, "no seed log to shorten");
    std::fs::OpenOptions::new()
        .write(true)
        .open(&log)
        .unwrap()
        .set_len(len / 2)
        .unwrap();
    builder(&src, &plan, sink(&base, &plan)).run().unwrap();
    assert_eq!(manifest(&base), expected);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1859_a_corrupt_seed_log_falls_back_to_rendering() {
    let (src, plan) = (source(), plan());
    let expected = reference(&src, &plan);
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("out");
    crash(&src, &plan, &base);
    let log = base.join(SEED_LOG);
    let mut bytes = std::fs::read(&log).expect("seed log");
    for b in bytes.iter_mut().skip(40) {
        *b ^= 0xA5;
    }
    std::fs::write(&log, bytes).unwrap();
    builder(&src, &plan, sink(&base, &plan)).run().unwrap();
    assert_eq!(manifest(&base), expected);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1859_resuming_a_finished_run_writes_the_same_manifest() {
    let (src, plan) = (source(), plan());
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("out");
    builder(&src, &plan, sink(&base, &plan)).run().unwrap();
    let first = manifest(&base);
    builder(&src, &plan, sink(&base, &plan)).run().unwrap();
    assert_eq!(manifest(&base), first);
}
