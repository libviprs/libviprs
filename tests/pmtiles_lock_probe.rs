use std::cell::Cell;
use std::io;
use std::path::{Path, PathBuf};
use std::time::Instant;

use libviprs::planner::{Layout, PyramidPlan, PyramidPlanner, TileCoord};
use libviprs::pmtiles::{FileRangeReader, RangeReader, Reader, Writer, WriterOptions};
use libviprs::pyramid_reader::{DirectoryPyramidReader, PyramidReader};
use libviprs::sink::TileFormat;
use libviprs::sink_pmtiles::{PmTilesSink, tile_coord_to_zxy};
use libviprs::{EngineBuilder, FsSink, PixelFormat, Raster};

const CELL: (u32, u32, u32) = (8192, 8192, 64);

const READ_SAMPLES: usize = 20_000;

const RANDOM_SEED: u64 = 0x5EED_1234_ABCD_0001;

thread_local! {
    static READS: Cell<(u64, u64)> = const { Cell::new((0, 0)) };
}

fn reads_snapshot() -> (u64, u64) {
    READS.with(Cell::get)
}

struct TimedSource(FileRangeReader);

impl RangeReader for TimedSource {
    fn read_range(&self, offset: u64, len: usize) -> io::Result<Vec<u8>> {
        let at = Instant::now();
        let out = self.0.read_range(offset, len);
        let ns = at.elapsed().as_nanos() as u64;
        READS.with(|cell| {
            let (calls, total) = cell.get();
            cell.set((calls + 1, total + ns));
        });
        out
    }

    fn size(&self) -> io::Result<Option<u64>> {
        self.0.size()
    }
}

#[derive(Clone, Copy, Default)]
struct Rec {
    lat_ns: u64,
    read_ns: u64,
    reads: u64,
    blocked_ns: u64,
    held_ns: u64,
    acquisitions: u64,
}

#[cfg(pmtiles_lock_probe)]
fn lock_snapshot() -> libviprs::pmtiles::reader::lock_probe::Stats {
    libviprs::pmtiles::reader::lock_probe::snapshot()
}

#[cfg(pmtiles_lock_probe)]
fn lock_delta(
    before: libviprs::pmtiles::reader::lock_probe::Stats,
    after: libviprs::pmtiles::reader::lock_probe::Stats,
) -> (u64, u64, u64) {
    (
        after.blocked_ns - before.blocked_ns,
        after.held_ns - before.held_ns,
        after.acquisitions - before.acquisitions,
    )
}

#[cfg(not(pmtiles_lock_probe))]
#[derive(Clone, Copy)]
struct NoLockStats;

#[cfg(not(pmtiles_lock_probe))]
fn lock_snapshot() -> NoLockStats {
    NoLockStats
}

#[cfg(not(pmtiles_lock_probe))]
fn lock_delta(_before: NoLockStats, _after: NoLockStats) -> (u64, u64, u64) {
    (0, 0, 0)
}

#[derive(Clone, Copy, Default)]
struct Shape {
    max_depth: u64,
    scanned: u64,
    reordered: u64,
    hits: u64,
    voluntary: u64,
    involuntary: u64,
}

impl Shape {
    fn merge(self, other: Self) -> Self {
        Self {
            max_depth: self.max_depth.max(other.max_depth),
            scanned: self.scanned + other.scanned,
            reordered: self.reordered + other.reordered,
            hits: self.hits + other.hits,
            voluntary: self.voluntary + other.voluntary,
            involuntary: self.involuntary + other.involuntary,
        }
    }

    fn with_thread_switches(mut self) -> Self {
        if let Ok(status) = std::fs::read_to_string("/proc/thread-self/status") {
            for line in status.lines() {
                if let Some(rest) = line.strip_prefix("voluntary_ctxt_switches:") {
                    self.voluntary = rest.trim().parse().unwrap_or(0);
                } else if let Some(rest) = line.strip_prefix("nonvoluntary_ctxt_switches:") {
                    self.involuntary = rest.trim().parse().unwrap_or(0);
                }
            }
        }
        self
    }
}

#[cfg(pmtiles_lock_probe)]
fn shape_now() -> Shape {
    let stats = libviprs::pmtiles::reader::lock_probe::snapshot();
    Shape {
        max_depth: stats.max_depth,
        scanned: stats.scanned,
        reordered: stats.reordered,
        hits: stats.hits,
        ..Shape::default()
    }
}

#[cfg(not(pmtiles_lock_probe))]
fn shape_now() -> Shape {
    Shape::default()
}

fn timed_pass<T: Sync>(
    targets: &[T],
    coords: &[TileCoord],
    threads: usize,
    lookup: &(dyn Fn(&T, TileCoord) -> usize + Sync),
) -> (Vec<Rec>, Shape) {
    let chunk = coords.len().div_ceil(threads.max(1));
    let parts: Vec<(Vec<Rec>, Shape)> = std::thread::scope(|scope| {
        let handles: Vec<_> = coords
            .chunks(chunk.max(1))
            .enumerate()
            .map(|(index, slice)| {
                let target = &targets[index % targets.len()];
                scope.spawn(move || {
                    let mut out = Vec::with_capacity(slice.len());
                    for coord in slice {
                        let reads_before = reads_snapshot();
                        let lock_before = lock_snapshot();
                        let at = Instant::now();
                        let bytes = lookup(target, *coord);
                        let lat_ns = at.elapsed().as_nanos() as u64;
                        let lock_after = lock_snapshot();
                        let reads_after = reads_snapshot();
                        assert!(bytes > 0, "a planned coordinate is present");
                        let (blocked_ns, held_ns, acquisitions) =
                            lock_delta(lock_before, lock_after);
                        out.push(Rec {
                            lat_ns,
                            read_ns: reads_after.1 - reads_before.1,
                            reads: reads_after.0 - reads_before.0,
                            blocked_ns,
                            held_ns,
                            acquisitions,
                        });
                    }
                    (out, shape_now().with_thread_switches())
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("a probe thread does not panic"))
            .collect()
    });
    let mut recs = Vec::with_capacity(coords.len());
    let mut shape = Shape::default();
    for (part, seen) in parts {
        recs.extend(part);
        shape = shape.merge(seen);
    }
    (recs, shape)
}

fn percentile(sorted: &[u64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let rank = ((sorted.len() as f64) * p).ceil() as usize;
    let index = rank.clamp(1, sorted.len()) - 1;
    sorted[index] as f64 / 1000.0
}

fn quantiles(values: &mut [u64]) -> String {
    values.sort_unstable();
    format!(
        "{{\"p50\":{:.3},\"p90\":{:.3},\"p99\":{:.3},\"p999\":{:.3},\"max\":{:.3}}}",
        percentile(values, 0.50),
        percentile(values, 0.90),
        percentile(values, 0.99),
        percentile(values, 0.999),
        percentile(values, 1.0),
    )
}

fn mean_us(values: impl Iterator<Item = u64>, count: usize) -> f64 {
    if count == 0 {
        return 0.0;
    }
    values.sum::<u64>() as f64 / count as f64 / 1000.0
}

fn summarise(
    arm: &str,
    threads: usize,
    round: usize,
    recs: &[Rec],
    shape: Shape,
    note: &str,
) -> String {
    let mut lat: Vec<u64> = recs.iter().map(|r| r.lat_ns).collect();
    let mut blocked: Vec<u64> = recs.iter().map(|r| r.blocked_ns).collect();
    let mut held: Vec<u64> = recs.iter().map(|r| r.held_ns).collect();
    let mut read: Vec<u64> = recs.iter().map(|r| r.read_ns).collect();

    let lat_block = quantiles(&mut lat);
    let blocked_block = quantiles(&mut blocked);
    let held_block = quantiles(&mut held);
    let read_block = quantiles(&mut read);

    let mut by_latency: Vec<Rec> = recs.to_vec();
    by_latency.sort_unstable_by_key(|r| r.lat_ns);
    let tail_from = by_latency.len() - by_latency.len() / 100;
    let tail = &by_latency[tail_from..];
    let tail_lat: u64 = tail.iter().map(|r| r.lat_ns).sum();
    let tail_blocked: u64 = tail.iter().map(|r| r.blocked_ns).sum();
    let tail_held: u64 = tail.iter().map(|r| r.held_ns).sum();
    let tail_read: u64 = tail.iter().map(|r| r.read_ns).sum();

    let all_lat: u64 = recs.iter().map(|r| r.lat_ns).sum();
    let all_blocked: u64 = recs.iter().map(|r| r.blocked_ns).sum();
    let all_held: u64 = recs.iter().map(|r| r.held_ns).sum();
    let all_read: u64 = recs.iter().map(|r| r.read_ns).sum();
    let acquisitions: u64 = recs.iter().map(|r| r.acquisitions).sum();
    let reads: u64 = recs.iter().map(|r| r.reads).sum();

    let share = |part: u64, whole: u64| {
        if whole == 0 {
            0.0
        } else {
            part as f64 / whole as f64
        }
    };

    format!(
        "{{\"arm\":\"{arm}\",\"threads\":{threads},\"round\":{round},\"n\":{n},\
\"lat_us\":{lat_block},\"blocked_us\":{blocked_block},\"held_us\":{held_block},\
\"read_us\":{read_block},\
\"tail\":{{\"n\":{tail_n},\"lat_mean_us\":{tail_lat_mean:.3},\
\"blocked_mean_us\":{tail_blocked_mean:.3},\"held_mean_us\":{tail_held_mean:.3},\
\"read_mean_us\":{tail_read_mean:.3},\"blocked_share\":{tail_blocked_share:.4},\
\"held_share\":{tail_held_share:.4},\"read_share\":{tail_read_share:.4}}},\
\"whole\":{{\"blocked_share\":{whole_blocked_share:.4},\"held_share\":{whole_held_share:.4},\
\"read_share\":{whole_read_share:.4},\"acq_per_lookup\":{acq:.3},\
\"reads_per_lookup\":{rd:.3}}},\
\"cache\":{{\"max_depth\":{depth},\"scanned_per_hit\":{scan:.2},\
\"moved_per_hit\":{moved:.2},\"hits\":{hits}}},\
\"parks\":{{\"voluntary\":{vol},\"involuntary\":{invol}}},\"note\":\"{note}\"}}",
        n = recs.len(),
        tail_n = tail.len(),
        tail_lat_mean = mean_us(tail.iter().map(|r| r.lat_ns), tail.len()),
        tail_blocked_mean = mean_us(tail.iter().map(|r| r.blocked_ns), tail.len()),
        tail_held_mean = mean_us(tail.iter().map(|r| r.held_ns), tail.len()),
        tail_read_mean = mean_us(tail.iter().map(|r| r.read_ns), tail.len()),
        tail_blocked_share = share(tail_blocked, tail_lat),
        tail_held_share = share(tail_held, tail_lat),
        tail_read_share = share(tail_read, tail_lat),
        whole_blocked_share = share(all_blocked, all_lat),
        whole_held_share = share(all_held, all_lat),
        whole_read_share = share(all_read, all_lat),
        acq = acquisitions as f64 / recs.len().max(1) as f64,
        rd = reads as f64 / recs.len().max(1) as f64,
        depth = shape.max_depth,
        scan = shape.scanned as f64 / shape.hits.max(1) as f64,
        moved = shape.reordered as f64 / shape.hits.max(1) as f64,
        hits = shape.hits,
        vol = shape.voluntary,
        invol = shape.involuntary,
    )
}

fn plan_for(width: u32, height: u32, tile_size: u32) -> PyramidPlan {
    PyramidPlanner::new(width, height, tile_size, 0, Layout::Xyz)
        .expect("a plan is valid")
        .plan()
}

fn coordinates(plan: &PyramidPlan) -> Vec<TileCoord> {
    let mut out = Vec::new();
    for level in &plan.levels {
        for row in 0..level.rows {
            for col in 0..level.cols {
                out.push(TileCoord {
                    level: level.level,
                    col,
                    row,
                });
            }
        }
    }
    out
}

struct Splitmix(u64);

impl Splitmix {
    fn below(&mut self, bound: usize) -> usize {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        let value = z ^ (z >> 31);
        if bound == 0 {
            0
        } else {
            (value % bound as u64) as usize
        }
    }
}

fn gradient(width: u32, height: u32) -> Raster {
    let mut data = vec![0u8; width as usize * height as usize * 3];
    for y in 0..height {
        for x in 0..width {
            let off = (y as usize * width as usize + x as usize) * 3;
            data[off] = (x % 251) as u8;
            data[off + 1] = (y % 241) as u8;
            data[off + 2] = ((x * 7 + y * 13) % 239) as u8;
        }
    }
    Raster::new(width, height, PixelFormat::Rgb8, data).expect("a gradient raster is well formed")
}

fn ensure_pyramids(dir: &Path, plan: &PyramidPlan) -> (PathBuf, PathBuf) {
    let archive = dir.join("pyramid.pmtiles");
    let tree = dir.join("tree");
    if archive.is_file() && tree.is_dir() {
        println!("probe: reusing the pyramids already in {}", dir.display());
        return (archive, tree);
    }
    std::fs::create_dir_all(dir).expect("the probe directory is writable");
    let source = gradient(CELL.0, CELL.1);
    if !archive.is_file() {
        let sink = PmTilesSink::builder(&archive)
            .plan(plan.clone())
            .tile_format(TileFormat::Png)
            .build()
            .expect("the archive sink builds");
        EngineBuilder::new(&source, plan.clone(), sink)
            .run()
            .expect("the archive run succeeds");
    }
    if !tree.is_dir() {
        let sink = FsSink::new(&tree, plan.clone()).with_format(TileFormat::Png);
        EngineBuilder::new(&source, plan.clone(), sink)
            .run()
            .expect("the directory run succeeds");
    }
    (archive, tree)
}

fn ensure_deep_archive(dir: &Path, coords: &[TileCoord], leaf_entries: usize) -> PathBuf {
    let archive = dir.join(format!("deep-{leaf_entries}.pmtiles"));
    if archive.is_file() {
        return archive;
    }
    let options = WriterOptions::default().with_leaf_entries(leaf_entries);
    let mut writer = Writer::create(&archive, options).expect("the deep writer opens");
    let mut payload = vec![0u8; 1500];
    for (index, coord) in coords.iter().enumerate() {
        let (z, x, y) = tile_coord_to_zxy(*coord).expect("a planned coordinate is addressable");
        for (at, byte) in payload.iter_mut().enumerate() {
            *byte = ((index * 31 + at * 17) % 251) as u8;
        }
        let mut hash = [0u8; 32];
        hash[..8].copy_from_slice(&(index as u64).to_le_bytes());
        writer
            .add_tile_with_hash(z, x, y, &payload, hash)
            .expect("a tile is added");
    }
    writer.finish().expect("the deep archive finishes");
    archive
}

fn loadavg() -> String {
    std::fs::read_to_string("/proc/loadavg")
        .map(|line| {
            line.split_whitespace()
                .take(3)
                .collect::<Vec<_>>()
                .join(" ")
        })
        .unwrap_or_else(|_| "unknown".to_string())
}

fn env_usize(name: &str, fallback: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|raw| raw.parse().ok())
        .unwrap_or(fallback)
}

#[test]
#[cfg_attr(miri, ignore)]
#[ignore = "a measurement, not an assertion: it generates two 21851-tile pyramids and runs millions of lookups"]
fn the_concurrent_tail_is_attributed() {
    let dir = PathBuf::from(
        std::env::var("LIBVIPRS_PROBE_DIR")
            .expect("LIBVIPRS_PROBE_DIR names the scratch directory"),
    );
    let rounds = env_usize("LIBVIPRS_PROBE_ROUNDS", 20);
    let thread_counts: Vec<usize> = std::env::var("LIBVIPRS_PROBE_THREADS")
        .unwrap_or_else(|_| "1,2,4,8".to_string())
        .split(',')
        .map(|raw| raw.trim().parse().expect("a thread count is a number"))
        .collect();
    let arms: Vec<String> = std::env::var("LIBVIPRS_PROBE_ARMS")
        .unwrap_or_else(|_| "pm-shared,pm-perthread,dir,pm-deep".to_string())
        .split(',')
        .map(|raw| raw.trim().to_string())
        .collect();
    let wants = |arm: &str| arms.iter().any(|name| name == arm);

    let plan = plan_for(CELL.0, CELL.1, CELL.2);
    let all = coordinates(&plan);
    assert_eq!(all.len(), 21_851, "the leaf-bearing cell plans 21851 tiles");
    let samples = READ_SAMPLES.min(all.len());
    let mut rng = Splitmix(RANDOM_SEED);
    let random: Vec<TileCoord> = (0..samples).map(|_| all[rng.below(all.len())]).collect();

    let (archive, tree) = ensure_pyramids(&dir, &plan);

    let shape = Reader::open(&archive).expect("the archive opens");
    let root = shape.root_entries();
    let leaf_pointers = root.iter().filter(|entry| entry.is_leaf()).count();
    println!(
        "probe: {} root entries, {leaf_pointers} of them leaf pointers; MAX_CACHED_LEAVES is {}",
        root.len(),
        libviprs::pmtiles::reader::MAX_CACHED_LEAVES,
    );
    drop(shape);
    println!(
        "probe: cfg pmtiles_lock_probe is {}",
        if cfg!(pmtiles_lock_probe) {
            "ON"
        } else {
            "OFF (blocked and held columns will be zero)"
        }
    );
    println!(
        "probe: available_parallelism {:?}, loadavg {}",
        std::thread::available_parallelism(),
        loadavg()
    );

    let mut lines: Vec<String> = Vec::new();

    let shared = Reader::new(TimedSource(
        FileRangeReader::open(&archive).expect("the archive opens for ranged reads"),
    ))
    .expect("the shared reader opens");
    let shared_lookup = |reader: &Reader<TimedSource>, coord: TileCoord| {
        let (z, x, y) = tile_coord_to_zxy(coord).expect("a planned coordinate is addressable");
        reader
            .get_tile(z, x, y)
            .expect("a lookup succeeds")
            .map_or(0, |bytes| bytes.len())
    };

    let per_thread: Vec<Reader<TimedSource>> = (0..*thread_counts.iter().max().unwrap_or(&8))
        .map(|_| {
            Reader::new(TimedSource(
                FileRangeReader::open(&archive).expect("the archive opens for ranged reads"),
            ))
            .expect("a per-thread reader opens")
        })
        .collect();

    let directory = DirectoryPyramidReader::try_open(&tree, plan.clone(), TileFormat::Png)
        .expect("the tree opens for reading");
    let dir_lookup = |reader: &DirectoryPyramidReader, coord: TileCoord| {
        reader
            .tile(coord)
            .expect("a lookup succeeds")
            .map_or(0, |bytes| bytes.len())
    };

    let deep = if wants("pm-deep") {
        let leaf_entries = env_usize("LIBVIPRS_PROBE_DEEP_LEAF_ENTRIES", 350);
        let path = ensure_deep_archive(&dir, &all, leaf_entries);
        let shape = Reader::open(&path).expect("the deep archive opens");
        let leaves = shape.root_entries().iter().filter(|e| e.is_leaf()).count();
        println!(
            "probe: deep archive at {leaf_entries} entries a leaf holds {} root entries, {leaves} leaf pointers",
            shape.root_entries().len()
        );
        drop(shape);
        let readers = vec![
            Reader::new(TimedSource(
                FileRangeReader::open(&path).expect("the deep archive opens for ranged reads"),
            ))
            .expect("the deep reader opens"),
        ];
        Some(readers)
    } else {
        None
    };

    let warm = all.clone();
    for _ in 0..2 {
        let _ = timed_pass(std::slice::from_ref(&shared), &warm, 1, &shared_lookup);
        for reader in &per_thread {
            let _ = timed_pass(std::slice::from_ref(reader), &warm, 1, &shared_lookup);
        }
        let _ = timed_pass(std::slice::from_ref(&directory), &random, 1, &dir_lookup);
        if let Some(readers) = &deep {
            let _ = timed_pass(&readers[..1], &warm, 1, &shared_lookup);
        }
    }

    for round in 0..rounds {
        for &threads in &thread_counts {
            if wants("pm-shared") {
                let (recs, shape) = timed_pass(
                    std::slice::from_ref(&shared),
                    &random,
                    threads,
                    &shared_lookup,
                );
                lines.push(summarise(
                    "pm-shared",
                    threads,
                    round,
                    &recs,
                    shape,
                    &format!("load {}", loadavg()),
                ));
            }
            if wants("pm-perthread") {
                let (recs, shape) =
                    timed_pass(&per_thread[..threads], &random, threads, &shared_lookup);
                lines.push(summarise("pm-perthread", threads, round, &recs, shape, ""));
            }
            if wants("dir") {
                let (recs, shape) = timed_pass(
                    std::slice::from_ref(&directory),
                    &random,
                    threads,
                    &dir_lookup,
                );
                lines.push(summarise("dir", threads, round, &recs, shape, ""));
            }
            if let Some(readers) = &deep {
                let (recs, shape) = timed_pass(&readers[..1], &random, threads, &shared_lookup);
                lines.push(summarise("pm-deep", threads, round, &recs, shape, ""));
            }
        }
        println!(
            "probe: round {} of {rounds} done, load {}",
            round + 1,
            loadavg()
        );
    }

    #[cfg(pmtiles_lock_probe)]
    {
        let stats = libviprs::pmtiles::reader::lock_probe::snapshot();
        println!(
            "probe: main-thread lock stats after everything: {stats:?} (the pass threads' own \
             totals are folded into the per-lookup columns)"
        );
    }

    for line in &lines {
        println!("PROBE {line}");
    }
    if let Ok(path) = std::env::var("LIBVIPRS_PROBE_OUT") {
        std::fs::write(&path, lines.join("\n") + "\n").expect("the probe output is writable");
        println!("probe: wrote {} lines to {path}", lines.len());
    }
}

#[test]
fn the_percentile_rule_is_the_harness_rule() {
    let sorted: Vec<u64> = (1..=100).map(|n| n * 1000).collect();
    assert_eq!(percentile(&sorted, 0.50), 50.0);
    assert_eq!(percentile(&sorted, 0.99), 99.0);
    assert_eq!(percentile(&sorted, 1.0), 100.0);
    assert_eq!(percentile(&[], 0.99), 0.0);
}
