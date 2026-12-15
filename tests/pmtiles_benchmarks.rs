use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use libviprs::planner::{Layout, PyramidPlan, PyramidPlanner, TileCoord};
use libviprs::pmtiles::{Entry, FileRangeReader, Header, RangeReader};
use libviprs::pyramid_reader::{DirectoryPyramidReader, PmTilesPyramidReader, PyramidReader};
use libviprs::sink::TileFormat;
use libviprs::sink_pmtiles::PmTilesSink;
use libviprs::{EngineBuilder, FsSink};

#[path = "common/pmtiles_bench.rs"]
mod bench;

use bench::{Measurement, Profile, Splitmix};

const CELL_VAR: &str = "LIBVIPRS_BENCH_CELL";

const SAY_PREFIX: &str = "CELL ";

const CELL_OUT_VAR: &str = "LIBVIPRS_BENCH_CELL_OUT";

const DIRECTORY: &str = "directory";
const PMTILES: &str = "pmtiles";

const ROOT_ONLY_MAX_ENTRIES: usize = 16_384;

const LARGEST_FLAT_ROOT: usize = ROOT_ONLY_MAX_ENTRIES - 1;

const COLD_SAMPLES: usize = 64;

const THREAD_LADDER: [usize; 4] = [1, 2, 4, 8];

fn reset_peak_rss() -> bool {
    std::fs::write("/proc/self/clear_refs", "5\n").is_ok()
}

fn phase_peak_rss(reset_worked: bool) -> Option<u64> {
    if reset_worked {
        bench::peak_rss_bytes()
    } else {
        None
    }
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

#[derive(Debug, Clone, Copy)]
struct Cell {
    width: u32,
    height: u32,
    tile_size: u32,
}

impl Cell {
    fn spec(&self) -> String {
        format!("{}x{}@{}", self.width, self.height, self.tile_size)
    }
}

struct Generated {
    row: Measurement,
    output: PathBuf,
    plan: PyramidPlan,
}

fn generate(storage: &str, profile: Profile, dir: &Path, cell: Cell) -> Generated {
    let plan = plan_for(cell.width, cell.height, cell.tile_size);
    let source = bench::gradient(cell.width, cell.height);

    let reset = reset_peak_rss();
    let (result, output) = match storage {
        PMTILES => {
            let archive = dir.join("pyramid.pmtiles");
            let sink = PmTilesSink::builder(&archive)
                .plan(plan.clone())
                .tile_format(TileFormat::Png)
                .build()
                .expect("the archive sink builds");
            let result = EngineBuilder::new(&source, plan.clone(), sink)
                .run()
                .expect("the archive run succeeds");
            (result, archive)
        }
        DIRECTORY => {
            let root = dir.join("tree");
            let sink = FsSink::new(&root, plan.clone()).with_format(TileFormat::Png);
            let result = EngineBuilder::new(&source, plan.clone(), sink)
                .run()
                .expect("the directory run succeeds");
            (result, root)
        }
        other => panic!("unknown storage backend {other:?}"),
    };
    let rss = phase_peak_rss(reset);

    let row = Measurement::new(
        "generate",
        storage,
        profile,
        cell.width,
        cell.height,
        cell.tile_size,
        1,
        result.duration,
        Some(result.peak_memory_bytes),
        rss,
        result.tiles_produced,
    )
    .with_output(bench::occupancy(&output));

    Generated { row, output, plan }
}

fn open_reader(storage: &str, output: &Path, plan: &PyramidPlan) -> Box<dyn PyramidReader> {
    match storage {
        PMTILES => {
            Box::new(PmTilesPyramidReader::try_open(output).expect("the archive opens for reading"))
        }
        DIRECTORY => Box::new(
            DirectoryPyramidReader::try_open(output, plan.clone(), TileFormat::Png)
                .expect("the tree opens for reading"),
        ),
        other => panic!("unknown storage backend {other:?}"),
    }
}

struct Pass {
    elapsed: Duration,
    latencies: Vec<Duration>,
    bytes: u64,
    hits: u64,
}

fn read_pass(reader: &dyn PyramidReader, coords: &[TileCoord]) -> Pass {
    let mut latencies = Vec::with_capacity(coords.len());
    let mut bytes = 0;
    let mut hits = 0;
    let started = Instant::now();
    for coord in coords {
        let at = Instant::now();
        let tile = reader.tile(*coord).expect("a lookup succeeds");
        latencies.push(at.elapsed());
        if let Some(tile) = tile {
            bytes += tile.len() as u64;
            hits += 1;
        }
    }
    Pass {
        elapsed: started.elapsed(),
        latencies,
        bytes,
        hits,
    }
}

fn cold_pass(storage: &str, output: &Path, plan: &PyramidPlan, coords: &[TileCoord]) -> Pass {
    let mut latencies = Vec::with_capacity(coords.len());
    let mut bytes = 0;
    let mut hits = 0;
    let started = Instant::now();
    for coord in coords {
        let at = Instant::now();
        let reader = open_reader(storage, output, plan);
        let tile = reader.tile(*coord).expect("a lookup succeeds");
        latencies.push(at.elapsed());
        if let Some(tile) = tile {
            bytes += tile.len() as u64;
            hits += 1;
        }
    }
    Pass {
        elapsed: started.elapsed(),
        latencies,
        bytes,
        hits,
    }
}

struct SplitPass {
    phases: Vec<Vec<Duration>>,
    totals: Vec<Duration>,
    bytes: u64,
    hits: u64,
}

impl SplitPass {
    fn total_p50_us(&mut self) -> Option<f64> {
        bench::percentile_micros(&mut self.totals)
    }
}

struct ReadLog<R: RangeReader> {
    inner: R,
    log: ReadTally,
}

type ReadTally = std::sync::Arc<std::sync::Mutex<Vec<(u64, usize)>>>;

fn read_tally() -> ReadTally {
    std::sync::Arc::new(std::sync::Mutex::new(Vec::new()))
}

fn tallied(log: &ReadTally) -> Vec<(u64, usize)> {
    log.lock().expect("the read log is not poisoned").clone()
}

impl<R: RangeReader> ReadLog<R> {
    fn sharing(inner: R, log: ReadTally) -> Self {
        Self { inner, log }
    }
}

impl<R: RangeReader> RangeReader for ReadLog<R> {
    fn read_range(&self, offset: u64, len: usize) -> std::io::Result<Vec<u8>> {
        self.log
            .lock()
            .expect("the read log is not poisoned")
            .push((offset, len));
        self.inner.read_range(offset, len)
    }

    fn size(&self) -> std::io::Result<Option<u64>> {
        self.inner.size()
    }
}

struct SplitIteration {
    phases: [Duration; 6],
    header: Header,
    entries: Vec<Entry>,
    tile: Option<Vec<u8>>,
}

fn split_iteration(output: &Path, coord: TileCoord) -> SplitIteration {
    split_iteration_over(output, coord, |path| {
        FileRangeReader::open(path).expect("the archive opens")
    })
}

fn split_iteration_over<R: RangeReader>(
    output: &Path,
    coord: TileCoord,
    open_source: impl Fn(&Path) -> R,
) -> SplitIteration {
    use libviprs::pmtiles::directory::deserialize_entries;
    use libviprs::pmtiles::header::HEADER_BYTES;
    use libviprs::pmtiles::reader::MAX_DIRECTORY_BYTES;

    let at = Instant::now();
    let source = open_source(output);
    std::hint::black_box(source.size().expect("the archive has a size"));
    let open = at.elapsed();

    let at = Instant::now();
    let header = Header::decode(
        &source
            .read_range(0, HEADER_BYTES)
            .expect("the header can be read"),
    )
    .expect("the header decodes");
    let header_time = at.elapsed();

    let at = Instant::now();
    let raw = source
        .read_range(
            header.root_offset,
            usize::try_from(header.root_length).expect("a root length fits a usize"),
        )
        .expect("the root can be read");
    let fetch = at.elapsed();

    let at = Instant::now();
    let plain = header
        .internal_compression
        .decompress(&raw, MAX_DIRECTORY_BYTES)
        .expect("the root inflates");
    let inflate = at.elapsed();

    let at = Instant::now();
    let entries = std::hint::black_box(deserialize_entries(&plain).expect("the root decodes"));
    let decode = at.elapsed();
    assert!(!entries.is_empty(), "a root of no entries is not a root");

    let reader = PmTilesPyramidReader::try_open(output).expect("the archive opens for reading");
    let at = Instant::now();
    let tile = reader.tile(coord).expect("a lookup succeeds");
    let lookup = at.elapsed();

    SplitIteration {
        phases: [open, header_time, fetch, inflate, decode, lookup],
        header,
        entries,
        tile,
    }
}

fn cold_split_pass(output: &Path, coords: &[TileCoord]) -> SplitPass {
    let mut phases: Vec<Vec<Duration>> = bench::COLD_PHASES
        .iter()
        .map(|_| Vec::with_capacity(coords.len()))
        .collect();
    let mut totals = Vec::with_capacity(coords.len());
    let mut bytes = 0;
    let mut hits = 0;

    for coord in coords {
        let iteration = split_iteration(output, *coord);
        if let Some(tile) = &iteration.tile {
            bytes += tile.len() as u64;
            hits += 1;
        }
        totals.push(iteration.phases.iter().copied().sum());
        for (slot, value) in phases.iter_mut().zip(iteration.phases) {
            slot.push(value);
        }
    }

    SplitPass {
        phases,
        totals,
        bytes,
        hits,
    }
}

fn concurrent_pass(reader: &dyn PyramidReader, coords: &[TileCoord], threads: usize) -> Pass {
    let chunk = coords.len().div_ceil(threads.max(1));
    let started = Instant::now();
    let parts: Vec<Pass> = std::thread::scope(|scope| {
        let handles: Vec<_> = coords
            .chunks(chunk.max(1))
            .map(|slice| scope.spawn(move || read_pass(reader, slice)))
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("a reader thread does not panic"))
            .collect()
    });
    let mut latencies = Vec::new();
    let mut bytes = 0;
    let mut hits = 0;
    for part in parts {
        latencies.extend(part.latencies);
        bytes += part.bytes;
        hits += part.hits;
    }
    Pass {
        elapsed: started.elapsed(),
        latencies,
        bytes,
        hits,
    }
}

#[allow(clippy::too_many_arguments)]
fn read_row(
    scenario: &str,
    storage: &str,
    profile: Profile,
    cell: Cell,
    concurrency: usize,
    rss: Option<u64>,
    root_entries: Option<u64>,
    mut pass: Pass,
) -> Measurement {
    let bytes = pass.bytes;
    Measurement::new(
        scenario,
        storage,
        profile,
        cell.width,
        cell.height,
        cell.tile_size,
        concurrency,
        pass.elapsed,
        None,
        rss,
        pass.hits,
    )
    .with_root_entries(root_entries)
    .with_latencies(&mut pass.latencies, bytes)
}

fn cold_split_rows(
    storage: &str,
    profile: Profile,
    cell: Cell,
    rss: Option<u64>,
    root_entries: Option<u64>,
    pass: &mut SplitPass,
) -> Vec<Measurement> {
    let mut rows = Vec::with_capacity(bench::COLD_PHASES.len());
    for (index, scenario) in bench::COLD_PHASES.iter().enumerate() {
        let samples = &mut pass.phases[index];
        let elapsed: Duration = samples.iter().copied().sum();
        let is_lookup = *scenario == "read_cold_lookup";
        let row = Measurement::new(
            scenario,
            storage,
            profile,
            cell.width,
            cell.height,
            cell.tile_size,
            1,
            elapsed,
            None,
            rss,
            samples.len() as u64,
        )
        .with_root_entries(root_entries);
        rows.push(if is_lookup {
            row.with_latencies(samples, pass.bytes)
        } else {
            row.with_latency_samples(samples)
        });
    }
    rows
}

fn read_scenarios(
    storage: &str,
    profile: Profile,
    cell: Cell,
    output: &Path,
    plan: &PyramidPlan,
    root_entries: Option<u64>,
) -> Vec<Measurement> {
    let all = coordinates(plan);
    assert!(!all.is_empty(), "a plan with no tiles is not a pyramid");
    let samples = profile.read_samples().min(all.len());
    let sequential: Vec<TileCoord> = all.iter().copied().take(samples).collect();

    let mut rng = Splitmix::new(0x5EED_1234_ABCD_0001);
    let random: Vec<TileCoord> = (0..samples).map(|_| all[rng.below(all.len())]).collect();

    let cold_coords: Vec<TileCoord> = sequential
        .iter()
        .copied()
        .take(COLD_SAMPLES.min(samples))
        .collect();

    let mut rows = Vec::new();
    let reset = reset_peak_rss();

    let cold = cold_pass(storage, output, plan, &cold_coords);
    assert_eq!(
        cold.hits,
        cold_coords.len() as u64,
        "every planned coordinate should be present in the pyramid"
    );
    let combined_p50 = {
        let mut latencies = cold.latencies.clone();
        bench::percentile_micros(&mut latencies)
    };
    rows.push(read_row(
        "read_cold",
        storage,
        profile,
        cell,
        1,
        phase_peak_rss(reset),
        root_entries,
        cold,
    ));

    if storage == PMTILES {
        let mut split = cold_split_pass(output, &cold_coords);
        assert_eq!(
            split.hits,
            cold_coords.len() as u64,
            "the split pass should find every coordinate the combined pass found"
        );
        if let (Some(split_p50), Some(combined_p50)) = (split.total_p50_us(), combined_p50) {
            println!(
                "{SAY_PREFIX}{storage} {}: cold split p50 {split_p50:.2} us against combined \
                 {combined_p50:.2} us, {:+.1}%",
                cell.spec(),
                100.0 * (split_p50 - combined_p50) / combined_p50,
            );
        }
        rows.extend(cold_split_rows(
            storage,
            profile,
            cell,
            phase_peak_rss(reset),
            root_entries,
            &mut split,
        ));
    }

    let reader = open_reader(storage, output, plan);
    let _ = read_pass(reader.as_ref(), &cold_coords);
    let warm = read_pass(reader.as_ref(), &cold_coords);
    rows.push(read_row(
        "read_warm",
        storage,
        profile,
        cell,
        1,
        phase_peak_rss(reset),
        root_entries,
        warm,
    ));

    let sequential_pass = read_pass(reader.as_ref(), &sequential);
    rows.push(read_row(
        "read_sequential",
        storage,
        profile,
        cell,
        1,
        phase_peak_rss(reset),
        root_entries,
        sequential_pass,
    ));

    let random_pass = read_pass(reader.as_ref(), &random);
    rows.push(read_row(
        "read_random",
        storage,
        profile,
        cell,
        1,
        phase_peak_rss(reset),
        root_entries,
        random_pass,
    ));

    for threads in THREAD_LADDER {
        let concurrent = concurrent_pass(reader.as_ref(), &random, threads);
        rows.push(read_row(
            "read_concurrent",
            storage,
            profile,
            cell,
            threads,
            phase_peak_rss(reset),
            root_entries,
            concurrent,
        ));
    }

    rows
}

fn report_directory_shape(storage: &str, cell: Cell, output: &Path) -> Option<u64> {
    if storage != PMTILES {
        return None;
    }
    let (entries, leaves) = root_shape(output);
    println!(
        "{SAY_PREFIX}{storage} {}: root holds {entries} entries, {leaves} of them leaf pointers",
        cell.spec(),
    );
    Some(entries)
}

fn root_shape(output: &Path) -> (u64, u64) {
    let reader = PmTilesPyramidReader::try_open(output).expect("the archive opens for reading");
    let root = reader.reader().root_entries();
    let leaves = root.iter().filter(|entry| entry.is_leaf()).count();
    (root.len() as u64, leaves as u64)
}

fn run_cell(storage: &str, profile: Profile, cell: Cell) -> Vec<Measurement> {
    let dir = tempfile::tempdir().expect("a scratch directory");
    let generated = generate(storage, profile, dir.path(), cell);
    let root_entries = report_directory_shape(storage, cell, &generated.output);
    let mut rows = vec![generated.row.with_root_entries(root_entries)];
    rows.extend(read_scenarios(
        storage,
        profile,
        cell,
        &generated.output,
        &generated.plan,
        root_entries,
    ));
    rows
}

fn parse_spec(spec: &str) -> (String, Cell) {
    let (storage, rest) = spec.split_once(':').unwrap_or_else(|| {
        panic!("a cell spec is <storage>:<width>x<height>@<tile>, got {spec:?}")
    });
    let (canvas, tile) = rest
        .split_once('@')
        .unwrap_or_else(|| panic!("a cell needs a tile size, got {rest:?}"));
    let (width, height) = canvas
        .split_once('x')
        .unwrap_or_else(|| panic!("a canvas is <width>x<height>, got {canvas:?}"));
    (
        storage.to_string(),
        Cell {
            width: width.parse().expect("a canvas width"),
            height: height.parse().expect("a canvas height"),
            tile_size: tile.parse().expect("a tile size"),
        },
    )
}

#[test]
#[ignore = "a child process of pmtiles_benchmarks; selected by LIBVIPRS_BENCH_CELL"]
#[cfg_attr(miri, ignore)]
fn benchmark_cell() {
    let Ok(spec) = std::env::var(CELL_VAR) else {
        return;
    };
    let out = std::env::var(CELL_OUT_VAR)
        .unwrap_or_else(|_| panic!("{CELL_VAR} is set and {CELL_OUT_VAR} is not"));
    let (storage, cell) = parse_spec(&spec);
    let rows = run_cell(&storage, Profile::from_env(), cell);
    std::fs::write(&out, bench::rows_to_json(&rows)).expect("a cell can write its rows");
    println!(
        "{storage} {} wrote {} rows to {out}",
        cell.spec(),
        rows.len()
    );
}

fn splice(documents: &[String]) -> String {
    let bodies: Vec<&str> = documents
        .iter()
        .map(|doc| {
            doc.trim()
                .strip_prefix('[')
                .and_then(|rest| rest.strip_suffix(']'))
                .unwrap_or_else(|| panic!("a cell document is a JSON array, got {doc:?}"))
                .trim_start_matches('\n')
                .trim_end()
        })
        .filter(|body| !body.is_empty())
        .collect();
    format!("[\n{}\n]\n", bodies.join(",\n"))
}

fn spawn_cell(storage: &str, cell: Cell, into: &Path) -> String {
    let exe = std::env::current_exe().expect("the test binary knows where it is");
    let output = std::process::Command::new(exe)
        .args(["--exact", "benchmark_cell", "--ignored", "--nocapture"])
        .env(CELL_VAR, format!("{storage}:{}", cell.spec()))
        .env(CELL_OUT_VAR, into)
        .output()
        .expect("the child cell starts");
    assert!(
        output.status.success(),
        "the {storage} {} cell failed:\n{}\n{}",
        cell.spec(),
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    for line in String::from_utf8_lossy(&output.stdout)
        .lines()
        .filter_map(|line| line.strip_prefix(SAY_PREFIX))
    {
        println!("  {line}");
    }
    let document = std::fs::read_to_string(into).unwrap_or_else(|e| {
        panic!(
            "the {storage} {} cell wrote no rows to {}: {e}\n{}",
            cell.spec(),
            into.display(),
            String::from_utf8_lossy(&output.stdout)
        )
    });
    assert!(
        document.contains("\"scenario\""),
        "the {storage} {} cell wrote a document with no rows in it:\n{document}",
        cell.spec()
    );
    document
}

#[test]
#[ignore = "wall-clock benchmark; run with --ignored --nocapture"]
#[cfg_attr(miri, ignore)]
fn pmtiles_versus_directory() {
    let profile = Profile::from_env();
    let provenance = bench::Provenance::capture();
    for warning in provenance.measurement_condition_warnings() {
        eprintln!("{warning}");
    }
    println!(
        "measured at {} on {} {}, {} CPUs, load {}, {}",
        provenance.commit.as_deref().unwrap_or("an unknown commit"),
        provenance.host.os,
        provenance.host.arch,
        provenance
            .host
            .ncpu
            .map(|n| n.to_string())
            .unwrap_or_else(|| "an unknown number of".to_string()),
        provenance.load_average_line(),
        provenance
            .rustc_version
            .as_deref()
            .unwrap_or("an unknown rustc"),
    );
    let staging = tempfile::tempdir().expect("a scratch directory for the cell documents");
    let mut documents: Vec<String> = Vec::new();
    for (index, (width, height, tile_size)) in profile.canvases().iter().enumerate() {
        let cell = Cell {
            width: *width,
            height: *height,
            tile_size: *tile_size,
        };
        for storage in [DIRECTORY, PMTILES] {
            let into = staging.path().join(format!("{index}-{storage}.json"));
            documents.push(spawn_cell(storage, cell, &into));
        }
    }
    let document = bench::document(&splice(&documents), &provenance);
    let path = bench::write_document(&document);

    let envelope: serde_json::Value =
        serde_json::from_str(&document).expect("the exported document is JSON");
    bench::archive_envelope("tests/pmtiles_benchmarks.rs", &envelope);
    let parsed = envelope["rows"]
        .as_array()
        .expect("the document carries a rows array")
        .clone();
    assert!(
        !parsed.is_empty(),
        "the sweep produced no rows at all, which is not a benchmark"
    );

    println!("wrote {} rows to {}", parsed.len(), path.display());
    println!(
        "{:<10} {:<6} {:<22} {:<10} {:>3} {:>12} {:>10} {:>12} {:>12} {:>10} {:>10} {:>10}",
        "canvas",
        "tile",
        "scenario",
        "storage",
        "T",
        "wall_ms",
        "rss_mb",
        "tiles/s",
        "bytes",
        "entries",
        "root",
        "p50_us",
    );
    let number = |value: &serde_json::Value, places: usize| match value.as_f64() {
        Some(value) => format!("{value:.places$}"),
        None => "-".to_string(),
    };
    let count = |value: &serde_json::Value| match value.as_u64() {
        Some(value) => value.to_string(),
        None => "-".to_string(),
    };
    for row in &parsed {
        println!(
            "{:<10} {:<6} {:<22} {:<10} {:>3} {:>12} {:>10} {:>12} {:>12} {:>10} {:>10} {:>10}",
            format!(
                "{}x{}",
                row["width"].as_u64().unwrap_or(0),
                row["height"].as_u64().unwrap_or(0)
            ),
            row["tile_size"].as_u64().unwrap_or(0),
            row["scenario"].as_str().unwrap_or("?"),
            row["storage"].as_str().unwrap_or("?"),
            count(&row["concurrency"]),
            number(&row["wall_time_ms"], 2),
            number(&row["peak_rss_mb"], 1),
            number(&row["tiles_per_second"], 1),
            count(&row["output_bytes"]),
            count(&row["filesystem_entries"]),
            count(&row["root_entries"]),
            number(&row["p50_latency_us"], 2),
        );
    }
}

const CI_CELL: Cell = Cell {
    width: 512,
    height: 512,
    tile_size: 256,
};

const SPLIT_GUARD_CELL: Cell = Cell {
    width: 2048,
    height: 2048,
    tile_size: 64,
};

#[test]
#[ignore = "benchmark plumbing, opt-in: cargo test --test pmtiles_benchmarks -- --ignored"]
#[cfg_attr(miri, ignore)]
fn both_backends_measure_the_same_pyramid() {
    let profile = Profile::Ci;
    let dir = tempfile::tempdir().expect("a scratch directory");

    let tree = generate(DIRECTORY, profile, dir.path(), CI_CELL);
    let archive = generate(PMTILES, profile, dir.path(), CI_CELL);

    let planned = coordinates(&tree.plan).len() as u64;
    assert!(planned > 1, "a 512x512 pyramid has more than one tile");
    assert_eq!(
        tree.row.tiles_produced, planned,
        "the directory run should produce every planned tile"
    );
    assert_eq!(
        archive.row.tiles_produced, planned,
        "the archive run should produce every planned tile"
    );

    assert_eq!(
        archive.row.filesystem_entries,
        Some(1),
        "a PMTiles pyramid is one file"
    );
    let tree_entries = tree
        .row
        .filesystem_entries
        .expect("the tree's occupancy was measured");
    assert!(
        tree_entries > planned,
        "a directory pyramid is at least one entry per tile plus its directories, got \
         {tree_entries}"
    );
    assert!(
        tree.row.output_bytes.is_some_and(|bytes| bytes > 0)
            && archive.row.output_bytes.is_some_and(|bytes| bytes > 0),
        "both backends should have written bytes"
    );
    assert!(
        tree.row.tiles_per_second.is_some_and(|tps| tps > 0.0)
            && archive.row.tiles_per_second.is_some_and(|tps| tps > 0.0),
        "a run that took no measurable time is not a measurement"
    );
    assert_eq!(archive.row.tile_size, CI_CELL.tile_size);
    assert_eq!(archive.row.engine, bench::ENGINE);
    assert_eq!(archive.row.storage, PMTILES);
    assert_eq!(tree.row.storage, DIRECTORY);

    let from_tree = open_reader(DIRECTORY, &tree.output, &tree.plan);
    let from_archive = open_reader(PMTILES, &archive.output, &archive.plan);
    for coord in coordinates(&tree.plan) {
        let a = from_tree.tile(coord).expect("a lookup succeeds");
        let b = from_archive.tile(coord).expect("a lookup succeeds");
        assert_eq!(
            a.is_some(),
            b.is_some(),
            "the two backends disagree on whether {coord:?} exists"
        );
    }
}

#[test]
#[ignore = "benchmark plumbing, opt-in: cargo test --test pmtiles_benchmarks -- --ignored"]
#[cfg_attr(miri, ignore)]
fn every_read_scenario_reports_a_row() {
    let profile = Profile::Ci;
    let dir = tempfile::tempdir().expect("a scratch directory");
    let generated = generate(PMTILES, profile, dir.path(), CI_CELL);

    let (root_entries, _) = root_shape(&generated.output);
    let rows = read_scenarios(
        PMTILES,
        profile,
        CI_CELL,
        &generated.output,
        &generated.plan,
        Some(root_entries),
    );
    let scenarios: Vec<&str> = rows.iter().map(|r| r.scenario.as_str()).collect();
    let mut expected = vec!["read_cold"];
    expected.extend(bench::COLD_PHASES);
    expected.extend(["read_warm", "read_sequential", "read_random"]);
    expected.extend(THREAD_LADDER.iter().map(|_| "read_concurrent"));
    assert_eq!(scenarios, expected);

    let ladder: Vec<usize> = rows
        .iter()
        .filter(|r| r.scenario == "read_concurrent")
        .map(|r| r.concurrency)
        .collect();
    assert_eq!(ladder, THREAD_LADDER.to_vec());
    assert_eq!(
        ladder.first(),
        Some(&1),
        "the concurrent curve has no single-thread control, so nothing in it is a baseline"
    );

    for row in &rows {
        assert!(
            row.tiles_produced > 0,
            "{} read no tiles at all",
            row.scenario
        );
        let phase_without_a_tile = bench::COLD_PHASES.contains(&row.scenario.as_str())
            && row.scenario != "read_cold_lookup";
        if phase_without_a_tile {
            assert_eq!(
                row.tile_bytes_returned, None,
                "{} claims to have returned tile bytes",
                row.scenario
            );
        } else {
            assert!(
                row.tile_bytes_returned.is_some_and(|bytes| bytes > 0),
                "{} returned no tile bytes",
                row.scenario
            );
        }
        let p50 = row.p50_latency_us.expect("a read row has a median");
        let p99 = row.p99_latency_us.expect("a read row has a p99");
        assert!(p99 >= p50, "{}: p99 {p99} is below p50 {p50}", row.scenario);
        assert_eq!(
            row.output_bytes, None,
            "{} priced the pyramid",
            row.scenario
        );
        assert_eq!(
            row.tracked_memory_mb, None,
            "{} charged the raster tracker",
            row.scenario
        );
        assert_eq!(
            row.root_entries,
            Some(root_entries),
            "{} lost the root entry count the ramp is measured against",
            row.scenario
        );
    }
    assert!(
        rows.iter().any(|r| r.concurrency > 1),
        "the concurrent scenario should report its thread count"
    );
}

#[test]
#[ignore = "benchmark plumbing, opt-in: cargo test --test pmtiles_benchmarks -- --ignored"]
#[cfg_attr(miri, ignore)]
fn the_cold_split_accounts_for_the_whole_combined_row() {
    let profile = Profile::Ci;
    let dir = tempfile::tempdir().expect("a scratch directory");
    let generated = generate(PMTILES, profile, dir.path(), SPLIT_GUARD_CELL);
    let (root_entries, leaves) = root_shape(&generated.output);
    assert_eq!(leaves, 0, "the split guard wants a flat root to decode");
    assert!(
        root_entries >= 1_000,
        "the split guard's cell decodes {root_entries} entries, which is too small a root for a \
         dropped phase to show up in the total"
    );

    let coords: Vec<TileCoord> = coordinates(&generated.plan)
        .into_iter()
        .take(COLD_SAMPLES)
        .collect();
    let coord = *coords.first().expect("the plan produced a coordinate");

    let combined_log = read_tally();
    let reader = libviprs::pmtiles::Reader::new(ReadLog::sharing(
        FileRangeReader::open(&generated.output).expect("the archive opens"),
        std::sync::Arc::clone(&combined_log),
    ))
    .expect("the archive opens for reading");
    let opening = tallied(&combined_log);
    let (z, x, y) = libviprs::sink_pmtiles::tile_coord_to_zxy(coord)
        .expect("a coordinate the plan produced is addressable in PMTiles");
    let combined_tile = reader.get_tile(z, x, y).expect("a lookup succeeds");
    let lookup: Vec<(u64, usize)> = tallied(&combined_log)[opening.len()..].to_vec();

    let split_log = read_tally();
    let split = {
        let log = std::sync::Arc::clone(&split_log);
        split_iteration_over(&generated.output, coord, move |path| {
            ReadLog::sharing(
                FileRangeReader::open(path).expect("the archive opens"),
                std::sync::Arc::clone(&log),
            )
        })
    };

    assert_eq!(
        tallied(&split_log),
        opening,
        "the split's timed phases do not read what opening the archive reads"
    );

    assert_eq!(
        opening.first().copied(),
        Some((0, libviprs::pmtiles::header::HEADER_BYTES)),
        "a cold open starts by reading the header, and the split times a read of that same range"
    );
    assert_eq!(
        split.header,
        *reader.header(),
        "the split decoded a different header from the one the reader went on to use, so every \
         phase after it is addressing a different archive"
    );

    assert_eq!(
        opening.get(1).copied(),
        Some((
            split.header.root_offset,
            usize::try_from(split.header.root_length).expect("a root length fits a usize")
        )),
        "the combined row's second read is not the root range the split fetched"
    );
    assert_eq!(
        opening.len(),
        2,
        "a cold open is the header and the root and nothing else, so a split of six phases that \
         covers more than two reads before the lookup is covering work the row does not do: \
         {opening:?}"
    );

    assert_eq!(
        split.entries.as_slice(),
        reader.root_entries(),
        "the split's inflate and decode did not reproduce the root directory the reader built"
    );

    assert_eq!(
        lookup.len(),
        1,
        "a leafless archive needs exactly one read for the payload: {lookup:?}"
    );
    assert!(
        combined_tile.is_some(),
        "the guard's coordinate has to be a tile the archive holds, or the lookup phase is timing \
         a miss and the payload read above is not the one a caller pays for"
    );
    assert_eq!(
        split.tile, combined_tile,
        "the split's lookup returned different bytes from the combined row's"
    );

    let pass = cold_split_pass(&generated.output, &coords);
    assert_eq!(pass.phases.len(), bench::COLD_PHASES.len());
    for (phase, samples) in bench::COLD_PHASES.iter().zip(&pass.phases) {
        assert_eq!(
            samples.len(),
            coords.len(),
            "{phase} measured {} of {} opens",
            samples.len(),
            coords.len()
        );
    }
}

#[test]
#[ignore = "benchmark plumbing, opt-in: cargo test --test pmtiles_benchmarks -- --ignored"]
fn the_large_profile_reaches_the_leaf_directory_path() {
    let biggest = Profile::Large
        .canvases()
        .iter()
        .map(|(w, h, t)| coordinates(&plan_for(*w, *h, *t)).len())
        .max()
        .expect("the large profile has cells");
    assert!(
        biggest > ROOT_ONLY_MAX_ENTRIES,
        "the largest cell in the large profile plans {biggest} tiles, under the \
         {ROOT_ONLY_MAX_ENTRIES} entry cutoff, so no cell in the sweep produces a leaf directory"
    );

    let closest = Profile::Large
        .canvases()
        .iter()
        .map(|(w, h, t)| {
            planned_tiles(Cell {
                width: *w,
                height: *h,
                tile_size: *t,
            })
        })
        .filter(|tiles| *tiles <= LARGEST_FLAT_ROOT)
        .max()
        .expect("the large profile has a cell inside the cutoff");
    assert!(
        LARGEST_FLAT_ROOT - closest < LARGEST_FLAT_ROOT / 100,
        "the closest the large profile gets to the {LARGEST_FLAT_ROOT} entry cutoff from below \
         is {closest} tiles, so the worst case is still an extrapolation"
    );

    for (w, h, t) in Profile::Ci.canvases() {
        let tiles = coordinates(&plan_for(*w, *h, *t)).len();
        assert!(
            tiles < ROOT_ONLY_MAX_ENTRIES,
            "the CI profile's {w}x{h}@{t} cell plans {tiles} tiles, which is not the cheap \
             profile it is meant to be"
        );
    }
}

fn planned_tiles(cell: Cell) -> usize {
    plan_for(cell.width, cell.height, cell.tile_size)
        .levels
        .iter()
        .map(|level| level.cols as usize * level.rows as usize)
        .sum()
}

fn brink_search() -> (Cell, usize) {
    let mut best: Option<(Cell, usize)> = None;
    for tile_size in 16u32..=256 {
        for width in [256u32, 512, 1024, 2048, 4096] {
            let fits = |height: u32| {
                planned_tiles(Cell {
                    width,
                    height,
                    tile_size,
                }) <= LARGEST_FLAT_ROOT
            };
            if !fits(width) {
                continue;
            }
            let (mut low, mut high) = (width, 2 * width);
            while low < high {
                let mid = low + (high - low).div_ceil(2);
                if fits(mid) {
                    low = mid;
                } else {
                    high = mid - 1;
                }
            }
            let cell = Cell {
                width,
                height: low,
                tile_size,
            };
            let tiles = planned_tiles(cell);
            if best.is_none_or(|(_, most)| tiles > most) {
                best = Some((cell, tiles));
            }
        }
    }
    best.expect("some cell in the search space plans a pyramid")
}

#[test]
#[ignore = "benchmark plumbing, opt-in: cargo test --test pmtiles_benchmarks -- --ignored"]
fn the_writers_root_only_cutoff_is_the_one_this_file_copied() {
    const WRITER: &str = include_str!("../src/pmtiles/writer.rs");
    let declaration = format!("const ROOT_ONLY_MAX_ENTRIES: u64 = {ROOT_ONLY_MAX_ENTRIES};");
    assert!(
        WRITER.contains(&declaration),
        "src/pmtiles/writer.rs no longer declares `{declaration}`, so every cutoff this file \
         names is a number from somewhere else"
    );
    assert!(
        WRITER.contains("if plan.entry_count < ROOT_ONLY_MAX_ENTRIES"),
        "the writer no longer decides a flat root with `plan.entry_count < \
         ROOT_ONLY_MAX_ENTRIES`, so the largest flat root may not be \
         {LARGEST_FLAT_ROOT} any more"
    );
}

#[test]
#[ignore = "benchmark plumbing, opt-in: cargo test --test pmtiles_benchmarks -- --ignored"]
fn the_brink_cell_is_the_largest_root_the_search_space_reaches() {
    let (found, tiles) = brink_search();
    let configured = Cell {
        width: bench::BRINK_CANVAS.0,
        height: bench::BRINK_CANVAS.1,
        tile_size: bench::BRINK_CANVAS.2,
    };
    assert_eq!(
        (found.width, found.height, found.tile_size),
        (configured.width, configured.height, configured.tile_size),
        "the search space's best cell is now {}, planning {tiles} tiles, and the profile still \
         walks {}",
        found.spec(),
        configured.spec(),
    );
    assert!(
        tiles <= LARGEST_FLAT_ROOT,
        "the brink cell plans {tiles} tiles, at or over the {LARGEST_FLAT_ROOT} entries the \
         writer will still keep in a flat root"
    );
    let short_by = LARGEST_FLAT_ROOT - tiles;
    assert!(
        short_by * 100 < LARGEST_FLAT_ROOT,
        "the brink cell plans {tiles} tiles, {short_by} short of the {LARGEST_FLAT_ROOT} entry \
         cutoff, which is far enough from it that the cell no longer measures the peak of the \
         ramp"
    );
}

#[test]
#[ignore = "generates the brink archive; run with --ignored"]
#[cfg_attr(miri, ignore)]
fn the_brink_cells_root_stops_just_under_the_writers_cutoff() {
    let cell = Cell {
        width: bench::BRINK_CANVAS.0,
        height: bench::BRINK_CANVAS.1,
        tile_size: bench::BRINK_CANVAS.2,
    };
    let dir = tempfile::tempdir().expect("a scratch directory");
    let generated = generate(PMTILES, Profile::Large, dir.path(), cell);
    let (entries, leaves) = root_shape(&generated.output);
    println!(
        "{} planned {} tiles and its root holds {entries} entries, {leaves} of them leaf \
         pointers, {} under the {LARGEST_FLAT_ROOT} the writer still keeps flat",
        cell.spec(),
        planned_tiles(cell),
        LARGEST_FLAT_ROOT as u64 - entries,
    );

    assert_eq!(
        leaves, 0,
        "the brink cell's archive grew leaf directories, so its root is a handful of pointers \
         and it measures the far side of the cliff rather than the top of the ramp"
    );
    assert!(
        (entries as usize) <= LARGEST_FLAT_ROOT,
        "the brink cell's root holds {entries} entries, at or past the {LARGEST_FLAT_ROOT} the \
         writer will keep flat, which is not a root this writer emits"
    );
    let short_by = LARGEST_FLAT_ROOT as u64 - entries;
    assert!(
        short_by * 100 < LARGEST_FLAT_ROOT as u64,
        "the brink cell's root holds {entries} entries, {short_by} under the \
         {LARGEST_FLAT_ROOT} entry cutoff, so the sweep brackets the worst case again instead \
         of measuring it"
    );

    assert_eq!(
        entries as usize,
        planned_tiles(cell),
        "the gradient's tiles are meant to be all distinct, so every planned tile should cost \
         one root entry; a run collapsed, and the root is smaller than the cell's tile count"
    );
}

#[test]
#[ignore = "benchmark plumbing, opt-in: cargo test --test pmtiles_benchmarks -- --ignored"]
#[cfg_attr(miri, ignore)]
fn the_exported_json_carries_every_field_the_site_reads() {
    let rows = vec![
        Measurement::new(
            "generate",
            PMTILES,
            Profile::Ci,
            2048,
            2048,
            256,
            1,
            Duration::from_millis(1234),
            Some(5 * 1024 * 1024),
            Some(90 * 1024 * 1024),
            349,
        )
        .with_output(Some((4_194_304, 1)))
        .with_root_entries(Some(5_469)),
        Measurement::new(
            "read_random",
            DIRECTORY,
            Profile::Large,
            2048,
            2048,
            64,
            8,
            Duration::from_micros(9_876),
            None,
            None,
            512,
        )
        .with_latencies(
            &mut [
                Duration::from_micros(3),
                Duration::from_micros(11),
                Duration::from_micros(40),
            ],
            123_456,
        ),
    ];

    let text = bench::to_json(&rows, &bench::Provenance::capture());
    let parsed: serde_json::Value =
        serde_json::from_str(&text).expect("the exported document is JSON");
    let envelope = parsed.as_object().expect("the document is an object");

    let mut keys: Vec<&str> = envelope.keys().map(String::as_str).collect();
    keys.sort_unstable();
    assert_eq!(
        keys,
        vec!["provenance", "rows", "schema"],
        "the document is a schema, where it came from, and its rows, and nothing else"
    );
    assert!(
        text.find("\"schema\"") < text.find("\"provenance\""),
        "the schema should come first, so a consumer can decide before it reads anything else"
    );
    assert!(
        text.find("\"provenance\"") < text.find("\"rows\""),
        "the provenance should come before the rows it describes"
    );
    assert_eq!(envelope["schema"], serde_json::json!(bench::SCHEMA_VERSION));
    let array = envelope["rows"].as_array().expect("rows is an array");
    assert_eq!(array.len(), 2, "one object per measurement");

    for record in array {
        let object = record.as_object().expect("every record is an object");
        let keys: Vec<&str> = object.keys().map(String::as_str).collect();
        for field in bench::FIELDS {
            assert!(
                object.contains_key(field),
                "the exported record is missing {field}; it has {keys:?}"
            );
        }
        assert_eq!(
            object.len(),
            bench::FIELDS.len(),
            "the record carries a field bench::FIELDS does not list: {keys:?}"
        );

        for field in bench::FIELDS {
            let value = &object[field];
            if bench::STRING_FIELDS.contains(&field) {
                assert!(value.is_string(), "{field} should be a string, got {value}");
                continue;
            }
            if value.is_null() {
                assert!(
                    bench::NULLABLE_FIELDS.contains(&field),
                    "{field} is null, and it is not a column a row is allowed to leave unmeasured"
                );
                continue;
            }
            assert!(value.is_number(), "{field} should be a number, got {value}");
            assert!(
                value.as_f64().expect("a number").is_finite(),
                "{field} is not finite: {value}"
            );
        }
    }

    let generation = array[0].as_object().expect("an object");
    assert_eq!(generation["engine"], bench::ENGINE);
    assert_eq!(generation["storage"], PMTILES);
    assert_ne!(generation["engine"], generation["storage"]);
    assert_eq!(generation["filesystem_entries"], 1);
    assert_eq!(generation["tile_size"], 256);
    assert!(
        generation["p50_latency_us"].is_null(),
        "a generation row measures no latency, so it publishes no latency"
    );

    let rss_mb = generation["peak_rss_mb"].as_f64().expect("a number");
    let tps = generation["tiles_per_second"].as_f64().expect("a number");
    let per_mb = generation["tiles_per_second_per_mb"]
        .as_f64()
        .expect("a number");
    assert!(
        (per_mb - tps / rss_mb).abs() < 1e-9,
        "tiles_per_second_per_mb should be tiles_per_second over peak_rss_mb"
    );

    let read = array[1].as_object().expect("an object");
    for field in [
        "peak_rss_mb",
        "tracked_memory_mb",
        "tiles_per_second_per_mb",
        "resource_cost",
        "output_bytes",
        "filesystem_entries",
        "root_entries",
    ] {
        assert!(
            read[field].is_null(),
            "{field} on an unmeasured row is {} rather than null",
            read[field]
        );
    }
    assert_eq!(read["tile_bytes_returned"], 123_456);
    assert_eq!(generation["root_entries"], 5_469);
}

#[test]
#[ignore = "benchmark plumbing, opt-in: cargo test --test pmtiles_benchmarks -- --ignored"]
#[cfg_attr(miri, ignore)]
fn the_envelope_says_which_host_produced_the_numbers() {
    let provenance = bench::Provenance::capture();
    let text = bench::to_json(&[sample_row("generate", PMTILES)], &provenance);
    let parsed: serde_json::Value =
        serde_json::from_str(&text).expect("the exported document is JSON");
    let object = parsed["provenance"]
        .as_object()
        .expect("the provenance is an object");

    let keys: Vec<&str> = object.keys().map(String::as_str).collect();
    for field in bench::PROVENANCE_FIELDS {
        assert!(
            object.contains_key(field),
            "the provenance is missing {field}; it has {keys:?}"
        );
    }
    assert_eq!(
        object.len(),
        bench::PROVENANCE_FIELDS.len(),
        "the provenance carries a field bench::PROVENANCE_FIELDS does not list: {keys:?}"
    );

    let host = object["host"].as_object().expect("the host is an object");
    let host_keys: Vec<&str> = host.keys().map(String::as_str).collect();
    for field in bench::PROVENANCE_HOST_FIELDS {
        assert!(
            host.contains_key(field),
            "the provenance's host is missing {field}; it has {host_keys:?}"
        );
    }
    assert_eq!(host.len(), bench::PROVENANCE_HOST_FIELDS.len());

    assert_eq!(host["arch"], std::env::consts::ARCH);
    assert_eq!(host["os"], std::env::consts::OS);
    assert_eq!(
        object["build_profile"],
        if cfg!(debug_assertions) {
            "debug"
        } else {
            "release"
        }
    );
    assert!(host["in_container"].is_boolean());

    assert!(
        object["commit"].is_string() || object["commit"].is_null(),
        "commit is {} rather than a commit or a hole",
        object["commit"]
    );
    assert_eq!(
        object["commit"].is_null(),
        object["dirty"].is_null(),
        "a commit with no dirty flag, or the reverse, is half an attestation"
    );

    let unknown = bench::Provenance::unknown();
    let text = bench::to_json(&[sample_row("generate", PMTILES)], &unknown);
    let parsed: serde_json::Value = serde_json::from_str(&text).expect("JSON");
    for field in ["commit", "dirty", "rustc_version", "load_average"] {
        assert!(
            parsed["provenance"][field].is_null(),
            "{field} on an unattested run is {} rather than null",
            parsed["provenance"][field]
        );
    }
    assert!(parsed["provenance"]["host"]["ncpu"].is_null());
    assert!(parsed["provenance"]["host"]["cpu_model"].is_null());
}

#[test]
#[ignore = "benchmark plumbing, opt-in: cargo test --test pmtiles_benchmarks -- --ignored"]
#[cfg_attr(miri, ignore)]
fn a_repository_with_no_commits_publishes_holes_rather_than_half_an_attestation() {
    let dir = tempfile::tempdir().expect("a scratch directory");
    let repo = dir.path();

    if !bench::git_is_available() {
        assert_eq!(
            bench::commit_and_dirty(repo),
            (None, None),
            "with no git to ask, the provenance must publish holes"
        );
        return;
    }

    bench::git_in(repo, &["init", "--quiet"]).expect("git init should succeed");
    assert!(
        bench::git_in(repo, &["status", "--porcelain"]).is_some(),
        "the premise of this test is that status still answers on an unborn HEAD"
    );
    assert!(
        bench::git_in(repo, &["rev-parse", "--short", "HEAD"]).is_none(),
        "and that rev-parse does not"
    );

    assert_eq!(
        bench::commit_and_dirty(repo),
        (None, None),
        "half an answer from git has to publish holes rather than a clean flag at no commit"
    );
}

#[test]
#[ignore = "benchmark plumbing, opt-in: cargo test --test pmtiles_benchmarks -- --ignored"]
#[cfg_attr(miri, ignore)]
fn a_repository_with_a_commit_is_read_back() {
    let dir = tempfile::tempdir().expect("a scratch directory");
    let repo = dir.path();

    if !bench::git_is_available() {
        assert_eq!(
            bench::commit_and_dirty(repo),
            (None, None),
            "with no git to ask, the provenance must publish holes rather than invent a commit"
        );
        return;
    }

    for args in [
        vec!["init", "--quiet"],
        vec!["config", "user.email", "bench@example.invalid"],
        vec!["config", "user.name", "bench"],
    ] {
        bench::git_in(repo, &args).unwrap_or_else(|| panic!("git {args:?} should succeed"));
    }
    std::fs::write(repo.join("measured.txt"), "one\n").expect("the file is written");
    bench::git_in(repo, &["add", "measured.txt"]).expect("the file stages");
    bench::git_in(repo, &["commit", "--quiet", "-m", "one"]).expect("the commit lands");

    let (commit, dirty) = bench::commit_and_dirty(repo);
    let commit = commit.expect("a repository with a commit names one");
    assert!(
        commit.len() >= 7 && commit.chars().all(|c| c.is_ascii_hexdigit()),
        "{commit:?} does not look like a short commit"
    );
    assert_eq!(dirty, Some(false), "a freshly committed tree is not dirty");

    std::fs::write(repo.join("measured.txt"), "two\n").expect("the file is edited");
    let (again, dirty) = bench::commit_and_dirty(repo);
    assert_eq!(
        again,
        Some(commit),
        "editing a tracked file does not move the commit, which is the whole problem"
    );
    assert_eq!(
        dirty,
        Some(true),
        "a tree edited since its commit is dirty, and the commit no longer describes it"
    );
}

#[test]
#[ignore = "benchmark plumbing, opt-in: cargo test --test pmtiles_benchmarks -- --ignored"]
fn a_run_whose_conditions_spoil_it_warns() {
    let mut prov = bench::Provenance::unknown();
    let warnings = prov.measurement_condition_warnings();
    assert!(
        warnings.iter().any(|w| w.contains("no commit")),
        "a document with no commit should say so: {warnings:?}"
    );
    assert!(
        !prov.host_looked_contended(),
        "a host with no load sample and no CPU count must not be called contended"
    );

    prov.commit = Some("d4f13924".to_string());
    prov.host.ncpu = Some(8);
    prov.load_average = Some(bench::LoadAverage {
        one_min: 9.5,
        five_min: 8.0,
        fifteen_min: 4.0,
    });
    prov.dirty = Some(true);
    prov.build_profile = "release";
    assert!(prov.host_looked_contended());
    let warnings = prov.measurement_condition_warnings();
    assert!(warnings.iter().any(|w| w.contains("1-minute host load")));
    assert!(warnings.iter().any(|w| w.contains("uncommitted changes")));

    prov.dirty = Some(false);
    prov.load_average = Some(bench::LoadAverage {
        one_min: 0.5,
        five_min: 0.4,
        fifteen_min: 0.3,
    });
    assert_eq!(prov.measurement_condition_warnings(), Vec::<String>::new());
}

#[test]
#[ignore = "benchmark plumbing, opt-in: cargo test --test pmtiles_benchmarks -- --ignored"]
fn a_load_average_parses_on_both_platforms_spellings() {
    let linux = bench::parse_load_average("0.52 0.58 0.59 1/523 12345\n")
        .expect("the Linux spelling parses");
    assert!((linux.one_min - 0.52).abs() < 1e-9);
    assert!((linux.fifteen_min - 0.59).abs() < 1e-9);

    let macos =
        bench::parse_load_average("{ 1.83 1.92 1.98 }\n").expect("the macOS spelling parses");
    assert!((macos.one_min - 1.83).abs() < 1e-9);
    assert!((macos.five_min - 1.92).abs() < 1e-9);
    assert!((macos.fifteen_min - 1.98).abs() < 1e-9);

    assert!(bench::parse_load_average("").is_none());
    assert!(bench::parse_load_average("1.0 2.0").is_none());
}

#[test]
#[ignore = "benchmark plumbing, opt-in: cargo test --test pmtiles_benchmarks -- --ignored"]
fn a_platform_without_a_peak_rss_reports_null_not_a_flattering_zero() {
    assert_eq!(phase_peak_rss(false), None);
    let row = Measurement::new(
        "generate",
        PMTILES,
        Profile::Ci,
        512,
        512,
        256,
        1,
        Duration::from_millis(10),
        None,
        phase_peak_rss(false),
        5,
    );
    assert_eq!(row.peak_rss_mb, None);
    assert_eq!(row.tiles_per_second_per_mb, None);
    assert_eq!(row.resource_cost, None);

    let text = bench::to_json(&[row], &bench::Provenance::unknown());
    let parsed: serde_json::Value = serde_json::from_str(&text).expect("JSON");
    for field in ["peak_rss_mb", "tiles_per_second_per_mb", "resource_cost"] {
        assert!(parsed["rows"][0][field].is_null(), "{field} should be null");
    }
}

#[test]
#[ignore = "benchmark plumbing, opt-in: cargo test --test pmtiles_benchmarks -- --ignored"]
#[cfg_attr(miri, ignore)]
fn an_unmeasurable_pyramid_publishes_no_entry_count() {
    let missing = std::path::Path::new("/this/path/does/not/exist/pyramid.pmtiles");
    assert_eq!(
        bench::occupancy(missing),
        None,
        "a path that cannot be stat'd has no occupancy"
    );

    let row = Measurement::new(
        "generate",
        PMTILES,
        Profile::Ci,
        512,
        512,
        256,
        1,
        Duration::from_millis(10),
        None,
        None,
        5,
    )
    .with_output(bench::occupancy(missing));
    assert_eq!(row.filesystem_entries, None);
    assert_eq!(row.output_bytes, None);

    let dir = tempfile::tempdir().expect("a scratch directory");
    let file = dir.path().join("pyramid.pmtiles");
    std::fs::write(&file, b"not really an archive").expect("the file is written");
    assert_eq!(bench::occupancy(&file), Some((21, 1)));
}

#[test]
#[ignore = "benchmark plumbing, opt-in: cargo test --test pmtiles_benchmarks -- --ignored"]
fn the_eight_thousand_pixel_cell_plans_the_tile_count_the_doc_publishes() {
    assert_eq!(coordinates(&plan_for(8192, 8192, 64)).len(), 21_851);
    let full_levels: usize = (0..8).map(|level| 1usize << (2 * level)).sum();
    assert_eq!(full_levels, 21_845);
    assert_eq!(
        plan_for(8192, 8192, 64).levels.len(),
        14,
        "the planner halves to a single pixel, which is where the other six tiles come from"
    );
}

#[test]
#[ignore = "benchmark plumbing, opt-in: cargo test --test pmtiles_benchmarks -- --ignored"]
fn a_child_row_file_splices_into_the_document() {
    let one = bench::rows_to_json(&[sample_row("generate", PMTILES)]);
    let two = bench::rows_to_json(&[
        sample_row("read_cold", DIRECTORY),
        sample_row("read_warm", DIRECTORY),
    ]);

    for document in [&one, &two] {
        serde_json::from_str::<Vec<serde_json::Value>>(document)
            .expect("a cell writes a JSON array");
    }
    assert!(
        one.contains('\n'),
        "a row is pretty printed over several lines"
    );

    let spliced = splice(&[one, two]);
    let document = bench::document(&spliced, &bench::Provenance::unknown());
    let envelope: serde_json::Value =
        serde_json::from_str(&document).expect("the spliced document is JSON");
    assert_eq!(envelope["schema"], serde_json::json!(bench::SCHEMA_VERSION));
    let parsed = envelope["rows"].as_array().expect("rows is an array");
    assert_eq!(parsed.len(), 3, "one record per row, from both documents");
    assert_eq!(parsed[0]["scenario"], "generate");
    assert_eq!(parsed[2]["scenario"], "read_warm");
    let width_at = document.find("\"width\"").expect("the width column");
    let engine_at = document.find("\"engine\"").expect("the engine column");
    let cost_at = document
        .find("\"resource_cost\"")
        .expect("the resource_cost column");
    assert!(
        width_at < engine_at && engine_at < cost_at,
        "the exported text should keep the column order bench::FIELDS lists"
    );
}

fn sample_row(scenario: &str, storage: &str) -> Measurement {
    Measurement::new(
        scenario,
        storage,
        Profile::Ci,
        2048,
        2048,
        256,
        1,
        Duration::from_millis(7),
        Some(1024),
        Some(2048),
        42,
    )
}

#[test]
#[ignore = "benchmark plumbing, opt-in: cargo test --test pmtiles_benchmarks -- --ignored"]
fn a_cell_spec_round_trips_through_its_string_form() {
    let cell = Cell {
        width: 8192,
        height: 4096,
        tile_size: 64,
    };
    let (storage, parsed) = parse_spec(&format!("{PMTILES}:{}", cell.spec()));
    assert_eq!(storage, PMTILES);
    assert_eq!(parsed.width, cell.width);
    assert_eq!(parsed.height, cell.height);
    assert_eq!(parsed.tile_size, cell.tile_size);
}
