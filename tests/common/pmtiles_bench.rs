#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::time::Duration;

#[allow(clippy::duplicate_mod)]
#[path = "bench_run.rs"]
pub mod bench_run;

use libviprs::{PixelFormat, Raster};
use sha2::Digest;

pub const DEFAULT_RESULTS_PATH: &str = "target/pmtiles_results.json";

pub const SCHEMA_VERSION: u32 = 2;

pub const ENGINE: &str = "libviprs";

pub const COLD_PHASES: [&str; 6] = [
    "read_cold_open",
    "read_cold_header",
    "read_cold_root_fetch",
    "read_cold_root_inflate",
    "read_cold_root_decode",
    "read_cold_lookup",
];

pub const BRINK_CANVAS: (u32, u32, u32) = (4096, 6256, 46);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Profile {
    Ci,
    Large,
}

impl Profile {
    pub fn from_env() -> Self {
        match std::env::var("LIBVIPRS_BENCH_PROFILE").as_deref() {
            Ok("large") => Self::Large,
            _ => Self::Ci,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Ci => "ci",
            Self::Large => "large",
        }
    }

    pub fn canvases(self) -> &'static [(u32, u32, u32)] {
        match self {
            Self::Ci => &[(2048, 2048, 256)],
            Self::Large => &[
                (2048, 2048, 256),
                (8192, 8192, 256),
                (16384, 16384, 256),
                (8192, 8192, 64),
                BRINK_CANVAS,
            ],
        }
    }

    pub fn read_samples(self) -> usize {
        match self {
            Self::Ci => 512,
            Self::Large => 20_000,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Measurement {
    pub width: u32,
    pub height: u32,
    pub tile_size: u32,
    pub megapixels: f64,
    pub engine: String,
    pub storage: String,
    pub concurrency: usize,
    pub wall_time_ms: f64,
    pub tracked_memory_mb: Option<f64>,
    pub peak_rss_mb: Option<f64>,
    pub tiles_produced: u64,
    pub tiles_per_second: Option<f64>,
    pub tiles_per_second_per_mb: Option<f64>,
    pub resource_cost: Option<f64>,
    pub scenario: String,
    pub profile: String,
    pub output_bytes: Option<u64>,
    pub filesystem_entries: Option<u64>,
    pub root_entries: Option<u64>,
    pub tile_bytes_returned: Option<u64>,
    pub p50_latency_us: Option<f64>,
    pub p99_latency_us: Option<f64>,
}

impl Measurement {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        scenario: &str,
        storage: &str,
        profile: Profile,
        width: u32,
        height: u32,
        tile_size: u32,
        concurrency: usize,
        elapsed: Duration,
        tracked_bytes: Option<u64>,
        rss_bytes: Option<u64>,
        tiles: u64,
    ) -> Self {
        let secs = elapsed.as_secs_f64();
        let megabytes = |bytes: u64| bytes as f64 / (1024.0 * 1024.0);
        let rss_mb = rss_bytes.map(megabytes);
        let tps = if secs > 0.0 {
            Some(tiles as f64 / secs)
        } else {
            None
        };
        let tps_per_mb = match (tps, rss_mb) {
            (Some(tps), Some(mb)) if mb > 0.0 => Some(tps / mb),
            _ => None,
        };
        let cost = match rss_mb {
            Some(mb) if tiles > 0 => Some((mb * secs) / tiles as f64),
            _ => None,
        };

        Self {
            width,
            height,
            tile_size,
            megapixels: f64::from(width) * f64::from(height) / 1_000_000.0,
            engine: ENGINE.to_string(),
            storage: storage.to_string(),
            concurrency,
            wall_time_ms: secs * 1000.0,
            tracked_memory_mb: tracked_bytes.map(megabytes),
            peak_rss_mb: rss_mb,
            tiles_produced: tiles,
            tiles_per_second: tps,
            tiles_per_second_per_mb: tps_per_mb,
            resource_cost: cost,
            scenario: scenario.to_string(),
            profile: profile.label().to_string(),
            output_bytes: None,
            filesystem_entries: None,
            root_entries: None,
            tile_bytes_returned: None,
            p50_latency_us: None,
            p99_latency_us: None,
        }
    }

    pub fn with_output(mut self, occupancy: Option<(u64, u64)>) -> Self {
        self.output_bytes = occupancy.map(|(bytes, _)| bytes);
        self.filesystem_entries = occupancy.map(|(_, entries)| entries);
        self
    }

    pub fn with_root_entries(mut self, entries: Option<u64>) -> Self {
        self.root_entries = entries;
        self
    }

    pub fn with_latencies(mut self, samples: &mut [Duration], returned: u64) -> Self {
        self.tile_bytes_returned = Some(returned);
        self.p50_latency_us = percentile_micros(samples);
        self.p99_latency_us = percentile_micros_at(samples, 0.99);
        self
    }

    pub fn with_latency_samples(mut self, samples: &mut [Duration]) -> Self {
        self.p50_latency_us = percentile_micros(samples);
        self.p99_latency_us = percentile_micros_at(samples, 0.99);
        self
    }

    fn to_json(&self) -> String {
        let mut out = String::from("  {\n");
        push_u64(&mut out, "width", u64::from(self.width));
        push_u64(&mut out, "height", u64::from(self.height));
        push_f64(&mut out, "megapixels", self.megapixels);
        push_u64(&mut out, "tile_size", u64::from(self.tile_size));
        push_str(&mut out, "engine", &self.engine);
        push_usize(&mut out, "concurrency", self.concurrency);
        push_f64(&mut out, "wall_time_ms", self.wall_time_ms);
        push_opt_f64(&mut out, "tracked_memory_mb", self.tracked_memory_mb);
        push_opt_f64(&mut out, "peak_rss_mb", self.peak_rss_mb);
        push_u64(&mut out, "tiles_produced", self.tiles_produced);
        push_opt_f64(&mut out, "tiles_per_second", self.tiles_per_second);
        push_opt_f64(
            &mut out,
            "tiles_per_second_per_mb",
            self.tiles_per_second_per_mb,
        );
        push_opt_f64(&mut out, "resource_cost", self.resource_cost);
        push_str(&mut out, "scenario", &self.scenario);
        push_str(&mut out, "storage", &self.storage);
        push_str(&mut out, "profile", &self.profile);
        push_opt_u64(&mut out, "output_bytes", self.output_bytes);
        push_opt_u64(&mut out, "filesystem_entries", self.filesystem_entries);
        push_opt_u64(&mut out, "root_entries", self.root_entries);
        push_opt_u64(&mut out, "tile_bytes_returned", self.tile_bytes_returned);
        push_opt_f64(&mut out, "p50_latency_us", self.p50_latency_us);
        out.push_str(&format!(
            "    \"p99_latency_us\": {}\n",
            json_opt_number(self.p99_latency_us)
        ));
        out.push_str("  }");
        out
    }
}

pub const FIELDS: [&str; 22] = [
    "width",
    "height",
    "megapixels",
    "tile_size",
    "engine",
    "concurrency",
    "wall_time_ms",
    "tracked_memory_mb",
    "peak_rss_mb",
    "tiles_produced",
    "tiles_per_second",
    "tiles_per_second_per_mb",
    "resource_cost",
    "scenario",
    "storage",
    "profile",
    "output_bytes",
    "filesystem_entries",
    "root_entries",
    "tile_bytes_returned",
    "p50_latency_us",
    "p99_latency_us",
];

pub const STRING_FIELDS: [&str; 4] = ["engine", "scenario", "storage", "profile"];

pub const NULLABLE_FIELDS: [&str; 11] = [
    "tracked_memory_mb",
    "peak_rss_mb",
    "tiles_per_second",
    "tiles_per_second_per_mb",
    "resource_cost",
    "output_bytes",
    "filesystem_entries",
    "root_entries",
    "tile_bytes_returned",
    "p50_latency_us",
    "p99_latency_us",
];

fn push_u64(out: &mut String, key: &str, value: u64) {
    out.push_str(&format!("    \"{key}\": {value},\n"));
}

fn push_usize(out: &mut String, key: &str, value: usize) {
    out.push_str(&format!("    \"{key}\": {value},\n"));
}

fn push_opt_u64(out: &mut String, key: &str, value: Option<u64>) {
    match value {
        Some(value) => push_u64(out, key, value),
        None => out.push_str(&format!("    \"{key}\": null,\n")),
    }
}

fn push_f64(out: &mut String, key: &str, value: f64) {
    out.push_str(&format!(
        "    \"{key}\": {},\n",
        json_opt_number(Some(value))
    ));
}

fn push_opt_f64(out: &mut String, key: &str, value: Option<f64>) {
    out.push_str(&format!("    \"{key}\": {},\n", json_opt_number(value)));
}

fn push_str(out: &mut String, key: &str, value: &str) {
    out.push_str(&format!("    \"{key}\": \"{}\",\n", escape(value)));
}

fn json_opt_number(value: Option<f64>) -> String {
    match value {
        Some(value) if value.is_finite() => format!("{value:?}"),
        _ => "null".to_string(),
    }
}

fn escape(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for c in value.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

pub fn rows_to_json(rows: &[Measurement]) -> String {
    let body: Vec<String> = rows.iter().map(Measurement::to_json).collect();
    format!("[\n{}\n]\n", body.join(",\n"))
}

pub fn document(rows_array: &str, provenance: &Provenance) -> String {
    let indented: String = rows_array
        .trim_end()
        .lines()
        .map(|line| {
            if line.is_empty() {
                line.to_string()
            } else {
                format!("  {line}")
            }
        })
        .collect::<Vec<_>>()
        .join("\n");
    format!(
        "{{\n  \"schema\": {SCHEMA_VERSION},\n  \"provenance\": {},\n  \"rows\": {}\n}}\n",
        provenance.to_json(),
        indented.trim_start()
    )
}

pub fn to_json(rows: &[Measurement], provenance: &Provenance) -> String {
    document(&rows_to_json(rows), provenance)
}

#[derive(Debug, Clone)]
pub struct Provenance {
    pub commit: Option<String>,
    pub dirty: Option<bool>,
    pub rustc_version: Option<String>,
    pub build_profile: &'static str,
    pub host: HostInfo,
    pub load_average: Option<LoadAverage>,
}

#[derive(Debug, Clone)]
pub struct HostInfo {
    pub cpu_model: Option<String>,
    pub ncpu: Option<u32>,
    pub arch: &'static str,
    pub os: &'static str,
    pub in_container: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct LoadAverage {
    pub one_min: f64,
    pub five_min: f64,
    pub fifteen_min: f64,
}

impl Provenance {
    pub fn capture() -> Self {
        let (commit, dirty) = commit_and_dirty(Path::new(env!("CARGO_MANIFEST_DIR")));
        Self {
            commit,
            dirty,
            rustc_version: rustc_version(),
            build_profile: if cfg!(debug_assertions) {
                "debug"
            } else {
                "release"
            },
            host: HostInfo {
                cpu_model: cpu_model(),
                ncpu: std::thread::available_parallelism()
                    .ok()
                    .map(|n| n.get() as u32),
                arch: std::env::consts::ARCH,
                os: std::env::consts::OS,
                in_container: detect_container(),
            },
            load_average: load_average(),
        }
    }

    pub fn unknown() -> Self {
        Self {
            commit: None,
            dirty: None,
            rustc_version: None,
            build_profile: "unknown",
            host: HostInfo {
                cpu_model: None,
                ncpu: None,
                arch: "unknown",
                os: "unknown",
                in_container: false,
            },
            load_average: None,
        }
    }

    pub fn host_looked_contended(&self) -> bool {
        match (self.load_average, self.host.ncpu) {
            (Some(load), Some(ncpu)) if ncpu > 0 => load.one_min >= f64::from(ncpu),
            _ => false,
        }
    }

    pub fn measurement_condition_warnings(&self) -> Vec<String> {
        let mut warnings = Vec::new();
        if self.build_profile != "release" {
            warnings.push(format!(
                "WARNING: this harness was built in the {} profile, so its wall-clock numbers \
                 measure an unoptimised build and are not comparable to anything published.",
                self.build_profile
            ));
        }
        if self.host_looked_contended() {
            warnings.push(format!(
                "WARNING: 1-minute host load {} against {} CPUs when it was sampled, so the box \
                 was already busy and these numbers are inflated by scheduling pressure rather \
                 than by the code under test.",
                self.load_average_line(),
                self.host.ncpu.unwrap_or(0),
            ));
        }
        if self.dirty == Some(true) {
            warnings.push(format!(
                "WARNING: the working tree had uncommitted changes, so commit {} does not \
                 describe what was measured and nobody can reproduce these numbers from it.",
                self.commit.as_deref().unwrap_or("unknown"),
            ));
        }
        if self.commit.is_none() {
            warnings.push(
                "WARNING: no commit could be read, so this document does not say which tree \
                 produced it."
                    .to_string(),
            );
        }
        warnings
    }

    pub fn load_average_line(&self) -> String {
        match self.load_average {
            Some(load) => format!(
                "{:.2} / {:.2} / {:.2}",
                load.one_min, load.five_min, load.fifteen_min
            ),
            None => "unavailable".to_string(),
        }
    }

    pub fn to_json(&self) -> String {
        let mut out = String::from("{\n");
        push_opt_str(&mut out, 4, "commit", self.commit.as_deref());
        push_opt_bool(&mut out, 4, "dirty", self.dirty);
        push_opt_str(&mut out, 4, "rustc_version", self.rustc_version.as_deref());
        push_opt_str(&mut out, 4, "build_profile", Some(self.build_profile));
        out.push_str("    \"host\": {\n");
        push_opt_str(&mut out, 6, "cpu_model", self.host.cpu_model.as_deref());
        push_indented_opt_u64(&mut out, 6, "ncpu", self.host.ncpu.map(u64::from));
        push_opt_str(&mut out, 6, "arch", Some(self.host.arch));
        push_opt_str(&mut out, 6, "os", Some(self.host.os));
        out.push_str(&format!(
            "      \"in_container\": {}\n    }},\n",
            self.host.in_container
        ));
        match self.load_average {
            Some(load) => out.push_str(&format!(
                "    \"load_average\": {{\n      \"one_min\": {},\n      \"five_min\": {},\n      \
                 \"fifteen_min\": {}\n    }}\n",
                json_opt_number(Some(load.one_min)),
                json_opt_number(Some(load.five_min)),
                json_opt_number(Some(load.fifteen_min)),
            )),
            None => out.push_str("    \"load_average\": null\n"),
        }
        out.push_str("  }");
        out
    }
}

pub const PROVENANCE_FIELDS: [&str; 6] = [
    "commit",
    "dirty",
    "rustc_version",
    "build_profile",
    "host",
    "load_average",
];

pub const PROVENANCE_HOST_FIELDS: [&str; 5] = ["cpu_model", "ncpu", "arch", "os", "in_container"];

fn push_opt_str(out: &mut String, indent: usize, key: &str, value: Option<&str>) {
    let pad = " ".repeat(indent);
    match value {
        Some(value) => out.push_str(&format!("{pad}\"{key}\": \"{}\",\n", escape(value))),
        None => out.push_str(&format!("{pad}\"{key}\": null,\n")),
    }
}

fn push_opt_bool(out: &mut String, indent: usize, key: &str, value: Option<bool>) {
    let pad = " ".repeat(indent);
    match value {
        Some(value) => out.push_str(&format!("{pad}\"{key}\": {value},\n")),
        None => out.push_str(&format!("{pad}\"{key}\": null,\n")),
    }
}

fn push_indented_opt_u64(out: &mut String, indent: usize, key: &str, value: Option<u64>) {
    let pad = " ".repeat(indent);
    match value {
        Some(value) => out.push_str(&format!("{pad}\"{key}\": {value},\n")),
        None => out.push_str(&format!("{pad}\"{key}\": null,\n")),
    }
}

pub fn commit_and_dirty(dir: &Path) -> (Option<String>, Option<bool>) {
    let Some(commit) = git_in(dir, &["rev-parse", "--short", "HEAD"]) else {
        return (None, None);
    };
    let Some(status) = git_in(dir, &["status", "--porcelain"]) else {
        return (None, None);
    };
    (Some(commit), Some(!status.is_empty()))
}

pub fn git_in(dir: &Path, args: &[&str]) -> Option<String> {
    let out = std::process::Command::new("git")
        .arg("-C")
        .arg(dir)
        .args(args)
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

pub fn git_is_available() -> bool {
    std::process::Command::new("git")
        .arg("--version")
        .output()
        .is_ok_and(|out| out.status.success())
}

fn rustc_version() -> Option<String> {
    let rustc = std::env::var("RUSTC").unwrap_or_else(|_| "rustc".to_string());
    let out = std::process::Command::new(rustc)
        .arg("--version")
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let line = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if line.is_empty() { None } else { Some(line) }
}

fn cpu_model() -> Option<String> {
    #[cfg(target_os = "macos")]
    {
        let out = std::process::Command::new("sysctl")
            .args(["-n", "machdep.cpu.brand_string"])
            .output()
            .ok()?;
        if out.status.success() {
            let model = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if !model.is_empty() {
                return Some(model);
            }
        }
        None
    }
    #[cfg(target_os = "linux")]
    {
        let text = std::fs::read_to_string("/proc/cpuinfo").ok()?;
        for line in text.lines() {
            if line.starts_with("model name")
                && let Some((_, rest)) = line.split_once(':')
            {
                return Some(rest.trim().to_string());
            }
        }
        None
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        None
    }
}

fn load_average() -> Option<LoadAverage> {
    #[cfg(target_os = "linux")]
    let text = std::fs::read_to_string("/proc/loadavg").ok()?;
    #[cfg(not(target_os = "linux"))]
    let text = {
        let out = std::process::Command::new("sysctl")
            .args(["-n", "vm.loadavg"])
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        String::from_utf8_lossy(&out.stdout).to_string()
    };
    parse_load_average(&text)
}

pub fn parse_load_average(text: &str) -> Option<LoadAverage> {
    let mut parts = text
        .split(|c: char| c.is_whitespace() || c == '{' || c == '}')
        .filter(|part| !part.is_empty())
        .filter_map(|part| part.parse::<f64>().ok());
    let one_min = parts.next()?;
    let five_min = parts.next()?;
    let fifteen_min = parts.next()?;
    Some(LoadAverage {
        one_min,
        five_min,
        fifteen_min,
    })
}

fn detect_container() -> bool {
    if Path::new("/.dockerenv").exists() {
        return true;
    }
    match std::fs::read_to_string("/proc/1/cgroup") {
        Ok(text) => {
            text.contains("docker") || text.contains("kubepods") || text.contains("containerd")
        }
        Err(_) => false,
    }
}

pub fn results_path() -> PathBuf {
    match std::env::var("LIBVIPRS_BENCH_JSON") {
        Ok(path) if !path.is_empty() => PathBuf::from(path),
        _ => PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(DEFAULT_RESULTS_PATH),
    }
}

pub fn write_document(text: &str) -> PathBuf {
    let path = results_path();
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).expect("the results directory can be created");
    }
    std::fs::write(&path, text).expect("the results file can be written");
    path
}

pub fn peak_rss_bytes() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            let kib: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kib * 1024);
        }
    }
    None
}

pub fn occupancy(path: &Path) -> Option<(u64, u64)> {
    let meta = std::fs::symlink_metadata(path).ok()?;
    if !meta.is_dir() {
        return Some((meta.len(), 1));
    }
    let mut bytes = 0;
    let mut entries = 1;
    let mut stack = vec![path.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(listing) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in listing.flatten() {
            let Ok(meta) = entry.metadata() else { continue };
            entries += 1;
            if meta.is_dir() {
                stack.push(entry.path());
            } else {
                bytes += meta.len();
            }
        }
    }
    Some((bytes, entries))
}

pub fn percentile_micros(samples: &mut [Duration]) -> Option<f64> {
    percentile_micros_at(samples, 0.50)
}

pub fn percentile_micros_at(samples: &mut [Duration], p: f64) -> Option<f64> {
    if samples.is_empty() {
        return None;
    }
    samples.sort_unstable();
    let rank = ((samples.len() as f64) * p).ceil() as usize;
    let index = rank.clamp(1, samples.len()) - 1;
    Some(samples[index].as_secs_f64() * 1_000_000.0)
}

pub fn gradient(width: u32, height: u32) -> Raster {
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

pub struct Splitmix(u64);

impl Splitmix {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn below(&mut self, bound: usize) -> usize {
        if bound == 0 {
            return 0;
        }
        (self.next_u64() % bound as u64) as usize
    }
}

pub fn archive_envelope(driver: &str, envelope: &serde_json::Value) -> Option<PathBuf> {
    const FIELDS: [(&str, &str, &str); 12] = [
        ("wall_time_ms", "time", "ms"),
        ("p50_latency_us", "time", "us"),
        ("p99_latency_us", "time", "us"),
        ("peak_rss_mb", "peak", "MiB"),
        ("tracked_memory_mb", "peak", "MiB"),
        ("tiles_produced", "count", "tiles"),
        ("filesystem_entries", "count", "entries"),
        ("root_entries", "count", "entries"),
        ("output_bytes", "bytes", "bytes"),
        ("tile_bytes_returned", "bytes", "bytes"),
        ("tiles_per_second", "count", "tiles/s"),
        ("resource_cost", "count", "MiB*s/tile"),
    ];
    let mut fixtures: Vec<(String, String)> = Vec::new();
    let mut rows = Vec::new();
    for source in envelope["rows"]
        .as_array()
        .expect("the envelope carries a rows array")
    {
        let (width, height, tile) = (
            source["width"].clone(),
            source["height"].clone(),
            source["tile_size"].clone(),
        );
        let id = format!("libviprs.pmtiles/gradient-{width}x{height}-t{tile}");
        if !fixtures.iter().any(|(known, _)| *known == id) {
            let descriptor = format!("gradient {width}x{height} tile {tile}");
            let digest = format!(
                "sha256:{}",
                bench_run::hex(&sha2::Sha256::digest(descriptor.as_bytes()))
            );
            fixtures.push((id, digest));
        }
        let cell = serde_json::json!({
            "scenario": source["scenario"],
            "storage": source["storage"],
            "width": width,
            "height": height,
            "tile_size": tile,
            "concurrency": source["concurrency"],
            "profile": source["profile"],
        });
        for (field, kind, unit) in FIELDS {
            if let Some(value) = source[field].as_f64() {
                rows.push(bench_run::row(field, kind, unit, value, cell.clone()));
            }
        }
    }
    bench_run::Run::begin(
        "libviprs.pmtiles",
        "pmtiles-benchmarks",
        driver,
        fixtures,
        0,
        1,
    )
    .write(rows)
    .expect("the bench-run document is written")
}
