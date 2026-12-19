#![allow(dead_code)]

use std::path::PathBuf;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};
use sha2::{Digest, Sha256};

pub fn row(metric: &str, kind: &str, unit: &str, value: f64, cell: Value) -> Value {
    json!({"metric": metric, "kind": kind, "unit": unit, "value": value, "cell": cell})
}

pub fn sampled_row(metric: &str, kind: &str, unit: &str, samples: &[f64], cell: Value) -> Value {
    assert!(!samples.is_empty(), "a row of no samples");
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    let median = sorted[sorted.len() / 2];
    let (min, max) = (sorted[0], sorted[sorted.len() - 1]);
    let mut out = row(metric, kind, unit, median, cell);
    out["min"] = json!(min);
    out["max"] = json!(max);
    out["samples"] = json!(samples);
    out["unstable"] = json!((max - min) / median > 0.20);
    out
}

pub struct Run {
    suite: String,
    harness: String,
    driver: String,
    fixtures: Vec<(String, String)>,
    warmups: u32,
    runs: u32,
    started_at: String,
    before: Value,
    during: Vec<Value>,
}

impl Run {
    pub fn begin(
        suite: &str,
        harness: &str,
        driver: &str,
        fixtures: Vec<(String, String)>,
        warmups: u32,
        runs: u32,
    ) -> Run {
        Run {
            suite: suite.to_string(),
            harness: harness.to_string(),
            driver: driver.to_string(),
            fixtures,
            warmups,
            runs,
            started_at: rfc3339(SystemTime::now()),
            before: load_sample(),
            during: Vec::new(),
        }
    }

    pub fn sample(&mut self) {
        self.during.push(load_sample());
    }

    pub fn write(mut self, mut rows: Vec<Value>) -> Result<Option<PathBuf>, String> {
        let Some(dir) = std::env::var_os("LIBVIPRS_BENCH_OUT")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
        else {
            return Ok(None);
        };
        let host = std::env::var("LIBVIPRS_BENCH_HOST")
            .ok()
            .filter(|h| !h.is_empty())
            .ok_or("LIBVIPRS_BENCH_HOST is not set: every row names the host it ran on")?;
        for row in &mut rows {
            if !row["value"].is_number() {
                return Err(format!(
                    "row {} has no value; nothing was written",
                    row["metric"]
                ));
            }
            row["host"] = json!(host);
        }
        if self.during.is_empty() {
            self.sample();
        }
        let commit = std::env::var("LIBVIPRS_BENCH_COMMIT")
            .ok()
            .filter(|v| !v.is_empty())
            .or_else(|| git(&["rev-parse", "HEAD"]));
        let dirty = match std::env::var("LIBVIPRS_BENCH_DIRTY").ok().as_deref() {
            Some("true") => Some(true),
            Some("false") => Some(false),
            _ => git(&["status", "--porcelain"]).map(|out| !out.is_empty()),
        };
        let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let lockfile = std::fs::read(manifest.join("Cargo.lock")).unwrap_or_default();
        let features: Vec<&str> = [
            cfg!(feature = "pvec-convert").then_some("pvec-convert"),
            cfg!(feature = "dwg-acadrust").then_some("dwg-acadrust"),
        ]
        .into_iter()
        .flatten()
        .collect();
        let tree = json!({"commit": commit, "dirty": dirty});
        let document = json!({
            "schema": "bench-run",
            "schemaVersion": 1,
            "family": "bench-run",
            "suite": self.suite,
            "role": std::env::var("LIBVIPRS_BENCH_ROLE").unwrap_or_else(|_| "candidate".to_string()),
            "startedAt": self.started_at,
            "finishedAt": rfc3339(SystemTime::now()),
            "provenance": {
                "hostName": host,
                "os": std::env::consts::OS,
                "arch": std::env::consts::ARCH,
                "cpuModel": std::fs::read_to_string("/proc/cpuinfo")
                    .ok()
                    .and_then(|text| {
                        text.lines()
                            .find_map(|l| l.strip_prefix("model name"))
                            .and_then(|rest| rest.split(':').nth(1))
                            .map(|m| m.trim().to_string())
                    })
                    .or_else(|| command("sysctl", &["-n", "machdep.cpu.brand_string"]))
                    .unwrap_or_else(|| "unknown".to_string()),
                "ncpu": std::thread::available_parallelism().map_or(1, |n| n.get()),
                "kernel": command("uname", &["-r"]),
                "containerLimits": match (
                    std::env::var("LIBVIPRS_BENCH_CPUS").ok().filter(|v| !v.is_empty()),
                    std::env::var("LIBVIPRS_BENCH_MEMORY").ok().filter(|v| !v.is_empty()),
                ) {
                    (Some(cpus), Some(memory)) => json!({"cpus": cpus, "memory": memory}),
                    _ => Value::Null,
                },
                "emulated": match std::env::var("LIBVIPRS_BENCH_EMULATED").ok().as_deref() {
                    Some("true") => json!(true),
                    Some("false") => json!(false),
                    _ => Value::Null,
                },
                "commit": commit,
                "dirty": dirty,
                "allowDirty": std::env::var("LIBVIPRS_BENCH_ALLOW_DIRTY").is_ok_and(|v| v == "true"),
                "library": tree,
                "pvec": null,
                "node": {
                    "rustc": command("rustc", &["--version"]),
                    "cargo": command("cargo", &["--version"]),
                    "buildProfile": if cfg!(debug_assertions) { "debug" } else { "release" },
                    "buildFlags": "",
                    "rustflags": std::env::var("RUSTFLAGS").unwrap_or_default(),
                    "debugAssertions": cfg!(debug_assertions),
                    "features": features,
                },
                "lockfileHash": format!("sha256:{}", hex(&Sha256::digest(&lockfile))),
            },
            "load": {"before": self.before, "during": self.during, "after": load_sample()},
            "harness": {
                "name": self.harness,
                "version": env!("CARGO_PKG_VERSION"),
                "commit": commit,
                "driver": self.driver,
                "queueJob": std::env::var("LIBVIPRS_BENCH_QUEUE_JOB").ok().filter(|j| !j.is_empty()),
                "ticket": null,
            },
            "fixtures": self.fixtures.iter()
                .map(|(id, digest)| json!({"id": id, "digest": digest}))
                .collect::<Vec<_>>(),
            "corpusLockDigest": null,
            "protocol": {"warmups": self.warmups, "runs": self.runs, "statistic": "median"},
            "rows": rows,
        });
        std::fs::create_dir_all(&dir).map_err(|e| format!("{dir:?} cannot be created: {e}"))?;
        let stamp: String = self
            .started_at
            .chars()
            .filter(char::is_ascii_digit)
            .collect();
        let path = dir.join(format!("{}-{stamp}.json", self.suite));
        let text = serde_json::to_string_pretty(&document).map_err(|e| e.to_string())?;
        std::fs::write(&path, text).map_err(|e| format!("{path:?} cannot be written: {e}"))?;
        Ok(Some(path))
    }
}

pub fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn command(program: &str, args: &[&str]) -> Option<String> {
    let out = Command::new(program).args(args).output().ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
}

fn git(args: &[&str]) -> Option<String> {
    let out = Command::new("git")
        .arg("-C")
        .arg(env!("CARGO_MANIFEST_DIR"))
        .args(args)
        .output()
        .ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
}

fn load_sample() -> Value {
    let load = std::fs::read_to_string("/proc/loadavg")
        .ok()
        .and_then(|t| t.split_whitespace().next()?.parse::<f64>().ok());
    json!({
        "at": rfc3339(SystemTime::now()),
        "cores": std::thread::available_parallelism().map_or(1, |n| n.get()),
        "loadAvg1m": load,
    })
}

fn rfc3339(at: SystemTime) -> String {
    let since = at.duration_since(UNIX_EPOCH).unwrap_or_default();
    let secs = since.as_secs() as i64;
    let (days, rem) = (secs.div_euclid(86_400), secs.rem_euclid(86_400));
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}.{:03}Z",
        rem / 3600,
        rem % 3600 / 60,
        rem % 60,
        since.subsec_millis()
    )
}
