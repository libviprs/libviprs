//! Issue #1817: on a pull request into `release`, the Merge Gate reruns every test that
//! failed, one at a time, so a red run says whether the test is broken or lost a race on a busy runner.
//!
//! `scripts/rerun-failed-tests.sh` does the work and is driven here against a fake `cargo` on
//! `PATH`, which records each call and fails the tests named in `FAKE_CARGO_FAIL`. The last test
//! pins the wiring in `.github/workflows/merge-gate.yml`, read line by line like the other guards on
//! that file.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const WORKFLOW: &str = include_str!("../.github/workflows/merge-gate.yml");

fn script() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("scripts/rerun-failed-tests.sh")
}

/// A directory with a fake `cargo` in `bin/`. It appends its arguments to `calls`, one call
/// per line, and exits 101 when the test after `--exact` is listed in `FAKE_CARGO_FAIL`. A test
/// listed in `FAKE_CARGO_NONE` matches nothing: zero tests run and the exit is 0, as libtest does.
fn sandbox() -> tempfile::TempDir {
    let dir = tempfile::tempdir().expect("tempdir");
    let bin = dir.path().join("bin");
    fs::create_dir_all(&bin).unwrap();
    let cargo = bin.join("cargo");
    fs::write(
        &cargo,
        "#!/usr/bin/env bash\n\
         echo \"$*\" >> \"$FAKE_CARGO_CALLS\"\n\
         name=''\n\
         while [ $# -gt 0 ]; do [ \"$1\" = --exact ] && name=$2; shift; done\n\
         for f in $FAKE_CARGO_NONE; do\n\
           if [ \"$f\" = \"$name\" ]; then echo 'running 0 tests'; echo 'test result: ok. 0 passed; 0 failed'; exit 0; fi\n\
         done\n\
         for f in $FAKE_CARGO_FAIL; do\n\
           if [ \"$f\" = \"$name\" ]; then echo \"test $name ... FAILED\"; echo 'test result: FAILED. 0 passed; 1 failed'; exit 101; fi\n\
         done\n\
         echo \"test $name ... ok\"\n\
         echo 'test result: ok. 1 passed; 0 failed'\n",
    )
    .unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&cargo, fs::Permissions::from_mode(0o755)).unwrap();
    }
    dir
}

struct Run {
    out: Output,
    calls: Vec<String>,
    summary: String,
}

fn rerun(dir: &Path, log: Option<&str>, outcomes: &str, fail: &str, cmd: &[&str]) -> Run {
    rerun_with(dir, log, outcomes, fail, "", cmd)
}

fn rerun_with(
    dir: &Path,
    log: Option<&str>,
    outcomes: &str,
    fail: &str,
    none: &str,
    cmd: &[&str],
) -> Run {
    let log_path = dir.join("step.log");
    if let Some(text) = log {
        fs::write(&log_path, text).unwrap();
    }
    let calls = dir.join("calls");
    let summary = dir.join("summary.md");
    let path = format!(
        "{}:{}",
        dir.join("bin").display(),
        std::env::var("PATH").unwrap_or_default()
    );
    let out = Command::new("bash")
        .arg(script())
        .arg(&log_path)
        .args(cmd)
        .env("PATH", path)
        .env("FAKE_CARGO_CALLS", &calls)
        .env("FAKE_CARGO_FAIL", fail)
        .env("FAKE_CARGO_NONE", none)
        .env("STEP_OUTCOMES", outcomes)
        .env("GITHUB_STEP_SUMMARY", &summary)
        .output()
        .expect("spawn bash");
    Run {
        out,
        calls: fs::read_to_string(&calls)
            .unwrap_or_default()
            .lines()
            .map(str::to_owned)
            .collect(),
        summary: fs::read_to_string(&summary).unwrap_or_default(),
    }
}

fn text(o: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    )
}

const TWO_FAILED: &str = "running 40 tests\n\
    test loom_tests::steal ... FAILED\n\
    test loom_tests::park ... ok\n\
    test loom_tests::wake - should panic ... FAILED\n\
    \nfailures:\n    loom_tests::steal\n    loom_tests::wake\n\
    \ntest result: FAILED. 38 passed; 2 failed; 0 ignored\n";

#[test]
#[cfg_attr(miri, ignore)] // spawns a process (#714)
fn issue_1817_a_test_that_passes_alone_is_listed_as_flaky_and_does_not_fail() {
    let dir = sandbox();
    let r = rerun(
        dir.path(),
        Some(TWO_FAILED),
        "failure",
        "",
        &["cargo", "test", "--lib"],
    );
    assert!(r.out.status.success(), "{}", text(&r.out));
    assert_eq!(
        r.calls,
        [
            "test --lib -- --exact loom_tests::steal --test-threads=1",
            "test --lib -- --exact loom_tests::wake --test-threads=1",
        ],
        "each failed test reruns alone, once, and nothing else runs"
    );
    for name in ["loom_tests::steal", "loom_tests::wake"] {
        assert!(
            r.summary.contains(name),
            "summary names {name}: {}",
            r.summary
        );
    }
    assert!(r.summary.to_lowercase().contains("flaky"), "{}", r.summary);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1817_a_test_that_fails_twice_fails_the_run() {
    let dir = sandbox();
    let r = rerun(
        dir.path(),
        Some(TWO_FAILED),
        "failure",
        "loom_tests::wake",
        &["cargo", "test", "--lib"],
    );
    assert_eq!(r.out.status.code(), Some(1), "{}", text(&r.out));
    assert_eq!(r.calls.len(), 2, "{:?}", r.calls);
    let summary = r.summary.to_lowercase();
    let twice = summary.find("failed twice").expect("a failed-twice list");
    let flaky = summary.find("flaky").expect("a flaky list");
    // Each name sits under its own heading.
    let wake = summary.find("loom_tests::wake").unwrap();
    let steal = summary.find("loom_tests::steal").unwrap();
    assert_eq!(twice < flaky, wake < steal, "{}", r.summary);
    assert!(
        wake > twice.min(flaky) && steal > twice.min(flaky),
        "{}",
        r.summary
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1817_a_failed_step_with_no_test_name_fails_the_run() {
    // A compile error: the step failed and there is nothing to rerun.
    let dir = sandbox();
    let log = "error[E0599]: no variant named `Left`\nerror: could not compile `libviprs`\n";
    let r = rerun(
        dir.path(),
        Some(log),
        "success failure",
        "",
        &["cargo", "test", "--lib"],
    );
    assert_eq!(r.out.status.code(), Some(1), "{}", text(&r.out));
    assert!(r.calls.is_empty(), "{:?}", r.calls);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1817_a_step_that_crashed_after_a_failure_fails_the_run() {
    // One test failed, then the run died before libtest's summary (a Miri abort, a SIGABRT): the
    // name passes alone, but the tests after the crash never got a verdict.
    let dir = sandbox();
    let log = "test loom_tests::steal ... FAILED\n\
               error: test failed, to rerun pass `--lib`\n\
               process didn't exit successfully (signal: 6, SIGABRT: process abort signal)\n";
    let r = rerun(
        dir.path(),
        Some(log),
        "failure",
        "",
        &["cargo", "test", "--lib"],
    );
    assert_eq!(r.out.status.code(), Some(1), "{}", text(&r.out));
    // Two steps failed and only one finished with a summary: the same.
    let dir = sandbox();
    let r = rerun(
        dir.path(),
        Some(TWO_FAILED),
        "failure failure",
        "",
        &["cargo", "test", "--lib"],
    );
    assert_eq!(r.out.status.code(), Some(1), "{}", text(&r.out));
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1817_a_rerun_that_runs_no_test_is_not_flaky() {
    // A name that matches nothing exits 0 with zero tests run; that is not a pass.
    let dir = sandbox();
    let r = rerun_with(
        dir.path(),
        Some(TWO_FAILED),
        "failure",
        "",
        "loom_tests::wake",
        &["cargo", "test", "--lib"],
    );
    assert_eq!(r.out.status.code(), Some(1), "{}", text(&r.out));
    let summary = r.summary.to_lowercase();
    let twice = summary.find("failed twice").unwrap();
    let flaky = summary.find("passed alone").unwrap();
    let wake = summary.find("loom_tests::wake").unwrap();
    assert!(twice < wake && wake < flaky, "{}", r.summary);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1817_a_green_run_reruns_nothing() {
    let dir = sandbox();
    let ok = "test loom_tests::park ... ok\ntest result: ok. 1 passed\n";
    let r = rerun(
        dir.path(),
        Some(ok),
        "success success",
        "",
        &["cargo", "test", "--lib"],
    );
    assert!(r.out.status.success(), "{}", text(&r.out));
    assert!(r.calls.is_empty(), "{:?}", r.calls);
    // No log at all (the local runner does not capture one) is the same.
    let dir = sandbox();
    let r = rerun(dir.path(), None, "", "", &["cargo", "test", "--lib"]);
    assert!(r.out.status.success(), "{}", text(&r.out));
    assert!(r.calls.is_empty(), "{:?}", r.calls);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1817_the_miri_command_keeps_its_toolchain_and_subcommand() {
    let dir = sandbox();
    let log = "test pixel::tests::round ... FAILED\ntest result: FAILED. 31 passed; 1 failed\n";
    let r = rerun(
        dir.path(),
        Some(log),
        "failure",
        "",
        &["cargo", "+nightly", "miri", "test", "--lib"],
    );
    assert!(r.out.status.success(), "{}", text(&r.out));
    assert_eq!(
        r.calls,
        ["+nightly miri test --lib -- --exact pixel::tests::round --test-threads=1"]
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1817_capture_tees_a_step_and_keeps_its_exit_status() {
    let dir = tempfile::tempdir().unwrap();
    let step = dir.path().join("step.sh");
    fs::write(&step, "echo 'test a::b ... FAILED'\nexit 101\n").unwrap();
    let log = dir.path().join("logs/loom.log");
    let out = Command::new("bash")
        .arg(script())
        .arg("--capture")
        .arg(&log)
        .arg(&step)
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(101), "{}", text(&out));
    assert!(String::from_utf8_lossy(&out.stdout).contains("test a::b ... FAILED"));
    assert!(
        fs::read_to_string(&log)
            .unwrap()
            .contains("test a::b ... FAILED")
    );
}

/// The steps of the job whose key is `job`, each as its trimmed lines, comments left out.
fn steps(job: &str) -> Vec<Vec<&'static str>> {
    let lines: Vec<&str> = WORKFLOW.lines().collect();
    let start = lines
        .iter()
        .position(|l| *l == format!("  {job}:"))
        .unwrap_or_else(|| panic!("no {job} job"));
    let mut out: Vec<Vec<&str>> = Vec::new();
    for line in &lines[start + 1..] {
        let indent = line.len() - line.trim_start().len();
        if !line.trim().is_empty() && indent <= 2 {
            break;
        }
        if line.trim_start().starts_with('#') || line.trim().is_empty() {
            continue;
        }
        if indent == 6 && line.trim_start().starts_with("- ") {
            out.push(vec![line.trim().trim_start_matches("- ")]);
        } else if indent > 6
            && let Some(s) = out.last_mut()
        {
            s.push(line.trim());
        }
    }
    out
}

#[test]
#[cfg_attr(miri, ignore)] // the scan counts it with the spawning tests in this file (#714)
fn issue_1817_merge_gate_captures_miri_and_loom_and_reruns_on_release_only() {
    for (job, marker, log) in [
        ("miri", "miri test", ".merge-gate-logs/miri.log"),
        ("loom", "--cfg loom", ".merge-gate-logs/loom.log"),
    ] {
        let steps = steps(job);
        let tested: Vec<_> = steps
            .iter()
            .filter(|s| {
                s.iter().any(|l| {
                    l.starts_with("run:")
                        && l.contains(marker)
                        && !l.contains("rerun-failed-tests.sh")
                })
            })
            .collect();
        assert!(!tested.is_empty(), "{job}: no test step");
        let capture = format!("shell: bash scripts/rerun-failed-tests.sh --capture {log} {{0}}");
        for s in &tested {
            assert!(
                s.contains(&capture.as_str()),
                "{job}: a test step does not tee its output to {log}: {s:?}"
            );
            assert!(
                s.contains(&"continue-on-error: ${{ github.base_ref == 'release' }}"),
                "{job}: a test step does not carry on to the rerun on release: {s:?}"
            );
        }
        let last = steps.last().unwrap();
        assert!(
            last.iter()
                .any(|l| l.starts_with("if:") && l.contains("github.base_ref == 'release'")),
            "{job}: the last step does not run only on release PRs: {last:?}"
        );
        let rerun = format!("run: bash scripts/rerun-failed-tests.sh {log} cargo ");
        assert!(
            last.iter().any(|l| l.starts_with(&rerun)),
            "{job}: the last step does not rerun from {log}: {last:?}"
        );
        assert!(
            !last
                .iter()
                .any(|l| l.starts_with("run:") && l.contains("${{")),
            "{job}: the rerun step's run: holds an expression tools/local-ci.py refuses"
        );
        // Every step id the rerun step reads an outcome from is one of the job's test steps.
        let outcomes = last
            .iter()
            .find(|l| l.starts_with("STEP_OUTCOMES:"))
            .unwrap_or_else(|| panic!("{job}: the rerun step passes no STEP_OUTCOMES"));
        for s in &tested {
            let id = s
                .iter()
                .find_map(|l| l.strip_prefix("id:"))
                .unwrap_or_else(|| panic!("{job}: a test step has no id: {s:?}"))
                .trim();
            assert!(
                outcomes.contains(&format!("steps.{id}.outcome")),
                "{job}: STEP_OUTCOMES leaves out {id}: {outcomes}"
            );
        }
    }
}
