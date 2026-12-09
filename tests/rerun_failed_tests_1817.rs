//! The sequential rerun at the end of a release pull request's Merge Gate (#1817).
//!
//! After the parallel run, the tests that failed are rerun one at a time. Failed
//! twice is real and fails the job; passed alone is flaky (load-suspect), is
//! listed by name and does not. Never the whole suite, and only for a pull
//! request into `release`.
//!
//! The script is driven here with a fake `cargo` first on `PATH`, so nothing in
//! this file builds or runs a real test.

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::process::{Command, Output};

const SCRIPT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/scripts/rerun-failed-tests.sh");
const WORKFLOW: &str = include_str!("../.github/workflows/merge-gate.yml");

/// A scratch directory for one test, under the target tmpdir when cargo gives
/// one. It holds a fake `cargo` that records every call in `calls` and decides
/// each test's rerun from `FAKE_FLAKY` (passes alone), `FAKE_REAL` (fails alone) and
/// `FAKE_ZERO` (runs nothing, "0 passed"). Used by every test below.
fn scratch(name: &str) -> PathBuf {
    let base = option_env!("CARGO_TARGET_TMPDIR")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    let dir = base.join(format!("rerun-1817-{}-{}", name, std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let cargo = dir.join("cargo");
    fs::write(
        &cargo,
        "#!/bin/sh\necho \"$*\" >> \"$FAKE_CALLS\"\n\
         for a in \"$@\"; do last=$a; done\n\
         while [ $# -gt 0 ]; do [ \"$1\" = --exact ] && { shift; t=$1; break; }; shift; done\n\
         case \" $FAKE_ZERO \" in *\" $t \"*) echo 'test result: ok. 0 passed; 0 failed'; exit 0;; esac\n\
         case \" $FAKE_REAL \" in *\" $t \"*) echo \"test $t ... FAILED\"; echo 'test result: FAILED. 0 passed; 1 failed'; exit 101;; esac\n\
         case \" $FAKE_FLAKY \" in *\" $t \"*) echo \"test $t ... ok\"; echo 'test result: ok. 1 passed; 0 failed'; exit 0;; esac\n\
         echo \"unexpected test $t\"; exit 99\n",
    )
    .unwrap();
    fs::set_permissions(&cargo, fs::Permissions::from_mode(0o755)).unwrap();
    dir
}

/// Runs `rerun-failed-tests.sh run <outcome> <log> -- cargo test --lib` with the fake cargo.
fn rerun(dir: &PathBuf, outcome: &str, log: &str, env: &[(&str, &str)]) -> (Output, String) {
    let logfile = dir.join("step.log");
    fs::write(&logfile, log).unwrap();
    let calls = dir.join("calls");
    fs::write(&calls, "").unwrap();
    let mut cmd = Command::new("bash");
    cmd.arg(SCRIPT)
        .args(["run", outcome])
        .arg(&logfile)
        .args(["--", "cargo", "test", "--lib"])
        .env(
            "PATH",
            format!("{}:{}", dir.display(), std::env::var("PATH").unwrap()),
        )
        .env("FAKE_CALLS", &calls)
        .env_remove("GITHUB_STEP_SUMMARY");
    for (k, v) in env {
        cmd.env(k, v);
    }
    let out = cmd.output().expect("bash is on PATH");
    (out, fs::read_to_string(&calls).unwrap())
}

fn text(o: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    )
}

const TWO_RED: &str = "running 5 tests\ntest a::passes ... ok\ntest a::shaky ... FAILED\ntest b::broken ... FAILED\n\nfailures:\n    a::shaky\n    b::broken\n\ntest result: FAILED. 1 passed; 2 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s\n";

#[test]
#[cfg_attr(miri, ignore)] // spawns a process, which Miri supports on no target (#714)
fn a_step_that_passed_reruns_nothing() {
    let dir = scratch("passed");
    let (o, calls) = rerun(&dir, "success", TWO_RED, &[]);
    assert!(o.status.success(), "{}", text(&o));
    assert_eq!(calls, "", "no cargo call for a step that did not fail");
}

#[test]
#[cfg_attr(miri, ignore)] // spawns a process, which Miri supports on no target (#714)
fn failed_tests_are_rerun_one_at_a_time_by_exact_name() {
    let dir = scratch("one-at-a-time");
    let (o, calls) = rerun(
        &dir,
        "failure",
        TWO_RED,
        &[("FAKE_FLAKY", "a::shaky"), ("FAKE_REAL", "b::broken")],
    );
    let lines: Vec<&str> = calls.lines().collect();
    assert_eq!(
        lines,
        [
            "test --lib -- --exact a::shaky --test-threads=1",
            "test --lib -- --exact b::broken --test-threads=1"
        ],
        "exactly the failed tests, each alone, never the suite: {}",
        text(&o)
    );
}

#[test]
#[cfg_attr(miri, ignore)] // spawns a process, which Miri supports on no target (#714)
fn failing_twice_is_real_and_fails_while_passing_alone_is_listed_and_does_not() {
    let dir = scratch("verdict");
    let (o, _) = rerun(
        &dir,
        "failure",
        TWO_RED,
        &[("FAKE_FLAKY", "a::shaky"), ("FAKE_REAL", "b::broken")],
    );
    let t = text(&o);
    assert!(!o.status.success(), "b::broken failed twice: {t}");
    assert!(t.contains("FLAKY (load-suspect): a::shaky"), "{t}");
    assert!(t.contains("FAILED TWICE (real): b::broken"), "{t}");
}

#[test]
#[cfg_attr(miri, ignore)] // spawns a process, which Miri supports on no target (#714)
fn only_flaky_tests_leave_the_run_green_with_their_names_listed() {
    let dir = scratch("flaky-only");
    let (o, _) = rerun(
        &dir,
        "failure",
        TWO_RED,
        &[("FAKE_FLAKY", "a::shaky b::broken")],
    );
    let t = text(&o);
    assert!(o.status.success(), "{t}");
    assert!(
        t.contains("FLAKY (load-suspect): a::shaky")
            && t.contains("FLAKY (load-suspect): b::broken"),
        "{t}"
    );
    assert!(!t.contains("FAILED TWICE"), "{t}");
}

#[test]
#[cfg_attr(miri, ignore)] // spawns a process, which Miri supports on no target (#714)
fn names_come_through_colour_codes_and_should_panic_suffixes() {
    let dir = scratch("parse");
    let log = "test \u{1b}[0mc::coloured ... \u{1b}[31mFAILED\u{1b}[0m\ntest d::panics - should panic ... FAILED\ntest result: FAILED. 0 passed; 2 failed; 0 ignored\n";
    let log = log.replace("test \u{1b}[0mc", "\u{1b}[0mtest c");
    let (o, calls) = rerun(
        &dir,
        "failure",
        &log,
        &[("FAKE_FLAKY", "c::coloured d::panics")],
    );
    assert!(o.status.success(), "{}", text(&o));
    assert_eq!(calls.lines().count(), 2, "{calls}");
    assert!(
        calls.contains("--exact c::coloured ") && calls.contains("--exact d::panics "),
        "{calls}"
    );
}

#[test]
#[cfg_attr(miri, ignore)] // spawns a process, which Miri supports on no target (#714)
fn a_failed_step_with_no_test_name_stays_red() {
    let dir = scratch("no-names");
    let (o, calls) = rerun(&dir, "failure", "error[E0432]: unresolved import\n", &[]);
    assert!(
        !o.status.success(),
        "a compile error is not something a rerun clears: {}",
        text(&o)
    );
    assert!(text(&o).contains("no failed test name"), "{}", text(&o));
    assert_eq!(calls, "");
}

#[test]
#[cfg_attr(miri, ignore)] // spawns a process, which Miri supports on no target (#714)
fn a_rerun_that_ran_no_test_does_not_count_as_passing() {
    let dir = scratch("zero");
    let (o, calls) = rerun(
        &dir,
        "failure",
        "test x::y ... FAILED\ntest result: FAILED. 0 passed; 1 failed\n",
        &[("FAKE_ZERO", "x::y")],
    );
    assert!(!o.status.success(), "0 passed is not a pass: {}", text(&o));
    assert_eq!(calls.lines().count(), 1, "{calls}");
    assert!(
        text(&o).contains("NOT CLEARED (the rerun ran no test): x::y"),
        "{}",
        text(&o)
    );
}

#[test]
#[cfg_attr(miri, ignore)] // spawns a process, which Miri supports on no target (#714)
fn a_crashed_or_cut_off_binary_is_not_rerun() {
    // What cargo 1.100 prints when a test binary aborts (measured in a container), beside a FAILED test
    // that would pass alone: rerunning the FAILED one must not hide the crash. Miri's undefined-behaviour
    // stop takes the same exit path, with "(exit status: 1)".
    let dir = scratch("crash");
    let crashed = "test a::shaky ... FAILED\ntest result: FAILED. 0 passed; 1 failed; 0 ignored\n\
                   error: test failed, to rerun pass `--lib`\n\
                   test a::later ... error: test failed, to rerun pass `--lib`\n\nCaused by:\n  \
                   process didn't exit successfully: `/t/lib-1` (signal: 6, SIGABRT: process abort signal)\n";
    let (o, calls) = rerun(&dir, "failure", crashed, &[("FAKE_FLAKY", "a::shaky")]);
    assert!(!o.status.success(), "{}", text(&o));
    assert!(text(&o).contains("died without reporting"), "{}", text(&o));
    assert_eq!(calls, "", "nothing is rerun beside a crash");
    // a FAILED line with no libtest result after it: the binary was cut off (a timeout, a kill)
    let (o, calls) = rerun(
        &dir,
        "failure",
        "test a::passes ... ok\ntest a::shaky ... FAILED\n",
        &[("FAKE_FLAKY", "a::shaky")],
    );
    assert!(!o.status.success(), "{}", text(&o));
    assert!(text(&o).contains("did not finish"), "{}", text(&o));
    assert_eq!(
        calls, "",
        "nothing is rerun for a binary that did not finish"
    );
}

#[test]
#[cfg_attr(miri, ignore)] // spawns a process, which Miri supports on no target (#714)
fn more_failures_than_the_cap_is_a_broken_run_not_load() {
    let dir = scratch("cap");
    let mut log: String = (0..4)
        .map(|i| format!("test m::t{i} ... FAILED\n"))
        .collect();
    log.push_str("test result: FAILED. 0 passed; 4 failed\n");
    let (o, calls) = rerun(&dir, "failure", &log, &[("RERUN_MAX", "3")]);
    assert!(!o.status.success(), "{}", text(&o));
    assert!(text(&o).contains("more than 3"), "{}", text(&o));
    assert_eq!(calls, "", "too many failures are not rerun");
}

#[test]
#[cfg_attr(miri, ignore)] // spawns a process, which Miri supports on no target (#714)
fn the_summary_file_gets_the_two_lists() {
    let dir = scratch("summary");
    let summary = dir.join("summary.md");
    fs::write(&summary, "").unwrap();
    let (_, _) = rerun(
        &dir,
        "failure",
        TWO_RED,
        &[
            ("FAKE_FLAKY", "a::shaky"),
            ("FAKE_REAL", "b::broken"),
            ("GITHUB_STEP_SUMMARY", summary.to_str().unwrap()),
        ],
    );
    let s = fs::read_to_string(&summary).unwrap();
    assert!(
        s.contains("a::shaky") && s.contains("b::broken") && s.contains("load-suspect"),
        "{s}"
    );
}

#[test]
#[cfg_attr(miri, ignore)] // spawns a process, which Miri supports on no target (#714)
fn the_tee_shell_keeps_the_exit_code_and_writes_the_log() {
    let dir = scratch("tee");
    let body = dir.join("body.sh");
    fs::write(&body, "echo 'test q::r ... FAILED'\nexit 3\n").unwrap();
    let log = dir.join("tee.log");
    let _ = fs::write(&log, "");
    let o = Command::new("bash")
        .arg(SCRIPT)
        .arg("tee")
        .arg(&body)
        .env("RERUN_LOG", &log)
        .output()
        .unwrap();
    assert_eq!(o.status.code(), Some(3), "{}", text(&o));
    assert!(
        fs::read_to_string(&log)
            .unwrap()
            .contains("test q::r ... FAILED")
    );
}

/// The text of one job in the workflow: from its `  <id>:` line to the next job.
fn job(id: &str) -> String {
    let header = format!("  {id}:");
    let mut lines = WORKFLOW.lines().skip_while(|l| *l != header);
    assert!(lines.next().is_some(), "no job {id}");
    let is_job_header = |l: &&str| {
        l.starts_with("  ")
            && !l.starts_with("   ")
            && l.trim_end().ends_with(':')
            && !l.trim_start().starts_with('#')
    };
    lines
        .take_while(|l| !is_job_header(l))
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn loom_and_miri_rerun_only_on_a_release_base() {
    for id in ["loom", "miri"] {
        let j = job(id);
        assert!(
            j.contains("scripts/rerun-failed-tests.sh run"),
            "{id} has no rerun step"
        );
        let rerun_if = j
            .lines()
            .find(|l| {
                l.trim_start().starts_with("if:")
                    && l.contains("rerun") == false
                    && l.contains("outcome")
            })
            .unwrap_or_else(|| panic!("{id}: the rerun step has no if: on a step outcome"));
        assert!(
            rerun_if.contains("github.base_ref == 'release'"),
            "{id}: {rerun_if}"
        );
        let relaxed: Vec<&str> = j
            .lines()
            .filter(|l| l.contains("continue-on-error"))
            .collect();
        assert!(
            !relaxed.is_empty(),
            "{id}: the parallel step must hand its verdict to the rerun"
        );
        for l in relaxed {
            assert!(
                l.contains("github.base_ref == 'release'"),
                "{id}: continue-on-error must be release only: {l}"
            );
        }
    }
}

#[test]
fn the_ordinary_jobs_are_untouched() {
    assert!(
        !job("pdfium-source").contains("rerun"),
        "the source audit has no tests to rerun"
    );
}
