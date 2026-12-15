use std::path::{Path, PathBuf};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn bench_targets() -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(root().join("tests"))
        .expect("tests dir")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "rs"))
        .filter(|p| {
            let stem = p.file_stem().unwrap().to_string_lossy();
            stem.contains("bench")
                && std::fs::read_to_string(p).is_ok_and(|t| t.contains("#[ignore"))
        })
        .map(|p| p.file_stem().unwrap().to_string_lossy().into_owned())
        .collect();
    names.push("conv_fixed_row".to_string());
    names
}

fn runs_a_bench(line: &str, names: &[String]) -> bool {
    let line = line.trim();
    if line.starts_with('#') {
        return false;
    }
    line.contains("cargo bench")
        || line.contains("--ignored")
        || line.contains("--include-ignored")
        || names.iter().any(|n| line.contains(n.as_str()))
}

fn gate_files() -> Vec<PathBuf> {
    let mut files = vec![
        root().join("tools/local-ci.py"),
        root().join("tools/vector-release-gate.sh"),
    ];
    for dir in [".github/workflows", ".githooks", "tools/hooks"] {
        for entry in std::fs::read_dir(root().join(dir))
            .into_iter()
            .flatten()
            .flatten()
        {
            files.push(entry.path());
        }
    }
    files
}

fn offending_lines(path: &Path, names: &[String]) -> Vec<String> {
    std::fs::read_to_string(path)
        .unwrap_or_default()
        .lines()
        .filter(|l| runs_a_bench(l, names))
        .map(|l| format!("{}: {}", path.display(), l.trim()))
        .collect()
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1912_no_hook_or_gate_script_runs_a_bench() {
    let names = bench_targets();
    let found: Vec<String> = gate_files()
        .iter()
        .flat_map(|p| offending_lines(p, &names))
        .collect();
    assert!(found.is_empty(), "{found:#?}");
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1912_the_check_reads_the_gate_files_it_names() {
    assert!(root().join("tools/local-ci.py").is_file());
    assert!(root().join("tools/vector-release-gate.sh").is_file());
    assert!(root().join(".github/workflows/merge-gate.yml").is_file());
    assert!(root().join("examples/conv_fixed_row.rs").is_file());
    let names = bench_targets();
    assert!(
        names.iter().any(|n| n == "pvec_generation_bench"),
        "{names:?}"
    );
    assert!(names.iter().any(|n| n == "pmtiles_benchmarks"), "{names:?}");
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1912_the_detector_flags_every_way_a_gate_could_run_a_bench() {
    let names = bench_targets();
    for line in [
        "cargo test --release --test pvec_generation_bench -- --ignored --nocapture",
        "cargo test --release --test pmtiles_benchmarks -- --ignored",
        "cargo run --release --example conv_fixed_row",
        "cargo bench --features pvec-convert",
        "cargo test --workspace -- --include-ignored",
        "      run: cargo test -- --ignored generation_bench",
    ] {
        assert!(runs_a_bench(line, &names), "{line}");
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1912_the_detector_leaves_ordinary_gate_lines_alone() {
    let names = bench_targets();
    for line in [
        "cargo test --release --test pvec_end_to_end",
        "cargo clippy --all-targets -- -D warnings",
        "# cargo test --test pvec_generation_bench -- --ignored",
        "    # cargo run --example conv_fixed_row",
        "",
    ] {
        assert!(!runs_a_bench(line, &names), "{line}");
    }
}
