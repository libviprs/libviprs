use std::path::Path;
use std::process::Command;

fn cargo() -> String {
    std::env::var("CARGO").unwrap_or_else(|_| "cargo".into())
}

fn packaged_files() -> Vec<String> {
    let out = Command::new(cargo())
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .args(["package", "-p", "libviprs", "--list", "--allow-dirty"])
        .output()
        .expect("spawn cargo package --list");
    assert!(
        out.status.success(),
        "cargo package --list failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(str::to_owned)
        .collect()
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1963_the_package_carries_only_allowlisted_paths() {
    let allowed_files = [
        "Cargo.toml",
        "Cargo.toml.orig",
        "Cargo.lock",
        ".cargo_vcs_info.json",
        "LICENSE",
        "README.md",
        "CHANGELOG.md",
    ];
    let allowed_dirs = ["src/", "fonts/"];
    let files = packaged_files();
    let strays: Vec<&String> = files
        .iter()
        .filter(|f| {
            !allowed_files.contains(&f.as_str()) && !allowed_dirs.iter().any(|d| f.starts_with(d))
        })
        .collect();
    assert!(
        strays.is_empty(),
        "{} packaged files are outside the allowlist, first few: {:?}",
        strays.len(),
        &strays[..strays.len().min(20)]
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1963_the_package_carries_no_tests_fixtures_or_captures() {
    let files = packaged_files();
    for dir in [
        "tests/",
        "fuzz/",
        "oracle-captures/",
        "conformance/",
        "docs/",
        "tools/",
        "scripts/",
        "crates/",
        "images/",
        "examples/",
        "benches/",
        "web/",
        "release/",
    ] {
        let hits = files.iter().filter(|f| f.starts_with(dir)).count();
        assert_eq!(
            hits, 0,
            "the package still carries {hits} files under {dir}"
        );
    }
    let test_data: Vec<&String> = files
        .iter()
        .filter(|f| {
            f.split('/').any(|part| {
                part.contains("fixtures") || part.contains("captures") || part == "corpus"
            })
        })
        .collect();
    assert!(
        test_data.is_empty(),
        "the package still carries fixtures or captures: {:?}",
        &test_data[..test_data.len().min(20)]
    );
    assert!(
        !files.iter().any(|f| f == "run-tests.sh"),
        "the package still carries run-tests.sh"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1963_the_package_keeps_what_the_library_embeds() {
    let files = packaged_files();
    for kept in [
        "Cargo.toml",
        "LICENSE",
        "README.md",
        "CHANGELOG.md",
        "src/lib.rs",
        "src/vector/black_on_white.style.json",
        "src/cad/default-pdf.pc3",
        "fonts/Vera.ttf",
        "fonts/VERA-COPYRIGHT.TXT",
        "fonts/LibviprsLatin-Regular.ttf",
        "fonts/LIBERATION-OFL.txt",
    ] {
        assert!(files.iter().any(|f| f == kept), "the package lost {kept}");
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1963_the_package_stays_under_its_ceiling() {
    let ceiling: u64 = 4 * 1024 * 1024;
    let target = tempfile::tempdir().unwrap();
    let out = Command::new(cargo())
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .args([
            "package",
            "-p",
            "libviprs",
            "--no-verify",
            "--allow-dirty",
            "--target-dir",
        ])
        .arg(target.path())
        .output()
        .expect("spawn cargo package");
    assert!(
        out.status.success(),
        "cargo package failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let krate = Path::new(target.path())
        .join("package")
        .join(format!("libviprs-{}.crate", env!("CARGO_PKG_VERSION")));
    let size = std::fs::metadata(&krate).expect("the .crate").len();
    assert!(
        size < ceiling,
        "the package is {size} bytes, over its ceiling of {ceiling}"
    );
}
