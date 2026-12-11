//! Issue #1828 (part of #1819): crates.io refuses an upload over 10 MiB, and the libviprs package was
//! 10.5 MiB compressed, nearly all of it test data the published crate never reads. The `exclude`
//! list in `[package]` keeps that out. This packages the crate the way `cargo publish` would, without
//! the verification build, and holds the `.crate` under the limit and the excluded paths out of it.

use std::path::Path;
use std::process::Command;

const CRATES_IO_LIMIT: u64 = 10 * 1024 * 1024;

#[test]
#[cfg_attr(miri, ignore)] // spawns cargo, which Miri supports on no target (#714)
fn issue_1828_the_package_fits_the_crates_io_limit_and_leaves_the_test_data_out() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".into());
    let target = tempfile::tempdir().unwrap();
    let out = Command::new(&cargo)
        .current_dir(root)
        .args(["package", "-p", "libviprs", "--no-verify", "--allow-dirty", "--target-dir"])
        .arg(target.path())
        .output()
        .expect("spawn cargo package");
    assert!(
        out.status.success(),
        "cargo package failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let krate = target
        .path()
        .join("package")
        .join(format!("libviprs-{}.crate", env!("CARGO_PKG_VERSION")));
    let size = std::fs::metadata(&krate).expect("the .crate").len();
    assert!(
        size < CRATES_IO_LIMIT,
        "the package is {size} bytes, over the crates.io limit of {CRATES_IO_LIMIT}"
    );

    let list = Command::new(&cargo)
        .current_dir(root)
        .args(["package", "-p", "libviprs", "--list", "--allow-dirty"])
        .output()
        .expect("spawn cargo package --list");
    assert!(list.status.success());
    let files = String::from_utf8_lossy(&list.stdout);
    for left_out in [
        "tests/fixtures/",
        "conformance/",
        "oracle-captures/convolution/",
        "web/",
        "docs/spikes/",
        "CHANGELOG.md-e",
    ] {
        assert!(
            !files.lines().any(|f| f.starts_with(left_out)),
            "the package still carries {left_out}"
        );
    }
    // What the library itself reads at build time stays in.
    for kept in ["fonts/Vera.ttf", "fonts/LibviprsLatin-Regular.ttf", "src/lib.rs"] {
        assert!(files.lines().any(|f| f == kept), "the package lost {kept}");
    }
}
