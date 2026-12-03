//! Issue #1774: the xrefs and underlays directories are stored plot defaults, kept by their canonical
//! absolute path like the images directory (#1738). Needs `--features pvec-convert`.

#![cfg(feature = "pvec-convert")]

use std::fs;
use std::path::PathBuf;

use libviprs::cad::plot_defaults::{self, PlotDefaultFile, PlotDefaultsError};

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("libviprs-1774-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

const KINDS: [(PlotDefaultFile, &str); 2] = [
    (PlotDefaultFile::Xrefs, "xrefs.dir"),
    (PlotDefaultFile::Underlays, "underlays.dir"),
];

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1774_the_directory_is_a_stored_default_in_its_own_file() {
    for (kind, name) in KINDS {
        let config = scratch(&format!("config-{name}"));
        let dir = scratch(&format!("dir-{name}"));
        plot_defaults::store(&config, kind, dir.to_string_lossy().as_bytes()).unwrap();
        assert!(config.join("plot").join(name).is_file(), "{name}");
        let loaded = plot_defaults::load(&config, kind).unwrap().unwrap();
        assert_eq!(
            loaded,
            dir.canonicalize().unwrap().to_string_lossy().as_bytes()
        );
        assert!(plot_defaults::clear(&config, kind).unwrap());
        assert!(plot_defaults::load(&config, kind).unwrap().is_none());
        assert!(!plot_defaults::clear(&config, kind).unwrap());
    }
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1774_the_kinds_do_not_share_a_file() {
    let config = scratch("config-apart");
    let (xrefs, underlays, images) = (scratch("x"), scratch("u"), scratch("i"));
    for (kind, dir) in [
        (PlotDefaultFile::Xrefs, &xrefs),
        (PlotDefaultFile::Underlays, &underlays),
        (PlotDefaultFile::Images, &images),
    ] {
        plot_defaults::store(&config, kind, dir.to_string_lossy().as_bytes()).unwrap();
    }
    for (kind, dir) in [
        (PlotDefaultFile::Xrefs, &xrefs),
        (PlotDefaultFile::Underlays, &underlays),
        (PlotDefaultFile::Images, &images),
    ] {
        let loaded = plot_defaults::load(&config, kind).unwrap().unwrap();
        assert_eq!(
            loaded,
            dir.canonicalize().unwrap().to_string_lossy().as_bytes()
        );
    }
    assert!(plot_defaults::clear(&config, PlotDefaultFile::Xrefs).unwrap());
    assert!(
        plot_defaults::load(&config, PlotDefaultFile::Underlays)
            .unwrap()
            .is_some()
    );
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1774_a_relative_or_nul_path_is_not_stored() {
    for (kind, _) in KINDS {
        let config = scratch("config-bad");
        for bad in [&b"relative/dir"[..], b"/with\0nul", b"", &vec![b'/'; 5000]] {
            let err = plot_defaults::store(&config, kind, bad).unwrap_err();
            assert!(
                matches!(
                    err,
                    PlotDefaultsError::Unreadable(_) | PlotDefaultsError::Io(_)
                ),
                "{err:?}"
            );
            assert!(plot_defaults::load(&config, kind).unwrap().is_none());
        }
    }
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1774_the_stored_path_is_canonical() {
    for (kind, _) in KINDS {
        let config = scratch("config-canon");
        let dir = scratch("canon");
        fs::create_dir_all(dir.join("sub")).unwrap();
        let spelled = format!("{}/sub/../", dir.display());
        plot_defaults::store(&config, kind, spelled.as_bytes()).unwrap();
        let loaded = plot_defaults::load(&config, kind).unwrap().unwrap();
        assert_eq!(
            loaded,
            dir.canonicalize().unwrap().to_string_lossy().as_bytes()
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1774_a_missing_or_file_path_is_not_stored() {
    for (kind, _) in KINDS {
        let config = scratch("config-missing");
        let dir = scratch("missing");
        let file = dir.join("a-file");
        fs::write(&file, b"x").unwrap();
        for bad in [dir.join("nope"), file] {
            let err =
                plot_defaults::store(&config, kind, bad.to_string_lossy().as_bytes()).unwrap_err();
            assert!(matches!(err, PlotDefaultsError::Unreadable(_)), "{err:?}");
            assert!(plot_defaults::load(&config, kind).unwrap().is_none());
        }
    }
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1774_a_stored_dir_that_is_gone_is_unreadable() {
    for (kind, _) in KINDS {
        let config = scratch("config-gone");
        let dir = scratch("gone");
        plot_defaults::store(&config, kind, dir.to_string_lossy().as_bytes()).unwrap();
        fs::remove_dir_all(&dir).unwrap();
        let err = plot_defaults::load(&config, kind).unwrap_err();
        assert_eq!(err.code(), "plot-default-unreadable");
    }
}
