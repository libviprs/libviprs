use std::fs;
use std::path::Path;

fn ignored_in(module: &str) -> Vec<String> {
    let inventory = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/miri_fs_test_inventory.txt");
    let prefix = format!("{module}::");
    fs::read_to_string(inventory)
        .unwrap()
        .lines()
        .filter_map(|line| line.split_whitespace().nth(2))
        .filter(|id| id.starts_with(&prefix))
        .map(str::to_owned)
        .collect()
}

fn count_miri_ignores(source: &str) -> usize {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(source);
    fs::read_to_string(path)
        .unwrap()
        .matches("cfg_attr(miri, ignore)")
        .count()
}

#[test]
fn nifti_tests_run_under_miri_with_embedded_fixtures() {
    assert_eq!(ignored_in("src/nifti.rs"), Vec::<String>::new());
    assert_eq!(count_miri_ignores("src/nifti.rs"), 0);
}

#[test]
fn exr_tests_run_under_miri_with_embedded_fixtures() {
    assert_eq!(ignored_in("src/exr.rs"), Vec::<String>::new());
    assert_eq!(count_miri_ignores("src/exr.rs"), 0);
}

#[test]
fn the_decoder_fixture_helpers_read_nothing_from_disk() {
    for source in ["src/nifti.rs", "src/exr.rs"] {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(source);
        let text = fs::read_to_string(path).unwrap();
        assert!(!text.contains("std::fs::read"), "{source} still reads fixtures from disk");
        assert!(text.contains("include_bytes!"), "{source} embeds no fixture");
    }
}
