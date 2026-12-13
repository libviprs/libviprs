const INVENTORY: &str = include_str!("miri_fs_test_inventory.txt");
const NIFTI: &str = include_str!("../src/nifti.rs");
const EXR: &str = include_str!("../src/exr.rs");

fn ignored_in(module: &str) -> Vec<&'static str> {
    let prefix = format!("{module}::");
    INVENTORY
        .lines()
        .filter_map(|line| line.split_whitespace().nth(2))
        .filter(|id| id.starts_with(&prefix))
        .collect()
}

#[test]
fn nifti_tests_run_under_miri_with_embedded_fixtures() {
    assert_eq!(ignored_in("src/nifti.rs"), Vec::<&str>::new());
    assert_eq!(NIFTI.matches("cfg_attr(miri, ignore)").count(), 0);
}

#[test]
fn exr_tests_run_under_miri_with_embedded_fixtures() {
    assert_eq!(ignored_in("src/exr.rs"), Vec::<&str>::new());
    assert_eq!(EXR.matches("cfg_attr(miri, ignore)").count(), 0);
}

#[test]
fn the_decoder_fixture_helpers_read_nothing_from_disk() {
    for (name, text) in [("src/nifti.rs", NIFTI), ("src/exr.rs", EXR)] {
        assert!(!text.contains("std::fs::read"), "{name} reads fixtures from disk");
        assert!(text.contains("include_bytes!"), "{name} embeds no fixture");
    }
}
