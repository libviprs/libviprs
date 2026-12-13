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
fn exr_keeps_only_the_fuzz_corpus_test_off_miri() {
    assert_eq!(
        ignored_in("src/exr.rs"),
        vec!["src/exr.rs::the_fuzz_corpus_decodes_or_fails_exactly_as_named"]
    );
    assert_eq!(EXR.matches("cfg_attr(miri, ignore)").count(), 1);
}

#[test]
fn the_decoder_fixture_helpers_read_nothing_from_disk() {
    for (name, text) in [("src/nifti.rs", NIFTI), ("src/exr.rs", EXR)] {
        assert!(
            !text.contains("must be readable"),
            "{name} reads fixtures from disk"
        );
        assert!(text.contains("include_bytes!"), "{name} embeds no fixture");
    }
}
