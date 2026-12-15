const INVENTORY: &str = include_str!("miri_fs_test_inventory.txt");
const NIFTI: &str = include_str!("../src/nifti.rs");
const EXR: &str = include_str!("../src/exr.rs");
const FITS: &str = include_str!("../src/fits.rs");
const RADIANCE: &str = include_str!("../src/radiance.rs");
const JXL: &str = include_str!("../src/jxl.rs");
const EXR_SURFACE: &str = include_str!("exr_ported_surface.rs");
const REASONS: &str = include_str!("miri_decoder_ignore_reasons_1861.txt");

const DECODER_MODULES: [&str; 13] = [
    "src/exr.rs",
    "src/nifti.rs",
    "src/fits.rs",
    "src/radiance.rs",
    "src/gif.rs",
    "src/mat.rs",
    "src/jxl.rs",
    "src/jp2k.rs",
    "src/avif.rs",
    "src/webp.rs",
    "src/encode_tiff.rs",
    "src/source.rs",
    "src/imageio.rs",
];

const DECODER_SURFACES: [&str; 5] = [
    "tests/exr_ported_surface.rs",
    "tests/jxl_ported_surface.rs",
    "tests/uhdr_ported_surface.rs",
    "tests/webp_ported_surface.rs",
    "tests/webp_tile_format.rs",
];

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

#[test]
fn the_fuzz_corpora_are_embedded_and_only_their_directory_guard_skips_miri() {
    for (module, text, guard) in [
        (
            "src/fits.rs",
            FITS,
            "the_embedded_corpus_lists_every_seed_file",
        ),
        (
            "src/radiance.rs",
            RADIANCE,
            "the_embedded_corpus_lists_every_seed_file",
        ),
        (
            "src/jxl.rs",
            JXL,
            "the_embedded_corpus_lists_every_seed_file",
        ),
    ] {
        let ignored = ignored_in(module);
        assert!(
            ignored.iter().any(|id| id.ends_with(guard)),
            "{module} has no directory guard in the inventory: {ignored:?}"
        );
        assert!(
            !ignored
                .iter()
                .any(|id| id.ends_with("the_fuzz_corpus_decodes_or_fails_exactly_as_named")),
            "{module} still skips Miri for the corpus test"
        );
        assert!(
            text.contains("include_bytes!(\"../fuzz/corpus/"),
            "{module} embeds no seed"
        );
    }
}

#[test]
fn the_exr_surface_reads_its_fixtures_from_the_binary() {
    assert!(!EXR_SURFACE.contains("std::fs::read(path)"));
    assert!(EXR_SURFACE.contains("include_bytes!"));
    assert_eq!(
        ignored_in("tests/exr_ported_surface.rs"),
        vec![
            "tests/exr_ported_surface.rs::the_sniff_route_reaches_the_exr_codec_from_both_entry_points"
        ]
    );
}

#[test]
fn every_decoder_test_that_still_skips_miri_has_a_recorded_reason() {
    let recorded: Vec<&str> = REASONS
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| {
            let (id, reason) = line.split_once('\t').expect("id, a tab, then the reason");
            assert!(!reason.trim().is_empty(), "{id} has an empty reason");
            id
        })
        .collect();
    let mut ignored: Vec<&str> = INVENTORY
        .lines()
        .filter_map(|line| line.split_whitespace().nth(2))
        .filter(|id| {
            DECODER_MODULES
                .iter()
                .chain(DECODER_SURFACES.iter())
                .any(|module| id.starts_with(&format!("{module}::")))
        })
        .collect();
    ignored.sort_unstable();
    let mut sorted = recorded.clone();
    sorted.sort_unstable();
    assert_eq!(sorted, ignored);
}
