use std::io::Write;

use libviprs::cad::{CadDecoder, CadError, CadSource};
use libviprs_dwg_acadsharp::AcadSharpDecoder;
use libviprs_dwg_acadsharp::ProviderLimits;

fn oversized_drawing(dir: &std::path::Path) -> std::path::PathBuf {
    let cap = ProviderLimits::hardened().max_input_bytes.unwrap();
    let path = dir.join("huge.dwg");
    let mut f = std::fs::File::create(&path).unwrap();
    f.write_all(b"AC1032").unwrap();
    f.set_len(cap + 1).unwrap();
    path
}

fn decoder(hardened: bool) -> Option<Box<dyn CadDecoder>> {
    let built = AcadSharpDecoder::new().map(|d| {
        if hardened {
            d.with_limits(ProviderLimits::hardened())
        } else {
            d
        }
    });
    match built {
        Ok(d) => Some(Box::new(d)),
        Err(e) => {
            assert!(
                std::env::var("LIBVIPRS_REQUIRE_ACADSHARP_NATIVE").as_deref() != Ok("1"),
                "native lane required: {e}"
            );
            eprintln!("skipped: {e}");
            None
        }
    }
}

fn why(result: Result<impl Sized, CadError>) -> String {
    match result {
        Ok(_) => "opened".to_owned(),
        Err(e) => format!("{e:?}"),
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn the_hardened_decoder_refuses_a_file_past_the_input_cap() {
    let Some(d) = decoder(true) else { return };
    let dir = tempfile::tempdir().unwrap();
    let path = oversized_drawing(dir.path());
    let err = why(d.open(CadSource::Path(&path)).map(|_| ()));
    assert_ne!(err, "opened", "a file past the hardened cap was opened");
    assert!(
        err.contains("LimitExceeded"),
        "the refusal should be the provider's limit error: {err}"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn the_plain_decoder_does_not_apply_the_input_cap() {
    let Some(d) = decoder(false) else { return };
    let dir = tempfile::tempdir().unwrap();
    let path = oversized_drawing(dir.path());
    let err = why(d.open(CadSource::Path(&path)).map(|_| ()));
    assert!(
        !err.contains("LimitExceeded"),
        "the plain decoder applied a limit it was not given: {err}"
    );
}

#[test]
fn the_hardened_limits_are_the_documented_ones() {
    let l = ProviderLimits::hardened();
    assert_eq!(l.max_input_bytes, Some(256 << 20));
    assert_eq!(l.max_entities, Some(10_000_000));
    assert_eq!(l.max_string_bytes, Some(1 << 20));
    assert_eq!(l.max_polyline_points, Some(1_000_000));
    assert_eq!(l.max_block_depth, Some(64));
    assert_eq!(l.max_output_bytes, Some(2 << 30));
    assert_eq!(
        ProviderLimits::default(),
        ProviderLimits {
            max_input_bytes: None,
            max_entities: None,
            max_string_bytes: None,
            max_polyline_points: None,
            max_block_depth: None,
            max_output_bytes: None,
        }
    );
}
