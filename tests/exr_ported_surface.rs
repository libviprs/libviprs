use libviprs::source::{DecodeLimits, SourceError};
use libviprs::{ExrError, Interpretation, PixelFormat, decode_bytes, decode_exr, decode_file};

fn sample() -> Vec<u8> {
    include_bytes!("../oracle-captures/foreign-exr/fixtures/rgba_half_zip.exr").to_vec()
}

#[test]
fn decode_exr_is_public_and_returns_float_bands() {
    let raster = decode_exr(&sample(), DecodeLimits::default()).unwrap();
    assert_eq!(raster.width(), 8);
    assert_eq!(raster.height(), 4);
    assert_eq!(raster.format(), PixelFormat::RgbaF32);
    assert_eq!(
        raster.format(),
        PixelFormat::with_channels(4, 4).unwrap(),
        "the RGBA carrier must be the canonical spelling of four float bands"
    );
    assert!(raster.format().is_float());
    assert!(
        raster.format().has_alpha(),
        "an RGBA EXR carries alpha, and resize consults has_alpha to decide \
         whether to premultiply"
    );
    assert_eq!(raster.interpretation(), Interpretation::ScRgb);
}

#[test]
#[cfg_attr(miri, ignore)]
fn the_sniff_route_reaches_the_exr_codec_from_both_entry_points() {
    let bytes = sample();
    let direct = decode_exr(&bytes, DecodeLimits::default()).unwrap();

    let sniffed = decode_bytes(&bytes).unwrap();
    assert_eq!(sniffed.format(), direct.format());
    assert_eq!(sniffed.data(), direct.data());

    let dir = tempfile::tempdir().unwrap();
    let misnamed = dir.path().join("actually_an_exr.png");
    std::fs::write(&misnamed, &bytes).unwrap();
    let from_file = decode_file(&misnamed).unwrap();
    assert_eq!(from_file.format(), direct.format());
    assert_eq!(
        from_file.data(),
        direct.data(),
        "the extension must never pick the loader"
    );
}

#[test]
fn channel_names_and_compression_are_readable_downstream() {
    let raster = decode_exr(&sample(), DecodeLimits::default()).unwrap();
    assert_eq!(
        raster.get_field("exr-channels").unwrap().as_str(),
        "R,G,B,A"
    );
    assert_eq!(raster.get_field("exr-compression").unwrap().as_str(), "zip");
}

#[test]
fn the_typed_error_is_matchable_downstream() {
    let bytes =
        include_bytes!("../oracle-captures/foreign-exr/fixtures/rgba_uint_zip.exr").as_slice();
    let err = decode_exr(bytes, DecodeLimits::default()).unwrap_err();
    assert!(
        matches!(
            &err,
            SourceError::Exr(ExrError::UnsupportedSampleType { channel }) if channel == "R"
        ),
        "got {err:?}"
    );

    let err = decode_exr(b"not an exr at all", DecodeLimits::default()).unwrap_err();
    assert!(matches!(&err, SourceError::Exr(ExrError::BadMagic { .. })));
}

#[test]
fn decode_limits_apply_to_exr_downstream() {
    let limits = DecodeLimits::default().with_max_pixels(16);
    let err = decode_exr(&sample(), limits).unwrap_err();
    assert!(
        matches!(
            err,
            SourceError::DimensionLimitExceeded {
                width: 8,
                height: 4,
                max_pixels: 16
            }
        ),
        "got {err:?}"
    );
}
