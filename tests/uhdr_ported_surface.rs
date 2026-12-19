use libviprs::imageio::MetadataValue;
use libviprs::pixel::PixelFormat;
use libviprs::raster::Raster;
use libviprs::source::{DecodeLimits, SourceError, decode_bytes, decode_bytes_with_limits};
use libviprs::uhdr::{self, GainMapMetadata, SaveOptions};

const ORACLE: &str = include_str!("../oracle-captures/foreign-uhdr/oracle.json");

fn oracle() -> serde_json::Value {
    serde_json::from_str(ORACLE).expect("the foreign-uhdr capture must be strict JSON")
}

fn fixture(name: &str) -> Vec<u8> {
    let bytes: &[u8] = match name {
        "base-only.jpg" => include_bytes!("../oracle-captures/foreign-uhdr/fixtures/base-only.jpg"),
        "gainmap-mono16.jpg" => {
            include_bytes!("../oracle-captures/foreign-uhdr/fixtures/gainmap-mono16.jpg")
        }
        "gainmap-mono8.jpg" => {
            include_bytes!("../oracle-captures/foreign-uhdr/fixtures/gainmap-mono8.jpg")
        }
        "gainmap-ramp256.jpg" => {
            include_bytes!("../oracle-captures/foreign-uhdr/fixtures/gainmap-ramp256.jpg")
        }
        "gainmap-rgb16.jpg" => {
            include_bytes!("../oracle-captures/foreign-uhdr/fixtures/gainmap-rgb16.jpg")
        }
        "gainmap-truncated.jpg" => {
            include_bytes!("../oracle-captures/foreign-uhdr/fixtures/gainmap-truncated.jpg")
        }
        "mpf-graft.jpg" => include_bytes!("../oracle-captures/foreign-uhdr/fixtures/mpf-graft.jpg"),
        "no-iso-base.jpg" => {
            include_bytes!("../oracle-captures/foreign-uhdr/fixtures/no-iso-base.jpg")
        }
        "no-iso-gainmap.jpg" => {
            include_bytes!("../oracle-captures/foreign-uhdr/fixtures/no-iso-gainmap.jpg")
        }
        "no-mpf.jpg" => include_bytes!("../oracle-captures/foreign-uhdr/fixtures/no-mpf.jpg"),
        "plain.jpg" => include_bytes!("../oracle-captures/foreign-uhdr/fixtures/plain.jpg"),
        "truncated-base.jpg" => {
            include_bytes!("../oracle-captures/foreign-uhdr/fixtures/truncated-base.jpg")
        }
        "truncated-gainmap.jpg" => {
            include_bytes!("../oracle-captures/foreign-uhdr/fixtures/truncated-gainmap.jpg")
        }
        "uhdr.jpg" => include_bytes!("../oracle-captures/foreign-uhdr/fixtures/uhdr.jpg"),
        other => panic!("fixture {other} is not embedded"),
    };
    bytes.to_vec()
}

fn float3(width: u32, height: u32, values: Vec<f32>) -> Raster {
    let bytes: Vec<u8> = values.into_iter().flat_map(f32::to_ne_bytes).collect();
    Raster::new(
        width,
        height,
        PixelFormat::FloatF32(std::num::NonZeroU16::new(3).unwrap()),
        bytes,
    )
    .expect("a three-band float raster")
}

fn floats(raster: &Raster) -> Vec<f32> {
    raster
        .data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_ne_bytes(*b))
        .collect()
}

fn metadata_case(record: &serde_json::Value, case: &str) -> GainMapMetadata {
    let block = &record["metadata"];
    let mut meta = GainMapMetadata::default();
    let mut apply = |v: &serde_json::Value| {
        let triple = |name: &str, slot: &mut [f64; 3]| {
            if let Some(a) = v.get(name).and_then(|x| x.as_array()) {
                for (i, s) in slot.iter_mut().enumerate() {
                    *s = a[i].as_f64().expect("a number");
                }
            }
        };
        triple("max-content-boost", &mut meta.max_content_boost);
        triple("min-content-boost", &mut meta.min_content_boost);
        triple("gamma", &mut meta.gamma);
        triple("offset-sdr", &mut meta.offset_sdr);
        triple("offset-hdr", &mut meta.offset_hdr);
    };
    if block.get("canonical").is_some() {
        apply(&block["canonical"]);
        if case != "canonical" {
            apply(&block[case]);
        }
    } else {
        assert_eq!(
            case, "canonical",
            "a flat metadata block has no named cases"
        );
        apply(block);
    }
    assert_ne!(
        meta.max_content_boost, [1.0; 3],
        "the metadata block was read as the identity, so the transform under test \
         would be measuring nothing"
    );
    meta
}

fn mono_fixture_rasters(record: &serde_json::Value) -> (Raster, Raster) {
    let base_bytes: Vec<u8> = record["base_sRGB_bytes"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|h| {
            let s = h.as_str().unwrap().to_string();
            (0..3)
                .map(move |i| u8::from_str_radix(&s[i * 2..i * 2 + 2], 16).unwrap())
                .collect::<Vec<_>>()
        })
        .collect();
    let gain_bytes: Vec<u8> = record["gainmap_decoded_values"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| u8::try_from(v.as_u64().unwrap()).unwrap())
        .collect();
    (
        Raster::new(16, 1, PixelFormat::Rgb8, base_bytes).unwrap(),
        Raster::new(16, 1, PixelFormat::Gray8, gain_bytes).unwrap(),
    )
}

fn end_of_first_jpeg(bytes: &[u8]) -> usize {
    bytes
        .windows(2)
        .position(|w| w == [0xFF, 0xD9])
        .expect("a complete JPEG has an EOI")
        + 2
}

fn same_sample(got: f32, expected: f32) -> bool {
    if got == expected {
        return true;
    }
    if !cfg!(miri) || got.is_sign_negative() != expected.is_sign_negative() {
        return false;
    }
    (i64::from(got.to_bits()) - i64::from(expected.to_bits())).abs() <= 4
}

#[test]
fn is_uhdr_agrees_with_the_loader_vips_chose_on_every_fixture() {
    let o = oracle();
    let files = o["records"]["detection_two_stage_gate"]["files"]
        .as_object()
        .expect("the gate record lists its files");
    let mut checked = 0;
    let mut wrong = Vec::new();
    for (name, record) in files {
        let want = match record["chosen_loader"].as_str() {
            Some(loader) => loader == "uhdrload",
            None => false,
        };
        let got = uhdr::is_uhdr(&fixture(name));
        checked += 1;
        if got != want {
            wrong.push(format!(
                "{name}: is_uhdr={got}, vips chose {}",
                record["chosen_loader"]
            ));
        }
    }
    assert_eq!(checked, 9, "the capture pins nine fixtures");
    assert!(
        wrong.is_empty(),
        "the gate disagrees with vips on {} of {checked}:\n  {}",
        wrong.len(),
        wrong.join("\n  ")
    );
}

#[test]
fn mpf_graft_is_the_positive_control_for_the_negative_direction() {
    let bytes = fixture("mpf-graft.jpg");

    let mpf_present = bytes.windows(uhdr::MPF_ID.len()).any(|w| w == uhdr::MPF_ID);
    assert!(
        mpf_present,
        "mpf-graft.jpg is supposed to carry the MPF marker; without it this \
         control proves nothing"
    );
    assert!(
        !uhdr::is_uhdr(&bytes),
        "an ordinary JPEG with MPF grafted on is not Ultra HDR"
    );

    assert!(
        uhdr::is_uhdr(&fixture("uhdr.jpg")),
        "the gate must accept a real container, or every negative above is vacuous"
    );

    let no_mpf = fixture("no-mpf.jpg");
    assert!(
        no_mpf
            .windows(uhdr::ISO_GAIN_MAP_ID.len())
            .any(|w| w == uhdr::ISO_GAIN_MAP_ID),
        "no-mpf.jpg is supposed to keep its ISO 21496-1 segment"
    );
    assert!(
        !uhdr::is_uhdr(&no_mpf),
        "a gain-map file with no MPF is routed to jpegload by vips, so the gate \
         must decline it too"
    );
}

#[test]
fn an_ordinary_jpeg_stays_jpeg_and_a_uhdr_file_does_not() {
    let plain = decode_bytes(&fixture("plain.jpg")).expect("plain.jpg decodes");
    assert!(
        !plain.get_fields().iter().any(|f| f.starts_with("gainmap")),
        "an ordinary JPEG must not come back carrying a gain map; the Uhdr row \
         is stealing files that are not Ultra HDR"
    );

    let uhdr_file = decode_bytes(&fixture("uhdr.jpg")).expect("uhdr.jpg decodes");
    assert!(
        uhdr_file.get_field("gainmap-data").is_some(),
        "an Ultra HDR file read as a plain JPEG silently drops its gain map, \
         which is the whole failure this issue is about"
    );

    assert_eq!(
        (plain.width(), plain.height(), plain.format()),
        (uhdr_file.width(), uhdr_file.height(), uhdr_file.format()),
        "the two fixtures are the same picture; only the container differs"
    );
}

#[test]
fn the_loaded_header_matches_the_captured_vipsheader_output() {
    let o = oracle();
    let header = &o["records"]["uhdrsave_writes_this_container"]["header"];
    let raster = decode_bytes(&fixture("uhdr.jpg")).expect("uhdr.jpg decodes");

    assert_eq!(
        (raster.width(), raster.height()),
        (
            header["width"].as_str().unwrap().parse().unwrap(),
            header["height"].as_str().unwrap().parse().unwrap()
        ),
        "geometry"
    );
    assert_eq!(raster.format(), PixelFormat::Rgb8, "3 bands, uchar");

    let mut checked = 0;
    for (name, want) in header.as_object().unwrap() {
        let Some(got) = raster.get_field(name) else {
            continue;
        };
        let want = want.as_str().expect("vipsheader prints strings");
        let rendered = match &got {
            MetadataValue::Blob(b) => format!("{} bytes of binary data", b.len()),
            MetadataValue::Str(s) => s.clone(),
            MetadataValue::Int(i) => i.to_string(),
            MetadataValue::Double(d) => {
                let s = format!("{d:.6}");
                let s = s.trim_end_matches('0').trim_end_matches('.').to_string();
                if s.len() > 7 { format!("{d:.4}") } else { s }
            }
            other => panic!("unexpected metadata carrier {other:?}"),
        };
        if name.starts_with("gainmap") || name == "exif-data" || name == "icc-profile-data" {
            checked += 1;
            assert_eq!(
                rendered.trim(),
                want.trim(),
                "field {name} does not match the captured header"
            );
        }
    }
    assert_eq!(
        checked, 12,
        "the capture names twelve carrier fields; see uhdrload_carriers.metadata_names"
    );
}

#[test]
fn v2y_8_matches_the_pinned_oracle_table() {
    let o = oracle();
    let hex: String = o["records"]["uhdr2scRGB_base_linearisation"]["v2Y_8_le_f32_hex"]
        .as_str()
        .expect("the capture records the table")
        .split_whitespace()
        .collect();
    let raw: Vec<u8> = (0..hex.len() / 2)
        .map(|i| u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).expect("hex"))
        .collect();
    assert_eq!(raw.len(), 256 * 4, "the capture records 256 f32 entries");

    let identity = GainMapMetadata::default();
    let base = Raster::new(
        256,
        1,
        PixelFormat::Rgb8,
        (0..256u32)
            .flat_map(|i| [i as u8, i as u8, i as u8])
            .collect(),
    )
    .unwrap();
    let gain = Raster::new(256, 1, PixelFormat::Gray8, vec![0u8; 256]).unwrap();
    let got = floats(&uhdr::uhdr_to_scrgb(&base, &gain, &identity).unwrap());

    let mut wrong = Vec::new();
    for i in 0..256 {
        let want = f32::from_le_bytes([raw[i * 4], raw[i * 4 + 1], raw[i * 4 + 2], raw[i * 4 + 3]]);
        if got[i * 3] != want {
            wrong.push(format!("[{i}] {} != {want}", got[i * 3]));
        }
    }
    assert!(
        wrong.is_empty(),
        "{} of 256 v2Y_8 entries differ from the capture:\n  {}",
        wrong.len(),
        wrong.join("\n  ")
    );
}

#[test]
fn the_mono_path_reproduces_the_oracle_floats_exactly() {
    let o = oracle();
    let record = &o["records"]["uhdr2scRGB_mono_gainmap"];
    let base_bytes: Vec<u8> = record["base_sRGB_bytes"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|h| {
            let s = h.as_str().unwrap();
            (0..3).map(move |i| u8::from_str_radix(&s[i * 2..i * 2 + 2], 16).unwrap())
        })
        .collect();
    let gain_bytes: Vec<u8> = record["gainmap_decoded_values"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| u8::try_from(v.as_u64().unwrap()).unwrap())
        .collect();
    let base = Raster::new(16, 1, PixelFormat::Rgb8, base_bytes).unwrap();
    let gain = Raster::new(16, 1, PixelFormat::Gray8, gain_bytes).unwrap();

    for case in ["canonical", "min_boost_half"] {
        let meta = metadata_case(record, case);
        let got = floats(&uhdr::uhdr_to_scrgb(&base, &gain, &meta).unwrap());
        let want = record["results"][case]["scRGB"].as_array().unwrap();
        let mut wrong = Vec::new();
        for (p, pixel) in want.iter().enumerate() {
            for (i, v) in pixel.as_array().unwrap().iter().enumerate() {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "the capture holds f32 values"
                )]
                let expected = v.as_f64().unwrap() as f32;
                if !same_sample(got[p * 3 + i], expected) {
                    wrong.push(format!(
                        "{case}[{p}][{i}]: {} != {expected}",
                        got[p * 3 + i]
                    ));
                }
            }
        }
        assert!(
            wrong.is_empty(),
            "{} of 48 samples differ from the capture in {case}:\n  {}",
            wrong.len(),
            wrong.join("\n  ")
        );
    }
}

#[test]
fn the_two_powf_cases_are_within_a_measured_ulp_bound() {
    let o = oracle();
    let record = &o["records"]["uhdr2scRGB_mono_gainmap"];
    let base_bytes: Vec<u8> = record["base_sRGB_bytes"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|h| {
            let s = h.as_str().unwrap();
            (0..3).map(move |i| u8::from_str_radix(&s[i * 2..i * 2 + 2], 16).unwrap())
        })
        .collect();
    let gain_bytes: Vec<u8> = record["gainmap_decoded_values"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| u8::try_from(v.as_u64().unwrap()).unwrap())
        .collect();
    let base = Raster::new(16, 1, PixelFormat::Rgb8, base_bytes).unwrap();
    let gain = Raster::new(16, 1, PixelFormat::Gray8, gain_bytes).unwrap();

    for case in ["gamma_2_2", "offsets"] {
        let meta = metadata_case(record, case);
        let got = floats(&uhdr::uhdr_to_scrgb(&base, &gain, &meta).unwrap());
        let want = record["results"][case]["scRGB"].as_array().unwrap();
        let mut worst_ulp = 0i64;
        for (p, pixel) in want.iter().enumerate() {
            for (i, v) in pixel.as_array().unwrap().iter().enumerate() {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "the capture holds f32 values"
                )]
                let expected = v.as_f64().unwrap() as f32;
                let ulp =
                    (i64::from(got[p * 3 + i].to_bits()) - i64::from(expected.to_bits())).abs();
                worst_ulp = worst_ulp.max(ulp);
            }
        }
        assert!(
            worst_ulp <= 8,
            "{case} is {worst_ulp} ulp from the capture, past the 8 measured here; \
             something other than the libm pow difference has moved"
        );
        assert!(
            worst_ulp > 0,
            "{case} is now bit-exact, so it belongs in \
             the_mono_path_reproduces_the_oracle_floats_exactly and this bound is \
             hiding nothing -- move it rather than leaving a slack test behind"
        );
    }
}

#[test]
fn the_three_band_path_linearises_the_gain_map_and_the_mono_path_does_not() {
    let o = oracle();
    let mono_record = &o["records"]["uhdr2scRGB_mono_gainmap"];
    let record = &o["records"]["uhdr2scRGB_rgb_gainmap"];
    let base_bytes: Vec<u8> = mono_record["base_sRGB_bytes"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|h| {
            let s = h.as_str().unwrap();
            (0..3).map(move |i| u8::from_str_radix(&s[i * 2..i * 2 + 2], 16).unwrap())
        })
        .collect();
    let gain_bytes: Vec<u8> = record["gainmap_decoded_values"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|p| {
            p.as_array()
                .unwrap()
                .iter()
                .map(|v| u8::try_from(v.as_u64().unwrap()).unwrap())
                .collect::<Vec<_>>()
        })
        .collect();
    let base = Raster::new(16, 1, PixelFormat::Rgb8, base_bytes).unwrap();
    let rgb_gain = Raster::new(16, 1, PixelFormat::Rgb8, gain_bytes.clone()).unwrap();
    let meta = metadata_case(record, "canonical");

    let got = floats(&uhdr::uhdr_to_scrgb(&base, &rgb_gain, &meta).unwrap());
    let want = record["results"]["scRGB"].as_array().unwrap();
    let mut wrong = Vec::new();
    for (p, pixel) in want.iter().enumerate() {
        for (i, v) in pixel.as_array().unwrap().iter().enumerate() {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "the capture holds f32 values"
            )]
            let expected = v.as_f64().unwrap() as f32;
            if !same_sample(got[p * 3 + i], expected) {
                wrong.push(format!("[{p}][{i}]: {} != {expected}", got[p * 3 + i]));
            }
        }
    }
    assert!(
        wrong.is_empty(),
        "{} of 48 samples differ from the capture:\n  {}",
        wrong.len(),
        wrong.join("\n  ")
    );

    let mono_gain = Raster::new(
        16,
        1,
        PixelFormat::Gray8,
        gain_bytes.as_chunks::<3>().0.iter().map(|c| c[0]).collect(),
    )
    .unwrap();
    let mono = floats(&uhdr::uhdr_to_scrgb(&base, &mono_gain, &meta).unwrap());
    assert_ne!(
        mono, got,
        "the one-band and three-band paths must disagree on identical gain-map \
         bytes; if they agree, one of them is not being taken"
    );
}

#[test]
fn degenerate_metadata_reproduces_the_captured_zeros_and_nans() {
    let o = oracle();
    let mono = &o["records"]["uhdr2scRGB_mono_gainmap"];
    let (base, gain) = mono_fixture_rasters(mono);

    for (case, min_boost, max_boost) in [("min_boost_zero", 0.0, 8.0), ("max_boost_zero", 1.0, 0.0)]
    {
        let meta = GainMapMetadata {
            min_content_boost: [min_boost; 3],
            max_content_boost: [max_boost; 3],
            ..GainMapMetadata::default()
        };
        let got = floats(&uhdr::uhdr_to_scrgb(&base, &gain, &meta).expect("libvips exits 0 here"));
        let want = o["records"]["uhdr2scRGB_degenerate_metadata"]["results"][case]["scRGB"]
            .as_array()
            .unwrap();
        let mut wrong = Vec::new();
        let mut nans = 0;
        for (p, pixel) in want.iter().enumerate() {
            for (i, v) in pixel.as_array().unwrap().iter().enumerate() {
                let have = got[p * 3 + i];
                let ok = match v.as_f64() {
                    #[expect(clippy::cast_possible_truncation, reason = "the capture holds f32")]
                    Some(n) => have == n as f32,
                    None => {
                        nans += 1;
                        have.is_nan()
                    }
                };
                if !ok {
                    wrong.push(format!("{case}[{p}][{i}]: {have} != {v}"));
                }
            }
        }
        assert!(
            wrong.is_empty(),
            "{} of 48 samples differ from the capture in {case}:\n  {}",
            wrong.len(),
            wrong.join("\n  ")
        );
        assert_eq!(
            nans, 3,
            "{case} is supposed to carry exactly one NaN pixel; if it carries none \
             this test is only checking that zeros are zeros"
        );
    }
}

#[test]
fn uhdr_prices_the_gain_map_as_well_as_the_base() {
    let small = uhdr::smallest_container();
    let base_end = end_of_first_jpeg(&small);

    let gain_soi = &small[base_end..];
    let iso_start = 2;
    let iso_len = usize::from(u16::from_be_bytes([gain_soi[4], gain_soi[5]])) + 2;
    let iso_segment = &gain_soi[iso_start..iso_start + iso_len];
    assert_eq!(
        &iso_segment[4..4 + uhdr::ISO_GAIN_MAP_ID.len()],
        uhdr::ISO_GAIN_MAP_ID,
        "the lifted segment must be the ISO one, or the graft proves nothing"
    );

    let mut big_gain = Vec::new();
    let encoder =
        image::codecs::jpeg::JpegEncoder::new_with_quality(std::io::Cursor::new(&mut big_gain), 50);
    image::ImageEncoder::write_image(
        encoder,
        &vec![0u8; 512 * 512],
        512,
        512,
        image::ExtendedColorType::L8,
    )
    .expect("a 512x512 mono jpeg");

    let mut grafted = small[..base_end].to_vec();
    grafted.extend_from_slice(&big_gain[..2]);
    grafted.extend_from_slice(iso_segment);
    grafted.extend_from_slice(&big_gain[2..]);
    assert!(
        uhdr::is_uhdr(&grafted),
        "the grafted container must still be Ultra HDR, or the budget is never \
         asked about its gain map"
    );

    let open = DecodeLimits::default().with_max_alloc_bytes(u64::MAX);
    assert!(
        decode_bytes_with_limits(&grafted, open).is_ok(),
        "the control must decode with the budget lifted"
    );

    let label = |budget: u64| match decode_bytes_with_limits(
        &grafted,
        DecodeLimits::default().with_max_alloc_bytes(budget),
    ) {
        Err(SourceError::AllocLimitExceeded { what, .. }) => what,
        other => panic!("expected an allocation refusal at {budget}, got {other:?}"),
    };
    assert_eq!(
        label(191),
        "Ultra HDR base image",
        "one byte under the 8x8x3 base price must refuse on the base"
    );
    assert_eq!(
        label(1000),
        "Ultra HDR gain map",
        "a budget that admits the base and not the gain map must refuse on the \
         gain map; if this decodes, the second image is unpriced"
    );
}

#[test]
fn a_written_container_reads_back_as_ultra_hdr() {
    let mut px = Vec::new();
    for y in 0..32u32 {
        for x in 0..32u32 {
            let (t, s) = (x as f32 / 31.0, y as f32 / 31.0);
            px.push(0.02 + 6.0 * t * s);
            px.push(0.5f32.mul_add(1.0 - t, 3.0 * s));
            px.push(1.5f32.mul_add(t, 0.25));
        }
    }
    let src = float3(32, 32, px.clone());
    let bytes = uhdr::encode_uhdr(&src, &SaveOptions::default()).expect("encodes");

    assert!(
        uhdr::is_uhdr(&bytes),
        "what this writes must satisfy its own gate"
    );
    let meta = uhdr::metadata(&bytes).expect("the written metadata parses back");
    let peak = px.iter().fold(1f32, |a, &v| a.max(v));
    assert!(
        (meta.max_content_boost[1] - f64::from(peak)).abs() < 1e-3,
        "the written max-content-boost ({}) must be the peak the image needed ({peak})",
        meta.max_content_boost[1]
    );

    let raster = decode_bytes(&bytes).expect("decodes");
    assert_eq!((raster.width(), raster.height()), (32, 32));
    assert_eq!(
        raster.format(),
        PixelFormat::Rgb8,
        "the base is 3-band uchar"
    );
    assert!(
        raster.get_field("gainmap-data").is_some(),
        "the gain map travels"
    );
}

#[test]
fn the_scrgb_round_trip_is_bounded_and_improves_with_quality() {
    let mut px = Vec::new();
    for y in 0..64u32 {
        for x in 0..64u32 {
            let (t, s) = (x as f32 / 63.0, y as f32 / 63.0);
            px.push(0.02 + 6.0 * t * s);
            px.push(0.5f32.mul_add(1.0 - t, 3.0 * s));
            px.push(1.5f32.mul_add(t, 0.25));
        }
    }
    let src = float3(64, 64, px.clone());

    let mut errors = Vec::new();
    for (quality, gain_map_shrink) in [(75u8, 2u32), (95, 2), (95, 1), (100, 1)] {
        let bytes = uhdr::encode_uhdr(
            &src,
            &SaveOptions::default()
                .with_quality(quality)
                .with_gain_map_shrink(gain_map_shrink),
        )
        .expect("encodes");
        let back = uhdr::from_container(&bytes, DecodeLimits::default()).expect("expands");
        let got = floats(&back);
        let worst = px
            .iter()
            .zip(&got)
            .fold(0f32, |a, (want, have)| a.max((want - have).abs()));
        let mean = px
            .iter()
            .zip(&got)
            .map(|(want, have)| f64::from((want - have).abs()))
            .sum::<f64>()
            / px.len() as f64;
        errors.push((quality, gain_map_shrink, worst, mean));
    }

    for (quality, shrink, worst, _) in &errors {
        assert!(
            *worst < 0.35,
            "q{quality} shrink{shrink} round-tripped with {worst} absolute error, past \
             the 0.35 bound; the measured worst on this tree was 0.2598"
        );
    }
    for pair in errors.windows(2) {
        assert!(
            pair[1].3 < pair[0].3,
            "raising the quality must lower the mean error: q{} shrink{} gave {} but \
             q{} shrink{} gave {}",
            pair[0].0,
            pair[0].1,
            pair[0].3,
            pair[1].0,
            pair[1].1,
            pair[1].3
        );
    }
}

#[test]
fn the_transform_refuses_what_vips_refuses() {
    let gain = Raster::new(2, 1, PixelFormat::Gray8, vec![0, 0]).unwrap();
    let good = GainMapMetadata::default();

    let one_band = Raster::new(2, 1, PixelFormat::Gray8, vec![1, 2]).unwrap();
    let four_band = Raster::new(2, 1, PixelFormat::Rgba8, vec![0; 8]).unwrap();
    let sixteen_bit = Raster::new(2, 1, PixelFormat::Rgb16, vec![0; 12]).unwrap();
    for (name, base) in [
        ("one band", &one_band),
        ("four bands", &four_band),
        ("16-bit", &sixteen_bit),
    ] {
        let err = uhdr::uhdr_to_scrgb(base, &gain, &good).expect_err(name);
        assert!(
            matches!(err, libviprs::uhdr::UhdrError::BadInput { .. }),
            "{name} must be a typed BadInput, got {err:?}"
        );
    }

    let ok = Raster::new(2, 1, PixelFormat::Rgb8, vec![1, 2, 3, 4, 5, 6]).unwrap();
    assert!(uhdr::uhdr_to_scrgb(&ok, &gain, &good).is_ok());

    let two_band_gain = Raster::new(
        2,
        1,
        PixelFormat::Multi8(std::num::NonZeroU16::new(2).unwrap()),
        vec![0; 4],
    )
    .unwrap();
    assert!(matches!(
        uhdr::uhdr_to_scrgb(&ok, &two_band_gain, &good).expect_err("2-band gain map"),
        libviprs::uhdr::UhdrError::BadInput { .. }
    ));
}

#[test]
fn a_smaller_gain_map_is_resampled_linearly_and_not_by_nearest() {
    let o = oracle();
    let record = &o["records"]["uhdr2scRGB_gainmap_resize"];
    let mono = &o["records"]["uhdr2scRGB_mono_gainmap"];
    let (base, _) = mono_fixture_rasters(mono);

    let small: Vec<u8> = record["gainmap_decoded_values"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| u8::try_from(v.as_u64().unwrap()).unwrap())
        .collect();
    assert_eq!(small.len(), 8, "the capture's gain map is 8 wide");
    let gain = Raster::new(8, 1, PixelFormat::Gray8, small.clone()).unwrap();

    let expected_codes: Vec<u8> = record["resized_to_16_wide"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| u8::try_from(v.as_u64().unwrap()).unwrap())
        .collect();
    assert_eq!(expected_codes.len(), 16);
    assert_ne!(
        expected_codes,
        (0..16u8)
            .map(|j| small[(j as usize / 2).min(7)])
            .collect::<Vec<_>>(),
        "the capture's resampled codes must differ from the nearest-neighbour \
         answer, or this test cannot tell the two apart"
    );

    let meta = metadata_case(record, "canonical");
    let got = floats(&uhdr::uhdr_to_scrgb(&base, &gain, &meta).unwrap());
    let want = record["results"]["scRGB"].as_array().unwrap();
    let mut wrong = Vec::new();
    for (p, pixel) in want.iter().enumerate() {
        for (i, v) in pixel.as_array().unwrap().iter().enumerate() {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "the capture holds f32 values"
            )]
            let expected = v.as_f64().unwrap() as f32;
            if !same_sample(got[p * 3 + i], expected) {
                wrong.push(format!("[{p}][{i}]: {} != {expected}", got[p * 3 + i]));
            }
        }
    }
    assert!(
        wrong.is_empty(),
        "{} of 48 samples differ from the capture:\n  {}",
        wrong.len(),
        wrong.join("\n  ")
    );
}
