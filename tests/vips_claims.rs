use std::collections::BTreeSet;

use libviprs::{PixelFormat, Raster};
use serde_json::Value;

const HISTOGRAM_RS: &str = include_str!("../src/histogram.rs");
const EXTRACT_RS: &str = include_str!("../src/extract.rs");
const RESAMPLE_RS: &str = include_str!("../src/resample.rs");
const ARITHMETIC_RS: &str = include_str!("../src/arithmetic.rs");
const ENCODE_RS: &str = include_str!("../src/encode.rs");
const SINK_OBJECT_STORE_RS: &str = include_str!("../src/sink_object_store.rs");
const SINK_PACKFILE_RS: &str = include_str!("../src/sink_packfile.rs");
const ORACLE_PIN_JSON: &str = include_str!("../oracle-captures/ORACLE_PIN.json");

fn doc_above(src: &str, needle: &str) -> String {
    let at = src
        .find(needle)
        .unwrap_or_else(|| panic!("{needle:?} is not in this file"));

    let line_start = src[..at].rfind('\n').map_or(0, |i| i + 1);
    let head = &src[..line_start];
    let mut lines: Vec<&str> = Vec::new();
    for line in head.lines().rev() {
        let t = line.trim_start();
        if t.starts_with("///") {
            lines.push(t);
        } else if t.starts_with("#[") || t.starts_with("//") || t.is_empty() {
            if t.is_empty() && !lines.is_empty() {
                break;
            }
        } else {
            break;
        }
    }
    lines.reverse();
    lines.join("\n")
}

fn uint_hist(counts: &[u32]) -> Raster {
    let n = core::num::NonZeroU16::new(1).expect("one band");
    let data: Vec<u8> = counts.iter().flat_map(|c| c.to_ne_bytes()).collect();
    Raster::new(counts.len() as u32, 1, PixelFormat::Uint32(n), data).expect("histogram fixture")
}

fn gray8(vals: &[u8]) -> Raster {
    Raster::new(vals.len() as u32, 1, PixelFormat::Gray8, vals.to_vec()).expect("gray8 fixture")
}

#[test]
fn the_hist_ismonotonic_divergence_is_in_the_public_doc() {
    let doc = doc_above(HISTOGRAM_RS, "pub fn try_hist_ismonotonic");
    for needle in ["70000", "65000", "8.18.6", "Divergence"] {
        assert!(
            doc.contains(needle),
            "try_hist_ismonotonic's public doc must carry the measured \
             divergence and name {needle:?}; the numbers live in a test doc \
             block rustdoc never renders (issue #952). Doc was:\n{doc}"
        );
    }

    let row = HISTOGRAM_RS
        .lines()
        .find(|l| l.contains("Raster::hist_ismonotonic"))
        .expect("the module table has a hist_ismonotonic row");
    assert!(
        row.contains("diverges") || row.contains("#952"),
        "the module parity table row must mark the divergence rather than \
         mapping it as a plain equivalent: {row:?}"
    );

    assert!(
        !uint_hist(&[70_000, 65_000])
            .try_hist_ismonotonic()
            .expect("a 2x1 uint raster is histogram-shaped"),
        "a strictly decreasing histogram is not monotonic, whatever vips says"
    );
    assert!(
        !uint_hist(&[400_000, 300_000, 200_000, 100_000])
            .try_hist_ismonotonic()
            .expect("histogram-shaped"),
        "the second sequence vips calls monotonic is decreasing too"
    );

    assert!(
        uint_hist(&[65_000, 70_000])
            .try_hist_ismonotonic()
            .expect("histogram-shaped")
    );

    assert!(
        !uint_hist(&[100_000, 100_000, 100_000, 99_999])
            .try_hist_ismonotonic()
            .expect("histogram-shaped")
    );
}

#[test]
fn the_white_ink_mechanism_reads_the_same_in_extract_and_in_resample() {
    assert!(
        !EXTRACT_RS.contains("the memset above never happens"),
        "src/extract.rs still claims the affine premultiply skips the memset, \
         which #692's closing measurement refuted (issue #952)"
    );

    for site in EXTRACT_RS.match_indices("#692") {
        let tail = &EXTRACT_RS[site.0..(site.0 + 60).min(EXTRACT_RS.len())];
        assert!(
            !tail.contains("tracks"),
            "issue #692 is closed and tracks nothing; src/extract.rs still \
             points at it: {tail:?}"
        );
    }

    const MECHANISM: &str = "clip(E, 0, M)";
    assert!(
        RESAMPLE_RS.contains(MECHANISM),
        "the corrected account lives in src/resample.rs; if this fails the \
         scan is looking for the wrong phrase, not the docs disagreeing"
    );
    assert!(
        EXTRACT_RS.contains(MECHANISM),
        "src/extract.rs must carry the corrected account too, and the \
         arithmetic is what says it (issue #952)"
    );
}

#[test]
fn add_const_is_the_integer_dialect_and_linear_is_the_vips_twin() {
    let im = gray8(&[200, 100]);

    let plus5 = im.add_const(5.0);
    assert_eq!(plus5.format(), PixelFormat::Gray16);
    assert_eq!(plus5.getpoint(0, 0), vec![205.0]);
    assert_eq!(plus5.getpoint(1, 0), vec![105.0]);

    let plus_half = im.add_const(0.5);
    assert_eq!(plus_half.getpoint(0, 0), vec![201.0]);
    assert_eq!(plus_half.getpoint(1, 0), vec![101.0]);

    let minus = im.sub_const(300.0);
    assert_eq!(minus.format(), PixelFormat::Gray8);
    assert_eq!(minus.getpoint(0, 0), vec![0.0]);
    assert_eq!(minus.getpoint(1, 0), vec![0.0]);

    let lin = im.linear(1.0, 5.0);
    assert!(lin.format().is_float(), "got {:?}", lin.format());
    assert_eq!(lin.getpoint(0, 0), vec![205.0]);
    assert_eq!(lin.getpoint(1, 0), vec![105.0]);
    assert_eq!(im.linear(1.0, 0.5).getpoint(0, 0), vec![200.5]);
    assert_eq!(im.linear(1.0, -300.0).getpoint(0, 0), vec![-100.0]);
    assert_eq!(im.linear(1.0, -300.0).getpoint(1, 0), vec![-200.0]);

    let doc = doc_above(ARITHMETIC_RS, "pub fn try_add_const");
    assert!(
        doc.contains("Raster::linear"),
        "try_add_const's doc must point at Raster::linear, which is the op \
         that answers what `vips linear` answers (issue #952). Doc was:\n{doc}"
    );
}

#[test]
fn the_hdr_save_refusal_names_vips_like_its_netpbm_siblings() {
    let rgb = Raster::new(1, 1, PixelFormat::Rgb8, vec![10, 200, 30]).expect("rgb8 fixture");
    let err = rgb
        .encode_radiance(libviprs::radiance::SaveOptions::default())
        .expect_err("radiance carries three float bands");
    let msg = err.to_string();
    assert!(
        msg.contains("vips"),
        "the .hdr refusal must say what vips does with the same image, the way \
         the Netpbm one does (issue #952): {msg:?}"
    );

    let mono = Raster::new(1, 1, PixelFormat::Gray8, vec![7]).expect("gray8 fixture");
    let netpbm = mono
        .encode_to_buffer("ppm")
        .expect_err(".ppm is the P6 container and this raster has one band");
    assert!(
        netpbm.to_string().contains("vips"),
        "the .ppm refusal is the sibling this is matching: {netpbm}"
    );

    let n = core::num::NonZeroU16::new(3).expect("three bands");
    let float3 = Raster::new(
        1,
        1,
        PixelFormat::FloatF32(n),
        [1.0f32, 2.0, 3.0]
            .iter()
            .flat_map(|v| v.to_ne_bytes())
            .collect(),
    )
    .expect("float3 fixture");
    assert!(
        float3
            .encode_radiance(libviprs::radiance::SaveOptions::default())
            .is_ok()
    );
}

#[test]
fn the_png_integer_refusals_carry_the_oracle_not_only_the_dependency() {
    let doc = doc_above(ENCODE_RS, "fn color_type_for_format");
    for needle in ["8.18.6", "3000000000", "dzsave"] {
        assert!(
            doc.contains(needle),
            "color_type_for_format's doc must carry the measured oracle and name \
             {needle:?} (issue #952). Doc was:\n{doc}"
        );
    }

    for (name, src) in [
        ("sink_object_store.rs", SINK_OBJECT_STORE_RS),
        ("sink_packfile.rs", SINK_PACKFILE_RS),
    ] {
        assert!(
            !src.contains("fn color_type_for_format"),
            "src/{name} must not reintroduce its own copy of the mapping; it \
             should call crate::sink::color_type_for_format instead (issue #940)"
        );
    }

    let n = |v: u16| core::num::NonZeroU16::new(v).expect("non-zero");
    let uint = Raster::new(
        1,
        1,
        PixelFormat::Uint32(n(1)),
        3_000_000_000u32.to_ne_bytes().to_vec(),
    )
    .expect("uint fixture");
    let float = Raster::new(
        1,
        1,
        PixelFormat::FloatF32(n(1)),
        1.5f32.to_ne_bytes().to_vec(),
    )
    .expect("float fixture");
    let gray16 =
        Raster::new(1, 1, PixelFormat::Gray16, 300u16.to_ne_bytes().to_vec()).expect("gray16");

    for (route, bad_uint, bad_float, ok_8, ok_16) in [
        (
            "encode_png",
            uint.encode_png(6).is_err(),
            float.encode_png(6).is_err(),
            gray8(&[7, 8]).encode_png(6).is_ok(),
            gray16.encode_png(6).is_ok(),
        ),
        (
            "encode_jpeg",
            uint.encode_jpeg(80).is_err(),
            float.encode_jpeg(80).is_err(),
            gray8(&[7, 8]).encode_jpeg(80).is_ok(),
            true,
        ),
        (
            "encode_to_buffer",
            uint.encode_to_buffer("png").is_err(),
            float.encode_to_buffer("png").is_err(),
            gray8(&[7, 8]).encode_to_buffer("png").is_ok(),
            gray16.encode_to_buffer("png").is_ok(),
        ),
    ] {
        assert!(bad_uint, "{route} must refuse the uint carrier");
        assert!(bad_float, "{route} must refuse the float carrier");
        assert!(ok_8, "{route} must still take Gray8");
        assert!(ok_16, "{route} must still take Gray16");
    }
}

#[test]
fn every_off_pin_capture_area_says_why_it_is_off_the_pin() {
    let pin: Value = serde_json::from_str(ORACLE_PIN_JSON).expect("ORACLE_PIN.json parses");
    let pinned = pin["pinned_vips_version"]
        .as_str()
        .expect("a string pinned_vips_version");
    let areas = pin["areas"].as_object().expect("an areas object");

    let mut off_pin = BTreeSet::new();
    for (area, entry) in areas {
        let version = entry["vips_version"]
            .as_str()
            .unwrap_or_else(|| panic!("area {area} needs a string vips_version"));
        let state = entry["state"]
            .as_str()
            .unwrap_or_else(|| panic!("area {area} needs a string state"));
        if version == pinned {
            assert_eq!(
                state, "on_pin",
                "area {area} records the pinned build, so its state is on_pin"
            );
            continue;
        }
        off_pin.insert(area.clone());
        assert!(
            matches!(state, "pre_pin" | "frozen"),
            "area {area} is off the pin with state {state:?}; use pre_pin \
             (a move is pending) or frozen (it is not)"
        );
        let note = entry["note"].as_str().unwrap_or("");
        assert!(
            note.len() > 40,
            "area {area} is off the pin at {version} and says nothing about \
             why. 8.18.4 cannot be installed, so a state word alone leaves the \
             staleness permanent rather than caught (issue #952)"
        );
    }

    let want: BTreeSet<String> = [
        "foreign-exr",
        "foreign-fits",
        "foreign-gif",
        "foreign-jxl",
        "foreign-radiance",
        "foreign-webp",
    ]
    .iter()
    .map(|s| (*s).to_string())
    .collect();
    assert_eq!(
        off_pin, want,
        "the set of areas off the pin changed; update this list in the same \
         commit that moves one, so 'nothing violates the rule' cannot be \
         confused with 'nothing was examined'"
    );
}
