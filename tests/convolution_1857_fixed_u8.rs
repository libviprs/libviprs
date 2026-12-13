use libviprs::{Kernel, PixelFormat, Precision, Raster};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

fn capture_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("oracle-captures/convolution")
}

fn read_netpbm(path: &Path) -> Raster {
    let bytes = std::fs::read(path).unwrap();
    let mut fields = Vec::new();
    let mut pos = 0;
    while fields.len() < 4 {
        while bytes[pos].is_ascii_whitespace() {
            pos += 1;
        }
        let start = pos;
        while !bytes[pos].is_ascii_whitespace() {
            pos += 1;
        }
        fields.push(String::from_utf8(bytes[start..pos].to_vec()).unwrap());
    }
    let data = bytes[pos + 1..].to_vec();
    let (w, h): (u32, u32) = (fields[1].parse().unwrap(), fields[2].parse().unwrap());
    let format = if fields[0] == "P5" {
        PixelFormat::Gray8
    } else {
        PixelFormat::Rgb8
    };
    Raster::new(w, h, format, data).unwrap()
}

fn read_mat(name: &str) -> Kernel {
    let text = std::fs::read_to_string(capture_dir().join("fixtures/kernels").join(name)).unwrap();
    let mut lines = text.lines();
    let head: Vec<f64> = lines
        .next()
        .unwrap()
        .split_whitespace()
        .map(|v| v.parse().unwrap())
        .collect();
    assert_eq!(head[3], 0.0);
    let data = lines
        .filter(|l| !l.trim().is_empty())
        .map(|l| l.split_whitespace().map(|v| v.parse().unwrap()).collect())
        .collect();
    Kernel {
        data,
        scale: head[2],
    }
}

fn impulse() -> Raster {
    let mut data = vec![0u8; 21 * 21];
    data[10 * 21 + 10] = 255;
    Raster::new(21, 21, PixelFormat::Gray8, data).unwrap()
}

fn oracle_sha(record: &str) -> String {
    let doc: Value =
        serde_json::from_slice(&std::fs::read(capture_dir().join("oracle.json")).unwrap()).unwrap();
    doc["records"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["record_id"] == record)
        .unwrap()["output"]["raw_sha256"]
        .as_str()
        .unwrap()
        .to_string()
}

fn sha(r: &Raster) -> String {
    Sha256::digest(r.data())
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1857_fixed_u8_matches_vips_oracle_on_impulse_masks() {
    for name in ["sharp", "blur", "line", "sobelk", "box5", "box5_1d"] {
        let kernel = read_mat(&format!("{name}.mat"));
        let out = impulse().try_conv_u8_fixed(&kernel).unwrap();
        assert_eq!(
            sha(&out),
            oracle_sha(&format!("conv_impulse_{name}_integer")),
            "{name}"
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1857_fixed_u8_matches_vips_oracle_on_boxsum() {
    let image = read_netpbm(&capture_dir().join("fixtures/boxsum1147.pgm"));
    let out = image.try_conv_u8_fixed(&read_mat("blur.mat")).unwrap();
    assert_eq!(sha(&out), oracle_sha("discrim_boxsum1147_blur_integer"));
}

fn kernels() -> Vec<Kernel> {
    let mut all: Vec<Kernel> = ["sharp", "blur", "line", "sobelk", "box5", "box5_1d"]
        .iter()
        .map(|n| read_mat(&format!("{n}.mat")))
        .collect();
    all.push(Kernel::gaussmat(1.4, 0.1, false, Precision::Integer));
    all.push(Kernel::gaussmat(2.0, 0.05, true, Precision::Integer));
    all.push(Kernel {
        data: vec![vec![1.0, -3.0, 7.0, -3.0, 1.0, 2.0, -9.0]],
        scale: 3.0,
    });
    all.push(Kernel {
        data: vec![vec![5.0], vec![-2.0], vec![9.0], vec![1.0]],
        scale: 7.0,
    });
    all.push(Kernel {
        data: vec![vec![0.0, 0.0], vec![0.0, 0.0]],
        scale: 1.0,
    });
    all.push(Kernel {
        data: vec![vec![255.0; 9]; 9],
        scale: 1.0,
    });
    all.push(Kernel {
        data: vec![vec![-4.0; 3]; 3],
        scale: 0.4,
    });
    all
}

fn images() -> Vec<Raster> {
    let fixtures = capture_dir().join("fixtures");
    let mut all = vec![
        read_netpbm(&fixtures.join("noise_mono.pgm")),
        read_netpbm(&fixtures.join("noise_colour.ppm")),
        read_netpbm(&fixtures.join("colour_test.ppm")),
        impulse(),
    ];
    all.push(Raster::new(1, 1, PixelFormat::Gray8, vec![77]).unwrap());
    all.push(Raster::new(2, 3, PixelFormat::Rgb8, (0..18).map(|v| v * 13).collect()).unwrap());
    all.push(Raster::new(3, 1, PixelFormat::Gray8, vec![0, 255, 9]).unwrap());
    all
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1857_fixed_u8_equals_integer_path_on_every_kernel_and_image() {
    for (ki, kernel) in kernels().iter().enumerate() {
        for (ii, image) in images().iter().enumerate() {
            let fixed = image.try_conv_u8_fixed(kernel).unwrap();
            let reference = image.try_conv(kernel, Precision::Integer).unwrap();
            assert_eq!(fixed.format(), reference.format(), "kernel {ki} image {ii}");
            assert_eq!(fixed.data(), reference.data(), "kernel {ki} image {ii}");
            assert_eq!(fixed.xoffset(), reference.xoffset());
            assert_eq!(fixed.yoffset(), reference.yoffset());
        }
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1857_fixed_u8_falls_back_when_the_sum_could_overflow_i32() {
    let kernel = Kernel {
        data: vec![vec![1.0e9; 5]; 5],
        scale: 1.0e9,
    };
    for image in images() {
        let fixed = image.try_conv_u8_fixed(&kernel).unwrap();
        let reference = image.try_conv(&kernel, Precision::Integer).unwrap();
        assert_eq!(fixed.data(), reference.data());
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1857_fixed_u8_keeps_the_integer_path_for_other_formats() {
    let data: Vec<u8> = (0..16u16).flat_map(|v| (v * 4001).to_ne_bytes()).collect();
    let image = Raster::new(4, 4, PixelFormat::Gray16, data).unwrap();
    let kernel = read_mat("blur.mat");
    let fixed = image.try_conv_u8_fixed(&kernel).unwrap();
    let reference = image.try_conv(&kernel, Precision::Integer).unwrap();
    assert_eq!(fixed.format(), reference.format());
    assert_eq!(fixed.data(), reference.data());
}

#[test]
fn issue_1857_fixed_u8_reports_the_same_errors() {
    let image = impulse();
    let zero = Kernel {
        data: vec![vec![1.0]],
        scale: 0.0,
    };
    assert!(image.try_conv_u8_fixed(&zero).is_err());
    let empty = Kernel {
        data: vec![],
        scale: 1.0,
    };
    assert!(image.try_conv_u8_fixed(&empty).is_err());
}
