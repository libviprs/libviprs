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
        let out = impulse().try_conv(&kernel, Precision::Integer).unwrap();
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
    let out = image
        .try_conv(&read_mat("blur.mat"), Precision::Integer)
        .unwrap();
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

fn combined_digest<'a>(outputs: impl Iterator<Item = &'a Raster>) -> String {
    let mut hasher = Sha256::new();
    for out in outputs {
        hasher.update(out.data());
    }
    hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1857_fixed_u8_digest_is_pinned_on_every_kernel_and_image() {
    const PINNED_KERNEL_DIGESTS: [&str; 13] = [
        "f8bc24b389398cc9b11293e92d11e983c6964d63401e0de3f40e1198d1a7208e",
        "a347508ac948c12f2e4092f73f6417e405adcdaeef3be6c1a68734f690341ddf",
        "18c603229f759f36cca7841ea0f2189d647d6e8189bb97fe5720ef1ca5a7f39b",
        "84cacbbf51ae79ddba632ee360582b207994edd3eb52e8f8322d5aac4b782136",
        "9f17506d3fd39f36caa86180de8ce54186bb66e25cff5b6fb4d4e30b2a1ab0c3",
        "595799994a781853bb47f325bec804c3c10fc0d633ebfef8ecd02cb51de73b81",
        "a4c406d04915aff103909ca48da61feff7690d5ef0c3a965078bc9a141fe6329",
        "f5592ce8181e2106d69851fd0972252d4da406e33507df18987c4c822562e9b8",
        "9f8a31706e4a3c68d5519f08deae062c9b9e9024315e5c755746cf8a13523fca",
        "43768d97fe4624624148ecde9f4de5ed836e70a9b905de45c77796933a969c0a",
        "031a9bb0aee007e2ae077c4579e7ec92357f9913ccc385a925107cb00c754b89",
        "5df47283c632a031fe65ed140c4e3a37080921952dbd9b326bc6e30d1f05aa7c",
        "031a9bb0aee007e2ae077c4579e7ec92357f9913ccc385a925107cb00c754b89",
    ];
    let images = images();
    let all = kernels();
    assert_eq!(all.len(), PINNED_KERNEL_DIGESTS.len());
    let actual: Vec<String> = all
        .iter()
        .map(|kernel| {
            let outputs: Vec<Raster> = images
                .iter()
                .map(|image| image.try_conv(kernel, Precision::Integer).unwrap())
                .collect();
            combined_digest(outputs.iter())
        })
        .collect();
    assert_eq!(actual, PINNED_KERNEL_DIGESTS);
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1857_fixed_u8_falls_back_when_the_sum_could_overflow_i32() {
    const PINNED_OVERFLOW_FALLBACK_DIGEST: &str =
        "e5e6f7f2963b64dfea0cac0e48270c8b79b0003314d83f8cf5360cea2019ce18";
    let kernel = Kernel {
        data: vec![vec![1.0e9; 5]; 5],
        scale: 1.0e9,
    };
    let outputs: Vec<Raster> = images()
        .iter()
        .map(|image| image.try_conv(&kernel, Precision::Integer).unwrap())
        .collect();
    assert_eq!(
        combined_digest(outputs.iter()),
        PINNED_OVERFLOW_FALLBACK_DIGEST
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1857_fixed_u8_keeps_the_integer_path_for_other_formats() {
    const PINNED_GRAY16_DIGEST: &str =
        "631320a7d051e26ae184b95e8f8cf9315df17a6cdb4646722dca3a7caba2cf4b";
    let data: Vec<u8> = (0..16u16).flat_map(|v| (v * 4001).to_ne_bytes()).collect();
    let image = Raster::new(4, 4, PixelFormat::Gray16, data).unwrap();
    let out = image
        .try_conv(&read_mat("blur.mat"), Precision::Integer)
        .unwrap();
    assert_eq!(out.format(), PixelFormat::Gray16);
    assert_eq!(combined_digest([&out].into_iter()), PINNED_GRAY16_DIGEST);
}

#[test]
fn issue_1857_fixed_u8_reports_the_same_errors() {
    let image = impulse();
    let zero = Kernel {
        data: vec![vec![1.0]],
        scale: 0.0,
    };
    assert!(image.try_conv(&zero, Precision::Integer).is_err());
    let empty = Kernel {
        data: vec![],
        scale: 1.0,
    };
    assert!(image.try_conv(&empty, Precision::Integer).is_err());
}
