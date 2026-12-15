use libviprs::{Kernel, PixelFormat, Precision, Raster};
use sha2::{Digest, Sha256};

fn sha(r: &Raster) -> String {
    Sha256::digest(r.data())
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn noise(w: u32, h: u32, format: PixelFormat, seed: u32) -> Raster {
    let mut state = seed;
    let data = (0..w as usize * h as usize * format.channels())
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 24) as u8
        })
        .collect();
    Raster::new(w, h, format, data).unwrap()
}

fn flat(w: u32, h: u32, format: PixelFormat, value: u8) -> Raster {
    let data = vec![value; w as usize * h as usize * format.channels()];
    Raster::new(w, h, format, data).unwrap()
}

fn checker(w: u32, h: u32, format: PixelFormat) -> Raster {
    let channels = format.channels();
    let data = (0..w as usize * h as usize * channels)
        .map(|i| {
            if (i / channels + i / (channels * w as usize)).is_multiple_of(2) {
                255
            } else {
                0
            }
        })
        .collect();
    Raster::new(w, h, format, data).unwrap()
}

fn kernels() -> Vec<(&'static str, Kernel)> {
    vec![
        (
            "gauss_s1.4",
            Kernel::gaussmat(1.4, 0.1, false, Precision::Integer),
        ),
        (
            "box5",
            Kernel {
                data: vec![vec![1.0; 5]; 5],
                scale: 25.0,
            },
        ),
        (
            "negative_scale",
            Kernel {
                data: vec![
                    vec![1.0, -2.0, 1.0],
                    vec![-2.0, 5.0, -2.0],
                    vec![1.0, -2.0, 1.0],
                ],
                scale: -3.0,
            },
        ),
        (
            "scale_one_thousand",
            Kernel {
                data: vec![vec![7.0, 11.0, 13.0, 17.0, 19.0]; 3],
                scale: 1000.0,
            },
        ),
        (
            "scale_near_the_i32_limit",
            Kernel {
                data: vec![vec![300_000.0; 5]; 5],
                scale: 7_500_000.0,
            },
        ),
        (
            "scale_near_the_i32_limit_negative",
            Kernel {
                data: vec![vec![-299_999.0, 300_001.0, -7.0, 3.0, 1.0]; 5],
                scale: -7_499_999.0,
            },
        ),
        (
            "row_of_seven",
            Kernel {
                data: vec![vec![1.0, -3.0, 7.0, -3.0, 1.0, 2.0, -9.0]],
                scale: 3.0,
            },
        ),
        (
            "column_of_four",
            Kernel {
                data: vec![vec![5.0], vec![-2.0], vec![9.0], vec![1.0]],
                scale: 7.0,
            },
        ),
        (
            "even_four_by_four",
            Kernel {
                data: vec![vec![1.0, 2.0, 2.0, 1.0]; 4],
                scale: 24.0,
            },
        ),
        (
            "identity",
            Kernel {
                data: vec![vec![1.0]],
                scale: 1.0,
            },
        ),
        (
            "wide_eleven",
            Kernel {
                data: vec![vec![1.0; 11]; 11],
                scale: 121.0,
            },
        ),
    ]
}

fn images() -> Vec<(String, Raster)> {
    let mut all = Vec::new();
    for (w, h) in [
        (1, 1),
        (1, 9),
        (2, 3),
        (5, 1),
        (7, 7),
        (31, 9),
        (32, 5),
        (33, 5),
        (65, 11),
        (97, 40),
    ] {
        for format in [PixelFormat::Gray8, PixelFormat::Rgb8, PixelFormat::Rgba8] {
            all.push((
                format!("noise {w}x{h} {format:?}"),
                noise(w, h, format, w * 31 + h),
            ));
        }
    }
    all.push(("flat 255".into(), flat(40, 12, PixelFormat::Rgb8, 255)));
    all.push(("flat 0".into(), flat(40, 12, PixelFormat::Rgb8, 0)));
    all.push(("checker gray".into(), checker(45, 13, PixelFormat::Gray8)));
    all.push(("checker rgb".into(), checker(45, 13, PixelFormat::Rgb8)));
    all
}

#[test]
#[cfg_attr(miri, ignore)]
fn issue_1901_fixed_u8_digest_equals_integer_path_over_the_wide_matrix() {
    for (kernel_name, kernel) in kernels() {
        for (image_name, image) in images() {
            let fixed = image.try_conv_u8_fixed(&kernel).unwrap();
            let reference = image.try_conv(&kernel, Precision::Integer).unwrap();
            assert_eq!(
                sha(&fixed),
                sha(&reference),
                "{kernel_name} on {image_name}"
            );
            assert_eq!(fixed.format(), reference.format());
            assert_eq!(fixed.xoffset(), reference.xoffset());
            assert_eq!(fixed.yoffset(), reference.yoffset());
        }
    }
}
