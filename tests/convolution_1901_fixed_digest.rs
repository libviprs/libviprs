use libviprs::{Kernel, PixelFormat, Precision, Raster};
use sha2::{Digest, Sha256};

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
fn issue_1901_fixed_u8_digest_is_pinned_over_the_wide_matrix() {
    const PINNED_KERNEL_DIGESTS: [&str; 11] = [
        "bb4b8d9cc03cf25a6d90c7107df2adb0cd52072d4d1e7826e886da80c36914b2",
        "d2ca795375f30840976278a9e43500ebee1b9f6a35582f1369698db76010c8d4",
        "bedca412d5b70b44fdbd73fb33aa23d1ff2a9dc3b822d615e3fa11dab7e72955",
        "a3e2876f2e86822a00aed02e7c2d821845420890d3be804b259b69c3d95dc3bb",
        "d2ca795375f30840976278a9e43500ebee1b9f6a35582f1369698db76010c8d4",
        "bf97c25216d0e5b056e9651bd8028274a14b85100f2ac2ab2f2c59b7f7ff78f4",
        "d75e2d2fcdc83208876d704c8aaec81764aa0d8a391ef723ae18a1cf1ff1898b",
        "c6ea32c57ba2f666b145c0b80c0e4d3d787c98b59648a6c6b1a783bc89d04ddc",
        "4b8864b76e8529b74f44eda4b60b3674355fcc54ee629a9bce63e39387fc9272",
        "71b536fbee30aaa4275165bfc388d4a4f23a5e5ed05d199c8ee876221f94d6f8",
        "4f475eb4411e9f5135f4600154c3c059d606479a80aa6aa25f26a0f27a3a44bb",
    ];
    let images = images();
    let all = kernels();
    assert_eq!(all.len(), PINNED_KERNEL_DIGESTS.len());
    let actual: Vec<String> = all
        .iter()
        .map(|(kernel_name, kernel)| {
            let mut hasher = Sha256::new();
            for (image_name, image) in &images {
                let out = image.try_conv(kernel, Precision::Integer).unwrap();
                assert_eq!(
                    out.format(),
                    image.format(),
                    "{kernel_name} on {image_name}"
                );
                hasher.update(out.data());
                hasher.update([out.xoffset() as u8, out.yoffset() as u8]);
            }
            hasher
                .finalize()
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect()
        })
        .collect();
    assert_eq!(actual, PINNED_KERNEL_DIGESTS);
}
