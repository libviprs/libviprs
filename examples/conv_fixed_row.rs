#[allow(clippy::duplicate_mod)]
#[path = "../tests/common/bench_run.rs"]
mod bench_run;

use libviprs::{Kernel, PixelFormat, Precision, Raster};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::time::Instant;

fn samples_ms(mut run: impl FnMut() -> Raster) -> Vec<f64> {
    run();
    (0..9)
        .map(|_| {
            let start = Instant::now();
            std::hint::black_box(run());
            start.elapsed().as_secs_f64() * 1000.0
        })
        .collect()
}

fn median(samples: &[f64]) -> f64 {
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted[sorted.len() / 2]
}

pub fn write_document(
    image: &Raster,
    results: &[(String, Vec<f64>)],
) -> Option<std::path::PathBuf> {
    let digest = format!("sha256:{}", bench_run::hex(&Sha256::digest(image.data())));
    let id = format!(
        "libviprs.conv-fixed/rgb8-{}x{}-lcg",
        image.width(),
        image.height()
    );
    let fixtures = vec![(id, digest)];
    let mut rows = Vec::new();
    for (kernel, samples) in results {
        let cell = json!({
            "kernel": kernel,
            "width": image.width(),
            "height": image.height(),
            "format": "Rgb8",
        });
        rows.push(bench_run::sampled_row(
            "conv_ms", "time", "ms", samples, cell,
        ));
    }
    bench_run::Run::begin(
        "libviprs.conv-fixed",
        "conv-fixed-row",
        "examples/conv_fixed_row.rs",
        fixtures,
        1,
        9,
    )
    .write(rows)
    .expect("the bench-run document is written")
}

fn main() {
    let (w, h) = (4096u32, 4096u32);
    let mut state = 0x2545_f491u32;
    let data: Vec<u8> = (0..w * h * 3)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 24) as u8
        })
        .collect();
    let image = Raster::new(w, h, PixelFormat::Rgb8, data).unwrap();
    let mut results = Vec::new();
    for (name, kernel) in [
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
    ] {
        let samples = samples_ms(|| image.conv(&kernel, Precision::Integer));
        println!("{name} conv_ms={:.1}", median(&samples));
        results.push((name.to_string(), samples));
    }
    write_document(&image, &results);
}
