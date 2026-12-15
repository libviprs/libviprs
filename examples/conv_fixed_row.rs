use libviprs::{Kernel, PixelFormat, Precision, Raster};
use std::time::Instant;

fn median_ms(mut run: impl FnMut() -> Raster) -> f64 {
    run();
    let mut samples: Vec<f64> = (0..9)
        .map(|_| {
            let start = Instant::now();
            std::hint::black_box(run());
            start.elapsed().as_secs_f64() * 1000.0
        })
        .collect();
    samples.sort_by(f64::total_cmp);
    samples[samples.len() / 2]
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
        let integer = median_ms(|| image.conv(&kernel, Precision::Integer));
        let fixed = median_ms(|| image.try_conv_u8_fixed(&kernel).unwrap());
        println!(
            "{name} integer_ms={integer:.1} fixed_ms={fixed:.1} ratio={:.2}",
            integer / fixed
        );
    }
}

pub fn write_document(
    _image: &Raster,
    _results: &[(String, Vec<f64>, Vec<f64>)],
) -> Option<std::path::PathBuf> {
    None
}
