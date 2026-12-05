//! Issue #1738: the image files of a plot are read through a bounded loader, with the `plot-file-*`
//! codes of the CTB and the PC3, and the images directory can be a stored default. Everything is built
//! in memory; nothing private is read. Needs `--features pvec-convert`.

#![cfg(feature = "pvec-convert")]

use std::fs;
use std::io::Cursor;
use std::path::PathBuf;

use libviprs::cad::plot_defaults::{self, PlotDefaultFile, PlotDefaultsError};
use libviprs::cad::plot_files::{
    MAX_PLOT_IMAGE_BYTES, MAX_PLOT_IMAGE_PIXELS, MAX_PLOT_IMAGES_TOTAL_PIXELS, PlotFileError,
    PlotImageBudget,
};

fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for b in data {
        crc ^= u32::from(*b);
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

/// A real 1 x 1 PNG whose header says it is `w` by `h`, so the declared size is what is checked.
fn png_declaring(w: u32, h: u32) -> Vec<u8> {
    let mut out = Vec::new();
    image::RgbImage::new(1, 1)
        .write_to(&mut Cursor::new(&mut out), image::ImageFormat::Png)
        .unwrap();
    // The IHDR body is at 16..29, its CRC at 29..33.
    out[16..20].copy_from_slice(&w.to_be_bytes());
    out[20..24].copy_from_slice(&h.to_be_bytes());
    let crc = crc32(&out[12..29]);
    out[29..33].copy_from_slice(&crc.to_be_bytes());
    out
}

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("libviprs-1738-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn issue_1738_a_png_is_accepted_and_its_declared_size_is_returned() {
    let mut budget = PlotImageBudget::new();
    assert_eq!(budget.load(&png_declaring(300, 200)).unwrap(), (300, 200));
}

#[test]
fn issue_1738_a_file_over_the_byte_cap_is_plot_file_too_large() {
    let mut budget = PlotImageBudget::new();
    let err = budget
        .load(&vec![0u8; MAX_PLOT_IMAGE_BYTES + 1])
        .unwrap_err();
    assert_eq!(err.code(), "plot-file-too-large", "{err:?}");
}

#[test]
fn issue_1738_bytes_that_are_no_image_are_plot_file_unrecognised() {
    let mut budget = PlotImageBudget::new();
    let err = budget.load(b"not an image at all").unwrap_err();
    assert_eq!(err, PlotFileError::Unrecognised);
    assert_eq!(err.code(), "plot-file-unrecognised");
}

#[test]
fn issue_1738_an_image_over_the_pixel_cap_is_refused_before_it_is_decoded() {
    let mut budget = PlotImageBudget::new();
    let side = 8192; // 64 Mi pixels is 8192 x 8192, one more row is over
    let err = budget.load(&png_declaring(side, side + 1)).unwrap_err();
    assert_eq!(err.code(), "plot-file-too-many-pixels", "{err:?}");
    assert!(u64::from(side) * u64::from(side) <= MAX_PLOT_IMAGE_PIXELS);
}

#[test]
fn issue_1738_the_pixels_of_all_the_images_are_held_to_a_total() {
    let mut budget = PlotImageBudget::new();
    let each = png_declaring(8000, 7000); // 56 M pixels, five of them pass 256 Mi
    let mut accepted = 0u64;
    let err = loop {
        match budget.load(&each) {
            Ok(_) => accepted += 56_000_000,
            Err(e) => break e,
        }
        assert!(
            accepted <= MAX_PLOT_IMAGES_TOTAL_PIXELS,
            "the total never passes its cap"
        );
    };
    assert_eq!(err.code(), "plot-file-too-many-pixels");
    assert_eq!(accepted, 4 * 56_000_000);
}

#[test]
fn issue_1738_a_refused_image_charges_nothing() {
    let mut budget = PlotImageBudget::new();
    for _ in 0..3 {
        budget.load(b"junk").unwrap_err();
    }
    assert!(budget.load(&png_declaring(8000, 7000)).is_ok());
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1738_the_images_directory_is_a_stored_default_by_its_absolute_path() {
    let config = scratch("config");
    let images = scratch("images");
    plot_defaults::store(
        &config,
        PlotDefaultFile::Images,
        images.to_string_lossy().as_bytes(),
    )
    .unwrap();
    let loaded = plot_defaults::load(&config, PlotDefaultFile::Images)
        .unwrap()
        .unwrap();
    assert_eq!(
        loaded,
        images.canonicalize().unwrap().to_string_lossy().as_bytes()
    );
    assert!(plot_defaults::clear(&config, PlotDefaultFile::Images).unwrap());
    assert!(
        plot_defaults::load(&config, PlotDefaultFile::Images)
            .unwrap()
            .is_none()
    );
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1738_a_relative_or_nul_path_is_not_stored_as_the_images_default() {
    let config = scratch("config-bad");
    for bad in [&b"relative/dir"[..], b"/with\0nul", b"", &vec![b'/'; 5000]] {
        let err = plot_defaults::store(&config, PlotDefaultFile::Images, bad).unwrap_err();
        assert!(
            matches!(
                err,
                PlotDefaultsError::Unreadable(_) | PlotDefaultsError::Io(_)
            ),
            "{err:?}"
        );
        assert!(
            plot_defaults::load(&config, PlotDefaultFile::Images)
                .unwrap()
                .is_none()
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1738_the_stored_images_dir_is_its_canonical_path() {
    let config = scratch("config-canon");
    let images = scratch("images-canon");
    let sub = images.join("a");
    fs::create_dir_all(&sub).unwrap();
    // The same directory spelled with a dot-dot and a trailing slash.
    let spelled = format!("{}/a/../a/", images.display());
    plot_defaults::store(&config, PlotDefaultFile::Images, spelled.as_bytes()).unwrap();
    let loaded = plot_defaults::load(&config, PlotDefaultFile::Images)
        .unwrap()
        .unwrap();
    assert_eq!(
        loaded,
        sub.canonicalize().unwrap().to_string_lossy().as_bytes(),
        "the stored text is the resolved path, not the spelling"
    );
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1738_a_missing_or_file_path_is_not_stored_as_the_images_default() {
    let config = scratch("config-notdir");
    let dir = scratch("notdir");
    let file = dir.join("f.txt");
    fs::write(&file, b"x").unwrap();
    for bad in [dir.join("absent"), file] {
        let err = plot_defaults::store(
            &config,
            PlotDefaultFile::Images,
            bad.to_string_lossy().as_bytes(),
        )
        .unwrap_err();
        assert_eq!(err.code(), "plot-default-unreadable", "{err:?}");
    }
    assert!(
        plot_defaults::load(&config, PlotDefaultFile::Images)
            .unwrap()
            .is_none()
    );
}

#[test]
#[cfg_attr(miri, ignore)] // reaches the filesystem, which Miri isolation blocks
fn issue_1738_a_stored_images_dir_that_is_now_a_file_is_unreadable() {
    let config = scratch("config-now-file");
    let images = scratch("images-now-file");
    plot_defaults::store(
        &config,
        PlotDefaultFile::Images,
        images.to_string_lossy().as_bytes(),
    )
    .unwrap();
    fs::remove_dir_all(&images).unwrap();
    fs::write(&images, b"not a directory").unwrap();
    let err = plot_defaults::load(&config, PlotDefaultFile::Images).unwrap_err();
    assert_eq!(err.code(), "plot-default-unreadable", "{err:?}");
}
