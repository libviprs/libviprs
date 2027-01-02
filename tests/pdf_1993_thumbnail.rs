#![cfg(all(feature = "pdfium", feature = "pvec-raster-thumbnail"))]

use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU32, Ordering};

use libviprs::pdf::{PdfError, render_page_pdfium, render_page_thumbnail};
use libviprs::thumbnail::ThumbnailStyle;
use lopdf::{Dictionary, Document, Object, Stream, dictionary};

#[allow(clippy::duplicate_mod)]
#[path = "common/pvec_bench.rs"]
mod pvec_bench;

const MIB: u64 = 1 << 20;
const WIDTHS: [u32; 5] = [64, 128, 256, 512, 1024];
const SHEET: (f64, f64) = (2592.0, 1728.0);
const DRAWING: &str =
    "40 w 200 200 m 2400 1500 l S 300 300 900 600 re f 0 0 1 rg 1500 900 400 400 re f";

struct Page {
    width: f64,
    height: f64,
    rotate: i64,
    content: String,
    image: Option<(u32, u32)>,
}

fn page(width: f64, height: f64, content: &str) -> Page {
    Page {
        width,
        height,
        rotate: 0,
        content: content.to_string(),
        image: None,
    }
}

fn gradient(w: u32, h: u32) -> Vec<u8> {
    (0..h)
        .flat_map(|y| {
            (0..w).flat_map(move |x| [(x / 16) as u8, (y / 16) as u8, ((x + y) / 32) as u8])
        })
        .collect()
}

fn build(pages: &[Page]) -> Document {
    let mut doc = Document::with_version("1.5");
    let pages_id = doc.new_object_id();
    let mut kids = Vec::new();
    for spec in pages {
        let mut content = Stream::new(Dictionary::new(), spec.content.clone().into_bytes());
        let _ = content.compress();
        let content_id = doc.add_object(content);
        let mut resources = Dictionary::new();
        if let Some((w, h)) = spec.image {
            let mut image = Stream::new(
                dictionary! {
                    "Type" => "XObject", "Subtype" => "Image", "Width" => i64::from(w),
                    "Height" => i64::from(h), "ColorSpace" => "DeviceRGB", "BitsPerComponent" => 8,
                },
                gradient(w, h),
            );
            let _ = image.compress();
            let image_id = doc.add_object(image);
            resources.set("XObject", dictionary! { "Im0" => image_id });
        }
        let page_id = doc.add_object(dictionary! {
            "Type" => "Page", "Parent" => pages_id,
            "MediaBox" => vec![0.into(), 0.into(), spec.width.into(), spec.height.into()],
            "Rotate" => spec.rotate,
            "Resources" => resources,
            "Contents" => content_id,
        });
        kids.push(Object::from(page_id));
    }
    let count = kids.len() as i64;
    doc.objects.insert(
        pages_id,
        dictionary! { "Type" => "Pages", "Kids" => kids, "Count" => count }.into(),
    );
    let catalog = doc.add_object(dictionary! { "Type" => "Catalog", "Pages" => pages_id });
    doc.trailer.set("Root", catalog);
    doc
}

struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Self {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let dir = std::env::temp_dir().join(format!(
            "pdf-1993-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn write_pdf(dir: &Scratch, tag: &str, pages: &[Page]) -> PathBuf {
    let path = dir.0.join(format!("{tag}.pdf"));
    let mut doc = build(pages);
    doc.save(&path).expect("the test PDF is written");
    path
}

fn sheet(dir: &Scratch, tag: &str) -> PathBuf {
    write_pdf(dir, tag, &[page(SHEET.0, SHEET.1, DRAWING)])
}

fn thumb(path: &Path, page: usize, width: u32) -> Vec<u8> {
    render_page_thumbnail(path, page, &ThumbnailStyle::default(), width)
        .unwrap_or_else(|e| panic!("a thumbnail of page {page} at {width}: {e}"))
}

struct Decoded {
    width: u32,
    height: u32,
    color: png::ColorType,
    luma: Vec<u8>,
}

fn decode(bytes: &[u8]) -> Decoded {
    let reader = png::Decoder::new(Cursor::new(bytes))
        .read_info()
        .expect("a PNG header");
    let info = reader.info();
    let color = info.color_type;
    let img = image::load_from_memory(bytes)
        .expect("it decodes")
        .to_luma8();
    Decoded {
        width: img.width(),
        height: img.height(),
        color,
        luma: img.into_raw(),
    }
}

fn ink(d: &Decoded) -> f64 {
    d.luma.iter().map(|&p| f64::from(255 - p)).sum::<f64>() / 255.0
}

fn ssim(a: &[f64], b: &[f64], width: usize, height: usize) -> f64 {
    let (c1, c2) = ((0.01f64 * 255.0).powi(2), (0.03f64 * 255.0).powi(2));
    let (mut total, mut windows) = (0.0, 0u32);
    for y in (0..height.saturating_sub(7)).step_by(8) {
        for x in (0..width.saturating_sub(7)).step_by(8) {
            let at = |s: &[f64]| -> Vec<f64> {
                (0..8)
                    .flat_map(|j| (0..8).map(move |i| (i, j)))
                    .map(|(i, j)| s[(y + j) * width + x + i])
                    .collect()
            };
            let (wa, wb) = (at(a), at(b));
            let mean = |w: &[f64]| w.iter().sum::<f64>() / 64.0;
            let (ma, mb) = (mean(&wa), mean(&wb));
            let va = wa.iter().map(|v| (v - ma).powi(2)).sum::<f64>() / 63.0;
            let vb = wb.iter().map(|v| (v - mb).powi(2)).sum::<f64>() / 63.0;
            let cov = wa
                .iter()
                .zip(&wb)
                .map(|(p, q)| (p - ma) * (q - mb))
                .sum::<f64>()
                / 63.0;
            total += ((2.0 * ma * mb + c1) * (2.0 * cov + c2))
                / ((ma * ma + mb * mb + c1) * (va + vb + c2));
            windows += 1;
        }
    }
    total / f64::from(windows.max(1))
}

#[test]
#[cfg_attr(miri, ignore)]
fn pdf_1993_thumbnail_is_at_the_asked_width_from_64_to_1024() {
    let dir = Scratch::new();
    let path = sheet(&dir, "widths");
    for width in WIDTHS {
        let d = decode(&thumb(&path, 1, width));
        let height = (f64::from(width) * SHEET.1 / SHEET.0).round() as u32;
        assert_eq!((d.width, d.height), (width, height), "at width {width}");
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn pdf_1993_thumbnail_is_grey_ink_on_paper_whatever_the_colours() {
    let dir = Scratch::new();
    let path = sheet(&dir, "grey");
    let d = decode(&thumb(&path, 1, 256));
    assert_eq!(
        d.color,
        png::ColorType::Grayscale,
        "the PNG is grey, not RGB"
    );
    let mut values: Vec<u8> = d.luma.clone();
    values.sort_unstable();
    values.dedup();
    assert!(values.len() >= 2, "one colour is not a picture");
    assert!(values.contains(&255), "there is paper");
    assert!(
        ink(&d) >= 0.001 * f64::from(d.width * d.height),
        "there is ink"
    );

    let plain = write_pdf(
        &dir,
        "grey-plain",
        &[page(SHEET.0, SHEET.1, &DRAWING.replace("0 0 1 rg", "0 g"))],
    );
    let dark = decode(&thumb(&plain, 1, 256));
    assert_eq!(dark.color, png::ColorType::Grayscale);
    assert!(
        ink(&dark) > ink(&d),
        "a blue block is a lighter grey than a black one"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn pdf_1993_a_page_with_no_content_is_paper_only() {
    let dir = Scratch::new();
    let path = write_pdf(&dir, "blank", &[page(SHEET.0, SHEET.1, "")]);
    for width in [64, 512] {
        let d = decode(&thumb(&path, 1, width));
        assert_eq!(d.width, width);
        assert!(
            d.luma.iter().all(|&p| p == 255),
            "every pixel is paper at {width}"
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn pdf_1993_the_page_index_picks_the_page() {
    let dir = Scratch::new();
    let path = write_pdf(
        &dir,
        "pages",
        &[
            page(400.0, 300.0, "20 w 0 150 m 400 150 l S"),
            page(400.0, 300.0, "150 0 100 300 re f"),
            page(400.0, 300.0, ""),
        ],
    );
    let (one, two, three) = (
        decode(&thumb(&path, 1, 200)),
        decode(&thumb(&path, 2, 200)),
        decode(&thumb(&path, 3, 200)),
    );
    assert_ne!(one.luma, two.luma, "pages 1 and 2 differ");
    assert!(ink(&one) > 0.0 && ink(&two) > ink(&one) * 2.0);
    assert!(three.luma.iter().all(|&p| p == 255), "page 3 is paper");
    for bad in [0, 4] {
        let err = render_page_thumbnail(&path, bad, &ThumbnailStyle::default(), 200)
            .expect_err("no such page");
        assert!(
            matches!(err, PdfError::PageOutOfRange { .. } | PdfError::Pdfium(_)),
            "page {bad}: {err:?}"
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn pdf_1993_a_rotated_page_turns_the_aspect_and_the_ink() {
    let dir = Scratch::new();
    let corner = "0 0 50 30 re f";
    for (rotate, top, left) in [(90, true, true), (270, false, false), (180, false, false)] {
        let mut spec = page(200.0, 100.0, corner);
        spec.rotate = rotate;
        let path = write_pdf(&dir, &format!("rot{rotate}"), &[spec]);
        let d = decode(&thumb(&path, 1, 100));
        if rotate == 180 {
            assert_eq!((d.width, d.height), (100, 50));
        } else {
            assert_eq!(
                (d.width, d.height),
                (100, 200),
                "a quarter turn swaps the sides"
            );
        }
        let (mut sx, mut sy, mut total) = (0.0, 0.0, 0.0);
        for (i, &p) in d.luma.iter().enumerate() {
            let c = f64::from(255 - p);
            sx += c * (i as u32 % d.width) as f64;
            sy += c * (i as u32 / d.width) as f64;
            total += c;
        }
        assert!(total > 0.0, "rotate {rotate} draws the ink");
        let (cx, cy) = (
            sx / total / f64::from(d.width),
            sy / total / f64::from(d.height),
        );
        if rotate == 180 {
            assert!(
                cx > 0.5 && cy < 0.5,
                "the lower left corner is now upper right: {cx} {cy}"
            );
        } else {
            assert_eq!(cx < 0.5, left, "rotate {rotate} x {cx}");
            assert_eq!(cy < 0.5, top, "rotate {rotate} y {cy}");
        }
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn pdf_1993_bad_files_are_typed_errors_not_panics() {
    let dir = Scratch::new();
    let style = ThumbnailStyle::default();
    let dir = Scratch::new();
    let junk = dir.0.join("junk.pdf");
    fs::write(&junk, b"%PDF-1.4\nthis is not a pdf at all\n").unwrap();
    let err = render_page_thumbnail(&junk, 1, &style, 128).expect_err("junk is refused");
    assert!(
        matches!(err, PdfError::Pdfium(_) | PdfError::Parse(_)),
        "{err:?}"
    );

    let empty = dir.0.join("empty.pdf");
    fs::write(&empty, b"").unwrap();
    assert!(render_page_thumbnail(&empty, 1, &style, 128).is_err());

    let missing = dir.0.join("missing.pdf");
    let err = render_page_thumbnail(&missing, 1, &style, 128).expect_err("no such file");
    assert!(
        matches!(err, PdfError::Io(_) | PdfError::Pdfium(_)),
        "{err:?}"
    );

    let whole = sheet(&dir, "whole");
    let bytes = fs::read(&whole).unwrap();
    let cut = dir.0.join("cut.pdf");
    fs::write(&cut, &bytes[..bytes.len() / 2]).unwrap();
    let _ = render_page_thumbnail(&cut, 1, &style, 128);

    let mut doc = build(&[page(100.0, 100.0, "0 0 50 50 re f")]);
    let id = Object::String(
        b"0123456789abcdef".to_vec(),
        lopdf::StringFormat::Hexadecimal,
    );
    doc.trailer.set("ID", Object::Array(vec![id.clone(), id]));
    let state = lopdf::EncryptionState::try_from(lopdf::EncryptionVersion::V2 {
        document: &doc,
        owner_password: "owner",
        user_password: "secret",
        key_length: 128,
        permissions: lopdf::Permissions::all(),
    })
    .expect("an RC4 encryption state");
    doc.encrypt(&state).expect("encrypts");
    let locked = dir.0.join("locked.pdf");
    doc.save(&locked).unwrap();
    let err = render_page_thumbnail(&locked, 1, &style, 128).expect_err("a password is needed");
    assert!(matches!(err, PdfError::PasswordRequired), "{err:?}");
}

#[test]
#[cfg_attr(miri, ignore)]
fn pdf_1993_zero_and_oversized_widths_are_typed_errors() {
    let dir = Scratch::new();
    let path = sheet(&dir, "caps");
    let style = ThumbnailStyle::default();
    let zero = render_page_thumbnail(&path, 1, &style, 0).expect_err("zero width");
    assert!(matches!(zero, PdfError::ThumbnailZeroWidth), "{zero:?}");
    for width in [4097, 100_000, u32::MAX] {
        let err = render_page_thumbnail(&path, 1, &style, width).expect_err("over the side cap");
        assert!(
            matches!(err, PdfError::ThumbnailTooLarge { max: 4096, .. }),
            "{width}: {err:?}"
        );
    }
    let tall = write_pdf(&dir, "tall", &[page(10.0, 20_000.0, "0 0 5 5 re f")]);
    let d = decode(&thumb(&tall, 1, 64));
    assert_eq!(d.height, 4096, "a tall page is scaled to the side limit");
    assert_eq!(d.width, 2, "and comes back narrower than the width asked");
    assert!(ink(&d) > 0.0);
    let tall_wide =
        render_page_thumbnail(&tall, 1, &style, 4097).expect_err("a width over the cap");
    assert!(matches!(
        tall_wide,
        PdfError::ThumbnailTooLarge { max: 4096, .. }
    ));
}

#[test]
#[cfg_attr(miri, ignore)]
fn pdf_1993_png_is_smaller_than_the_rgb_one() {
    let dir = Scratch::new();
    let path = sheet(&dir, "smaller");
    let grey = thumb(&path, 1, 288).len();
    let raster = render_page_pdfium(&path, 1, 8).expect("the RGB render");
    let mut rgb = Vec::new();
    image::RgbaImage::from_raw(raster.width(), raster.height(), raster.data().to_vec())
        .map(image::DynamicImage::ImageRgba8)
        .unwrap()
        .to_rgb8()
        .write_to(&mut Cursor::new(&mut rgb), image::ImageFormat::Png)
        .unwrap();
    assert!(raster.width() >= 280 && raster.width() <= 296);
    assert!(
        grey * 2 < rgb.len(),
        "grey {grey} against rgb {}",
        rgb.len()
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn pdf_1993_ink_and_paper_are_parameters() {
    let dir = Scratch::new();
    let path = sheet(&dir, "style");
    let style = ThumbnailStyle {
        ink: [10, 40, 120],
        paper: [250, 240, 200],
    };
    let bytes = render_page_thumbnail(&path, 1, &style, 256).expect("a styled thumbnail");
    let decoder = png::Decoder::new(Cursor::new(&bytes[..]))
        .read_info()
        .unwrap();
    let info = decoder.info();
    assert_eq!(info.color_type, png::ColorType::Indexed);
    let palette = info.palette.as_ref().expect("a palette").to_vec();
    assert_eq!(&palette[..3], &style.paper, "index 0 is paper");
    assert_eq!(
        &palette[palette.len() - 3..],
        &style.ink,
        "the last entry is ink"
    );
    let plain = thumb(&path, 1, 256);
    let (a, b) = (decode(&bytes), decode(&plain));
    assert_eq!(a.width, b.width);
    assert_eq!(decode(&plain).color, png::ColorType::Grayscale);
}

#[test]
#[cfg_attr(miri, ignore)]
fn pdf_1993_matches_the_supersampled_reference() {
    let dir = Scratch::new();
    let drawing = "12 w 20 20 m 270 170 l S 40 40 90 60 re f 3 w 150 30 100 80 re S 0.5 w 0 100 m 288 100 l S";
    for content in [
        drawing,
        "0.4 g 100 20 150 150 re f 0 g 2 w 10 10 m 10 180 l 278 180 l S",
    ] {
        let path = write_pdf(&dir, "ref", &[page(288.0, 192.0, content)]);
        let small = decode(&thumb(&path, 1, 288));
        let big = render_page_pdfium(&path, 1, 288).expect("the 4x render");
        assert_eq!((big.width(), big.height()), (1152, 768));
        let bands = big.bands() as usize;
        let reference: Vec<f64> = (0..192usize)
            .flat_map(|y| (0..288usize).map(move |x| (x, y)))
            .map(|(x, y)| {
                let sum: f64 = (0..4)
                    .flat_map(|j| (0..4).map(move |i| (i, j)))
                    .map(|(i, j)| {
                        let at = ((y * 4 + j) * 1152 + x * 4 + i) * bands;
                        let d = big.data();
                        (f64::from(d[at]) + f64::from(d[at + 1]) + f64::from(d[at + 2])) / 3.0
                    })
                    .sum();
                255.0 - sum / 16.0
            })
            .collect();
        let coverage: Vec<f64> = small.luma.iter().map(|&p| f64::from(255 - p)).collect();
        let score = ssim(&coverage, &reference, 288, 192);
        let ratio = coverage.iter().sum::<f64>() / reference.iter().sum::<f64>();
        assert!(score >= 0.92, "SSIM {score}");
        assert!((0.85..=1.15).contains(&ratio), "ink ratio {ratio}");
    }
}

fn vm_kib(key: &str) -> u64 {
    let status = fs::read_to_string("/proc/self/status").unwrap();
    status
        .lines()
        .find_map(|l| l.strip_prefix(key))
        .and_then(|l| l.split_whitespace().next())
        .and_then(|v| v.parse().ok())
        .unwrap()
}

#[test]
#[cfg_attr(miri, ignore)]
fn pdf_1993_peak_child() {
    let (Ok(file), Ok(width), Ok(mode)) = (
        std::env::var("PDF_1993_FILE"),
        std::env::var("PDF_1993_WIDTH"),
        std::env::var("PDF_1993_MODE"),
    ) else {
        return;
    };
    let dir = Scratch::new();
    let warm = write_pdf(&dir, "warm", &[page(100.0, 100.0, "0 0 5 5 re f")]);
    render_page_pdfium(&warm, 1, 72).expect("the library loads");
    let file = PathBuf::from(file);
    assert!(pvec_bench::reset_peak_rss(), "the peak can be reset here");
    let floor = vm_kib("VmRSS:") * 1024;
    let width: u32 = width.parse().unwrap();
    if mode == "before" {
        let dpi = (f64::from(width) * 72.0 / SHEET.0).ceil().max(1.0) as u32;
        render_page_pdfium(&file, 1, dpi).expect("today's render");
    } else {
        thumb(&file, 1, width);
    }
    println!(
        "PEAK={}",
        pvec_bench::peak_rss().expect("VmHWM").saturating_sub(floor)
    );
}

fn child_peak(file: &Path, width: u32, mode: &str) -> u64 {
    let out = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "pdf_1993_peak_child",
            "--nocapture",
            "--test-threads=1",
        ])
        .env("PDF_1993_FILE", file)
        .env("PDF_1993_WIDTH", width.to_string())
        .env("PDF_1993_MODE", mode)
        .output()
        .unwrap();
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "the child ran: {text}{}",
        String::from_utf8_lossy(&out.stderr)
    );
    text.lines()
        .find_map(|l| l.split_once("PEAK=").map(|(_, v)| v.trim()))
        .expect("the child printed its peak")
        .parse()
        .unwrap()
}

#[test]
#[cfg_attr(miri, ignore)]
fn pdf_1993_the_peak_follows_the_width_not_the_page() {
    let dir = Scratch::new();
    if !cfg!(target_os = "linux") {
        return;
    }
    let small = write_pdf(
        &dir,
        "peak-small",
        &[page(612.0, 792.0, "20 w 0 0 m 612 792 l S")],
    );
    let vast = write_pdf(
        &dir,
        "peak-vast",
        &[page(14_400.0, 14_400.0, "400 w 0 0 m 14400 14400 l S")],
    );
    let (a, b) = (
        child_peak(&small, 128, "thumb"),
        child_peak(&vast, 128, "thumb"),
    );
    assert!(
        a.abs_diff(b) < 8 * MIB,
        "{} MiB for a letter page, {} MiB for a 200 inch page",
        a / MIB,
        b / MIB
    );
    assert!(
        b < 32 * MIB,
        "a 128 px thumbnail of a vector page costs {} MiB",
        b / MIB
    );
    let big = child_peak(&vast, 1024, "thumb");
    assert!(
        big < 64 * MIB,
        "a 1024 px thumbnail costs {} MiB",
        big / MIB
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn pdf_1993_an_image_page_costs_no_more_than_the_lightest_render_today() {
    let dir = Scratch::new();
    if !cfg!(target_os = "linux") {
        return;
    }
    let mut spec = page(
        SHEET.0,
        SHEET.1,
        "q 2592 0 0 1728 0 0 cm /Im0 Do Q 40 w 200 200 m 2400 1500 l S",
    );
    spec.image = Some((6000, 4000));
    let path = write_pdf(&dir, "peak-image", &[spec]);
    let (after, before) = (
        child_peak(&path, 128, "thumb"),
        child_peak(&path, 128, "before"),
    );
    assert!(
        after < before + 8 * MIB,
        "the thumbnail peaks at {} MiB and today's render at {} MiB",
        after / MIB,
        before / MIB
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn pdf_1993_only_the_page_asked_for_is_read() {
    let dir = Scratch::new();
    if !cfg!(target_os = "linux") {
        return;
    }
    let heavy: String = (0..30_000)
        .map(|i| {
            format!(
                "{} {} m {} {} l ",
                i % 500,
                i % 300,
                (i * 7) % 500,
                (i * 3) % 300
            )
        })
        .collect::<String>()
        + "S";
    let light = page(500.0, 300.0, "10 w 0 0 m 500 300 l S");
    let mut pages = vec![page(500.0, 300.0, "10 w 0 0 m 500 300 l S")];
    pages.extend((0..59).map(|_| page(500.0, 300.0, &heavy)));
    let (many, one) = (
        write_pdf(&dir, "sixty", &pages),
        write_pdf(&dir, "single", &[light]),
    );
    assert_eq!(
        thumb(&many, 1, 128),
        thumb(&one, 1, 128),
        "page 1 is the same picture"
    );
    let (a, b) = (
        child_peak(&many, 128, "thumb"),
        child_peak(&one, 128, "thumb"),
    );
    assert!(
        a.saturating_sub(b) < 16 * MIB,
        "{} MiB with 60 pages, {} MiB with one",
        a / MIB,
        b / MIB
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn pdf_1993_blueprint_mix_at_128_stays_under_a_quarter_of_a_gibibyte() {
    let dir = Scratch::new();
    let Ok(file) = std::env::var("LIBVIPRS_BLUEPRINT_MIX") else {
        return;
    };
    if !cfg!(target_os = "linux") {
        return;
    }
    let file = PathBuf::from(file);
    for width in [64, 128, 1024] {
        let d = decode(&thumb(&file, 1, width));
        assert_eq!(d.width, width);
        assert!(ink(&d) > 0.0);
    }
    let peak = child_peak(&file, 128, "thumb");
    assert!(
        peak < 256 * MIB,
        "blueprint-mix.pdf at 128 px peaks at {} MiB",
        peak / MIB
    );
}
