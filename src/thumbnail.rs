use image::codecs::png::PngEncoder;
use image::{ExtendedColorType, ImageEncoder};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ThumbnailStyle {
    pub ink: [u8; 3],
    pub paper: [u8; 3],
}

impl Default for ThumbnailStyle {
    fn default() -> Self {
        Self {
            ink: [0, 0, 0],
            paper: [255, 255, 255],
        }
    }
}

pub const MAX_THUMBNAIL_SIDE: u32 = 4096;

pub(crate) fn encode_coverage(
    coverage: &[u8],
    width: u32,
    height: u32,
    style: &ThumbnailStyle,
) -> Result<Vec<u8>, image::ImageError> {
    let blend = |c: u8, k: usize| {
        let (p, i) = (u32::from(style.paper[k]), u32::from(style.ink[k]));
        ((p * (255 - u32::from(c)) + i * u32::from(c) + 127) / 255) as u8
    };
    let rgb: Vec<u8> = coverage
        .iter()
        .flat_map(|&c| [blend(c, 0), blend(c, 1), blend(c, 2)])
        .collect();
    let mut png = Vec::new();
    PngEncoder::new(&mut png).write_image(&rgb, width, height, ExtendedColorType::Rgb8)?;
    Ok(png)
}
