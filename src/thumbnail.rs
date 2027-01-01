use png::{BitDepth, ColorType, Encoder, EncodingError};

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

fn pack(indices: &[u8], width: usize, bits: usize) -> Vec<u8> {
    let per_byte = 8 / bits;
    indices
        .chunks(width)
        .flat_map(|row| {
            let mut bytes = vec![0u8; (width * bits).div_ceil(8)];
            for (x, &v) in row.iter().enumerate() {
                bytes[x / per_byte] |= v << (8 - bits * (x % per_byte + 1));
            }
            bytes
        })
        .collect()
}

fn encode_levels(
    coverage: &[u8],
    width: u32,
    height: u32,
    style: &ThumbnailStyle,
    levels: usize,
) -> Result<Vec<u8>, EncodingError> {
    let last = levels - 1;
    let index = |c: u8| match levels {
        2 => usize::from(c >= 128),
        256 => usize::from(c),
        _ => (usize::from(c) * last + 127) / 255,
    };
    let indices: Vec<u8> = coverage.iter().map(|&c| index(c) as u8).collect();
    let bits = match levels {
        2 => 1,
        16 => 4,
        _ => 8,
    };
    let depth = match bits {
        1 => BitDepth::One,
        4 => BitDepth::Four,
        _ => BitDepth::Eight,
    };
    let plain = *style == ThumbnailStyle::default();
    let (color, samples) = if plain {
        (
            ColorType::Grayscale,
            indices.iter().map(|&i| (last as u8) - i).collect(),
        )
    } else {
        (ColorType::Indexed, indices)
    };
    let packed = if bits == 8 {
        samples
    } else {
        pack(&samples, width as usize, bits)
    };
    let mut out = Vec::new();
    let mut encoder = Encoder::new(&mut out, width, height);
    encoder.set_color(color);
    encoder.set_depth(depth);
    if !plain {
        let palette: Vec<u8> = (0..levels)
            .flat_map(|j| {
                (0..3).map(move |k| {
                    let (p, i) = (i32::from(style.paper[k]), i32::from(style.ink[k]));
                    (f64::from(p) + f64::from(i - p) * j as f64 / last as f64).round() as u8
                })
            })
            .collect();
        encoder.set_palette(palette);
    }
    let mut writer = encoder.write_header()?;
    writer.write_image_data(&packed)?;
    writer.finish()?;
    Ok(out)
}

pub(crate) fn encode_coverage(
    coverage: &[u8],
    width: u32,
    height: u32,
    style: &ThumbnailStyle,
) -> Result<Vec<u8>, EncodingError> {
    if coverage.iter().all(|&c| c == 0 || c == 255) {
        return encode_levels(coverage, width, height, style, 2);
    }
    let four = encode_levels(coverage, width, height, style, 16)?;
    let eight = encode_levels(coverage, width, height, style, 256)?;
    Ok(if four.len() < eight.len() {
        four
    } else {
        eight
    })
}
