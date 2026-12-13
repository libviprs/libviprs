use std::path::Path;

#[cfg(feature = "jxl")]
use std::num::NonZeroU16;

#[cfg(feature = "jxl")]
use jxl_oxide::{AllocTracker, AuxBoxData, InitializeResult, JxlImage};
use thiserror::Error;
#[cfg(feature = "jxl")]
use zune_core::bit_depth::BitDepth;
#[cfg(feature = "jxl")]
use zune_core::colorspace::ColorSpace;
#[cfg(feature = "jxl")]
use zune_core::options::EncoderOptions;
#[cfg(feature = "jxl")]
use zune_jpegxl::JxlSimpleEncoder;

use crate::codec::EncodeError;
#[cfg(feature = "jxl")]
use crate::conversion::Interpretation;
#[cfg(feature = "jxl")]
use crate::frames::{FrameDelay, LoopCount};
#[cfg(feature = "jxl")]
use crate::imageio::MetadataValue;
use crate::imageio::SaveError;
#[cfg(feature = "jxl")]
use crate::pixel::PixelFormat;
use crate::pixel::SampleKind;
#[cfg(feature = "jxl")]
use crate::raster::buffer_len;
use crate::raster::{Raster, RasterError};
#[cfg(feature = "jxl")]
use crate::source::resolve_page_range;
use crate::source::{DecodeLimits, SourceError};

pub const MIN_DIMENSION: u32 = 2;

#[cfg(feature = "jxl")]
const EXIF_PREFIX: &[u8] = b"Exif\0\0";

#[derive(Debug, Error)]
#[non_exhaustive]
pub enum JxlError {
    #[error("jxl: JPEG XL decoding is not available in this build (enable the `jxl` feature)")]
    FeatureNotEnabled,
    #[error("jxl: {message}")]
    Decode { message: String },
    #[error("jxl: this build has no JPEG XL sample stream for {kind:?} samples")]
    UnsupportedSampleKind { kind: SampleKind },
    #[error("jxl: the stream ended early, before {expected}")]
    Truncated { expected: &'static str },
    #[error(
        "jxl: this build cannot decode a {pixel_format} JPEG XL: converting the inks \
         needs an ICC transform and no ColorManagementSystem is installed on the \
         decoder, so jxl-oxide's default NullCms refuses one; carrying them through \
         untouched needs a CMYK route into `crate::colour`, which this loader does \
         not have yet"
    )]
    CmykNotSupported { pixel_format: String },
    #[error(
        "jxl: a JPEG XL with {channels} channels has no raster carrier; a raster holds 1 to {max} bands"
    )]
    UnsupportedChannelCount { channels: u32, max: u32 },
    #[error(
        "jxl: the header declared {declared} channels and the rendered frame carries {rendered}"
    )]
    ChannelCountMismatch { declared: u32, rendered: u32 },
    #[error(
        "jxl: the decoder's allocation tracker refused a buffer against the \
         {max_alloc_bytes}-byte decode allocation budget; raise \
         DecodeLimits::max_alloc_bytes"
    )]
    DecoderAllocLimitExceeded { max_alloc_bytes: u64 },
    #[error("jxl: animation rate {tps_numerator}/{tps_denominator} is not a rate")]
    BadAnimationRate {
        tps_numerator: u32,
        tps_denominator: u32,
    },
    #[error("jxl: the decoder counted keyframe {index} and cannot describe it")]
    FrameHeaderMissing { index: u32 },
    #[error(transparent)]
    Raster(#[from] RasterError),
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Compression {
    #[default]
    Lossless,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct SaveOptions {
    pub compression: Compression,
}

impl SaveOptions {
    #[must_use]
    pub fn with_compression(mut self, compression: Compression) -> Self {
        self.compression = compression;
        self
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct LoadOptions {
    pub page: u32,
    pub n: i32,
}

impl Default for LoadOptions {
    fn default() -> Self {
        Self { page: 0, n: 1 }
    }
}

impl LoadOptions {
    #[must_use]
    pub fn with_page(mut self, page: u32) -> Self {
        self.page = page;
        self
    }

    #[must_use]
    pub fn with_n(mut self, n: i32) -> Self {
        self.n = n;
        self
    }
}

pub fn decode_jxl(bytes: &[u8], limits: DecodeLimits) -> Result<Raster, SourceError> {
    decode_jxl_with(bytes, limits, LoadOptions::default())
}

pub fn decode_jxl_with(
    bytes: &[u8],
    limits: DecodeLimits,
    options: LoadOptions,
) -> Result<Raster, SourceError> {
    decode(bytes, limits, options)
}

#[cfg(feature = "jxl")]
fn decode(bytes: &[u8], limits: DecodeLimits, options: LoadOptions) -> Result<Raster, SourceError> {
    let tracker =
        AllocTracker::with_limit(usize::try_from(limits.max_alloc_bytes).unwrap_or(usize::MAX));
    let mut uninit = JxlImage::builder().alloc_tracker(tracker).build_uninit();

    let consumed = uninit
        .feed_bytes(bytes)
        .map_err(|e| decode_error(e, limits))?;
    let mut image = match uninit.try_init().map_err(|e| decode_error(e, limits))? {
        InitializeResult::Initialized(image) => image,
        InitializeResult::NeedMoreData(_) => {
            return Err(JxlError::Truncated {
                expected: "the end of the image header",
            }
            .into());
        }
    };

    let (width, height) = (image.width(), image.height());
    limits.check_coord(width, height)?;
    limits.check_pixels(width, height)?;

    let jxl_format = image.pixel_format();
    check_colour_space(jxl_format)?;

    let metadata = &image.image_header().metadata;
    let bits_per_sample = metadata.bit_depth.bits_per_sample();
    let is_float = is_float_sample(metadata.bit_depth)
        || metadata
            .ec_info
            .iter()
            .any(|ec| ec.is_alpha() && is_float_sample(ec.bit_depth));
    let bands = u32::try_from(jxl_format.channels()).unwrap_or(u32::MAX);
    let format = carrier(bands, is_float, bits_per_sample)?;

    limits.check_image_alloc(
        "JPEG XL frame buffer",
        width,
        height,
        u64::from(bands),
        format.kind().bytes() as u64,
    )?;
    let samples = buffer_len(width, height, bands as usize).map_err(JxlError::Raster)?;

    image
        .feed_bytes(&bytes[consumed..])
        .map_err(|e| decode_error(e, limits))?;
    image.finalize().map_err(|e| decode_error(e, limits))?;
    if image.num_loaded_keyframes() == 0 {
        return Err(JxlError::Truncated {
            expected: "the first complete frame",
        }
        .into());
    }

    let file_pages = u32::try_from(image.num_loaded_keyframes()).unwrap_or(u32::MAX);
    let pages = resolve_page_range("jxl", options.page, options.n, file_pages)?;
    let loaded = pages.end - pages.start;

    let roll_height = u32::try_from(u64::from(height) * u64::from(loaded)).unwrap_or(u32::MAX);
    limits.check_coord(width, roll_height)?;
    limits.check_pixels(width, roll_height)?;
    limits.check_image_alloc(
        "JPEG XL frame buffer",
        width,
        roll_height,
        u64::from(bands),
        format.kind().bytes() as u64,
    )?;

    let icc = image.rendered_icc();
    let exif = exif_blob(&image);
    let xmp = match image.aux_boxes().first_xml() {
        AuxBoxData::Data(x) => Some(x.to_vec()),
        _ => None,
    };

    let per_frame: Option<Vec<Option<FrameDelay>>> = image
        .image_header()
        .metadata
        .animation
        .as_ref()
        .map(|animation| {
            (0..file_pages)
                .map(|index| {
                    let header = image
                        .frame_header(index as usize)
                        .ok_or(JxlError::FrameHeaderMissing { index })?;
                    frame_millis(
                        header.duration,
                        animation.tps_numerator,
                        animation.tps_denominator,
                    )
                })
                .collect::<Result<Vec<_>, JxlError>>()
        })
        .transpose()?;
    let plays = image
        .image_header()
        .metadata
        .animation
        .as_ref()
        .map(|animation| LoopCount::from_plays(animation.num_loops));
    let animated = per_frame
        .as_ref()
        .is_some_and(|delays| delays.iter().any(Option::is_some));

    let kind = format.kind();
    let sample_bytes = kind.bytes();
    let frame_bytes =
        samples
            .checked_mul(sample_bytes)
            .ok_or(SourceError::DimensionLimitExceeded {
                width,
                height: roll_height,
                max_pixels: limits.max_pixels,
            })?;
    let roll_bytes =
        frame_bytes
            .checked_mul(loaded as usize)
            .ok_or(SourceError::DimensionLimitExceeded {
                width,
                height: roll_height,
                max_pixels: limits.max_pixels,
            })?;
    let mut data = vec![0u8; roll_bytes];
    let mut scratch16 = Vec::new();
    let mut scratch32 = Vec::new();
    for (slot, index) in pages.clone().enumerate() {
        let offset = slot * frame_bytes;
        let render = image
            .render_frame(index as usize)
            .map_err(|e| decode_error(e, limits))?;
        let mut stream = render.stream();
        check_channel_count(bands, stream.channels())?;
        match kind {
            SampleKind::U8 => {
                stream.write_to_buffer(&mut data[offset..offset + frame_bytes]);
            }
            SampleKind::U16 => {
                scratch16.clear();
                scratch16.resize(samples, 0u16);
                stream.write_to_buffer(&mut scratch16);
                let (out, _) = data[offset..offset + frame_bytes].as_chunks_mut::<2>();
                for (sample, out) in scratch16.iter().zip(out) {
                    *out = sample.to_ne_bytes();
                }
            }
            SampleKind::F32 => {
                scratch32.clear();
                scratch32.resize(samples, 0f32);
                stream.write_to_buffer(&mut scratch32);
                let (out, _) = data[offset..offset + frame_bytes].as_chunks_mut::<4>();
                for (sample, out) in scratch32.iter().zip(out) {
                    *out = sample.to_ne_bytes();
                }
            }
            SampleKind::I8 | SampleKind::I16 | SampleKind::U32 | SampleKind::I32 => {
                return Err(JxlError::UnsupportedSampleKind { kind }.into());
            }
        }
    }

    let mut raster = Raster::new(width, roll_height, format, data).map_err(JxlError::Raster)?;
    raster.meta.interpretation = Some(interpretation(jxl_format.is_grayscale(), format));
    raster.meta.orientation = 1;
    raster
        .fields
        .set("icc-profile-data", MetadataValue::Blob(icc));
    if let Some(exif) = exif {
        raster.fields.set("exif-data", MetadataValue::Blob(exif));
    }
    if let Some(xmp) = xmp {
        raster.fields.set("xmp-data", MetadataValue::Blob(xmp));
    }
    raster.fields.set(
        "bits-per-sample",
        MetadataValue::Int(i64::from(bits_per_sample)),
    );
    if file_pages > 1 {
        raster.set_n_pages(file_pages);
    }
    if loaded > 1 {
        raster.try_set_page_height(height)?;
    }
    if animated {
        let delays: Vec<i64> = per_frame
            .as_ref()
            .expect("`animated` is only true when the durations were read")
            [pages.start as usize..pages.end as usize]
            .iter()
            .map(|delay| i64::from(delay.unwrap_or_default().millis()))
            .collect();
        if let Some(&first) = delays.first() {
            let centiseconds = FrameDelay::from_millis(first as u32).to_centiseconds();
            raster
                .fields
                .set("gif-delay", MetadataValue::Int(i64::from(centiseconds)));
        }
        raster.fields.set("delay", MetadataValue::IntArray(delays));
        if let Some(plays) = plays {
            raster
                .fields
                .set("loop", MetadataValue::Int(i64::from(plays.plays())));
        }
    }
    Ok(raster)
}

#[cfg(not(feature = "jxl"))]
fn decode(bytes: &[u8], limits: DecodeLimits, options: LoadOptions) -> Result<Raster, SourceError> {
    let _ = (bytes, limits, options);
    Err(JxlError::FeatureNotEnabled.into())
}

impl Raster {
    pub fn encode_jxl(&self, options: SaveOptions) -> Result<Vec<u8>, EncodeError> {
        encode(self, options)
    }

    pub fn save_jxl(&self, path: &Path, options: SaveOptions) -> Result<(), SaveError> {
        let bytes = self.encode_jxl(options).map_err(encode_to_save)?;
        std::fs::write(path, bytes)?;
        Ok(())
    }
}

#[cfg(feature = "jxl")]
fn encode(raster: &Raster, options: SaveOptions) -> Result<Vec<u8>, EncodeError> {
    let SaveOptions { compression } = options;
    let Compression::Lossless = compression;

    let (colorspace, depth) = encoder_colorspace(raster.format())?;
    let (width, height) = (raster.width(), raster.height());
    if width < MIN_DIMENSION || height < MIN_DIMENSION {
        return Err(EncodeError::encode(format!(
            "zune-jpegxl cannot encode a {width}x{height} image; its floor is \
             {MIN_DIMENSION} pixels on each axis, where vips jxlsave goes down to 1x1"
        )));
    }

    debug_assert_eq!(
        raster.data().len(),
        raster.stride() * height as usize,
        "a Raster's buffer is exactly its geometry"
    );
    let encoder = JxlSimpleEncoder::new(
        raster.data(),
        EncoderOptions::new(width as usize, height as usize, colorspace, depth),
    );
    let mut out = Vec::new();
    encoder
        .encode(&mut out)
        .map_err(|e| EncodeError::encode(e.to_string().trim_end().to_owned()))?;
    Ok(out)
}

#[cfg(not(feature = "jxl"))]
fn encode(raster: &Raster, options: SaveOptions) -> Result<Vec<u8>, EncodeError> {
    let _ = (raster, options);
    Err(EncodeError::unsupported("jxl"))
}

#[cfg(feature = "jxl")]
pub(crate) fn encode_jxl_for_save(raster: &Raster) -> Result<Vec<u8>, SaveError> {
    raster
        .encode_jxl(SaveOptions::default())
        .map_err(encode_to_save)
}

fn encode_to_save(err: EncodeError) -> SaveError {
    match err {
        EncodeError::Io(io) => SaveError::Io(io),
        other => SaveError::Encode(crate::sink::SinkError::EncodeMsg(other.to_string())),
    }
}

#[cfg(feature = "jxl")]
fn decode_error(
    err: Box<dyn std::error::Error + Send + Sync + 'static>,
    limits: DecodeLimits,
) -> JxlError {
    if is_out_of_memory(err.as_ref()) {
        return JxlError::DecoderAllocLimitExceeded {
            max_alloc_bytes: limits.max_alloc_bytes,
        };
    }
    JxlError::Decode {
        message: err.to_string(),
    }
}

#[cfg(feature = "jxl")]
fn is_out_of_memory(err: &(dyn std::error::Error + 'static)) -> bool {
    let mut cause = Some(err);
    while let Some(e) = cause {
        if e.downcast_ref::<jxl_grid::OutOfMemory>().is_some() {
            return true;
        }
        cause = e.source();
    }
    false
}

#[cfg(feature = "jxl")]
fn check_colour_space(format: jxl_oxide::PixelFormat) -> Result<(), JxlError> {
    if format.has_black() {
        return Err(JxlError::CmykNotSupported {
            pixel_format: format!("{format:?}"),
        });
    }
    Ok(())
}

#[cfg(feature = "jxl")]
fn check_channel_count(declared: u32, rendered: u32) -> Result<(), JxlError> {
    if declared != rendered {
        return Err(JxlError::ChannelCountMismatch { declared, rendered });
    }
    Ok(())
}

#[cfg(feature = "jxl")]
fn is_float_sample(depth: jxl_oxide::image::BitDepth) -> bool {
    matches!(depth, jxl_oxide::image::BitDepth::FloatSample { .. })
}

#[cfg(feature = "jxl")]
fn carrier(bands: u32, is_float: bool, bits_per_sample: u32) -> Result<PixelFormat, JxlError> {
    let n = u16::try_from(bands).ok().and_then(NonZeroU16::new).ok_or(
        JxlError::UnsupportedChannelCount {
            channels: bands,
            max: u16::MAX as u32,
        },
    )?;
    Ok(match (is_float, bits_per_sample, n.get()) {
        (true, _, 4) => PixelFormat::RgbaF32,
        (true, _, _) => PixelFormat::FloatF32(n),
        (false, 9.., 1) => PixelFormat::Gray16,
        (false, 9.., 3) => PixelFormat::Rgb16,
        (false, 9.., 4) => PixelFormat::Rgba16,
        (false, 9.., _) => PixelFormat::Multi16(n),
        (false, _, 1) => PixelFormat::Gray8,
        (false, _, 3) => PixelFormat::Rgb8,
        (false, _, 4) => PixelFormat::Rgba8,
        (false, _, _) => PixelFormat::Multi8(n),
    })
}

#[cfg(feature = "jxl")]
fn interpretation(is_grayscale: bool, format: PixelFormat) -> Interpretation {
    match (is_grayscale, format.kind()) {
        (true, SampleKind::U16 | SampleKind::I16) => Interpretation::Grey16,
        (
            true,
            SampleKind::U8 | SampleKind::I8 | SampleKind::U32 | SampleKind::I32 | SampleKind::F32,
        ) => Interpretation::Bw,
        (false, SampleKind::F32) => Interpretation::ScRgb,
        (false, SampleKind::U16 | SampleKind::I16) => Interpretation::Rgb16,
        (false, SampleKind::U8 | SampleKind::I8 | SampleKind::U32 | SampleKind::I32) => {
            Interpretation::Srgb
        }
    }
}

#[cfg(feature = "jxl")]
const MULTIPAGE_DURATION: u32 = 0xffff_ffff;

#[cfg(feature = "jxl")]
fn frame_millis(
    ticks: u32,
    tps_numerator: u32,
    tps_denominator: u32,
) -> Result<Option<FrameDelay>, JxlError> {
    if tps_numerator == 0 {
        return Err(JxlError::BadAnimationRate {
            tps_numerator,
            tps_denominator,
        });
    }
    if ticks == MULTIPAGE_DURATION {
        return Ok(None);
    }
    let millis = u64::from(ticks) * 1000 * u64::from(tps_denominator) / u64::from(tps_numerator);
    Ok(Some(FrameDelay::from_millis(
        u32::try_from(millis).unwrap_or(u32::MAX),
    )))
}

#[cfg(feature = "jxl")]
fn exif_blob(image: &JxlImage) -> Option<Vec<u8>> {
    let AuxBoxData::Data(exif) = image.aux_boxes().first_exif().ok()? else {
        return None;
    };
    let payload = exif.payload();
    let offset = usize::try_from(exif.tiff_header_offset()).ok()?;
    let tiff = payload.get(offset..)?;
    let mut blob = Vec::with_capacity(EXIF_PREFIX.len() + tiff.len());
    blob.extend_from_slice(EXIF_PREFIX);
    blob.extend_from_slice(tiff);
    Some(blob)
}

#[cfg(feature = "jxl")]
fn encoder_colorspace(format: PixelFormat) -> Result<(ColorSpace, BitDepth), EncodeError> {
    let two = NonZeroU16::new(2).expect("2 is non-zero");
    match format {
        PixelFormat::Gray8 => Ok((ColorSpace::Luma, BitDepth::Eight)),
        PixelFormat::Gray16 => Ok((ColorSpace::Luma, BitDepth::Sixteen)),
        PixelFormat::Rgb8 => Ok((ColorSpace::RGB, BitDepth::Eight)),
        PixelFormat::Rgb16 => Ok((ColorSpace::RGB, BitDepth::Sixteen)),
        PixelFormat::Rgba8 => Ok((ColorSpace::RGBA, BitDepth::Eight)),
        PixelFormat::Rgba16 => Ok((ColorSpace::RGBA, BitDepth::Sixteen)),
        PixelFormat::Multi8(n) if n == two => Ok((ColorSpace::LumaA, BitDepth::Eight)),
        PixelFormat::Multi16(n) if n == two => Ok((ColorSpace::LumaA, BitDepth::Sixteen)),
        PixelFormat::RgbaF32 | PixelFormat::FloatF32(_) => Err(EncodeError::encode(format!(
            "zune-jpegxl encodes 8- and 16-bit integer samples and {format:?} is float; \
             cast to an integer format first, so the quantisation is yours rather than \
             the encoder's (vips jxlsave writes float samples natively)"
        ))),
        other => Err(EncodeError::encode(format!(
            "zune-jpegxl holds 1, 2, 3 or 4 bands of 8- or 16-bit samples and {other:?} \
             has no such spelling; cast to Gray8, Rgb8 or Rgba8 first"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pixel::PixelFormat;

    #[test]
    fn jxl_does_not_dispatch_on_byte_width() {
        const SRC: &str = include_str!("jxl.rs");
        let needles = [
            concat!("bytes_per_", "channel"),
            concat!("with_", "channels"),
        ];
        assert!(
            SRC.contains(concat!("fn ", "interpretation")),
            "positive control failed: the scan cannot see this module's source"
        );
        for needle in needles {
            assert_eq!(
                SRC.matches(needle).count(),
                0,
                "{needle} is back in src/jxl.rs; dispatch on \
                 PixelFormat::kind() and PixelFormat::with_kind() instead"
            );
        }
    }

    #[cfg(feature = "jxl")]
    #[test]
    fn the_jxl_tag_comes_from_the_sample_kind() {
        use crate::pixel::SampleKind;
        assert_eq!(interpretation(true, PixelFormat::Gray8), Interpretation::Bw);
        assert_eq!(
            interpretation(true, PixelFormat::Gray16),
            Interpretation::Grey16
        );
        assert_eq!(
            interpretation(true, PixelFormat::with_kind(1, SampleKind::F32).unwrap()),
            Interpretation::Bw,
            "one colour channel is b-w for uchar and float alike"
        );
        assert_eq!(
            interpretation(false, PixelFormat::Rgb8),
            Interpretation::Srgb
        );
        assert_eq!(
            interpretation(false, PixelFormat::Rgb16),
            Interpretation::Rgb16
        );
        assert_eq!(
            interpretation(false, PixelFormat::RgbaF32),
            Interpretation::ScRgb,
            "scrgb is linear light, so it belongs to the float carrier alone"
        );
    }
    #[cfg(feature = "jxl")]
    use crate::source::DeclaredGeometry;
    #[cfg(feature = "jxl")]
    use crate::source::decode_bytes_with_limits;

    const LOSSLESS_RGB: [u8; 71] = [
        0xff, 0x0a, 0x10, 0x30, 0x10, 0x09, 0x08, 0x00, 0x01, 0x00, 0xec, 0x00, 0x4b, 0x18, 0x8b,
        0x15, 0xc2, 0x09, 0x32, 0x37, 0x38, 0xa6, 0xeb, 0x02, 0xb1, 0x00, 0x94, 0xce, 0x40, 0xdf,
        0x67, 0x8c, 0x87, 0xae, 0x85, 0x66, 0x8e, 0x97, 0xf4, 0x88, 0xc3, 0xf0, 0x2c, 0x95, 0xc2,
        0x99, 0x42, 0x78, 0xd8, 0xad, 0x48, 0xdc, 0x3f, 0x43, 0x19, 0xe2, 0x2f, 0x34, 0x83, 0xde,
        0xca, 0x62, 0x52, 0x93, 0x08, 0x3c, 0x38, 0x51, 0x1e, 0x9d, 0x04,
    ];

    #[cfg(feature = "jxl")]
    const LOSSLESS_RGBA: [u8; 91] = [
        0xff, 0x0a, 0x10, 0x30, 0xb0, 0x12, 0x08, 0x00, 0x10, 0x00, 0x3c, 0x01, 0x4b, 0x18, 0x8b,
        0x15, 0x52, 0x5c, 0xd6, 0x6f, 0xf7, 0x26, 0x91, 0x2f, 0xd4, 0xda, 0xd2, 0xba, 0x9f, 0xcd,
        0xab, 0x9d, 0x31, 0x17, 0x6a, 0x17, 0x90, 0x05, 0x80, 0xda, 0x21, 0x73, 0x1c, 0x2a, 0xc1,
        0xf5, 0x2d, 0x40, 0x25, 0x3b, 0x7c, 0x11, 0xcb, 0x6d, 0x9e, 0x34, 0xeb, 0x75, 0x91, 0x81,
        0xe7, 0xee, 0x20, 0xe1, 0x4f, 0x6b, 0xa2, 0x36, 0x5e, 0x9a, 0x6f, 0x84, 0x4c, 0x50, 0x2a,
        0x67, 0x3e, 0x5c, 0xe6, 0xac, 0x01, 0xf5, 0x56, 0xa1, 0xa4, 0x29, 0xe2, 0x95, 0x09, 0xde,
        0x69,
    ];

    #[cfg(feature = "jxl")]
    const LOSSLESS_GREY: [u8; 34] = [
        0xff, 0x0a, 0x10, 0x30, 0x10, 0x14, 0x37, 0x02, 0x08, 0x00, 0x01, 0x00, 0x50, 0x00, 0x4b,
        0x18, 0x8b, 0x15, 0x42, 0x19, 0x36, 0x6e, 0x53, 0xcd, 0xd2, 0xd3, 0xd3, 0xc9, 0x67, 0x51,
        0x50, 0x26, 0xd0, 0x02,
    ];

    #[cfg(feature = "jxl")]
    const LOSSLESS_RGB16: [u8; 138] = [
        0x00, 0x00, 0x00, 0x0c, 0x4a, 0x58, 0x4c, 0x20, 0x0d, 0x0a, 0x87, 0x0a, 0x00, 0x00, 0x00,
        0x14, 0x66, 0x74, 0x79, 0x70, 0x6a, 0x78, 0x6c, 0x20, 0x00, 0x00, 0x00, 0x00, 0x6a, 0x78,
        0x6c, 0x20, 0x00, 0x00, 0x00, 0x09, 0x6a, 0x78, 0x6c, 0x6c, 0x0a, 0x00, 0x00, 0x00, 0x61,
        0x6a, 0x78, 0x6c, 0x63, 0xff, 0x0a, 0x10, 0x30, 0xfc, 0x40, 0x02, 0x08, 0x00, 0x01, 0x00,
        0x30, 0x01, 0x4b, 0x18, 0x8b, 0x15, 0x01, 0x12, 0x9e, 0x18, 0x6a, 0x9b, 0xe9, 0x13, 0x08,
        0xf9, 0x27, 0x4e, 0xc3, 0xda, 0x05, 0x22, 0x01, 0x78, 0xea, 0x7f, 0x61, 0xdf, 0xeb, 0xe9,
        0xb7, 0xad, 0xec, 0x19, 0xf6, 0x6a, 0x74, 0x0a, 0xba, 0x07, 0xfb, 0x83, 0xc2, 0x19, 0x2d,
        0xda, 0x11, 0x3c, 0xf8, 0x5c, 0x93, 0x02, 0xdc, 0x00, 0xb4, 0x40, 0x19, 0x61, 0x80, 0x8c,
        0x24, 0x9b, 0xad, 0xb3, 0xb2, 0x56, 0x78, 0xf7, 0x92, 0x54, 0xe4, 0x72, 0xaa, 0x80, 0x94,
        0x49, 0x88, 0x13,
    ];

    #[cfg(feature = "jxl")]
    const LOSSLESS_F32: [u8; 192] = [
        0x00, 0x00, 0x00, 0x0c, 0x4a, 0x58, 0x4c, 0x20, 0x0d, 0x0a, 0x87, 0x0a, 0x00, 0x00, 0x00,
        0x14, 0x66, 0x74, 0x79, 0x70, 0x6a, 0x78, 0x6c, 0x20, 0x00, 0x00, 0x00, 0x00, 0x6a, 0x78,
        0x6c, 0x20, 0x00, 0x00, 0x00, 0x09, 0x6a, 0x78, 0x6c, 0x6c, 0x0a, 0x00, 0x00, 0x00, 0x97,
        0x6a, 0x78, 0x6c, 0x63, 0xff, 0x0a, 0x10, 0x30, 0x72, 0x00, 0x45, 0x8b, 0x08, 0x00, 0x01,
        0x00, 0x04, 0x02, 0x4b, 0x38, 0x69, 0x98, 0xca, 0x83, 0xf7, 0x2b, 0x28, 0x48, 0xa1, 0xc5,
        0xc1, 0x39, 0xf6, 0x96, 0x87, 0x0c, 0x79, 0x76, 0x6e, 0x00, 0x00, 0x80, 0xbe, 0x00, 0x00,
        0x00, 0x01, 0x00, 0x80, 0x01, 0x00, 0x00, 0xf6, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x28, 0x00, 0x00, 0x20, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x06, 0x00,
        0x00, 0xd0, 0x1f, 0x00, 0x00, 0x52, 0x00, 0x00, 0x5c, 0x00, 0x00, 0xa0, 0x00, 0x00, 0xc0,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x00, 0x0c, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x80, 0x01, 0x00, 0x00, 0xf6, 0x07, 0x00, 0x00, 0x11, 0x00, 0x00,
        0x16, 0x00, 0x00, 0x28, 0x00, 0x00, 0x20, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x04, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    ];

    #[cfg(feature = "jxl")]
    const LOSSY_RGB: [u8; 103] = [
        0xff, 0x0a, 0x10, 0xb0, 0x01, 0x00, 0x1c, 0x48, 0x00, 0x70, 0x01, 0xf3, 0x43, 0x13, 0x00,
        0x80, 0x0a, 0x95, 0x51, 0xc6, 0x0d, 0x5e, 0xce, 0xf5, 0x7c, 0xf9, 0xa1, 0xc3, 0x62, 0xda,
        0xc6, 0x75, 0x86, 0xb6, 0xda, 0xb6, 0xb0, 0x84, 0xb1, 0xd9, 0x5e, 0x18, 0x24, 0x24, 0x1c,
        0x35, 0xcc, 0xa9, 0x66, 0x4e, 0x21, 0x51, 0x43, 0xab, 0x28, 0x15, 0x52, 0xe0, 0x0e, 0xd7,
        0x2a, 0xcd, 0x18, 0xdb, 0x46, 0x4a, 0xe1, 0x1f, 0xf8, 0x87, 0x89, 0x1e, 0xa0, 0xba, 0xff,
        0xc1, 0x90, 0xa4, 0xf7, 0xfd, 0xac, 0x12, 0x69, 0x02, 0x8a, 0xfa, 0x46, 0x02, 0x26, 0x7c,
        0xb6, 0x9f, 0x7d, 0xc7, 0xf5, 0xad, 0x91, 0xf5, 0xf7, 0x06, 0x1e, 0x60, 0x69,
    ];

    #[cfg(feature = "jxl")]
    const ANIM3: [u8; 237] = [
        0xff, 0x0a, 0x10, 0x30, 0xc1, 0x00, 0x62, 0x02, 0x08, 0x00, 0xff, 0xff, 0xff, 0xff, 0x03,
        0x00, 0xec, 0x00, 0x4b, 0x18, 0x8b, 0x15, 0xc2, 0x09, 0x32, 0x37, 0x38, 0xa6, 0xeb, 0x02,
        0xb1, 0x00, 0x94, 0xce, 0x40, 0xdf, 0x67, 0x8c, 0x87, 0xae, 0x85, 0x66, 0x8e, 0x97, 0xf4,
        0x88, 0xc3, 0xf0, 0x2c, 0x95, 0xc2, 0x99, 0x42, 0x78, 0xd8, 0xad, 0x48, 0xdc, 0x3f, 0x43,
        0x19, 0xe2, 0x2f, 0x34, 0x83, 0xde, 0xca, 0x62, 0x52, 0x93, 0x08, 0x3c, 0x38, 0x51, 0x1e,
        0x9d, 0x04, 0x08, 0x00, 0xff, 0xff, 0xff, 0xff, 0x03, 0x00, 0x14, 0x01, 0x4b, 0x18, 0x8b,
        0x15, 0x52, 0x5c, 0xf5, 0x76, 0x89, 0x12, 0x77, 0x4a, 0x3c, 0x25, 0x5b, 0x76, 0xc9, 0x5a,
        0xb6, 0x6e, 0xb7, 0x76, 0x81, 0x60, 0x00, 0x96, 0xd0, 0x39, 0xd0, 0x39, 0xfc, 0x88, 0x1f,
        0x5d, 0xc0, 0x47, 0x85, 0x1d, 0x99, 0x86, 0x3b, 0x7a, 0xfa, 0x44, 0x8d, 0x85, 0xdd, 0x47,
        0xa7, 0xd3, 0x45, 0xa5, 0xeb, 0x6a, 0xa1, 0xb5, 0x3d, 0xa2, 0xdf, 0x66, 0xce, 0x40, 0x88,
        0xe8, 0x30, 0x53, 0xde, 0x46, 0x00, 0x08, 0x00, 0xff, 0xff, 0xff, 0xff, 0x07, 0x00, 0x1c,
        0x01, 0x4b, 0x18, 0x8b, 0x15, 0x52, 0x5c, 0x76, 0x37, 0xf5, 0x11, 0x91, 0x80, 0x1a, 0x7d,
        0x16, 0x68, 0x87, 0x47, 0xd3, 0x1e, 0x69, 0x7a, 0xa4, 0x17, 0x08, 0x06, 0xa0, 0xf6, 0x10,
        0xd5, 0x19, 0x0d, 0x8c, 0x54, 0xeb, 0x22, 0x34, 0xc8, 0xa1, 0xca, 0x5f, 0xba, 0x9f, 0x80,
        0xff, 0x48, 0xd9, 0x1b, 0x70, 0x57, 0x2e, 0x34, 0xc4, 0xee, 0xfe, 0xc8, 0xb6, 0x1c, 0xb4,
        0x32, 0x73, 0x2a, 0x7f, 0x03, 0xe0, 0x4d, 0xb4, 0x21, 0x41, 0x11, 0x10,
    ];

    #[cfg(feature = "jxl")]
    const ANIM5: [u8; 272] = [
        0xff, 0x0a, 0x10, 0x30, 0xc1, 0x00, 0x72, 0x02, 0x00, 0x13, 0xf8, 0xff, 0xff, 0xff, 0x1f,
        0x04, 0xa8, 0x00, 0xf3, 0x43, 0x13, 0x00, 0x80, 0x0a, 0x95, 0x51, 0xc6, 0x0d, 0x5e, 0xce,
        0xf5, 0x7c, 0xf9, 0xa1, 0xc3, 0x62, 0xda, 0xc6, 0x75, 0x86, 0xb6, 0xda, 0xb6, 0xb0, 0x84,
        0xb1, 0xd9, 0x5e, 0x18, 0x24, 0x24, 0x94, 0x13, 0x7d, 0x33, 0xc6, 0x20, 0x50, 0x49, 0x02,
        0x00, 0x13, 0xf8, 0xff, 0xff, 0xff, 0x1f, 0x04, 0xac, 0x00, 0xf3, 0x43, 0x13, 0x00, 0x80,
        0x0a, 0x95, 0x51, 0xc6, 0x0d, 0x5e, 0xce, 0xf5, 0x7c, 0xf9, 0xa1, 0xc3, 0x62, 0xda, 0xc6,
        0x75, 0x86, 0xb6, 0xda, 0xb6, 0xb0, 0x84, 0xb1, 0xd9, 0x5e, 0x18, 0x24, 0x24, 0x9c, 0x24,
        0x54, 0x36, 0x43, 0x31, 0x48, 0x54, 0x92, 0x00, 0x00, 0x13, 0xf8, 0xff, 0xff, 0xff, 0x1f,
        0x04, 0xac, 0x00, 0xf3, 0x43, 0x13, 0x00, 0x80, 0x0a, 0x95, 0x51, 0xc6, 0x0d, 0x5e, 0xce,
        0xf5, 0x7c, 0xf9, 0xa1, 0xc3, 0x62, 0xda, 0xc6, 0x75, 0x86, 0xb6, 0xda, 0xb6, 0xb0, 0x84,
        0xb1, 0xd9, 0x5e, 0x18, 0x24, 0x24, 0x1c, 0x25, 0x94, 0x36, 0xf3, 0x60, 0x90, 0xa8, 0x24,
        0x01, 0x00, 0x13, 0xf8, 0xff, 0xff, 0xff, 0x1f, 0x04, 0xac, 0x00, 0xf3, 0x43, 0x13, 0x00,
        0x80, 0x0a, 0x95, 0x51, 0xc6, 0x0d, 0x5e, 0xce, 0xf5, 0x7c, 0xf9, 0xa1, 0xc3, 0x62, 0xda,
        0xc6, 0x75, 0x86, 0xb6, 0xda, 0xb6, 0xb0, 0x84, 0xb1, 0xd9, 0x5e, 0x18, 0x24, 0x24, 0x1c,
        0x25, 0x94, 0x36, 0x73, 0x64, 0x90, 0xa8, 0x24, 0x01, 0x00, 0x13, 0xf8, 0xff, 0xff, 0xff,
        0x3f, 0x01, 0xac, 0x00, 0xf3, 0x43, 0x13, 0x00, 0x80, 0x0a, 0x95, 0x51, 0xc6, 0x0d, 0x5e,
        0xce, 0xf5, 0x7c, 0xf9, 0xa1, 0xc3, 0x62, 0xda, 0xc6, 0x75, 0x86, 0xb6, 0xda, 0xb6, 0xb0,
        0x84, 0xb1, 0xd9, 0x5e, 0x18, 0x24, 0x24, 0x1c, 0x25, 0x94, 0x36, 0xc3, 0x67, 0x10, 0xa8,
        0x24, 0x01,
    ];

    #[cfg(feature = "jxl")]
    const META_OFF0: [u8; 178] = [
        0x00, 0x00, 0x00, 0x0c, 0x4a, 0x58, 0x4c, 0x20, 0x0d, 0x0a, 0x87, 0x0a, 0x00, 0x00, 0x00,
        0x14, 0x66, 0x74, 0x79, 0x70, 0x6a, 0x78, 0x6c, 0x20, 0x00, 0x00, 0x00, 0x00, 0x6a, 0x78,
        0x6c, 0x20, 0x00, 0x00, 0x00, 0x16, 0x45, 0x78, 0x69, 0x66, 0x00, 0x00, 0x00, 0x00, 0x49,
        0x49, 0x2a, 0x00, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x2d, 0x78, 0x6d,
        0x6c, 0x20, 0x3c, 0x78, 0x3a, 0x78, 0x6d, 0x70, 0x6d, 0x65, 0x74, 0x61, 0x20, 0x78, 0x6d,
        0x6c, 0x6e, 0x73, 0x3a, 0x78, 0x3d, 0x22, 0x61, 0x64, 0x6f, 0x62, 0x65, 0x3a, 0x6e, 0x73,
        0x3a, 0x6d, 0x65, 0x74, 0x61, 0x2f, 0x22, 0x2f, 0x3e, 0x00, 0x00, 0x00, 0x4f, 0x6a, 0x78,
        0x6c, 0x63, 0xff, 0x0a, 0x10, 0x30, 0x10, 0x09, 0x08, 0x00, 0x01, 0x00, 0xec, 0x00, 0x4b,
        0x18, 0x8b, 0x15, 0xc2, 0x09, 0x32, 0x37, 0x38, 0xa6, 0xeb, 0x02, 0xb1, 0x00, 0x94, 0xce,
        0x40, 0xdf, 0x67, 0x8c, 0x87, 0xae, 0x85, 0x66, 0x8e, 0x97, 0xf4, 0x88, 0xc3, 0xf0, 0x2c,
        0x95, 0xc2, 0x99, 0x42, 0x78, 0xd8, 0xad, 0x48, 0xdc, 0x3f, 0x43, 0x19, 0xe2, 0x2f, 0x34,
        0x83, 0xde, 0xca, 0x62, 0x52, 0x93, 0x08, 0x3c, 0x38, 0x51, 0x1e, 0x9d, 0x04,
    ];

    #[cfg(feature = "jxl")]
    const META_OFF6: [u8; 139] = [
        0x00, 0x00, 0x00, 0x0c, 0x4a, 0x58, 0x4c, 0x20, 0x0d, 0x0a, 0x87, 0x0a, 0x00, 0x00, 0x00,
        0x14, 0x66, 0x74, 0x79, 0x70, 0x6a, 0x78, 0x6c, 0x20, 0x00, 0x00, 0x00, 0x00, 0x6a, 0x78,
        0x6c, 0x20, 0x00, 0x00, 0x00, 0x1c, 0x45, 0x78, 0x69, 0x66, 0x00, 0x00, 0x00, 0x06, 0x50,
        0x41, 0x44, 0x50, 0x41, 0x44, 0x49, 0x49, 0x2a, 0x00, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x4f, 0x6a, 0x78, 0x6c, 0x63, 0xff, 0x0a, 0x10, 0x30, 0x10, 0x09, 0x08,
        0x00, 0x01, 0x00, 0xec, 0x00, 0x4b, 0x18, 0x8b, 0x15, 0xc2, 0x09, 0x32, 0x37, 0x38, 0xa6,
        0xeb, 0x02, 0xb1, 0x00, 0x94, 0xce, 0x40, 0xdf, 0x67, 0x8c, 0x87, 0xae, 0x85, 0x66, 0x8e,
        0x97, 0xf4, 0x88, 0xc3, 0xf0, 0x2c, 0x95, 0xc2, 0x99, 0x42, 0x78, 0xd8, 0xad, 0x48, 0xdc,
        0x3f, 0x43, 0x19, 0xe2, 0x2f, 0x34, 0x83, 0xde, 0xca, 0x62, 0x52, 0x93, 0x08, 0x3c, 0x38,
        0x51, 0x1e, 0x9d, 0x04,
    ];

    #[cfg(feature = "jxl")]
    const META_BAD_OFFSET: [u8; 133] = [
        0x00, 0x00, 0x00, 0x0c, 0x4a, 0x58, 0x4c, 0x20, 0x0d, 0x0a, 0x87, 0x0a, 0x00, 0x00, 0x00,
        0x14, 0x66, 0x74, 0x79, 0x70, 0x6a, 0x78, 0x6c, 0x20, 0x00, 0x00, 0x00, 0x00, 0x6a, 0x78,
        0x6c, 0x20, 0x00, 0x00, 0x00, 0x16, 0x45, 0x78, 0x69, 0x66, 0x00, 0x00, 0x03, 0xe7, 0x49,
        0x49, 0x2a, 0x00, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x4f, 0x6a, 0x78,
        0x6c, 0x63, 0xff, 0x0a, 0x10, 0x30, 0x10, 0x09, 0x08, 0x00, 0x01, 0x00, 0xec, 0x00, 0x4b,
        0x18, 0x8b, 0x15, 0xc2, 0x09, 0x32, 0x37, 0x38, 0xa6, 0xeb, 0x02, 0xb1, 0x00, 0x94, 0xce,
        0x40, 0xdf, 0x67, 0x8c, 0x87, 0xae, 0x85, 0x66, 0x8e, 0x97, 0xf4, 0x88, 0xc3, 0xf0, 0x2c,
        0x95, 0xc2, 0x99, 0x42, 0x78, 0xd8, 0xad, 0x48, 0xdc, 0x3f, 0x43, 0x19, 0xe2, 0x2f, 0x34,
        0x83, 0xde, 0xca, 0x62, 0x52, 0x93, 0x08, 0x3c, 0x38, 0x51, 0x1e, 0x9d, 0x04,
    ];

    #[cfg(feature = "jxl")]
    const RAMP_PIXELS: [[u8; 3]; 12] = [
        [0, 0, 0],
        [61, 97, 29],
        [122, 194, 58],
        [183, 35, 87],
        [13, 151, 211],
        [74, 248, 240],
        [135, 89, 13],
        [196, 186, 42],
        [26, 46, 166],
        [87, 143, 195],
        [148, 240, 224],
        [209, 81, 253],
    ];

    #[cfg(feature = "jxl")]
    const RAMP_ALPHA: [u8; 12] = [0, 85, 170, 255, 40, 125, 210, 39, 80, 165, 250, 79];

    #[cfg(feature = "jxl")]
    const RAMP16_PIXELS: [[u16; 3]; 12] = [
        [0, 0, 0],
        [1013, 4099, 7919],
        [2026, 8198, 15838],
        [3039, 12297, 23757],
        [3039, 12297, 23757],
        [4052, 16396, 31676],
        [5065, 20495, 39595],
        [6078, 24594, 47514],
        [6078, 24594, 47514],
        [7091, 28693, 55433],
        [8104, 32792, 63352],
        [9117, 36891, 5735],
    ];

    #[cfg(feature = "jxl")]
    const EXIF_BLOB: &[u8] = b"Exif\x00\x00II*\x00\x08\x00\x00\x00\x00\x00";

    #[cfg(feature = "jxl")]
    const XMP_PACKET: &[u8] = b"<x:xmpmeta xmlns:x=\"adobe:ns:meta/\"/>";

    fn ramp_rgb() -> Raster {
        let mut data = Vec::with_capacity(4 * 3 * 3);
        for y in 0..3u32 {
            for x in 0..4u32 {
                data.push(((x * 61 + y * 13) % 256) as u8);
                data.push(((x * 97 + y * 151) % 256) as u8);
                data.push(((x * 29 + y * 211) % 256) as u8);
            }
        }
        Raster::new(4, 3, PixelFormat::Rgb8, data).unwrap()
    }

    #[cfg(feature = "jxl")]
    fn ramp_rgba() -> Raster {
        let mut data = Vec::with_capacity(4 * 3 * 4);
        for y in 0..3u32 {
            for x in 0..4u32 {
                data.push(((x * 61 + y * 13) % 256) as u8);
                data.push(((x * 97 + y * 151) % 256) as u8);
                data.push(((x * 29 + y * 211) % 256) as u8);
                data.push(((x * 85 + y * 40) % 256) as u8);
            }
        }
        Raster::new(4, 3, PixelFormat::Rgba8, data).unwrap()
    }

    #[cfg(feature = "jxl")]
    fn ramp_rgb16() -> Raster {
        let mut data = Vec::with_capacity(4 * 3 * 3 * 2);
        for y in 0..3u32 {
            for x in 0..4u32 {
                for m in [1013u32, 4099, 7919] {
                    let v = ((x * m + y * (m * 3)) % 65536) as u16;
                    data.extend_from_slice(&v.to_ne_bytes());
                }
            }
        }
        Raster::new(4, 3, PixelFormat::Rgb16, data).unwrap()
    }

    #[cfg(feature = "jxl")]
    fn pixels(raster: &Raster) -> Vec<Vec<u8>> {
        (0..raster.height())
            .flat_map(|y| (0..raster.width()).map(move |x| (x, y)))
            .map(|(x, y)| {
                raster
                    .getpoint(x, y)
                    .iter()
                    .map(|s| *s as u8)
                    .collect::<Vec<u8>>()
            })
            .collect()
    }

    #[cfg(feature = "jxl")]
    fn samples(raster: &Raster) -> Vec<Vec<f64>> {
        (0..raster.height())
            .flat_map(|y| (0..raster.width()).map(move |x| (x, y)))
            .map(|(x, y)| raster.getpoint(x, y))
            .collect()
    }

    #[cfg(feature = "jxl")]
    fn blob(raster: &Raster, name: &str) -> Vec<u8> {
        match raster.get_field(name) {
            Some(MetadataValue::Blob(b)) => b.clone(),
            other => panic!("{name} should be a blob, got {other:?}"),
        }
    }

    #[cfg(feature = "jxl")]
    #[test]
    fn lossless_decode_matches_vips_getpoint() {
        let raster = decode_bytes_with_limits(&LOSSLESS_RGB, DecodeLimits::default())
            .expect("the vips lossless capture decodes");
        assert_eq!((raster.width(), raster.height()), (4, 3));
        assert_eq!(raster.format(), PixelFormat::Rgb8);
        assert_eq!(pixels(&raster), RAMP_PIXELS.map(Vec::from).to_vec());
        assert_eq!(raster.interpretation(), Interpretation::Srgb);
        assert_eq!(
            raster.get_field("bits-per-sample"),
            Some(MetadataValue::Int(8))
        );
        assert!(
            raster.icc_profile().is_some_and(|p| p.len() > 100),
            "jxlload always attaches the target-data profile"
        );
        assert_eq!(raster.get_field("n-pages"), None);
        assert_eq!(raster.get_n_pages(), 1);
        assert_eq!(raster.orientation(), 1);
    }

    #[cfg(feature = "jxl")]
    #[test]
    fn lossless_alpha_decodes_as_four_bands() {
        let raster = decode_bytes_with_limits(&LOSSLESS_RGBA, DecodeLimits::default())
            .expect("the vips lossless RGBA capture decodes");
        assert_eq!(raster.format(), PixelFormat::Rgba8);
        let expected: Vec<Vec<u8>> = RAMP_PIXELS
            .iter()
            .zip(RAMP_ALPHA)
            .map(|(rgb, a)| vec![rgb[0], rgb[1], rgb[2], a])
            .collect();
        assert_eq!(pixels(&raster), expected);
        assert_eq!(raster.data(), ramp_rgba().data(), "lossless is exact");
    }

    #[cfg(feature = "jxl")]
    #[test]
    fn greyscale_stays_one_band_unlike_webp() {
        let raster = decode_bytes_with_limits(&LOSSLESS_GREY, DecodeLimits::default())
            .expect("the vips greyscale capture decodes");
        assert_eq!(raster.format(), PixelFormat::Gray8);
        assert_eq!(raster.interpretation(), Interpretation::Bw);
        let expected: Vec<Vec<u8>> = RAMP_PIXELS.iter().map(|p| vec![p[0]]).collect();
        assert_eq!(pixels(&raster), expected);
    }

    #[cfg(feature = "jxl")]
    #[test]
    fn sixteen_bit_decodes_at_full_range() {
        let raster = decode_bytes_with_limits(&LOSSLESS_RGB16, DecodeLimits::default())
            .expect("the vips 16-bit capture decodes");
        assert_eq!(raster.format(), PixelFormat::Rgb16);
        assert_eq!(raster.interpretation(), Interpretation::Rgb16);
        assert_eq!(
            raster.get_field("bits-per-sample"),
            Some(MetadataValue::Int(16))
        );
        let got: Vec<Vec<u16>> = samples(&raster)
            .iter()
            .map(|p| p.iter().map(|s| *s as u16).collect())
            .collect();
        assert_eq!(got, RAMP16_PIXELS.map(Vec::from).to_vec());
        assert_eq!(raster.data(), ramp_rgb16().data(), "lossless is exact");
    }

    #[cfg(feature = "jxl")]
    #[test]
    fn float_decodes_as_scrgb_without_quantising() {
        let raster = decode_bytes_with_limits(&LOSSLESS_F32, DecodeLimits::default())
            .expect("the vips float capture decodes");
        assert_eq!(
            raster.format(),
            PixelFormat::FloatF32(NonZeroU16::new(3).unwrap())
        );
        assert_eq!(raster.interpretation(), Interpretation::ScRgb);
        assert_eq!(
            raster.get_field("bits-per-sample"),
            Some(MetadataValue::Int(32))
        );
        let expected: Vec<Vec<f64>> = (0..3u32)
            .flat_map(|y| (0..4u32).map(move |x| (x, y)))
            .map(|(x, y)| {
                (0..3)
                    .map(|b| f64::from(x) * 0.25 + f64::from(y) * 0.0625 + f64::from(b) * 0.03125)
                    .collect()
            })
            .collect();
        for (got, want) in samples(&raster).iter().zip(&expected) {
            for (g, w) in got.iter().zip(want) {
                assert!(
                    (g - w).abs() < 1e-9,
                    "dyadic float samples survive exactly: got {g}, want {w}"
                );
            }
        }
    }

    #[cfg(feature = "jxl")]
    #[test]
    fn vardct_decode_is_within_one_count_of_libjxl() {
        let raster = decode_bytes_with_limits(&LOSSY_RGB, DecodeLimits::default())
            .expect("the vips lossy capture decodes");
        assert_eq!(raster.format(), PixelFormat::Rgb8);
        let vips: [[u8; 3]; 12] = [
            [0, 0, 45],
            [80, 94, 23],
            [141, 196, 0],
            [172, 70, 0],
            [0, 149, 217],
            [150, 247, 206],
            [122, 97, 93],
            [213, 178, 0],
            [0, 51, 192],
            [51, 138, 208],
            [147, 239, 238],
            [221, 82, 208],
        ];
        let got = pixels(&raster);
        let mut differing = 0;
        for (p, (g, w)) in got.iter().zip(&vips).enumerate() {
            for (b, (gs, ws)) in g.iter().zip(w).enumerate() {
                let delta = i32::from(*gs) - i32::from(*ws);
                assert!(
                    delta.abs() <= 1,
                    "VarDCT parity is one count per channel, not {delta}, at pixel {p} band {b}"
                );
                differing += usize::from(delta != 0);
            }
        }
        assert_eq!(
            differing, 7,
            "the measured capture differs in exactly seven of thirty-six channels; \
             a change here means the decoder moved"
        );
        assert_ne!(got, RAMP_PIXELS.map(Vec::from).to_vec());
    }

    #[cfg(feature = "jxl")]
    #[test]
    fn animated_jxl_loads_frame_zero_and_reports_the_page_count() {
        let raster = decode_bytes_with_limits(&ANIM3, DecodeLimits::default())
            .expect("the animation decodes");
        assert_eq!(
            (raster.width(), raster.height()),
            (4, 3),
            "one frame, not the 4x9 toilet roll"
        );
        assert_eq!(pixels(&raster), RAMP_PIXELS.map(Vec::from).to_vec());
        assert_eq!(raster.get_n_pages(), 3);
    }

    #[cfg(feature = "jxl")]
    #[test]
    fn n_pages_counts_the_frames_in_the_file_and_nothing_else() {
        let raster = decode_bytes_with_limits(&ANIM5, DecodeLimits::default())
            .expect("the five-frame codestream decodes");
        assert_eq!((raster.width(), raster.height()), (4, 3));
        assert_eq!(raster.bands(), 3);
        assert_eq!(
            raster.get_n_pages(),
            5,
            "n-pages is the frame count of the original, not the band count, \
             not an axis, and not the one page that was loaded"
        );
    }

    #[cfg(feature = "jxl")]
    #[test]
    fn exif_box_gets_the_prefix_back_and_the_offset_skipped() {
        for (name, bytes) in [
            ("tiff_header_offset 0", &META_OFF0[..]),
            ("tiff_header_offset 6", &META_OFF6[..]),
        ] {
            let raster = decode_bytes_with_limits(bytes, DecodeLimits::default())
                .unwrap_or_else(|e| panic!("{name} decodes: {e}"));
            assert_eq!(
                pixels(&raster),
                RAMP_PIXELS.map(Vec::from).to_vec(),
                "{name}"
            );
            assert_eq!(blob(&raster, "exif-data"), EXIF_BLOB, "{name}");
        }
        let raster = decode_bytes_with_limits(&META_OFF0, DecodeLimits::default()).unwrap();
        assert_eq!(blob(&raster, "xmp-data"), XMP_PACKET);
        let bare = decode_bytes_with_limits(&META_OFF6, DecodeLimits::default()).unwrap();
        assert_eq!(bare.get_field("xmp-data"), None);
    }

    #[cfg(feature = "jxl")]
    #[test]
    fn a_malformed_exif_box_costs_the_blob_and_not_the_image() {
        let raster = decode_bytes_with_limits(&META_BAD_OFFSET, DecodeLimits::default())
            .expect("the pixels are fine even though the EXIF box is not");
        assert_eq!(pixels(&raster), RAMP_PIXELS.map(Vec::from).to_vec());
        assert_eq!(raster.get_field("exif-data"), None);
    }

    #[cfg(feature = "jxl")]
    #[test]
    fn lossless_encode_decode_is_the_identity() {
        let two = NonZeroU16::new(2).unwrap();
        let grey = Raster::new(
            4,
            3,
            PixelFormat::Gray8,
            RAMP_PIXELS.iter().map(|p| p[0]).collect::<Vec<u8>>(),
        )
        .unwrap();
        let grey_alpha = Raster::new(
            4,
            3,
            PixelFormat::Multi8(two),
            RAMP_PIXELS
                .iter()
                .zip(RAMP_ALPHA)
                .flat_map(|(p, a)| [p[0], a])
                .collect::<Vec<u8>>(),
        )
        .unwrap();
        for original in [ramp_rgb(), ramp_rgba(), grey, grey_alpha, ramp_rgb16()] {
            let bytes = original
                .encode_jxl(SaveOptions::default())
                .unwrap_or_else(|e| panic!("{:?} encodes: {e}", original.format()));
            assert_eq!(
                &bytes[..2],
                b"\xff\x0a",
                "the encoder writes a bare codestream, as vips does at --keep none"
            );
            let back = decode_bytes_with_limits(&bytes, DecodeLimits::default())
                .unwrap_or_else(|e| panic!("our own {:?} bytes decode: {e}", original.format()));
            assert_eq!((back.width(), back.height()), (4, 3));
            assert_eq!(
                back.format(),
                original.format(),
                "the carrier survives the round trip"
            );
            assert_eq!(back.data(), original.data(), "lossless is exact");
        }
    }

    #[cfg(feature = "jxl")]
    #[test]
    fn float_is_refused_rather_than_quantised() {
        for format in [
            PixelFormat::RgbaF32,
            PixelFormat::FloatF32(NonZeroU16::new(3).unwrap()),
        ] {
            let wide = Raster::zeroed(4, 3, format).unwrap();
            let err = wide
                .encode_jxl(SaveOptions::default())
                .expect_err("zune-jpegxl has no float depth");
            assert!(matches!(err, EncodeError::Encode(_)), "{err:?}");
            let msg = err.to_string();
            assert!(msg.contains("float"), "{msg}");
            assert!(msg.contains("cast"), "{msg}");
        }
    }

    #[cfg(feature = "jxl")]
    #[test]
    fn a_one_pixel_axis_is_refused_with_the_floor_named() {
        for (w, h) in [(1u32, 3u32), (3, 1)] {
            let thin = Raster::zeroed(w, h, PixelFormat::Rgb8).unwrap();
            let err = thin
                .encode_jxl(SaveOptions::default())
                .expect_err("zune-jpegxl refuses a single-pixel axis");
            assert!(matches!(err, EncodeError::Encode(_)), "{err:?}");
            let msg = err.to_string();
            assert!(msg.contains(&format!("{w}x{h}")), "{msg}");
            assert!(msg.contains("2 pixels on each axis"), "{msg}");
        }
        let ok = Raster::zeroed(MIN_DIMENSION, MIN_DIMENSION, PixelFormat::Rgb8).unwrap();
        assert!(ok.encode_jxl(SaveOptions::default()).is_ok());
    }

    #[cfg(feature = "jxl")]
    #[test]
    fn decode_limits_are_enforced_on_the_declared_geometry() {
        let tight = DecodeLimits::default().with_max_coord(2);
        assert!(matches!(
            decode_jxl(&ANIM3, tight),
            Err(SourceError::CoordLimitExceeded {
                width: 4,
                height: 3,
                max_coord: 2
            })
        ));
        let small = DecodeLimits::default().with_max_pixels(4);
        assert!(matches!(
            decode_jxl(&ANIM3, small),
            Err(SourceError::DimensionLimitExceeded {
                width: 4,
                height: 3,
                max_pixels: 4
            })
        ));
        let starved = DecodeLimits::default().with_max_alloc_bytes(8);
        let err = decode_jxl(&ANIM3, starved).expect_err("8 bytes is not a 4x3 RGB frame");
        assert!(
            matches!(
                err,
                SourceError::Jxl(JxlError::DecoderAllocLimitExceeded { max_alloc_bytes: 8 })
            ),
            "{err:?}"
        );
    }

    #[cfg(feature = "jxl")]
    #[test]
    fn the_declared_frame_is_priced_before_the_frame_data_is_fed_in() {
        let big = Raster::zeroed(512, 512, PixelFormat::Rgb8).unwrap();
        let bytes = big.encode_jxl(SaveOptions::default()).unwrap();
        let needed = 512u64 * 512 * 3;

        let starved = DecodeLimits::default().with_max_alloc_bytes(256 * 1024);
        let err = decode_jxl(&bytes, starved).expect_err("256 KiB is not a 512x512 RGB frame");
        assert!(
            matches!(
                err,
                SourceError::AllocLimitExceeded {
                    what: "JPEG XL frame buffer",
                    geometry: Some(DeclaredGeometry {
                        width: 512,
                        height: 512,
                        bands: 3,
                    }),
                    needed_bytes: n,
                    max_alloc_bytes: 262_144,
                } if n == needed
            ),
            "{err:?}"
        );
        let message = err.to_string();
        assert!(message.contains("786432"), "{message}");
        assert!(message.contains("262144"), "{message}");

        let roomy = DecodeLimits::default().with_max_alloc_bytes(4 * 1024 * 1024);
        let back = decode_jxl(&bytes, roomy).expect("a 4 MiB budget holds a 512x512 RGB frame");
        assert_eq!((back.width(), back.height()), (512, 512));
    }

    #[cfg(feature = "jxl")]
    #[test]
    fn the_frame_budget_bites_at_exactly_the_declared_price() {
        let big = Raster::zeroed(512, 512, PixelFormat::Rgb8).unwrap();
        let bytes = big.encode_jxl(SaveOptions::default()).unwrap();
        let price = 512u64 * 512 * 3;

        let short = DecodeLimits::default().with_max_alloc_bytes(price - 1);
        let err = decode_jxl(&bytes, short).expect_err("786431 bytes is one short of the frame");
        assert!(
            matches!(
                err,
                SourceError::AllocLimitExceeded {
                    what: "JPEG XL frame buffer",
                    geometry: Some(DeclaredGeometry {
                        width: 512,
                        height: 512,
                        bands: 3,
                    }),
                    needed_bytes: 786_432,
                    max_alloc_bytes: 786_431,
                }
            ),
            "{err:?}"
        );

        let exact = DecodeLimits::default().with_max_alloc_bytes(price);
        let err = decode_jxl(&bytes, exact).expect_err("the decoder needs room of its own too");
        assert!(
            matches!(
                err,
                SourceError::Jxl(JxlError::DecoderAllocLimitExceeded {
                    max_alloc_bytes: 786_432
                })
            ),
            "a frame priced at exactly the budget must clear the pre-check, so the \
             only refusal left is the decoder's own tracker: {err:?}"
        );

        let deep = Raster::zeroed(256, 256, PixelFormat::Rgb16).unwrap();
        let deep_bytes = deep.encode_jxl(SaveOptions::default()).unwrap();
        let deep_price = 256u64 * 256 * 3 * 2;
        let short = DecodeLimits::default().with_max_alloc_bytes(deep_price - 1);
        let err = decode_jxl(&deep_bytes, short).expect_err("393215 bytes is one short");
        assert!(
            matches!(
                err,
                SourceError::AllocLimitExceeded {
                    what: "JPEG XL frame buffer",
                    geometry: Some(DeclaredGeometry {
                        width: 256,
                        height: 256,
                        bands: 3,
                    }),
                    needed_bytes: 393_216,
                    max_alloc_bytes: 393_215,
                }
            ),
            "{err:?}"
        );
    }

    #[cfg(feature = "jxl")]
    #[test]
    fn malformed_input_is_refused_with_a_typed_error() {
        for (name, bytes, expect_truncated) in [
            (
                "truncated in the codestream header",
                &LOSSLESS_RGB[..6],
                true,
            ),
            ("truncated in the frame body", &LOSSLESS_RGB[..40], true),
            ("container signature only", &META_OFF0[..12], true),
            ("container with no codestream", &META_OFF0[..32], true),
            ("empty", &[][..], true),
        ] {
            let err = decode_jxl(bytes, DecodeLimits::default())
                .expect_err(&format!("{name} should not decode"));
            match err {
                SourceError::Jxl(JxlError::Truncated { expected }) => {
                    assert!(expect_truncated, "{name} reported Truncated: {expected}");
                    assert!(
                        expected == "the end of the image header"
                            || expected == "the first complete frame",
                        "{name} named {expected}"
                    );
                }
                SourceError::Jxl(JxlError::Decode { ref message }) => {
                    assert!(!expect_truncated, "{name} reported Decode: {message}");
                }
                other => panic!("{name} should be a typed JxlError, got {other:?}"),
            }
        }
    }

    #[cfg(feature = "jxl")]
    #[test]
    fn a_black_ink_channel_is_refused_by_name() {
        use jxl_oxide::PixelFormat as JxlPixelFormat;

        for ok in [
            JxlPixelFormat::Gray,
            JxlPixelFormat::Graya,
            JxlPixelFormat::Rgb,
            JxlPixelFormat::Rgba,
        ] {
            assert!(check_colour_space(ok).is_ok(), "{ok:?} has no black ink");
        }

        for (space, name) in [
            (JxlPixelFormat::Cmyk, "Cmyk"),
            (JxlPixelFormat::Cmyka, "Cmyka"),
        ] {
            let err = check_colour_space(space).expect_err("a black channel is refused");
            assert!(
                matches!(&err, JxlError::CmykNotSupported { pixel_format } if pixel_format == name),
                "{err:?}"
            );
            let message = err.to_string();
            assert!(message.contains("ColorManagementSystem"), "{message}");
            assert!(message.contains("NullCms"), "{message}");
            assert!(message.contains("crate::colour"), "{message}");
        }
    }

    #[cfg(feature = "jxl")]
    #[test]
    fn the_defensive_channel_checks_report_their_own_variants() {
        for bands in [0u32, u32::from(u16::MAX) + 1] {
            let err = carrier(bands, false, 8)
                .err()
                .unwrap_or_else(|| panic!("{bands} bands should have no raster carrier"));
            assert!(
                matches!(
                    err,
                    JxlError::UnsupportedChannelCount {
                        channels,
                        max: 65535
                    } if channels == bands
                ),
                "{err:?}"
            );
        }
        for bands in 1..=5u32 {
            assert!(carrier(bands, false, 8).is_ok(), "{bands} bands");
        }

        assert!(check_channel_count(3, 3).is_ok());
        let err = check_channel_count(3, 4).expect_err("3 declared is not 4 rendered");
        assert!(
            matches!(
                err,
                JxlError::ChannelCountMismatch {
                    declared: 3,
                    rendered: 4
                }
            ),
            "{err:?}"
        );
    }

    #[cfg(feature = "jxl")]
    #[test]
    fn both_container_forms_reach_the_decoder_through_the_sniff_route() {
        assert_eq!(&LOSSLESS_RGB[..2], b"\xff\x0a");
        assert_eq!(
            &LOSSLESS_RGB16[..12],
            b"\x00\x00\x00\x0cJXL \x0d\x0a\x87\x0a"
        );
        let bare = decode_bytes_with_limits(&LOSSLESS_RGB, DecodeLimits::default()).unwrap();
        let boxed = decode_bytes_with_limits(&LOSSLESS_RGB16, DecodeLimits::default()).unwrap();
        assert_eq!(bare.format(), PixelFormat::Rgb8);
        assert_eq!(boxed.format(), PixelFormat::Rgb16);
        assert_eq!((boxed.width(), boxed.height()), (4, 3));
    }

    #[test]
    fn save_options_default_is_lossless_and_updatable() {
        let explicit = SaveOptions {
            compression: Compression::Lossless,
        };
        let updated = SaveOptions {
            ..Default::default()
        };
        assert_eq!(SaveOptions::default(), explicit);
        assert_eq!(updated, explicit);
        assert_eq!(Compression::default(), Compression::Lossless);
    }

    #[test]
    #[cfg(not(feature = "jxl"))]
    #[cfg_attr(miri, ignore)]
    fn without_the_feature_every_entry_point_is_a_typed_refusal() {
        let err = decode_jxl(&LOSSLESS_RGB, DecodeLimits::default()).unwrap_err();
        assert!(
            matches!(err, SourceError::Jxl(JxlError::FeatureNotEnabled)),
            "expected the feature-off variant, got {err:?}"
        );
        assert!(
            err.to_string().contains("JPEG XL") && err.to_string().contains("`jxl`"),
            "the refusal names the format and the feature, got {err}"
        );

        let raster = ramp_rgb();
        let err = raster.encode_jxl(SaveOptions::default()).unwrap_err();
        assert!(
            matches!(err, EncodeError::Unsupported { ref format } if format == "jxl"),
            "{err:?}"
        );

        let dir = tempfile::tempdir().unwrap();
        let err = raster
            .save_jxl(&dir.path().join("out.jxl"), SaveOptions::default())
            .unwrap_err();
        assert!(
            err.to_string().contains("jxl"),
            "save_jxl carries the encoder's wording, got {err}"
        );
    }

    #[cfg(feature = "jxl")]
    #[test]
    fn the_fuzz_corpus_decodes_or_fails_exactly_as_named() {
        let limits = DecodeLimits::default().with_max_alloc_bytes(4 * 1024 * 1024);

        let mut seen = 0usize;
        for (name, bytes) in CORPUS.iter().copied() {
            let result = decode_jxl(bytes, limits);
            seen += 1;
            if name.starts_with("valid-") {
                assert!(result.is_ok(), "{name} should decode: {:?}", result.err());
            } else if name.starts_with("rejected-") {
                let err = result.expect_err(&format!("{name} should not decode"));
                assert!(
                    matches!(err, SourceError::Jxl(_)),
                    "{name} should be a typed JxlError, got {err:?}"
                );
            } else {
                assert!(
                    name.starts_with("nocrash-"),
                    "{name} needs one of the three outcome prefixes"
                );
            }
        }
        assert!(seen >= 26, "the corpus lost seeds: only {seen} left");
    }

    #[cfg(feature = "jxl")]
    const CORPUS: &[(&str, &[u8])] = &[
        (
            "nocrash-container-box-length-overruns",
            include_bytes!("../fuzz/corpus/fuzz_jxl/nocrash-container-box-length-overruns"),
        ),
        (
            "nocrash-exif-box-shorter-than-its-offset",
            include_bytes!("../fuzz/corpus/fuzz_jxl/nocrash-exif-box-shorter-than-its-offset"),
        ),
        (
            "nocrash-header-bit-flip-byte-3",
            include_bytes!("../fuzz/corpus/fuzz_jxl/nocrash-header-bit-flip-byte-3"),
        ),
        (
            "nocrash-header-bit-flip-byte-4",
            include_bytes!("../fuzz/corpus/fuzz_jxl/nocrash-header-bit-flip-byte-4"),
        ),
        (
            "nocrash-header-bit-flip-byte-5",
            include_bytes!("../fuzz/corpus/fuzz_jxl/nocrash-header-bit-flip-byte-5"),
        ),
        (
            "nocrash-header-bit-flip-byte-6",
            include_bytes!("../fuzz/corpus/fuzz_jxl/nocrash-header-bit-flip-byte-6"),
        ),
        (
            "nocrash-header-bit-flip-byte-7",
            include_bytes!("../fuzz/corpus/fuzz_jxl/nocrash-header-bit-flip-byte-7"),
        ),
        (
            "nocrash-header-bit-flip-byte-9",
            include_bytes!("../fuzz/corpus/fuzz_jxl/nocrash-header-bit-flip-byte-9"),
        ),
        (
            "nocrash-zero-length-box-not-last",
            include_bytes!("../fuzz/corpus/fuzz_jxl/nocrash-zero-length-box-not-last"),
        ),
        (
            "rejected-codestream-magic-only",
            include_bytes!("../fuzz/corpus/fuzz_jxl/rejected-codestream-magic-only"),
        ),
        (
            "rejected-codestream-truncated-frame",
            include_bytes!("../fuzz/corpus/fuzz_jxl/rejected-codestream-truncated-frame"),
        ),
        (
            "rejected-codestream-truncated-header",
            include_bytes!("../fuzz/corpus/fuzz_jxl/rejected-codestream-truncated-header"),
        ),
        (
            "rejected-container-box-length-under-eight",
            include_bytes!("../fuzz/corpus/fuzz_jxl/rejected-container-box-length-under-eight"),
        ),
        (
            "rejected-container-no-codestream",
            include_bytes!("../fuzz/corpus/fuzz_jxl/rejected-container-no-codestream"),
        ),
        (
            "rejected-container-signature-only",
            include_bytes!("../fuzz/corpus/fuzz_jxl/rejected-container-signature-only"),
        ),
        (
            "rejected-empty",
            include_bytes!("../fuzz/corpus/fuzz_jxl/rejected-empty"),
        ),
        (
            "valid-codestream-grey8",
            include_bytes!("../fuzz/corpus/fuzz_jxl/valid-codestream-grey8"),
        ),
        (
            "valid-codestream-rgb8",
            include_bytes!("../fuzz/corpus/fuzz_jxl/valid-codestream-rgb8"),
        ),
        (
            "valid-codestream-rgba8",
            include_bytes!("../fuzz/corpus/fuzz_jxl/valid-codestream-rgba8"),
        ),
        (
            "valid-container-exif-and-xml",
            include_bytes!("../fuzz/corpus/fuzz_jxl/valid-container-exif-and-xml"),
        ),
        (
            "valid-container-float",
            include_bytes!("../fuzz/corpus/fuzz_jxl/valid-container-float"),
        ),
        (
            "valid-container-rgb16",
            include_bytes!("../fuzz/corpus/fuzz_jxl/valid-container-rgb16"),
        ),
        (
            "valid-exif-box-already-prefixed",
            include_bytes!("../fuzz/corpus/fuzz_jxl/valid-exif-box-already-prefixed"),
        ),
        (
            "valid-exif-offset-past-payload",
            include_bytes!("../fuzz/corpus/fuzz_jxl/valid-exif-offset-past-payload"),
        ),
        (
            "valid-three-frames",
            include_bytes!("../fuzz/corpus/fuzz_jxl/valid-three-frames"),
        ),
        (
            "valid-vardct",
            include_bytes!("../fuzz/corpus/fuzz_jxl/valid-vardct"),
        ),
    ];

    #[cfg(feature = "jxl")]
    #[test]
    #[cfg_attr(miri, ignore)]
    fn the_embedded_corpus_lists_every_seed_file() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("fuzz")
            .join("corpus")
            .join("fuzz_jxl");
        let on_disk = std::fs::read_dir(&dir)
            .expect("the seeded corpus is in the tree")
            .count();
        assert_eq!(CORPUS.len(), on_disk);
    }

    #[cfg(feature = "jxl")]
    #[test]
    #[ignore = "capture step: writes fixtures for capture.py --viprs, needs JXL_ORACLE_OUT"]
    fn write_oracle_inputs() {
        let dir =
            std::env::var("JXL_ORACLE_OUT").expect("JXL_ORACLE_OUT names an output directory");
        let grey = Raster::new(
            4,
            3,
            PixelFormat::Gray8,
            RAMP_PIXELS.iter().map(|p| p[0]).collect::<Vec<u8>>(),
        )
        .unwrap();
        for (name, raster) in [
            ("viprs_rgb", ramp_rgb()),
            ("viprs_rgba", ramp_rgba()),
            ("viprs_grey", grey),
            ("viprs_rgb16", ramp_rgb16()),
        ] {
            raster
                .save_jxl(
                    Path::new(&format!("{dir}/{name}.jxl")),
                    SaveOptions::default(),
                )
                .unwrap();
        }
    }

    #[cfg(feature = "jxl")]
    const ANIM4_DELAY: [u8; 251] = [
        0xff, 0x0a, 0x10, 0x30, 0xc1, 0x68, 0x10, 0x13, 0x08, 0x00, 0xb6, 0x00, 0x00, 0xc8, 0x00,
        0x4b, 0x18, 0x8b, 0x15, 0x92, 0x48, 0xac, 0xee, 0x6e, 0x9e, 0x73, 0x48, 0xfd, 0x97, 0xea,
        0x17, 0x88, 0x05, 0x40, 0x03, 0x56, 0xd8, 0xfa, 0x6a, 0x05, 0xad, 0xa0, 0xca, 0xfd, 0x08,
        0x5e, 0xeb, 0x86, 0xaf, 0xc8, 0xb9, 0x63, 0x38, 0x26, 0xef, 0x45, 0x69, 0xb3, 0x3a, 0x38,
        0x4f, 0xeb, 0x60, 0x10, 0x00, 0x08, 0x00, 0x0e, 0x01, 0x00, 0xcc, 0x00, 0x4b, 0x18, 0x8b,
        0x15, 0x0a, 0x1d, 0xbb, 0x6d, 0x25, 0xd2, 0x6a, 0xff, 0x05, 0x82, 0x01, 0xf8, 0xcb, 0x14,
        0xb2, 0x73, 0xf6, 0x2d, 0x76, 0xcc, 0x8e, 0x4d, 0x4f, 0xaf, 0xee, 0x1c, 0xec, 0x85, 0x57,
        0x6c, 0xd7, 0xd9, 0xc4, 0x25, 0xb2, 0xd2, 0x82, 0x90, 0xc0, 0xdc, 0xca, 0x54, 0x20, 0x22,
        0x10, 0x18, 0x28, 0x08, 0x00, 0x22, 0x03, 0x00, 0xd8, 0x00, 0x4b, 0x18, 0x8b, 0x15, 0x0a,
        0x25, 0x70, 0xdb, 0x4a, 0x24, 0xd2, 0xee, 0xbf, 0x40, 0x30, 0x00, 0xdf, 0x52, 0x99, 0x64,
        0x9f, 0x7c, 0x8a, 0x6c, 0x93, 0x6d, 0xd5, 0x83, 0x77, 0x6e, 0x50, 0xf4, 0xb9, 0x3d, 0x33,
        0x03, 0xf2, 0x5c, 0xeb, 0x1e, 0xc6, 0x56, 0x36, 0x1a, 0x8e, 0x40, 0xd6, 0x45, 0x80, 0x88,
        0x40, 0x60, 0x20, 0x00, 0x08, 0x00, 0x32, 0x04, 0x00, 0xf0, 0x00, 0x4b, 0x18, 0x8b, 0x15,
        0x52, 0x5c, 0xd2, 0x6f, 0xf7, 0x8a, 0x17, 0x91, 0x0f, 0xe2, 0xf2, 0xba, 0xfb, 0xd1, 0x5a,
        0xd6, 0x3e, 0xb7, 0x0b, 0x04, 0x03, 0xa0, 0x49, 0x5d, 0xf2, 0xf2, 0xff, 0x42, 0xa5, 0x2e,
        0xef, 0xee, 0x50, 0x8e, 0x87, 0x1f, 0x7a, 0xc5, 0x5e, 0x0c, 0x9c, 0x18, 0x6d, 0x66, 0x07,
        0xf4, 0xf2, 0x8c, 0x36, 0x55, 0x0f, 0x78, 0x37, 0x84, 0x0e, 0x11,
    ];

    #[cfg(feature = "jxl")]
    const ANIM4_ROLL: [u8; 144] = [
        0, 0, 0, 5, 11, 3, 10, 22, 6, 15, 33, 9, 25, 7, 13, 30, 18, 16, 35, 29, 19, 40, 40, 22, 50,
        14, 26, 55, 25, 29, 60, 36, 32, 65, 47, 35, 75, 21, 39, 80, 32, 42, 85, 43, 45, 90, 54, 48,
        100, 28, 52, 105, 39, 55, 110, 50, 58, 115, 61, 61, 125, 35, 65, 130, 46, 68, 135, 57, 71,
        140, 68, 74, 150, 42, 78, 155, 53, 81, 160, 64, 84, 165, 75, 87, 175, 49, 91, 180, 60, 94,
        185, 71, 97, 190, 82, 100, 200, 56, 104, 205, 67, 107, 210, 78, 110, 215, 89, 113, 225, 63,
        117, 230, 74, 120, 235, 85, 123, 240, 96, 126, 250, 70, 130, 255, 81, 133, 4, 92, 136, 9,
        103, 139, 19, 77, 143, 24, 88, 146, 29, 99, 149, 34, 110, 152,
    ];

    #[cfg(feature = "jxl")]
    fn all_pages() -> LoadOptions {
        LoadOptions::default().with_n(-1)
    }

    #[cfg(feature = "jxl")]
    #[test]
    fn every_keyframe_stacks_into_one_roll() {
        let raster = decode_jxl_with(&ANIM4_DELAY, DecodeLimits::default(), all_pages())
            .expect("the four-frame capture decodes");
        assert_eq!((raster.width(), raster.height()), (4, 12));
        assert_eq!(raster.format(), PixelFormat::Rgb8);
        assert_eq!(raster.data(), &ANIM4_ROLL[..]);
        assert_eq!(raster.get_page_height(), 3);
        assert_eq!(raster.pages_loaded(), 4);
        assert_eq!(raster.get_n_pages(), 4);
    }

    #[cfg(feature = "jxl")]
    #[test]
    fn the_delays_are_milliseconds_and_there_is_no_gif_loop() {
        let raster = decode_jxl_with(&ANIM4_DELAY, DecodeLimits::default(), all_pages())
            .expect("the four-frame capture decodes");
        assert_eq!(
            raster.get_int_array("delay"),
            Some(&[45i64, 67, 200, 12][..])
        );
        assert_eq!(raster.get_field("loop"), Some(MetadataValue::Int(3)));
        assert_eq!(raster.get_field("gif-delay"), Some(MetadataValue::Int(4)));
        assert_eq!(raster.get_field("gif-loop"), None);
    }

    #[cfg(feature = "jxl")]
    #[test]
    fn a_multipage_document_carries_no_delay_and_no_loop() {
        for (bytes, pages) in [(&ANIM3[..], 3u32), (&ANIM5[..], 5)] {
            let raster = decode_jxl_with(bytes, DecodeLimits::default(), all_pages())
                .expect("a multipage file loads every page");
            assert_eq!(raster.width(), 4);
            assert_eq!(raster.height(), 3 * pages);
            assert_eq!(raster.get_page_height(), 3, "{pages} pages");
            assert_eq!(raster.pages_loaded(), pages);
            assert_eq!(raster.get_n_pages(), pages);
            for field in ["delay", "loop", "gif-delay", "gif-loop"] {
                assert_eq!(raster.get_field(field), None, "{field} on a document");
            }
        }
    }

    #[cfg(feature = "jxl")]
    #[test]
    fn a_frame_duration_becomes_milliseconds_or_nothing() {
        for (ticks, millis) in [(45u32, 45u32), (67, 67), (200, 200), (12, 12), (0, 0)] {
            assert_eq!(
                frame_millis(ticks, 1000, 1).expect("1000/1 is a rate"),
                Some(FrameDelay::from_millis(millis)),
                "{ticks} ticks at 1000/1"
            );
        }
        assert_eq!(
            frame_millis(3, 10, 1).expect("10/1 is a rate"),
            Some(FrameDelay::from_millis(300))
        );
        assert_eq!(
            frame_millis(1, 30000, 1001).expect("30000/1001 is a rate"),
            Some(FrameDelay::from_millis(33))
        );
        assert_eq!(
            frame_millis(30, 30000, 1001).expect("30000/1001 is a rate"),
            Some(FrameDelay::from_millis(1001))
        );
        assert_eq!(
            frame_millis(0xffff_ffff, 1000, 1).expect("1000/1 is a rate"),
            None
        );
        assert!(matches!(
            frame_millis(45, 0, 1),
            Err(JxlError::BadAnimationRate {
                tps_numerator: 0,
                tps_denominator: 1
            })
        ));
        assert_ne!(frame_millis(45, 0, 1).ok(), Some(None), "not the sentinel");
        assert_eq!(
            frame_millis(0xffff_ffff, 30000, 1001).expect("30000/1001 is a rate"),
            None
        );
        assert_eq!(
            frame_millis(0xffff_fffe, 1, 1).expect("1/1 is a rate"),
            Some(FrameDelay::from_millis(u32::MAX))
        );
    }

    #[cfg(feature = "jxl")]
    #[test]
    fn a_partial_load_subsets_the_delay_array() {
        let raster = decode_jxl_with(
            &ANIM4_DELAY,
            DecodeLimits::default(),
            LoadOptions::default().with_page(1).with_n(2),
        )
        .expect("frames 1 and 2 exist");
        assert_eq!((raster.width(), raster.height()), (4, 6));
        assert_eq!(raster.data(), &ANIM4_ROLL[36..108]);
        assert_eq!(raster.pages_loaded(), 2);
        assert_eq!(raster.get_page_height(), 3);
        assert_eq!(raster.get_int_array("delay"), Some(&[67i64, 200][..]));
        assert_eq!(raster.get_field("gif-delay"), Some(MetadataValue::Int(7)));
        assert_eq!(raster.get_n_pages(), 4);
    }

    #[cfg(feature = "jxl")]
    #[test]
    fn a_one_page_load_carries_no_page_split() {
        for (page, delay) in [(0u32, 45i64), (1, 67), (2, 200), (3, 12)] {
            let raster = decode_jxl_with(
                &ANIM4_DELAY,
                DecodeLimits::default(),
                LoadOptions::default().with_page(page),
            )
            .expect("every page of a four-frame file loads");
            assert_eq!((raster.width(), raster.height()), (4, 3), "page {page}");
            assert_eq!(raster.get_field("page-height"), None, "page {page}");
            assert_eq!(
                raster.data(),
                &ANIM4_ROLL[page as usize * 36..page as usize * 36 + 36],
                "page {page}"
            );
            assert_eq!(
                raster.get_int_array("delay"),
                Some(&[delay][..]),
                "page {page}"
            );
        }
        let default = decode_jxl(&ANIM4_DELAY, DecodeLimits::default())
            .expect("the default load reads one frame");
        assert_eq!((default.width(), default.height()), (4, 3));
        assert_eq!(default.data(), &ANIM4_ROLL[..36]);
        assert_eq!(default.get_n_pages(), 4);
        assert_eq!(
            LoadOptions::default(),
            LoadOptions::default().with_page(0).with_n(1)
        );
    }

    #[cfg(feature = "jxl")]
    #[test]
    fn a_page_past_the_end_is_refused_rather_than_clamped() {
        assert!(
            decode_jxl_with(
                &ANIM4_DELAY,
                DecodeLimits::default(),
                LoadOptions::default().with_page(3).with_n(1),
            )
            .is_ok()
        );
        for (page, n) in [(4u32, 1i32), (2, 5), (0, 0), (9, -1), (0, -2)] {
            let err = decode_jxl_with(
                &ANIM4_DELAY,
                DecodeLimits::default(),
                LoadOptions::default().with_page(page).with_n(n),
            )
            .expect_err("vips calls this a bad page number");
            assert!(
                matches!(
                    err,
                    SourceError::PageOutOfRange {
                        format: "jxl",
                        pages: 4,
                        ..
                    }
                ),
                "page={page} n={n} got {err:?}"
            );
        }
        let err = decode_jxl_with(
            &LOSSLESS_RGB,
            DecodeLimits::default(),
            LoadOptions::default().with_page(1).with_n(1),
        )
        .expect_err("a still has one page");
        assert!(
            matches!(err, SourceError::PageOutOfRange { pages: 1, .. }),
            "got {err:?}"
        );
    }

    #[cfg(feature = "jxl")]
    #[test]
    fn a_still_image_has_no_animation_fields() {
        for options in [LoadOptions::default(), all_pages()] {
            let raster = decode_jxl_with(&LOSSLESS_RGB, DecodeLimits::default(), options)
                .expect("a still loads under either option shape");
            assert_eq!((raster.width(), raster.height()), (4, 3));
            for field in ["delay", "loop", "gif-delay", "gif-loop", "n-pages"] {
                assert_eq!(raster.get_field(field), None, "{field} on a still");
            }
        }
    }

    #[cfg(feature = "jxl")]
    #[test]
    fn a_page_of_the_roll_is_the_page_loaded_on_its_own() {
        for (bytes, pages) in [(&ANIM4_DELAY[..], 4u32), (&ANIM3[..], 3)] {
            let roll = decode_jxl_with(bytes, DecodeLimits::default(), all_pages())
                .expect("the capture decodes");
            assert_eq!(roll.pages_loaded(), pages);
            for page in 0..roll.pages_loaded() {
                let extracted = roll.try_extract_page(page).expect("page is in range");
                let alone = decode_jxl_with(
                    bytes,
                    DecodeLimits::default(),
                    LoadOptions::default().with_page(page),
                )
                .expect("page is in range");
                assert_eq!(
                    (extracted.width(), extracted.height()),
                    (alone.width(), alone.height()),
                    "page {page}"
                );
                assert_eq!(extracted.data(), alone.data(), "page {page}");
            }
        }
    }

    #[cfg(feature = "jxl")]
    #[test]
    fn the_ceilings_are_checked_against_the_roll_not_the_frame() {
        let pixels = DecodeLimits::default().with_max_pixels(40);
        assert!(
            decode_jxl_with(&ANIM4_DELAY, pixels, LoadOptions::default()).is_ok(),
            "one frame fits under 40 pixels"
        );
        assert!(
            matches!(
                decode_jxl_with(&ANIM4_DELAY, pixels, all_pages()),
                Err(SourceError::DimensionLimitExceeded { height: 12, .. })
            ),
            "four frames do not"
        );

        let coord = DecodeLimits::default().with_max_coord(6);
        assert!(decode_jxl_with(&ANIM4_DELAY, coord, LoadOptions::default()).is_ok());
        assert!(matches!(
            decode_jxl_with(&ANIM4_DELAY, coord, all_pages()),
            Err(SourceError::CoordLimitExceeded { height: 12, .. })
        ));
    }

    #[cfg(feature = "jxl")]
    #[test]
    fn a_multi_page_roll_saved_back_is_one_tall_still() {
        let roll = decode_jxl_with(&ANIM4_DELAY, DecodeLimits::default(), all_pages())
            .expect("the four-frame capture decodes");
        assert_eq!(roll.pages_loaded(), 4);

        let bytes = roll
            .encode_jxl(SaveOptions::default())
            .expect("a 4x12 Rgb8 raster encodes");
        let back = decode_jxl(&bytes, DecodeLimits::default()).expect("it reads back");
        assert_eq!((back.width(), back.height()), (4, 12));
        assert_eq!(back.data(), &ANIM4_ROLL[..]);
        assert_eq!(back.pages_loaded(), 1);
        for field in ["n-pages", "page-height", "delay", "loop"] {
            assert_eq!(back.get_field(field), None, "{field} on the round trip");
        }
    }
}
