use std::io::Cursor;
use std::num::NonZeroU16;

use exr::prelude::{ReadChannels, ReadLayers};
use thiserror::Error;

use crate::conversion::Interpretation;
use crate::imageio::MetadataValue;
use crate::pixel::PixelFormat;
use crate::raster::{Raster, RasterError, buffer_len};
use crate::source::{DecodeLimits, SourceError};

pub(crate) const MAGIC: [u8; 4] = [0x76, 0x2f, 0x31, 0x01];

const SAMPLE_BYTES: usize = 4;

const CHANNEL_R: &str = "R";
const CHANNEL_G: &str = "G";
const CHANNEL_B: &str = "B";
const CHANNEL_A: &str = "A";
const CHANNEL_Y: &str = "Y";

#[derive(Debug, Error)]
#[non_exhaustive]
pub enum ExrError {
    #[error("exr: expected the magic bytes 76 2f 31 01, found {found:02x?}")]
    BadMagic { found: Vec<u8> },
    #[error("exr: {message}")]
    Decode { message: String },
    #[error("exr: deep data is not supported; the first part declares deep samples")]
    DeepData,
    #[error(
        "exr: channel {channel:?} stores 32-bit unsigned integers, which need the \
         uint sample carrier (issue #517); only HALF and FLOAT channels load"
    )]
    UnsupportedSampleType { channel: String },
    #[error(
        "exr: channel {channel:?} is subsampled {x_sampling}x{y_sampling}; only \
         1x1 channels load"
    )]
    SubsampledChannel {
        channel: String,
        x_sampling: usize,
        y_sampling: usize,
    },
    #[error("exr: the first part declares no channels")]
    NoChannels,
    #[error("exr: declared data window {width}x{height} is out of bounds")]
    DimensionOutOfBounds { width: u64, height: u64 },
    #[error("exr: {channels} channels exceed the {max}-band carrier ceiling")]
    TooManyChannels { channels: usize, max: usize },
    #[error(
        "exr: the decoder returned a {got_width}x{got_height} layer where the \
         first part declares {want_width}x{want_height}; a multi-part file whose \
         first part cannot be decoded is not supported"
    )]
    PartMismatch {
        got_width: usize,
        got_height: usize,
        want_width: u32,
        want_height: u32,
    },
    #[error(
        "exr: channel {channel:?} carries {samples} samples for a {expected}-pixel \
         data window"
    )]
    ChannelSizeMismatch {
        channel: String,
        samples: usize,
        expected: usize,
    },
    #[error(transparent)]
    Raster(#[from] RasterError),
}

impl From<exr::error::Error> for ExrError {
    fn from(err: exr::error::Error) -> Self {
        Self::Decode {
            message: err.to_string(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Selection {
    names: Vec<String>,
    interpretation: Interpretation,
}

pub fn decode_exr(bytes: &[u8], limits: DecodeLimits) -> Result<Raster, SourceError> {
    if !bytes.starts_with(&MAGIC) {
        return Err(ExrError::BadMagic {
            found: bytes[..bytes.len().min(MAGIC.len())].to_vec(),
        }
        .into());
    }

    let meta = exr::meta::MetaData::read_from_buffered(Cursor::new(bytes), false)
        .map_err(ExrError::from)?;
    let part_count = meta.headers.len();
    let header = meta.headers.first().ok_or(ExrError::Decode {
        message: "the file declares no parts".to_owned(),
    })?;

    if header.deep {
        return Err(ExrError::DeepData.into());
    }

    let (width, height) = check_geometry(header.layer_size, limits)?;
    let selection = select_channels(&header.channels)?;
    let bands = selection.names.len();
    let band_count =
        u16::try_from(bands)
            .ok()
            .and_then(NonZeroU16::new)
            .ok_or(ExrError::TooManyChannels {
                channels: bands,
                max: usize::from(u16::MAX),
            })?;

    let declared = header.channels.list.len();
    limits.check_image_alloc(
        "OpenEXR sample buffers",
        width,
        height,
        declared as u64,
        SAMPLE_BYTES as u64,
    )?;

    let image = exr::prelude::read()
        .no_deep_data()
        .largest_resolution_level()
        .all_channels()
        .first_valid_layer()
        .all_attributes()
        .non_parallel()
        .from_buffered(Cursor::new(bytes))
        .map_err(ExrError::from)?;
    let layer = &image.layer_data;

    let exr::math::Vec2(got_w, got_h) = layer.size;
    if got_w != width as usize || got_h != height as usize {
        return Err(ExrError::PartMismatch {
            got_width: got_w,
            got_height: got_h,
            want_width: width,
            want_height: height,
        }
        .into());
    }

    let pixels = buffer_len(width, height, 1).map_err(ExrError::Raster)?;
    let mut data =
        vec![0u8; buffer_len(width, height, bands * SAMPLE_BYTES).map_err(ExrError::Raster)?];
    for (band, name) in selection.names.iter().enumerate() {
        let channel = layer
            .channel_data
            .list
            .iter()
            .find(|c| c.name.as_slice() == name.as_bytes())
            .ok_or(ExrError::PartMismatch {
                got_width: got_w,
                got_height: got_h,
                want_width: width,
                want_height: height,
            })?;
        write_channel(&mut data, &channel.sample_data, name, band, bands, pixels)?;
    }

    let format = PixelFormat::with_channels(usize::from(band_count.get()), SAMPLE_BYTES)
        .expect("a non-zero band count at the 4-byte float depth is a valid format");
    let mut raster = Raster::new(width, height, format, data).map_err(ExrError::Raster)?;
    raster.meta.interpretation = Some(selection.interpretation);
    attach_fields(&mut raster, header, &selection, part_count);
    Ok(raster)
}

fn check_geometry(
    size: exr::math::Vec2<usize>,
    limits: DecodeLimits,
) -> Result<(u32, u32), SourceError> {
    let exr::math::Vec2(w, h) = size;
    let (Ok(width), Ok(height)) = (u32::try_from(w), u32::try_from(h)) else {
        return Err(ExrError::DimensionOutOfBounds {
            width: w as u64,
            height: h as u64,
        }
        .into());
    };
    if width == 0 || height == 0 {
        return Err(ExrError::DimensionOutOfBounds {
            width: u64::from(width),
            height: u64::from(height),
        }
        .into());
    }
    limits.check_coord(width, height)?;
    limits.check_pixels(width, height)?;
    Ok((width, height))
}

fn select_channels(channels: &exr::meta::attribute::ChannelList) -> Result<Selection, ExrError> {
    let names: Vec<String> = channels.list.iter().map(|c| c.name.to_string()).collect();
    if names.is_empty() {
        return Err(ExrError::NoChannels);
    }
    let has = |want: &str| names.iter().any(|n| n == want);

    let (selected, interpretation) = if has(CHANNEL_R) && has(CHANNEL_G) && has(CHANNEL_B) {
        let mut v = vec![
            CHANNEL_R.to_owned(),
            CHANNEL_G.to_owned(),
            CHANNEL_B.to_owned(),
        ];
        if has(CHANNEL_A) {
            v.push(CHANNEL_A.to_owned());
        }
        (v, Interpretation::ScRgb)
    } else if has(CHANNEL_Y) {
        let mut v = vec![CHANNEL_Y.to_owned()];
        if has(CHANNEL_A) {
            v.push(CHANNEL_A.to_owned());
        }
        (v, Interpretation::Multiband)
    } else {
        (names.clone(), Interpretation::Multiband)
    };

    for name in &selected {
        let Some(desc) = channels
            .list
            .iter()
            .find(|c| c.name.as_slice() == name.as_bytes())
        else {
            continue;
        };
        if desc.sample_type == exr::meta::attribute::SampleType::U32 {
            return Err(ExrError::UnsupportedSampleType {
                channel: name.clone(),
            });
        }
        let exr::math::Vec2(sx, sy) = desc.sampling;
        if sx != 1 || sy != 1 {
            return Err(ExrError::SubsampledChannel {
                channel: name.clone(),
                x_sampling: sx,
                y_sampling: sy,
            });
        }
    }

    Ok(Selection {
        names: selected,
        interpretation,
    })
}

fn write_channel(
    data: &mut [u8],
    samples: &exr::image::FlatSamples,
    name: &str,
    band: usize,
    bands: usize,
    pixels: usize,
) -> Result<(), ExrError> {
    let len = samples.len();
    if len != pixels {
        return Err(ExrError::ChannelSizeMismatch {
            channel: name.to_owned(),
            samples: len,
            expected: pixels,
        });
    }
    let mut put = |i: usize, v: f32| {
        let off = (i * bands + band) * SAMPLE_BYTES;
        data[off..off + SAMPLE_BYTES].copy_from_slice(&v.to_ne_bytes());
    };
    match samples {
        exr::image::FlatSamples::F16(v) => {
            for (i, s) in v.iter().enumerate() {
                put(i, s.to_f32());
            }
        }
        exr::image::FlatSamples::F32(v) => {
            for (i, s) in v.iter().enumerate() {
                put(i, *s);
            }
        }
        exr::image::FlatSamples::U32(_) => {
            return Err(ExrError::UnsupportedSampleType {
                channel: name.to_owned(),
            });
        }
    }
    Ok(())
}

fn attach_fields(
    raster: &mut Raster,
    header: &exr::meta::header::Header,
    selection: &Selection,
    part_count: usize,
) {
    raster.fields.set(
        "exr-channels",
        MetadataValue::Str(selection.names.join(",")),
    );
    raster.fields.set(
        "exr-compression",
        MetadataValue::Str(compression_name(header.compression).to_owned()),
    );
    let exr::math::Vec2(left, top) = header.own_attributes.layer_position;
    raster
        .fields
        .set("exr-data-window-left", MetadataValue::Int(i64::from(left)));
    raster
        .fields
        .set("exr-data-window-top", MetadataValue::Int(i64::from(top)));
    raster
        .fields
        .set("exr-parts", MetadataValue::Int(part_count as i64));
    if let exr::meta::BlockDescription::Tiles(tiles) = header.blocks {
        let exr::math::Vec2(tw, th) = tiles.tile_size;
        raster
            .fields
            .set("tile-width", MetadataValue::Int(tw as i64));
        raster
            .fields
            .set("tile-height", MetadataValue::Int(th as i64));
    }
}

const fn compression_name(compression: exr::compression::Compression) -> &'static str {
    use exr::compression::Compression;
    match compression {
        Compression::Uncompressed => "none",
        Compression::RLE => "rle",
        Compression::ZIP1 => "zips",
        Compression::ZIP16 => "zip",
        Compression::PIZ => "piz",
        Compression::PXR24 => "pxr24",
        Compression::B44 => "b44",
        Compression::B44A => "b44a",
        Compression::DWAA(_) => "dwaa",
        Compression::DWAB(_) => "dwab",
        Compression::HTJ2K32 => "ht-j2k-32",
        Compression::HTJ2K256 => "ht-j2k-256",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::source::DeclaredGeometry;

    fn fixture(name: &str) -> Vec<u8> {
        match name {
            "rgb_half_zip" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-exr/fixtures/rgb_half_zip.exr"
            ))
            .to_vec(),
            "rgba_aov_half_zip" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-exr/fixtures/rgba_aov_half_zip.exr"
            ))
            .to_vec(),
            "rgba_float_fine" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-exr/fixtures/rgba_float_fine.exr"
            ))
            .to_vec(),
            "rgba_half_1x1" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-exr/fixtures/rgba_half_1x1.exr"
            ))
            .to_vec(),
            "rgba_half_b44" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-exr/fixtures/rgba_half_b44.exr"
            ))
            .to_vec(),
            "rgba_half_b44a" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-exr/fixtures/rgba_half_b44a.exr"
            ))
            .to_vec(),
            "rgba_half_display" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-exr/fixtures/rgba_half_display.exr"
            ))
            .to_vec(),
            "rgba_half_dwaa" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-exr/fixtures/rgba_half_dwaa.exr"
            ))
            .to_vec(),
            "rgba_half_dwab" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-exr/fixtures/rgba_half_dwab.exr"
            ))
            .to_vec(),
            "rgba_half_none" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-exr/fixtures/rgba_half_none.exr"
            ))
            .to_vec(),
            "rgba_half_offset" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-exr/fixtures/rgba_half_offset.exr"
            ))
            .to_vec(),
            "rgba_half_piz" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-exr/fixtures/rgba_half_piz.exr"
            ))
            .to_vec(),
            "rgba_half_pxr24" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-exr/fixtures/rgba_half_pxr24.exr"
            ))
            .to_vec(),
            "rgba_half_rle" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-exr/fixtures/rgba_half_rle.exr"
            ))
            .to_vec(),
            "rgba_half_tiled_ragged" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-exr/fixtures/rgba_half_tiled_ragged.exr"
            ))
            .to_vec(),
            "rgba_half_tiled" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-exr/fixtures/rgba_half_tiled.exr"
            ))
            .to_vec(),
            "rgba_half_zip" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-exr/fixtures/rgba_half_zip.exr"
            ))
            .to_vec(),
            "rgba_half_zips" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-exr/fixtures/rgba_half_zips.exr"
            ))
            .to_vec(),
            "rgba_uint_zip" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-exr/fixtures/rgba_uint_zip.exr"
            ))
            .to_vec(),
            "y_half_zip" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-exr/fixtures/y_half_zip.exr"
            ))
            .to_vec(),
            "z_float_zip" => include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/oracle-captures/foreign-exr/fixtures/z_float_zip.exr"
            ))
            .to_vec(),
            other => panic!("fixture {other} is not embedded"),
        }
    }

    fn samples(raster: &Raster) -> Vec<f32> {
        let data = raster.data();
        (0..data.len() / SAMPLE_BYTES)
            .map(|i| {
                let mut raw = [0u8; SAMPLE_BYTES];
                raw.copy_from_slice(&data[i * SAMPLE_BYTES..(i + 1) * SAMPLE_BYTES]);
                f32::from_ne_bytes(raw)
            })
            .collect()
    }

    fn ramp(x: usize, y: usize, width: usize, b: usize, step: f32) -> f32 {
        (x + y * width + b * 7) as f32 * step
    }

    #[test]
    fn rgba_half_decodes_exactly() {
        let raster = decode_exr(&fixture("rgba_half_zip"), DecodeLimits::default()).unwrap();
        assert_eq!((raster.width(), raster.height()), (8, 4));
        assert_eq!(raster.format().channels(), 4);
        assert!(raster.format().is_float());
        assert_eq!(raster.interpretation(), Interpretation::ScRgb);

        let got = samples(&raster);
        assert_eq!(got.len(), 8 * 4 * 4);
        for y in 0..4 {
            for x in 0..8 {
                for b in 0..4 {
                    let want = ramp(x, y, 8, b, 0.5);
                    let idx = (y * 8 + x) * 4 + b;
                    assert_eq!(
                        got[idx], want,
                        "sample ({x}, {y}) band {b}: half widens to f32 exactly, \
                         so this must be equal and not merely close"
                    );
                }
            }
        }
    }

    #[test]
    fn lossless_compressions_agree_byte_for_byte() {
        let reference = decode_exr(&fixture("rgba_half_zip"), DecodeLimits::default()).unwrap();
        for name in [
            "rgba_half_none",
            "rgba_half_rle",
            "rgba_half_zips",
            "rgba_half_piz",
            "rgba_half_pxr24",
        ] {
            let raster = decode_exr(&fixture(name), DecodeLimits::default()).unwrap();
            assert_eq!(
                raster.data(),
                reference.data(),
                "{name} is a lossless coding of the same payload, so it must \
                 decode byte for byte to the ZIP result"
            );
        }
    }

    #[test]
    fn tiled_matches_scanline_and_reports_tile_size() {
        let reference = decode_exr(&fixture("rgba_half_zip"), DecodeLimits::default()).unwrap();
        let tiled = decode_exr(&fixture("rgba_half_tiled"), DecodeLimits::default()).unwrap();
        assert_eq!(tiled.data(), reference.data());
        assert_eq!(tiled.get_field("tile-width"), Some(MetadataValue::Int(4)));
        assert_eq!(tiled.get_field("tile-height"), Some(MetadataValue::Int(2)));
        assert_eq!(reference.get_field("tile-width"), None);
    }

    #[test]
    fn ragged_tiles_decode_their_edges() {
        let raster =
            decode_exr(&fixture("rgba_half_tiled_ragged"), DecodeLimits::default()).unwrap();
        assert_eq!((raster.width(), raster.height()), (7, 5));
        let got = samples(&raster);
        for y in 0..5 {
            for x in 0..7 {
                for b in 0..4 {
                    let want = ramp(x, y, 7, b, 0.5);
                    assert_eq!(got[(y * 7 + x) * 4 + b], want, "({x}, {y}) band {b}");
                }
            }
        }
    }

    #[test]
    fn float_channels_keep_full_precision_where_vips_rounds_to_half() {
        let raster = decode_exr(&fixture("rgba_float_fine"), DecodeLimits::default()).unwrap();
        let got = samples(&raster);

        let want = 7.0f32 * (1.0f32 / 3.0f32);
        assert_eq!(
            got[1], want,
            "a FLOAT channel is copied through, not quantised"
        );

        let vips_value = 2.333_984_4f32;
        assert_ne!(
            got[1], vips_value,
            "this test is the whole point of not going through ImfRgba; if it \
             passes trivially the fixture has stopped discriminating"
        );
        let half_of_want = f32::from(exr::prelude::f16::from_f32(want));
        assert_eq!(
            half_of_want, vips_value,
            "the vips value must be exactly the half rounding of the true sample, \
             which is what makes the divergence attributable rather than noise"
        );
    }

    #[test]
    fn rgb_without_alpha_stays_three_bands() {
        let raster = decode_exr(&fixture("rgb_half_zip"), DecodeLimits::default()).unwrap();
        assert_eq!(raster.format().channels(), 3);
        assert_eq!(
            raster.get_field("exr-channels"),
            Some(MetadataValue::Str("R,G,B".to_owned()))
        );
        let got = samples(&raster);
        assert_eq!(&got[..3], &[0.0, 3.5, 7.0]);
    }

    #[test]
    fn luminance_only_file_stays_one_band() {
        let raster = decode_exr(&fixture("y_half_zip"), DecodeLimits::default()).unwrap();
        assert_eq!(raster.format().channels(), 1);
        assert_eq!(raster.interpretation(), Interpretation::Multiband);
        assert_eq!(
            raster.get_field("exr-channels"),
            Some(MetadataValue::Str("Y".to_owned()))
        );
        let got = samples(&raster);
        assert_eq!(&got[..2], &[0.0, 0.5]);
    }

    #[test]
    fn depth_only_file_survives_where_vips_returns_black() {
        let raster = decode_exr(&fixture("z_float_zip"), DecodeLimits::default()).unwrap();
        assert_eq!(raster.format().channels(), 1);
        assert_eq!(
            raster.get_field("exr-channels"),
            Some(MetadataValue::Str("Z".to_owned()))
        );
        let got = samples(&raster);
        assert_eq!(&got[..3], &[0.0, 0.5, 1.0]);
        assert!(
            got.iter().any(|s| *s != 0.0),
            "vips decodes this file to all zeros; the point of the name-based \
             selection is that libviprs does not"
        );
    }

    #[test]
    fn offset_data_window_normalises_to_the_origin() {
        let reference = decode_exr(&fixture("rgba_half_zip"), DecodeLimits::default()).unwrap();
        let offset = decode_exr(&fixture("rgba_half_offset"), DecodeLimits::default()).unwrap();
        assert_eq!((offset.width(), offset.height()), (8, 4));
        assert_eq!(offset.data(), reference.data());
        assert_eq!(
            offset.get_field("exr-data-window-left"),
            Some(MetadataValue::Int(5))
        );
        assert_eq!(
            offset.get_field("exr-data-window-top"),
            Some(MetadataValue::Int(7))
        );
    }

    #[test]
    fn display_window_does_not_size_the_image() {
        let raster = decode_exr(&fixture("rgba_half_display"), DecodeLimits::default()).unwrap();
        assert_eq!((raster.width(), raster.height()), (8, 4));
    }

    #[test]
    fn uint_channels_are_refused_by_variant() {
        let err = decode_exr(&fixture("rgba_uint_zip"), DecodeLimits::default()).unwrap_err();
        assert!(
            matches!(
                &err,
                SourceError::Exr(ExrError::UnsupportedSampleType { channel })
                    if channel == CHANNEL_R
            ),
            "expected UnsupportedSampleType for the first selected channel, got {err:?}"
        );
        assert!(
            err.to_string().contains("#517"),
            "the message must name the tracking issue so the ceiling is \
             actionable, got {err}"
        );
    }

    #[test]
    fn alloc_budget_is_checked_before_decoding() {
        let limits = DecodeLimits::default().with_max_alloc_bytes(511);
        let err = decode_exr(&fixture("rgba_half_zip"), limits).unwrap_err();
        assert!(
            matches!(
                err,
                SourceError::AllocLimitExceeded {
                    what: "OpenEXR sample buffers",
                    geometry: Some(DeclaredGeometry {
                        width: 8,
                        height: 4,
                        bands: 4,
                    }),
                    needed_bytes: 512,
                    max_alloc_bytes: 511,
                }
            ),
            "expected the 8x4x4 geometry to be priced at 512 bytes, got {err:?}"
        );
    }

    #[test]
    fn the_window_budget_bites_at_exactly_the_declared_price() {
        let exact = DecodeLimits::default().with_max_alloc_bytes(512);
        let raster = decode_exr(&fixture("rgba_half_zip"), exact)
            .expect("512 bytes is exactly the 8x4x4 declared window");
        assert_eq!((raster.width(), raster.height()), (8, 4));
        assert_eq!(raster.format().channels(), 4);

        let short = DecodeLimits::default().with_max_alloc_bytes(511);
        assert!(matches!(
            decode_exr(&fixture("rgba_half_zip"), short),
            Err(SourceError::AllocLimitExceeded {
                needed_bytes: 512,
                ..
            })
        ));
    }

    #[test]
    fn alloc_budget_prices_every_declared_channel_not_only_the_selected_ones() {
        let selected_price = 8 * 4 * 4 * SAMPLE_BYTES as u64;
        assert_eq!(
            selected_price, 512,
            "the four selected bands cost this much"
        );
        let limits = DecodeLimits::default().with_max_alloc_bytes(1024);
        assert!(
            selected_price <= 1024,
            "the budget has to sit above the selected price, or the test would \
             pass for the wrong reason"
        );

        let err = decode_exr(&fixture("rgba_aov_half_zip"), limits).unwrap_err();
        assert!(
            matches!(
                err,
                SourceError::AllocLimitExceeded {
                    what: "OpenEXR sample buffers",
                    geometry: Some(DeclaredGeometry {
                        width: 8,
                        height: 4,
                        bands: 16,
                    }),
                    needed_bytes: 2048,
                    max_alloc_bytes: 1024,
                }
            ),
            "expected the sixteen declared channels to be priced at 2048 bytes, \
             got {err:?}"
        );

        let raster = decode_exr(&fixture("rgba_aov_half_zip"), DecodeLimits::default()).unwrap();
        assert_eq!((raster.width(), raster.height()), (8, 4));
        assert_eq!(raster.format().channels(), 4);
        assert!(raster.format().is_float());
        assert_eq!(
            raster.get_field("exr-channels"),
            Some(MetadataValue::Str("R,G,B,A".to_owned()))
        );
    }

    #[test]
    fn coord_ceiling_is_enforced_on_the_data_window() {
        let limits = DecodeLimits::default().with_max_coord(4);
        let err = decode_exr(&fixture("rgba_half_zip"), limits).unwrap_err();
        assert!(
            matches!(err, SourceError::CoordLimitExceeded { width: 8, .. }),
            "got {err:?}"
        );
    }

    #[test]
    fn bad_magic_is_rejected_with_the_bytes_it_saw() {
        let err = decode_exr(b"\x89PNG\r\n\x1a\n", DecodeLimits::default()).unwrap_err();
        assert!(
            matches!(&err, SourceError::Exr(ExrError::BadMagic { found })
                if found == &[0x89, b'P', b'N', b'G']),
            "got {err:?}"
        );
        let err = decode_exr(b"", DecodeLimits::default()).unwrap_err();
        assert!(
            matches!(&err, SourceError::Exr(ExrError::BadMagic { found }) if found.is_empty()),
            "got {err:?}"
        );
    }

    #[test]
    fn truncated_files_error_rather_than_panic() {
        let full = fixture("rgba_half_zip");
        let mut cut = 4;
        while cut < full.len() {
            let err = decode_exr(&full[..cut], DecodeLimits::default());
            assert!(err.is_err(), "a {cut}-byte prefix must not decode");
            cut *= 2;
        }
    }

    #[test]
    fn single_pixel_image_decodes() {
        let raster = decode_exr(&fixture("rgba_half_1x1"), DecodeLimits::default()).unwrap();
        assert_eq!((raster.width(), raster.height()), (1, 1));
        assert_eq!(samples(&raster), vec![0.0, 3.5, 7.0, 10.5]);
    }

    #[test]
    fn compression_and_part_count_are_attached() {
        let raster = decode_exr(&fixture("rgba_half_zip"), DecodeLimits::default()).unwrap();
        assert_eq!(
            raster.get_field("exr-compression"),
            Some(MetadataValue::Str("zip".to_owned()))
        );
        assert_eq!(raster.get_field("exr-parts"), Some(MetadataValue::Int(1)));
        assert_eq!(
            raster.get_field("n-pages"),
            None,
            "an EXR carries no page count, matching `vipsheader -a`, which \
             reports none for any of the fixtures"
        );
        assert_eq!(
            raster.get_n_pages(),
            1,
            "the shared accessor must read 1 for an EXR, the same value it \
             reads for a raster vips loaded through openexrload"
        );
        let piz = decode_exr(&fixture("rgba_half_piz"), DecodeLimits::default()).unwrap();
        assert_eq!(
            piz.get_field("exr-compression"),
            Some(MetadataValue::Str("piz".to_owned()))
        );
    }

    fn through_the_vips_rgba_funnel(raster: &Raster, channels: &str) -> Vec<u8> {
        let names: Vec<&str> = channels.split(',').collect();
        let got = samples(raster);
        let bands = names.len();
        let pixels = got.len() / bands;
        let band_of = |want: &str| names.iter().position(|n| *n == want);
        let (r, g, b) = match (band_of("R"), band_of("G"), band_of("B")) {
            (Some(r), Some(g), Some(b)) => (Some(r), Some(g), Some(b)),
            _ => match band_of("Y") {
                Some(y) => (Some(y), Some(y), Some(y)),
                None => (None, None, None),
            },
        };
        let a = band_of("A");

        let mut out = Vec::with_capacity(pixels * 4 * SAMPLE_BYTES);
        for i in 0..pixels {
            let pick = |band: Option<usize>, fill: f32| match band {
                Some(band) => got[i * bands + band],
                None => fill,
            };
            for sample in [pick(r, 0.0), pick(g, 0.0), pick(b, 0.0), pick(a, 1.0)] {
                let rounded = f32::from(exr::prelude::f16::from_f32(sample));
                out.extend_from_slice(&rounded.to_ne_bytes());
            }
        }
        out
    }

    #[test]
    fn vips_parity_holds_exactly_once_the_rgba_funnel_is_applied() {
        use sha2::{Digest, Sha256};

        let cases: [(&str, &str, &str); 20] = [
            (
                "rgba_half_none",
                "R,G,B,A",
                "6aeb8bf8858b1fcbd4e99c752dd75fe3bbee77feaacb38fe5f25b31f4890afd7",
            ),
            (
                "rgba_half_rle",
                "R,G,B,A",
                "6aeb8bf8858b1fcbd4e99c752dd75fe3bbee77feaacb38fe5f25b31f4890afd7",
            ),
            (
                "rgba_half_zips",
                "R,G,B,A",
                "6aeb8bf8858b1fcbd4e99c752dd75fe3bbee77feaacb38fe5f25b31f4890afd7",
            ),
            (
                "rgba_half_zip",
                "R,G,B,A",
                "6aeb8bf8858b1fcbd4e99c752dd75fe3bbee77feaacb38fe5f25b31f4890afd7",
            ),
            (
                "rgba_half_piz",
                "R,G,B,A",
                "6aeb8bf8858b1fcbd4e99c752dd75fe3bbee77feaacb38fe5f25b31f4890afd7",
            ),
            (
                "rgba_half_pxr24",
                "R,G,B,A",
                "6aeb8bf8858b1fcbd4e99c752dd75fe3bbee77feaacb38fe5f25b31f4890afd7",
            ),
            (
                "rgba_half_b44",
                "R,G,B,A",
                "ae81530d4363c851bb11ed73a2ad7b84bae23004df039a587fed5ec3d90d325b",
            ),
            (
                "rgba_half_b44a",
                "R,G,B,A",
                "ae81530d4363c851bb11ed73a2ad7b84bae23004df039a587fed5ec3d90d325b",
            ),
            (
                "rgba_half_dwaa",
                "R,G,B,A",
                "6aeb8bf8858b1fcbd4e99c752dd75fe3bbee77feaacb38fe5f25b31f4890afd7",
            ),
            (
                "rgba_half_dwab",
                "R,G,B,A",
                "6aeb8bf8858b1fcbd4e99c752dd75fe3bbee77feaacb38fe5f25b31f4890afd7",
            ),
            (
                "rgba_half_tiled",
                "R,G,B,A",
                "6aeb8bf8858b1fcbd4e99c752dd75fe3bbee77feaacb38fe5f25b31f4890afd7",
            ),
            (
                "rgba_half_tiled_ragged",
                "R,G,B,A",
                "3a38f12ef1667460c681d4480a75ac06bc0ade95d78b2d8b80612752a4c59576",
            ),
            (
                "rgba_half_offset",
                "R,G,B,A",
                "6aeb8bf8858b1fcbd4e99c752dd75fe3bbee77feaacb38fe5f25b31f4890afd7",
            ),
            (
                "rgba_half_display",
                "R,G,B,A",
                "6aeb8bf8858b1fcbd4e99c752dd75fe3bbee77feaacb38fe5f25b31f4890afd7",
            ),
            (
                "rgba_half_1x1",
                "R,G,B,A",
                "ebf864659dcb9186bc672338d297fa38d954c2a67e475e582a28a54c00ae0a5b",
            ),
            (
                "rgb_half_zip",
                "R,G,B",
                "86265b6a58ba9589c3d392c23487807c9b9472d639baed99f134bf06b13de2ff",
            ),
            (
                "y_half_zip",
                "Y",
                "e86796bead796bc30d8755bfcc5b8383bf771956780bf6128343e6a2109202a6",
            ),
            (
                "rgba_aov_half_zip",
                "R,G,B,A",
                "6aeb8bf8858b1fcbd4e99c752dd75fe3bbee77feaacb38fe5f25b31f4890afd7",
            ),
            (
                "z_float_zip",
                "Z",
                "c1538d4cd57a608431e67d7ed8be9460673d60751dfedc5d75a2c9bd5976ca68",
            ),
            (
                "rgba_float_fine",
                "R,G,B,A",
                "3051352d60e56288f5729ad9ac39acff67317bd5f05f5bd863dc0ec914815419",
            ),
        ];

        for (name, channels, want) in cases {
            let raster = decode_exr(&fixture(name), DecodeLimits::default())
                .unwrap_or_else(|e| panic!("{name} must decode: {e}"));
            assert_eq!(
                raster.get_field("exr-channels"),
                Some(MetadataValue::Str(channels.to_owned())),
                "{name}: the funnel below is written for this exact selection"
            );
            let projected = through_the_vips_rgba_funnel(&raster, channels);
            let got = crate::hex::hex_lower(&Sha256::digest(&projected));
            assert_eq!(
                got, want,
                "{name}: projecting the libviprs decode through vips's RGBA-half \
                 funnel must reproduce the captured `vips rawsave` payload byte \
                 for byte"
            );
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn the_fuzz_corpus_decodes_or_fails_exactly_as_named() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("fuzz")
            .join("corpus")
            .join("fuzz_exr");
        let limits = DecodeLimits::default().with_max_alloc_bytes(4 * 1024 * 1024);

        let mut seen = 0usize;
        for entry in std::fs::read_dir(&dir).expect("the seeded corpus is in the tree") {
            let path = entry.expect("corpus entry").path();
            let name = path
                .file_name()
                .expect("corpus entries are files")
                .to_string_lossy()
                .into_owned();
            let bytes = std::fs::read(&path).expect("corpus file");
            let result = decode_exr(&bytes, limits);
            seen += 1;

            let ok = match name.as_str() {
                "empty" => matches!(&result, Err(SourceError::Exr(ExrError::BadMagic { .. }))),
                "magic-only" | "truncated-header" | "truncated-body" | "bad-channel-type" => {
                    matches!(&result, Err(SourceError::Exr(ExrError::Decode { .. })))
                }
                "data-window-bomb" => matches!(
                    &result,
                    Err(SourceError::DimensionLimitExceeded {
                        width: 200_000,
                        height: 200_000,
                        ..
                    })
                ),
                "valid-deep-scanline" => {
                    matches!(&result, Err(SourceError::Exr(ExrError::DeepData)))
                }
                "valid-uint-channels" => matches!(
                    &result,
                    Err(SourceError::Exr(ExrError::UnsupportedSampleType { .. }))
                ),
                "valid-rgba-half-zip" | "valid-tiled" => {
                    matches!(&result, Ok(r) if r.format().channels() == 4)
                }
                "valid-depth-only" => matches!(&result, Ok(r) if r.format().channels() == 1),
                "valid-many-channels" => {
                    matches!(&result, Ok(r) if r.format().channels() == 4)
                }
                other => panic!(
                    "corpus file {other:?} has no expected outcome; add one here \
                     when you add a seed"
                ),
            };
            assert!(ok, "corpus file {name:?} gave {result:?}");
        }
        assert_eq!(seen, 12, "the corpus should hold twelve seeds");
    }

    #[test]
    fn lossy_codings_decode_and_are_not_pinned_as_lossless() {
        let reference = decode_exr(&fixture("rgba_half_zip"), DecodeLimits::default()).unwrap();
        let b44 = decode_exr(&fixture("rgba_half_b44"), DecodeLimits::default()).unwrap();
        assert_eq!((b44.width(), b44.height()), (8, 4));
        assert_ne!(
            b44.data(),
            reference.data(),
            "B44 is lossy by construction, so an exact match here would mean the \
             fixture is no longer exercising it"
        );
        assert_eq!(
            b44.get_field("exr-compression"),
            Some(MetadataValue::Str("b44".to_owned()))
        );
    }
}
