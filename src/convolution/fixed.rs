use super::{
    ConvolutionError, DenseKernel, Kernel, Precision, compact_taps, conv_raster, intize, is_uchar,
    mask_origin, rasters_from,
};
use crate::raster::{Raster, alloc_op_output};

impl Raster {
    pub fn try_conv_u8_fixed(&self, kernel: &Kernel) -> Result<Raster, ConvolutionError> {
        const TILE: usize = 32;

        let dense = DenseKernel::new(kernel)?;
        if !is_uchar(self.format()) {
            return conv_raster(self, &dense, Precision::Integer);
        }
        if dense.scale == 0.0 {
            return Err(ConvolutionError::ZeroScale);
        }
        for (param, value) in [("scale", dense.scale), ("offset", dense.offset)] {
            if !value.is_finite() {
                return Err(ConvolutionError::NonFiniteMaskParameter { param, value });
            }
        }
        let ints = intize(&dense);
        let reach: i64 = ints
            .coeff
            .iter()
            .try_fold(0i64, |sum, &c| {
                sum.checked_add(c.checked_abs()?.checked_mul(255)?)
            })
            .unwrap_or(i64::MAX);
        let rounding = ints.scale / 2;
        let fits = |v: i64| i32::try_from(v).is_ok();
        if !fits(reach) || !fits(ints.scale) || !fits(reach + rounding.abs()) {
            return conv_raster(self, &dense, Precision::Integer);
        }

        let (w, h) = (self.width() as usize, self.height() as usize);
        let channels = self.format().channels();
        let stride = w * channels;
        let (ay, ax) = (dense.h / 2, dense.w / 2);
        let taps = compact_taps(
            dense.w,
            dense.h,
            ints.coeff.iter().map(|&c| c as i32),
            (ay, ax),
        );
        let (rounding, scale) = (rounding as i32, ints.scale as i32);

        let divisor = u64::from(scale.unsigned_abs());
        let largest = u64::try_from(reach + i64::from(rounding).abs()).unwrap_or(0);
        let shift = 64 - (largest * divisor).leading_zeros();
        let multiplier = (1u64 << shift).div_ceil(divisor) as u32;
        let offset = ints.offset.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;

        let pad = ax * channels;
        let padded_len = stride + 2 * pad + TILE;
        let mut slots = vec![vec![0u8; padded_len]; dense.h];
        let mut slot_source = vec![usize::MAX; dense.h];
        let mut plan: Vec<(usize, usize, i32)> = Vec::with_capacity(taps.len());

        let mut out = alloc_op_output(self.width(), self.height(), self.format())?;
        let data = self.data();

        for y in 0..h {
            plan.clear();
            for tap in &taps {
                let source = (y + tap.ty).saturating_sub(ay).min(h - 1);
                let slot = source % dense.h;
                if slot_source[slot] != source {
                    slot_source[slot] = source;
                    let line = &data[source * stride..(source + 1) * stride];
                    let buffer = &mut slots[slot];
                    for cell in buffer[..pad].chunks_exact_mut(channels) {
                        cell.copy_from_slice(&line[..channels]);
                    }
                    buffer[pad..pad + stride].copy_from_slice(line);
                    for cell in buffer[pad + stride..2 * pad + stride].chunks_exact_mut(channels) {
                        cell.copy_from_slice(&line[stride - channels..]);
                    }
                }
                plan.push((slot, tap.tx * channels, tap.c));
            }

            let row_out = &mut out[y * stride..(y + 1) * stride];
            for (tile, chunk) in row_out.chunks_mut(TILE).enumerate() {
                let start = tile * TILE;
                let mut acc = [0i32; TILE];
                for &(slot, shift_x, c) in &plan {
                    let begin = shift_x + start;
                    let src: &[u8; TILE] = slots[slot][begin..begin + TILE].try_into().unwrap();
                    for (a, &s) in acc.iter_mut().zip(src) {
                        *a += c * i32::from(s);
                    }
                }
                for (dst, &sum) in chunk.iter_mut().zip(&acc) {
                    let n = sum + rounding;
                    let magnitude = u64::from(n.unsigned_abs()) * u64::from(multiplier);
                    let quotient = (magnitude >> shift) as i32;
                    let sign = (n ^ scale) >> 31;
                    let value = ((quotient ^ sign) - sign).saturating_add(offset);
                    *dst = value.clamp(0, 255) as u8;
                }
            }
        }

        let [mut raster] = rasters_from(self, self.width(), self.height(), self.format(), [out])?;
        raster.meta.xoffset = mask_origin(ax);
        raster.meta.yoffset = mask_origin(ay);
        Ok(raster)
    }
}
