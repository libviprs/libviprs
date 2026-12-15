use super::{
    ConvolutionError, DenseKernel, Kernel, Precision, Tap, clamp_coord, compact_taps, conv_raster,
    intize, is_uchar, mask_origin, rasters_from,
};
use crate::raster::{Raster, alloc_op_output};

impl Raster {
    pub fn try_conv_u8_fixed(&self, kernel: &Kernel) -> Result<Raster, ConvolutionError> {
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
        let taps: Vec<Tap<i32>> = compact_taps(
            dense.w,
            dense.h,
            ints.coeff.iter().map(|&c| c as i32),
            (ay, ax),
        );
        let (rounding, scale) = (rounding as i32, ints.scale as i32);
        let offset = ints.offset;
        let requantise = Requantise::new(scale, reach + rounding.abs() as i64);

        let mut rows: Vec<RowTaps> = Vec::new();
        for tap in &taps {
            match rows.last_mut() {
                Some(row) if row.ty == tap.ty => row.taps.push((tap.tx * channels, tap.c)),
                _ => rows.push(RowTaps {
                    ty: tap.ty,
                    taps: vec![(tap.tx * channels, tap.c)],
                    padded: vec![0u8; (w + 2 * ax) * channels],
                }),
            }
        }

        let mut out = alloc_op_output(self.width(), self.height(), self.format())?;
        let data = self.data();
        let mut acc = [0i32; BLOCK];

        for y in 0..h {
            for row in &mut rows {
                let source = clamp_coord(y as i64 + row.ty as i64 - ay as i64, self.height());
                let line = &data[source * stride..(source + 1) * stride];
                for (i, pixel) in row.padded.chunks_exact_mut(channels).enumerate() {
                    let col = clamp_coord(i as i64 - ax as i64, self.width());
                    pixel.copy_from_slice(&line[col * channels..(col + 1) * channels]);
                }
            }
            let out_row = &mut out[y * stride..(y + 1) * stride];
            for (block, dst) in out_row.chunks_mut(BLOCK).enumerate() {
                let start = block * BLOCK;
                let acc = &mut acc[..dst.len()];
                acc.fill(rounding);
                for row in &rows {
                    for &(shift, c) in &row.taps {
                        let from = &row.padded[start + shift..start + shift + dst.len()];
                        for (slot, &s) in acc.iter_mut().zip(from) {
                            *slot += c * i32::from(s);
                        }
                    }
                }
                requantise.store(acc, offset, dst);
            }
        }

        let [mut raster] = rasters_from(self, self.width(), self.height(), self.format(), [out])?;
        raster.meta.xoffset = mask_origin(ax);
        raster.meta.yoffset = mask_origin(ay);
        Ok(raster)
    }
}

const BLOCK: usize = 1024;

struct RowTaps {
    ty: usize,
    taps: Vec<(usize, i32)>,
    padded: Vec<u8>,
}

struct Requantise {
    scale: i32,
    magic: Option<(u64, u32)>,
}

impl Requantise {
    fn new(scale: i32, max_abs: i64) -> Self {
        let magic = (scale > 0)
            .then(|| {
                let bits = 64 - (max_abs.max(1) as u64).leading_zeros();
                let l = 32 - (scale as u32 - 1).leading_zeros();
                let m = ((1u128 << (bits + l)) / scale as u128) as u64 + 1;
                (m <= u64::from(u32::MAX)).then_some((m, bits + l))
            })
            .flatten();
        Requantise { scale, magic }
    }

    fn store(&self, sums: &[i32], offset: i64, dst: &mut [u8]) {
        match self.magic {
            Some((m, shift)) => {
                for (d, &v) in dst.iter_mut().zip(sums) {
                    let q = ((u64::from(v.unsigned_abs()) * m) >> shift) as i64;
                    let q = if v < 0 { -q } else { q };
                    *d = (q + offset).clamp(0, 255) as u8;
                }
            }
            None => {
                for (d, &v) in dst.iter_mut().zip(sums) {
                    *d = (i64::from(v / self.scale) + offset).clamp(0, 255) as u8;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Requantise;

    #[test]
    fn reciprocal_requantise_matches_integer_division() {
        let max_abs = 300_000i64;
        for scale in [1, 2, 3, 7, 25, 100, 255, 1000, 4096, 65535, 1_000_003] {
            let requantise = Requantise::new(scale, max_abs);
            let mut sums: Vec<i32> = (-max_abs..=max_abs).step_by(37).map(|v| v as i32).collect();
            sums.extend([
                0,
                1,
                -1,
                max_abs as i32,
                -max_abs as i32,
                scale - 1,
                scale,
                -scale,
            ]);
            sums.retain(|v| i64::from(*v).abs() <= max_abs);
            for offset in [0i64, 128, -40] {
                let mut got = vec![0u8; sums.len()];
                requantise.store(&sums, offset, &mut got);
                let want: Vec<u8> = sums
                    .iter()
                    .map(|&v| (i64::from(v / scale) + offset).clamp(0, 255) as u8)
                    .collect();
                assert!(got == want, "scale {scale} offset {offset}");
            }
        }
    }
}
