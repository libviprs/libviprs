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

        let mut out = alloc_op_output(self.width(), self.height(), self.format())?;
        let data = self.data();
        let mut acc = vec![0i32; stride];

        for y in 0..h {
            acc.fill(0);
            for tap in &taps {
                let row_index = clamp_coord(y as i64 + tap.ty as i64 - ay as i64, self.height());
                let row = &data[row_index * stride..(row_index + 1) * stride];
                let dx = tap.tx as i64 - ax as i64;
                let lo = (-dx).clamp(0, w as i64) as usize;
                let hi = (w as i64 - dx).clamp(lo as i64, w as i64) as usize;
                for x in (0..lo).chain(hi..w) {
                    let col = clamp_coord(x as i64 + dx, self.width());
                    for band in 0..channels {
                        acc[x * channels + band] += tap.c * i32::from(row[col * channels + band]);
                    }
                }
                if hi > lo {
                    let first = (lo as i64 + dx) as usize * channels;
                    let span = (hi - lo) * channels;
                    let source = &row[first..first + span];
                    for (slot, &s) in acc[lo * channels..hi * channels].iter_mut().zip(source) {
                        *slot += tap.c * i32::from(s);
                    }
                }
            }
            let offset = ints.offset;
            for (dst, &sum) in out[y * stride..(y + 1) * stride].iter_mut().zip(&acc) {
                let value = i64::from((sum + rounding) / scale) + offset;
                *dst = value.clamp(0, 255) as u8;
            }
        }

        let [mut raster] = rasters_from(self, self.width(), self.height(), self.format(), [out])?;
        raster.meta.xoffset = mask_origin(ax);
        raster.meta.yoffset = mask_origin(ay);
        Ok(raster)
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
            sums.extend([0, 1, -1, max_abs as i32, -max_abs as i32, scale - 1, scale, -scale]);
            for offset in [0i64, 128, -40] {
                let mut got = vec![0u8; sums.len()];
                requantise.store(&sums, offset, &mut got);
                let want: Vec<u8> = sums
                    .iter()
                    .map(|&v| (i64::from(v / scale) + offset).clamp(0, 255) as u8)
                    .collect();
                assert_eq!(got, want, "scale {scale} offset {offset}");
            }
        }
    }
}
