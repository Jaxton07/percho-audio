//! Percho Audio: X-ASR DynamicQuantizeLinear + MatMulInteger.
//! Pack once. The activation range covers the entire input, not each row.
use super::{Lay, Quant};
use crate::pool;

pub struct Dynamic {
    pub n: usize,
    k: usize,
    scale: f32,
    packed: Option<Quant>,
    sums: Vec<i32>,
    plain: Vec<i8>,
}

impl Dynamic {
    pub fn new(n: usize, k: usize, raw: &[u8], scale: f32) -> Self {
        assert_eq!(raw.len(), n * k);
        #[cfg(target_arch = "aarch64")]
        let dot = std::arch::is_aarch64_feature_detected!("dotprod");
        #[cfg(not(target_arch = "aarch64"))]
        let dot = false;
        if !dot || k % 16 != 0 || n % 8 != 0 {
            return Self {
                n,
                k,
                scale,
                plain: raw.iter().map(|&v| v as i8).collect(),
                packed: None,
                sums: vec![],
            };
        }
        // The file is architecture independent. Each Dot4 panel interleaves
        // eight output rows in groups of four adjacent bytes.
        let sums = raw
            .chunks_exact(k)
            .map(|row| row.iter().map(|&v| i32::from(v as i8)).sum())
            .collect();
        let mut w = vec![0u8; n * k];
        for (src, dst) in raw.chunks_exact(k * 8).zip(w.chunks_exact_mut(k * 8)) {
            for (j, row) in src.chunks_exact(k).enumerate() {
                for (four, block) in row.chunks_exact(4).zip(dst.chunks_exact_mut(32)) {
                    block[j * 4..j * 4 + 4].copy_from_slice(four);
                }
            }
        }
        let packed = Some(Quant {
            n,
            k,
            group: k,
            int4: false,
            lay: Lay::Dot4,
            w,
            s: vec![1.; n],
        });
        Self {
            n,
            k,
            scale,
            packed,
            sums,
            plain: vec![],
        }
    }

    pub fn apply(&self, x: &[f32], m: usize, bias: Option<&[f32]>) -> Vec<f32> {
        let (k, n) = (self.k, self.n);
        assert_eq!(x.len(), m * k);
        // Independent lanes avoid a long min/max dependency chain.
        let mut low = [0.0f32; 8];
        let mut high = [0.0f32; 8];
        for row in x.chunks_exact(8) {
            for i in 0..8 {
                low[i] = low[i].min(row[i]);
                high[i] = high[i].max(row[i]);
            }
        }
        let mut lo = low.into_iter().fold(0., f32::min);
        let mut hi = high.into_iter().fold(0., f32::max);
        for &v in x.chunks_exact(8).remainder() {
            lo = lo.min(v);
            hi = hi.max(v);
        }
        let scale = if hi == lo { 1. } else { (hi - lo) / 255. };
        let zero = (-lo / scale).round_ties_even().clamp(0., 255.) as i32;
        let shift = zero - 128;
        let mut a = pool::any_i8(x.len());
        for (q, &v) in a.iter_mut().zip(x) {
            *q = ((v / scale).round_ties_even() + shift as f32).clamp(-128., 127.) as i8;
        }
        let mut result = pool::any(m * n);
        if let Some(packed) = &self.packed {
            // SDOT uses signed bytes. Subtract the activation zero point via
            // weight column sums, before scaling and adding the real bias.
            let offsets: Vec<_> = self.sums.iter().map(|&s| (-shift * s) as f32).collect();
            let unit = vec![1.; m];
            packed.block4(&a, &unit, m, 0, n.div_ceil(8), &offsets, &mut result, 0, n);
        } else {
            for (r, row) in result.chunks_exact_mut(n).enumerate() {
                let ar = &a[r * k..(r + 1) * k];
                for (out, w) in row.iter_mut().zip(self.plain.chunks_exact(k)) {
                    *out = ar
                        .iter()
                        .zip(w)
                        .map(|(&v, &b)| (i32::from(v) - shift) * i32::from(b))
                        .sum::<i32>() as f32;
                }
            }
        }
        pool::give_i8(a);
        let factor = scale * self.scale;
        if let Some(b) = bias {
            for row in result.chunks_exact_mut(n) {
                for (y, &offset) in row.iter_mut().zip(b) {
                    *y = *y * factor + offset;
                }
            }
        } else {
            for y in &mut result {
                *y *= factor;
            }
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn asymmetric_shared_range() {
        let raw: Vec<u8> = (0..256)
            .map(|i| ((i % 16) as i8 - (i / 16) as i8) as u8)
            .collect();
        let layer = Dynamic::new(16, 16, &raw, 0.5);
        for rows in [1, 2, 3, 6, 24] {
            let mut x: Vec<_> = (0..rows * 16).map(|i| (i % 120) as f32 - 17.).collect();
            x[1] = 238.;
            let y = layer.apply(&x, rows, Some(&[3.; 16]));
            for (input, row) in x.chunks(16).zip(y.chunks(16)) {
                for (j, v) in row.iter().enumerate() {
                    let want = input
                        .iter()
                        .enumerate()
                        .map(|(i, &a)| a * (i as f32 - j as f32))
                        .sum::<f32>()
                        * 0.5
                        + 3.;
                    assert_eq!(*v, want);
                }
            }
        }
        assert_eq!(layer.apply(&[0.; 16], 1, None), vec![0.; 16]);
    }
}
