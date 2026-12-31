//! Percho Audio: fixed X-ASR Zipformer2 with streaming RNN-T decoding.
use super::{Decoding, Ints, Model, R, SHAPE, Stream, Tensors, Weight};
use crate::kernels::{Dynamic, Quant};
use std::fs::File;

pub(super) fn linear(
    q: &Ints<'_>,
    rows: usize,
    k: usize,
    perm: Option<fn(usize) -> usize>,
) -> R<Weight> {
    // PXA2 stores the middle encoder projections as packed INT4. Repack
    // directly into the CPU's tiled layout, without expanding the matrix.
    if q.bits == 4 {
        if perm.is_some()
            || q.row != k
            || q.group != 64
            || k % q.group != 0
            || q.scale.len() != rows * (k / q.group)
            || q.scale.iter().any(|s| !s.is_finite())
        {
            return Err(SHAPE);
        }
        return Ok(Weight::Int(Quant::new(
            rows,
            k,
            q.group,
            true,
            |j, p| q.code(j, p),
            |j, c| q.scale(j, c * q.group),
        )));
    }
    if !q.per_row(k)
        || q.scale.len() != rows
        || k % 16 != 0
        || q.scale.iter().any(|v| !v.is_finite() || *v != q.scale[0])
    {
        return Err(SHAPE);
    }
    let reordered;
    let raw = if let Some(perm) = perm {
        reordered = q
            .raw
            .chunks_exact(k)
            .flat_map(|row| (0..k).map(move |i| row[perm(i)]))
            .collect::<Vec<_>>();
        &reordered[..]
    } else {
        &q.raw
    };
    Ok(Weight::Dynamic(Dynamic::new(rows, k, raw, q.scale[0])))
}

pub struct Xasr(Model);

// Limit alternate paths to the current window. The next preview can only
// append tokens, so a late change of alignment cannot rewrite older text.
pub(super) fn search(
    m: &Model,
    enc: &[f32],
    t: usize,
    dec: &mut Decoding,
    frame: u32,
) -> Vec<super::Token> {
    dec.ctx.drain(..dec.ctx.len() - 2);
    let mut paths = vec![super::Hyp {
        head: Default::default(),
        dec: dec.clone(),
        logp: 0.,
        toks: vec![],
        pending: false,
        ctx: 0,
    }];
    m.beam_rnnt(enc, t, 0, &mut paths, frame, 3, None);
    let best = paths
        .into_iter()
        .max_by(|a, b| a.logp.total_cmp(&b.logp))
        .unwrap();
    *dec = best.dec;
    best.toks
}

impl Drop for Xasr {
    fn drop(&mut self) {
        // Keep the bounded scratch pool between audio packets and sessions.
        crate::pool::clear();
    }
}

pub struct XasrStream<'a> {
    inner: Stream<'a>,
    text: String,
}

impl Xasr {
    /// Caller verifies the pinned pack before passing its open descriptor.
    pub fn from_file(file: File) -> R<Self> {
        let t = Tensors::parse_file(file)?;
        if !t.xasr
            || t.pieces.len() != 5000
            || t.cfg.get("context") != Some(&2)
            || t.cfg.get("chunk") != Some(&24)
        {
            return Err(SHAPE);
        }
        Ok(Self(Model::from_tensors(t)?))
    }
    pub fn stream(&self) -> XasrStream<'_> {
        XasrStream {
            inner: self.0.stream(0),
            text: String::new(),
        }
    }
}
impl XasrStream<'_> {
    /// Select a bounded search within each window instead of greedy decoding.
    pub fn with_search(mut self, enabled: bool) -> Self {
        self.inner.xasr_search = enabled;
        self
    }

    pub fn feed(&mut self, samples: &[f32], end: bool) {
        self.inner.finished = end;
        for tok in self.inner.accept(samples) {
            self.text.push_str(&self.inner.m.pieces[tok.id as usize]);
        }
    }
    pub fn text(&self) -> &str {
        &self.text
    }
    pub fn reset(&mut self) {
        // Keep outstanding acoustic frames, encoder caches and the previous
        // two symbols across a pause, like sherpa's segment reset.
        if self.text.is_empty() {
            self.inner.dec = Decoding::new(self.inner.m, 0);
        } else {
            let ctx = &mut self.inner.dec.ctx;
            ctx.drain(..ctx.len() - 2);
        }
        self.text.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::Linear;

    #[test]
    fn packed_projection_uses_signed_scales_and_both_nibbles() {
        let mut q = Ints {
            bits: 4,
            row: 128,
            group: 64,
            // Codes -8, 7 in alternating columns. Negative scales are legal.
            raw: vec![0xf0; 8 * 64].into(),
            scale: [0.5, -0.25].repeat(8),
        };
        let layer = Linear {
            w: linear(&q, 8, 128, None).unwrap(),
            b: Some(vec![1.; 8]),
        };
        for m in [1, 3, 12] {
            let x = [127., -127.].repeat(m * 64);
            let expected = 1. - 127. * 15. * 32. * (0.5 - 0.25);
            for value in layer.apply(&x, m) {
                assert!((value - expected).abs() < 0.01);
            }
        }
        assert!(linear(&q, 8, 128, Some(|i| i)).is_err());
        q.scale[0] = f32::NAN;
        assert!(linear(&q, 8, 128, None).is_err());
        q.group = 32;
        assert!(linear(&q, 8, 128, None).is_err());
    }
}
