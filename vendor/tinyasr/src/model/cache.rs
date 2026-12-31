//! Percho: reuse acoustic work across the final beams for a single segment.
//! No pruning scores, duration temperature, or context bonuses are cached.
use super::{Decoding, Hyp, IhCache, Model};
use alloc::vec::Vec;

pub(super) struct JointRow {
    pub context: Vec<u32>,
    pub top: Vec<(f32, usize)>,
    pub blank: f32,
    pub duration: Vec<f32>,
}

#[derive(Default)]
pub(super) struct SearchCache {
    pub projected: Option<Vec<f32>>,
    pub rows: Vec<Vec<JointRow>>,
    pub decoder: DecoderCache,
}

impl SearchCache {
    pub fn new(frames: usize, width: usize, no_graph: bool) -> Self {
        let mut cache = Self::default();
        if width == 4 && no_graph && frames <= 512 {
            cache.rows.resize_with(frames, Vec::new);
            cache
                .decoder
                .states
                .resize_with(frames.min(96) + 1, Vec::new);
        }
        cache
    }
}

#[derive(Default)]
pub(super) struct DecoderCache {
    inputs: IhCache,
    states: Vec<Vec<Decoding>>,
}

impl DecoderCache {
    pub fn advance(&mut self, model: &Model, paths: &mut [Hyp], pending: &mut Vec<u32>) {
        pending.clear();
        let mut decoders = Vec::new();
        let mut save = Vec::new();
        for (j, h) in paths.iter_mut().enumerate() {
            if !h.pending {
                continue;
            }
            h.pending = false;
            let id = h.toks.last().unwrap().id;
            // The full, untruncated context includes the history of the LSTM.
            // Different frame alignments of the same tokens share one state.
            if let Some(rows) = self.states.get(h.toks.len()) {
                if let Some(old) = rows
                    .iter()
                    .find(|dec| dec.ctx.split_last() == Some((&id, h.dec.ctx.as_slice())))
                {
                    h.dec.clone_from(old);
                    continue;
                }
                if rows.len() < 6 {
                    save.push(j);
                }
            }
            pending.push(id);
            decoders.push(&mut h.dec);
        }
        model.advance_batch(&mut decoders, pending, &mut self.inputs);
        for j in save {
            let h = &paths[j];
            let rows = &mut self.states[h.toks.len()];
            if rows.len() < 6 {
                rows.push(h.dec.clone());
            }
        }
    }
}
