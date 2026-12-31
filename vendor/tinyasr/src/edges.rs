//! Optional utterance-boundary evidence for Percho Audio. The host never
//! needs a second encoder pass or a copy of the whole utterance.
use crate::{
    Token,
    session::{FR, TAIL},
};
use alloc::{string::String, vec::Vec};

#[derive(Default)]
pub struct EncoderEdges {
    pub start: Vec<f32>,
    pub end: Vec<f32>,
    /// First lexical emission, in 40 ms frames.
    pub first: Option<u32>,
    /// Last lexical emission relative to the beginning of artificial silence.
    pub last_offset: Option<i32>,
    /// Optional non-overlapping four-frame means, before time remapping.
    pub windows: Option<Vec<f32>>,
    /// Lexical characters and (frame, character count so far) per emission.
    pub lexical: String,
    pub offsets: Vec<(u32, usize)>,
}

impl EncoderEdges {
    pub fn with_windows() -> Self {
        Self {
            windows: Some(Vec::new()),
            ..Self::default()
        }
    }

    pub(crate) fn pool(&mut self, enc: &[f32], frames: usize, samples: usize) {
        let real = samples.saturating_sub(TAIL) / FR as usize;
        if real == 0 || frames < real || enc.is_empty() || enc.len() % frames != 0 {
            return;
        }
        let dim = enc.len() / frames;
        let mean = |i: usize, j: usize| {
            let mut a = alloc::vec![0.; dim];
            for row in enc[i * dim..j * dim].chunks_exact(dim) {
                for (v, &x) in a.iter_mut().zip(row) {
                    *v += x;
                }
            }
            for x in &mut a {
                *x /= (j - i) as f32;
            }
            a
        };
        self.start = mean(0, real.min(16));
        self.end = mean(real.saturating_sub(14), frames.min(real + 2));
        if let Some(out) = self.windows.as_mut() {
            let end = frames.min(real + 2);
            out.reserve(end / 4 * dim);
            for block in enc[..end * dim].chunks_exact(4 * dim) {
                let start = out.len();
                out.resize(start + dim, 0.);
                for row in block.chunks_exact(dim) {
                    for (v, x) in out[start..].iter_mut().zip(row) {
                        *v += 0.25 * x;
                    }
                }
            }
        }
    }

    pub(crate) fn locate(&mut self, pieces: &[String], path: &[Token], real: usize) {
        if self.windows.is_some() {
            let mut count = 0;
            for t in path {
                let old = count;
                for c in pieces[t.id as usize]
                    .chars()
                    .filter(|c| c.is_alphanumeric())
                {
                    self.lexical.push(c);
                    count += 1;
                }
                if count > old {
                    self.offsets.push((t.frame, count));
                }
            }
        }
        let mut words = path
            .iter()
            .filter(|t| pieces[t.id as usize].chars().any(char::is_alphanumeric));
        if let Some(first) = words.next() {
            self.first = Some(first.frame);
            self.last_offset = Some(words.next_back().unwrap_or(first).frame as i32 - real as i32);
        }
    }
}

impl crate::Models {
    /// Pool an isolated recording for development of a boundary classifier.
    /// Session recognition obtains these vectors from the existing final pass.
    pub fn training_edges(&self, waveform: &[f32], lang: &str) -> Result<EncoderEdges, String> {
        self.training_features(waveform, lang, false)
    }

    pub fn training_features(
        &self,
        waveform: &[f32],
        lang: &str,
        windows: bool,
    ) -> Result<EncoderEdges, String> {
        let id = self.one_lang(lang)?;
        let mut audio = waveform.to_vec();
        let fr = FR as usize;
        audio.resize(audio.len().div_ceil(fr) * fr + TAIL, 0.);
        let mut edges = if windows {
            EncoderEdges::with_windows()
        } else {
            EncoderEdges::default()
        };
        if let Some((enc, frames)) = crate::par::serial(|| self.asr.encode_audio(&audio, id)) {
            edges.pool(&enc, frames, audio.len());
        }
        Ok(edges)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_match_training_and_omit_punctuation_from_offsets() {
        let mut edges = EncoderEdges::with_windows();
        let frames: Vec<f32> = (0..24).map(|x| x as f32).collect();
        edges.pool(&frames, 12, 7 * FR as usize + TAIL);
        assert_eq!(
            edges.windows.as_deref(),
            Some([3., 4., 11., 12.].as_slice())
        );
        let pieces = ["▁我们", "，", "▁go"].map(String::from);
        let path = [(0, 1), (1, 4), (2, 8)].map(|(id, frame)| Token {
            id,
            frame,
            logp: 0.,
        });
        edges.locate(&pieces, &path, 7);
        assert_eq!(edges.lexical, "我们go");
        assert_eq!(edges.offsets, [(1, 2), (8, 4)]);
    }

    #[test]
    fn average_does_not_treat_padding_as_real_speech() {
        let mut edges = EncoderEdges::default();
        let samples = 20 * FR as usize + TAIL;
        let frames: Vec<f32> = (0..38).map(|x| x as f32).collect();
        edges.pool(&frames, 38, samples);
        assert_eq!(edges.start, vec![7.5]);
        assert_eq!(edges.end, vec![13.5]);
        let vocab: Vec<String> = ["▁", "我", "嗯", "。"]
            .into_iter()
            .map(String::from)
            .collect();
        let path: Vec<Token> = [(0, 5), (1, 12), (2, 30), (3, 37)]
            .into_iter()
            .map(|(id, frame)| Token {
                id,
                frame,
                logp: -1.0,
            })
            .collect();
        edges.locate(&vocab, &path, 20);
        assert_eq!(edges.first, Some(12));
        assert_eq!(edges.last_offset, Some(10));
    }
}
