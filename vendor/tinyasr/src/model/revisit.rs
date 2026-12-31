// Percho Audio: compare one competing Han label at its original emission
// frame. Keep all other labels, punctuation, boundaries and frame indices.
use super::{Decoding, Model, Token, has_latin_word};
use crate::TokenBias;
use alloc::{string::String, vec::Vec};

fn eligible(s: &str) -> bool {
    s.len() == 3 && s.starts_with(crate::retry::han) && !"嗯呃额啊哦".contains(s)
}

fn log_sum(row: &[f32]) -> f32 {
    let peak = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    crate::kernels::log_sum_exp(row, peak)
}

// Bound the extra decoder work, including for very long dictation. Visit
// the six least confident positions in order so they share one prefix state.
fn review_positions(pieces: &[String], tokens: &[Token]) -> Vec<usize> {
    if tokens.len() > 128 || !has_latin_word(pieces, tokens) {
        return Vec::new();
    }
    let mut positions: Vec<_> = tokens
        .iter()
        .enumerate()
        .filter(|(_, t)| t.logp < -0.8 && eligible(&pieces[t.id as usize]))
        .map(|(i, _)| i)
        .collect();
    positions.sort_unstable_by(|&a, &b| tokens[a].logp.total_cmp(&tokens[b].logp).then(a.cmp(&b)));
    positions.truncate(6);
    positions.sort_unstable();
    positions
}

// Recompute both scores in the same row. A path can carry the token
// metadata of one alignment after scores for several alignments were added.
fn competitor(logits: &[f32], ids: &[u32], original: u32) -> Option<(u32, f32)> {
    let k = ids.iter().position(|&id| id == original)?;
    let (j, &value) = logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))?;
    if ids[j] == 0 || value - logits[k] < 0.25 {
        return None;
    }
    let logp = value - log_sum(logits);
    (logp >= -1.6).then_some((ids[j], logp))
}

impl Model {
    // Compare the next three actual labels at their original frames. Both
    // histories advance over the same suffix and use independent LSTM states.
    fn suffix_consistent(
        &self,
        ep: &[f32],
        prefix: &Decoding,
        old: u32,
        new: u32,
        tail: &[Token],
    ) -> bool {
        let (out, ids) = &self.joiner.out[prefix.lang];
        let mut left = prefix.clone();
        let mut right = prefix.clone();
        let (mut a, mut b) = (old, new);
        let mut delta = 0.;
        for token in tail.iter().take(3) {
            self.advance(&mut left, a);
            self.advance(&mut right, b);
            let joint = self.joint_rows(ep, token.frame as usize, &[&left, &right]);
            let logits = out.apply(&joint, 2);
            let (u, v) = logits.split_at(ids.len());
            let Some(i) = ids.iter().position(|&id| id == token.id) else {
                return false;
            };
            delta += (v[i] - log_sum(v)) - (u[i] - log_sum(u));
            a = token.id;
            b = token.id;
        }
        delta >= -1.
    }

    pub(super) fn revisit_han(
        &self,
        enc: &[f32],
        frames: usize,
        lang: usize,
        bias: &dyn TokenBias,
        tokens: &mut [Token],
    ) {
        let positions = review_positions(&self.pieces, tokens);
        if positions.is_empty() {
            return;
        }
        let ep = self.joiner.enc.apply(enc, frames);
        let (out, ids) = &self.joiner.out[lang];
        let mut dec = Decoding::new(self, lang);
        let mut from = 0;
        for i in positions {
            for t in &tokens[from..i] {
                self.advance(&mut dec, t.id);
            }
            from = i;
            let original = tokens[i];
            let joint = self.joint_rows(&ep, original.frame as usize, &[&dec]);
            let logits = out.apply(&joint, 1);
            let Some((id, logp)) = competitor(&logits, ids, original.id) else {
                continue;
            };
            if eligible(&self.pieces[id as usize])
                && bias.prefer_han(&self.pieces, tokens, i, id)
                && self.suffix_consistent(&ep, &dec, original.id, id, &tokens[i + 1..])
            {
                tokens[i] = Token {
                    id,
                    frame: original.frame,
                    logp,
                };
                break;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compares_allowed_ids_and_rejects_blanks_ties_and_diffuse_rows() {
        let ids = [0, 10, 23];
        let (id, score) = competitor(&[-1., 0., 0.5], &ids, 10).unwrap();
        assert_eq!(id, 23);
        assert!(score < 0. && score > -1.);
        assert!(competitor(&[0., -1., -2.], &ids, 10).is_none());
        assert!(competitor(&[-3., 0., 0.24], &ids, 10).is_none());
        assert!(competitor(&[-3., 0., 0.], &ids, 10).is_none());
        assert!(competitor(&[-3., 0., 1.], &ids, 20).is_none());
        assert!(competitor(&[0., -1., 0., 0., 0.01, 0., 0.], &[0, 1, 2, 3, 4, 5, 6], 1).is_none());
    }

    #[test]
    fn only_mixed_single_characters_with_stable_tie_breaking() {
        let pieces = ["", "他", "▁T", "V", "你好", "嗯", "9", "。"].map(String::from);
        let make = |id| Token {
            id,
            logp: -1.,
            frame: 1,
        };
        assert!(review_positions(&pieces, &[make(1), make(2), make(7), make(3)]).is_empty());
        let mut path = [2, 3, 4, 5, 6, 7, 1, 1, 1, 1, 1, 1, 1, 1].map(make);
        path[6].logp = -0.8;
        path[13].logp = -2.;
        assert_eq!(review_positions(&pieces, &path), [7, 8, 9, 10, 11, 13]);
        assert!(review_positions(&pieces, &path.repeat(10)).is_empty());
    }
}
