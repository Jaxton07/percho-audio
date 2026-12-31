//! Percho: time-aligned CTC prefix evidence in the final TDT beam.
#[cfg(not(feature = "std"))]
use crate::compat::F32Ext;
use crate::kernels::exp;
use alloc::vec::Vec;

#[derive(Clone, Default)]
pub(crate) struct JointHead {
    // At each audio boundary, log mass for alignments ending in blank
    // and in the last label, respectively. Only the latest column is kept.
    path: Vec<[f32; 2]>,
    last: u8,
    english: bool,
    letters: usize,
}
/// Optional phonetic evidence for the final bilingual search.
/// The caller supplies per-frame log scores and the character map.
pub struct PrefixSearch<'a> {
    probs: Vec<[f32; 86]>,
    labels: &'a [u8],
    table: [f32; 1024],
}
const NONE: f32 = -1e20;
impl<'a> PrefixSearch<'a> {
    /// The 86 scores per frame are natural logarithms relative to the
    /// frame maximum. Label zero is blank. The map has a..z, word end,
    /// then two label slots per Han character from U+4E00 to U+9FFF.
    pub fn new(probs: Vec<[f32; 86]>, labels: &'a [u8]) -> Option<Self> {
        if probs.is_empty()
            || probs.len() > 512
            || labels.len() != 27 + 2 * (0xa000 - 0x4e00)
            || labels[..27].contains(&0)
            || probs.iter().flatten().any(|&v| !(-60.1..=0.).contains(&v))
            || labels.iter().any(|&v| v >= 86)
        {
            return None;
        }
        Some(Self {
            probs,
            labels,
            table: core::array::from_fn(|i| (1. + exp(-(i as f32) / 64.)).ln()),
        })
    }
    pub(crate) fn root(&self) -> JointHead {
        let mut h = JointHead {
            path: Vec::with_capacity(self.probs.len() + 1),
            ..JointHead::default()
        };
        h.path.push([0., NONE]);
        for v in &self.probs {
            h.path.push([h.path.last().unwrap()[0] + v[0], NONE]);
        }
        h
    }
    #[inline]
    fn add(&self, a: f32, b: f32) -> f32 {
        let d = (a - b).abs();
        if d >= 16. {
            a.max(b)
        } else {
            a.max(b) + self.table[(d * 64.) as usize]
        }
    }
    // Extend the label sequence by one symbol, updating the time column
    // in place. Repeated labels require an intervening blank.
    fn advance(&self, h: &mut JointHead, c: u8) {
        if c == 0 {
            return;
        }
        let mut prev = [NONE, NONE];
        let mut next = [NONE, NONE];
        for (slot, v) in h.path.iter_mut().zip(&self.probs) {
            let from = if h.last == c {
                slot[0]
            } else {
                self.add(slot[0], slot[1])
            };
            next = [
                self.add(prev[0], prev[1]) + v[0],
                self.add(prev[1], from) + v[c as usize],
            ];
            *slot = prev;
            prev = next;
        }
        *h.path.last_mut().unwrap() = next;
        h.last = c;
        h.letters += 1;
    }
    pub(crate) fn extend(&self, h: &JointHead, piece: &str) -> JointHead {
        let mut out = h.clone();
        for c in piece.chars() {
            if c.is_ascii_alphabetic() {
                self.advance(&mut out, self.labels[c.to_ascii_lowercase() as usize - 97]);
                out.english = true;
            } else if c != '\'' {
                if out.english {
                    self.advance(&mut out, self.labels[26]);
                    out.english = false;
                }
                if ('一'..='鿿').contains(&c) {
                    let j = 27 + (c as usize - 0x4e00) * 2;
                    self.advance(&mut out, self.labels[j]);
                    self.advance(&mut out, self.labels[j + 1]);
                }
            }
        }
        out
    }
    // Compare at the new TDT frame, permitting up to six frames of lag
    // or lead. At the end require a complete alignment and a closed word.
    pub(crate) fn score(&self, h: &JointHead, p: usize) -> f32 {
        let n = self.probs.len();
        if p >= n && h.english {
            return self.score(&self.extend(h, " "), p);
        }
        let lo = if p >= n { n } else { p.saturating_sub(6) };
        let hi = n.min(p + 6);
        let mut v = NONE;
        for j in lo..=hi {
            let s = h.path[j];
            v = v.max(self.add(s[0], s[1]) - 0.5 * (p.min(n).abs_diff(j) as f32));
        }
        // Offset the extra alignment cost of spelling longer words.
        0.12 * (v.max(-1e5) + 2.25 * h.letters as f32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn map() -> Vec<u8> {
        let mut labels = vec![0; 27 + 2 * (0xa000 - 0x4e00)];
        for i in 0..29 {
            labels[i] = (i + 1) as u8;
        }
        labels
    }

    #[test]
    fn same_letter_twice_requires_blank_and_final_word_boundary() {
        let alphabet = map();
        let mut scores = vec![[0.; 86]; 4];
        for (i, label) in [1, 0, 1, 27].into_iter().enumerate() {
            scores[i][label] = -0.1 * (i + 1) as f32;
        }
        let model = PrefixSearch::new(scores, &alphabet).unwrap();
        let root = model.root();
        let first = model.extend(&root, "▁A");
        let aa = model.extend(&first, "a");
        assert_eq!(root.letters, 0);
        assert_eq!(first.letters, 1);
        assert_eq!(aa.path[2], [NONE; 2]);
        assert!((aa.path[3][1] + 0.6).abs() < 1e-5);
        let expected = 0.12 * (3. * 2.25 - 1.);
        assert!((model.score(&aa, 4) - expected).abs() < 1e-5);
        assert_eq!(
            model.score(&aa, 6),
            model.score(&model.extend(&aa, "。"), 4)
        );
    }

    #[test]
    fn each_time_column_sums_legal_alignments() {
        let alphabet = map();
        let model = PrefixSearch::new(vec![[0.; 86]; 6], &alphabet).unwrap();
        let a = model.extend(&model.root(), "a");
        // With all contributions one, there are t*(t+1)/2 ways to
        // position a single nonempty run. Log-add uses a lookup table.
        for t in 1..=6 {
            let [blank, label] = a.path[t];
            let mass = model.add(blank, label);
            assert!((mass - ((t * (t + 1) / 2) as f32).ln()).abs() < 0.02);
        }
        let joined = model.extend(&a, "'b一");
        let split = model.extend(&model.extend(&a, "b▁"), "一");
        assert_eq!(joined.path, split.path);
        assert_eq!(
            (joined.last, joined.letters, joined.english),
            (29, 5, false)
        );
    }

    #[test]
    fn invalid_prefix_input_is_rejected() {
        let mut labels = map();
        let build = |n, map: &[u8]| PrefixSearch::new(vec![[0.; 86]; n], map).is_some();
        assert!(!build(0, &labels));
        assert!(!build(513, &labels));
        assert!(!build(1, &labels[..25]));
        assert!(PrefixSearch::new(vec![[f32::NAN; 86]], &labels).is_none());
        labels[27] = 86;
        assert!(!build(1, &labels));
    }
}
