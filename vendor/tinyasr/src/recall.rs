//! Percho: retry a final TDT search when sustained signal falls between
//! recognized words. All indices are on the compressed 40 ms timeline.
#[cfg(not(feature = "std"))]
use crate::compat::F64Ext;
use crate::model::{Token, Units};
use crate::session::FR;
use crate::text::{units, words};
use alloc::string::String;
use alloc::vec::Vec;

/// Ignore frozen context and the silence appended by the decoder.
#[derive(Clone, Copy)]
pub(crate) struct Window {
    pub start: usize,
    pub end: usize,
}

#[derive(Default)]
struct Coverage {
    count: usize,
    latin: bool,
    longest: usize,
    excess: usize,
    last: usize,
}

impl Window {
    /// A bounded insertion bonus. Tokens emitted on the same frame gain
    /// nothing, and waiting longer than two frames gives no extra reward.
    pub fn bonus(self, frame: usize, prefix: &[Token]) -> f32 {
        if !(self.start..self.end).contains(&frame) {
            return 0.;
        }
        let previous = prefix
            .last()
            .map_or(self.start, |t| self.start.max(t.frame as usize));
        0.35 * frame.saturating_sub(previous).min(2) as f32
    }

    pub fn recover(
        self,
        audio: &[f32],
        pieces: &[String],
        mode: Units,
        original: Vec<Token>,
        retry: impl FnOnce() -> Vec<Token>,
    ) -> Vec<Token> {
        if self.end < self.start + 9 || original.is_empty() {
            return original;
        }
        let power: Vec<_> = audio
            .chunks(FR as usize)
            .take(self.end)
            .map(|frame| frame.iter().map(|s| s * s).sum::<f32>() / FR as f32)
            .collect();
        let Some(open) = power.get(self.start..self.end) else {
            return original;
        };
        // At least -60 dBFS and within 18 dB of the strongest frame.
        let threshold = (open.iter().copied().fold(0., f32::max) / 64.).max(1e-6);
        let coverage = |tokens: &[Token]| {
            let mut c = Coverage {
                last: self.start,
                ..Default::default()
            };
            for word in units(words(pieces, tokens, 0.), mode) {
                let first = (word.t * 25.).round() as usize;
                if first < self.start || !word.w.chars().any(char::is_alphanumeric) {
                    continue;
                }
                c.latin |= word.w.bytes().any(|b| b.is_ascii_alphabetic());
                let gap = power[c.last..first.clamp(c.last, self.end)]
                    .iter()
                    .filter(|&&p| p > threshold)
                    .count();
                c.longest = c.longest.max(gap);
                // A short delay between emitted words is normal.
                c.excess += gap.saturating_sub(6);
                c.count += 1;
                c.last = ((word.tw * 25.).round() as usize).clamp(c.last, self.end);
            }
            c
        };
        let before = coverage(&original);
        // Pure Mandarin gaps can be a single drawn-out syllable. Restrict
        // this retry to spans with English evidence in the open text.
        if !before.latin || before.longest < 9 {
            return original;
        }
        let revision = retry();
        let after = coverage(&revision);
        // The additional words must fill a measured gap. A new tail beyond
        // the original last word can be background speech.
        if after.latin
            && after.count > before.count
            && after.excess < before.excess
            && after.last.abs_diff(before.last) <= 8
        {
            revision
        } else {
            original
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn path(frames: &[u32]) -> Vec<Token> {
        frames
            .iter()
            .enumerate()
            .map(|(i, &frame)| Token {
                id: (i + 1) as u32,
                frame,
                logp: -0.2,
            })
            .collect()
    }

    fn audio(signal: core::ops::Range<usize>) -> Vec<f32> {
        let mut audio = vec![0.; 50 * FR as usize];
        for i in signal {
            audio[i * FR as usize..(i + 1) * FR as usize].fill(0.1);
        }
        audio
    }

    fn times(tokens: &[Token]) -> Vec<u32> {
        tokens.iter().map(|t| t.frame).collect()
    }

    #[test]
    fn same_frame_and_padding_never_collect_an_insertion_bonus() {
        let w = Window { start: 5, end: 25 };
        assert_eq!(w.bonus(4, &[]), 0.);
        assert_eq!(w.bonus(5, &[]), 0.);
        assert_eq!(w.bonus(6, &[]), 0.35);
        assert_eq!(w.bonus(6, &path(&[6])), 0.);
        assert_eq!(w.bonus(7, &path(&[6])), 0.35);
        assert_eq!(w.bonus(16, &path(&[6])), 0.70);
        assert_eq!(w.bonus(25, &path(&[16])), 0.);
    }

    #[test]
    fn silence_short_gaps_and_committed_context_do_not_trigger_search() {
        let pieces = ["", "▁one", "▁two"].map(String::from);
        let w = Window { start: 10, end: 30 };
        let noise = vec![0.0001; 50 * FR as usize];
        for signal in [audio(0..10), audio(13..21), audio(30..50), noise] {
            let r = w.recover(&signal, &pieces, Units::Word, path(&[11, 27]), || {
                panic!("unexpected search")
            });
            assert_eq!(times(&r), [11, 27]);
        }
        let mut signal = audio(10..30);
        signal[12 * FR as usize..].fill(0.005);
        w.recover(&signal, &pieces, Units::Word, path(&[11, 27]), || {
            panic!("quiet background")
        });
    }

    #[test]
    fn only_a_longer_path_filling_the_gap_with_a_stable_endpoint_can_win() {
        let w = Window { start: 0, end: 48 };
        let pieces = ["", "▁one", "▁two", "▁three", "▁four", "▁five"].map(String::from);
        let signal = audio(0..40);
        let recover = |frames: &[u32]| {
            times(
                &w.recover(&signal, &pieces, Units::Word, path(&[3, 19, 24]), || {
                    path(frames)
                }),
            )
        };
        assert_eq!(recover(&[3, 11, 19, 24]), [3, 11, 19, 24]);
        assert_eq!(recover(&[3, 19, 21, 24]), [3, 19, 24]);
        assert_eq!(recover(&[3, 11, 24]), [3, 19, 24]);
        assert_eq!(recover(&[3, 10, 17, 24, 33]), [3, 19, 24]);
    }

    #[test]
    fn a_latin_word_in_frozen_context_does_not_enable_mandarin_insertions() {
        let w = Window { start: 3, end: 30 };
        let pieces = ["", "▁yes", "▁早", "好"].map(String::from);
        w.recover(
            &audio(0..30),
            &pieces,
            Units::Char,
            path(&[1, 4, 20]),
            || panic!("unexpected search"),
        );
    }

    #[test]
    fn han_characters_inside_a_mixed_word_use_their_own_times() {
        let w = Window { start: 0, end: 30 };
        let pieces = ["", "▁OK早", "上", "好"].map(String::from);
        let r = w.recover(&audio(0..30), &pieces, Units::Char, path(&[3, 17]), || {
            path(&[3, 10, 17])
        });
        assert_eq!(times(&r), [3, 10, 17]);
    }
}
