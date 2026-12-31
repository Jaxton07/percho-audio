//! Percho: encourage a particular word only at its predicted position.
use super::{String, Token};
use crate::WordHint;

pub(super) struct Prefix<'a> {
    hints: &'a [WordHint],
    index: usize,
    word: String,
}

impl<'a> Prefix<'a> {
    pub fn new(hints: &'a [WordHint], pieces: &[String], tokens: &[Token]) -> Self {
        let mut index = 0;
        let mut word = String::new();
        for ch in tokens.iter().flat_map(|t| pieces[t.id as usize].chars()) {
            if ch.is_ascii_alphabetic() || ch == '\'' {
                word.push(ch.to_ascii_lowercase());
            } else {
                if !word.is_empty() {
                    index += 1;
                    word.clear();
                }
                if crate::retry::han(ch) {
                    index += 1;
                }
            }
        }
        Self { hints, index, word }
    }

    // The increment is a change in the best matching prefix potential.
    // Retract the bonus if the decoder abandons a partial word.
    pub fn delta(&self, piece: &str) -> f32 {
        let (mut old, mut new) = (0f32, 0f32);
        'hint: for hint in self.hints {
            if hint.index != self.index || !hint.word.starts_with(&self.word) {
                continue;
            }
            let target = hint.word.as_bytes();
            let value = |n| (0.4 + 0.6 * n as f32 / target.len() as f32) * hint.bonus;
            let mut k = self.word.len();
            if k != 0 {
                old = old.max(value(k));
            }
            for ch in piece.chars() {
                if ch.is_ascii_alphabetic() {
                    if target.get(k) != Some(&(ch.to_ascii_lowercase() as u8)) {
                        continue 'hint;
                    }
                    k += 1;
                } else if k != 0 {
                    if k != target.len() {
                        continue 'hint;
                    }
                    break;
                } else if crate::retry::han(ch) {
                    continue 'hint;
                }
            }
            if k != 0 {
                new = new.max(value(k));
            }
        }
        new - old
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn incompatible_continuations_retract_the_bonus() {
        let hints = [WordHint {
            index: 1,
            word: "these".into(),
            evidence: 8.,
            bonus: 2.,
            replaces_han: false,
        }];
        let pieces = ["看", "▁The", "se"].map(String::from);
        let tokens = [0, 1, 2].map(|id| Token {
            id,
            frame: 0,
            logp: 0.,
        });
        let delta = |n, part| Prefix::new(&hints, &pieces, &tokens[..n]).delta(part);
        assert_eq!(delta(0, "▁The"), 0.);
        let start = delta(1, "▁The");
        assert!(start > 0.);
        assert_eq!(start + delta(2, "re"), 0.);
        assert_eq!(start + delta(2, "▁next"), 0.);
        assert_eq!(start + delta(2, "se"), 2.);
        assert_eq!(delta(3, "▁more"), 0.);
    }
}
