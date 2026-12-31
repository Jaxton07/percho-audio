//! Optional Percho Audio TDT search for an English reading of a weak
//! Mandarin prefix. No output text is synthesized by these checks.
use crate::Token;
use alloc::{string::String, vec::Vec};

pub(super) fn han(c: char) -> bool {
    ('一'..='鿿').contains(&c)
}

// The only accepted layout is Han followed by zero or more English words.
// For the alternative the Han part must be empty. Keep BPE continuations
// together, rejecting numbers, technical symbols and a switch back to Han.
fn parse(pieces: &[String], tokens: &[Token], original: bool) -> Option<Vec<String>> {
    let mut count = 0;
    let mut content = 0;
    let mut weak = false;
    let mut words = Vec::new();
    let mut word = String::new();
    for t in tokens {
        for c in pieces[t.id as usize].chars() {
            if c.is_ascii_alphabetic() || c == '\'' && !word.is_empty() {
                if original && count == 0 {
                    return None;
                }
                word.push(c.to_ascii_lowercase());
            } else if han(c) {
                if !original || !word.is_empty() || !words.is_empty() || count >= 12 {
                    return None;
                }
                count += 1;
                if !"嗯呃啊呀哦额哈".contains(c) {
                    content += 1;
                }
                weak |= t.logp < -0.85;
            } else if "▁.。、?!，？！,;：:“”‘’ -".contains(c) {
                if !word.is_empty() {
                    words.push(core::mem::take(&mut word));
                }
            } else {
                return None;
            }
        }
    }
    if !word.is_empty() {
        words.push(word);
    }
    // A short Chinese lead-in before English is a common genuine switch.
    // Require more evidence there than for a wholly Han hypothesis.
    let minimum = if words.is_empty() { 2 } else { 3 };
    (!original || weak && content >= minimum).then_some(words)
}

pub(super) fn prefix(pieces: &[String], tokens: &[Token]) -> Option<Vec<String>> {
    parse(pieces, tokens, true)
}

// Preserve all the English words already recognized, in order. A short
// replacement must be close to the original path in log probability.
pub(super) fn accept(pieces: &[String], suffix: &[String], tokens: &[Token], loss: f32) -> bool {
    let Some(words) = parse(pieces, tokens, false) else {
        return false;
    };
    let Some(new) = words.strip_suffix(suffix) else {
        return false;
    };
    let letters = new
        .iter()
        .flat_map(|s| s.bytes())
        .filter(u8::is_ascii_alphabetic)
        .count();
    let limit = match new.len() {
        0 => return false,
        1 => 1.,
        2 => 2.5,
        _ => 4.5,
    };
    letters >= 3 && loss.is_finite() && loss <= limit
}

#[cfg(test)]
mod tests {
    use super::*;

    fn path(s: &str, logp: f32) -> (Vec<String>, Vec<Token>) {
        let pieces: Vec<_> = s.split('|').map(String::from).collect();
        let tokens = (0..pieces.len())
            .map(|i| Token {
                id: i as u32,
                frame: i as u32,
                logp,
            })
            .collect();
        (pieces, tokens)
    }

    fn candidate(s: &str, suffix: &[String], loss: f32) -> bool {
        let (v, t) = path(s, -0.4);
        accept(&v, suffix, &t, loss)
    }

    #[test]
    fn skip_confident_speech_numbers_and_embedded_switches() {
        for text in [
            "",
            "▁start",
            "有",
            "对|，|嗯",
            "哦|啊",
            "打开|3|个",
            "学|习|▁A|PI|了",
            "▁A|PI|学习",
            "联系|@|Sam",
            "这是超过十二个汉字的一整段话",
        ] {
            let (v, t) = path(text, -2.);
            assert!(prefix(&v, &t).is_none(), "{text}");
        }
        let (v, t) = path("▁天|气|。", -0.85);
        assert!(prefix(&v, &t).is_none());
    }

    #[test]
    fn require_new_english_and_unchanged_whole_word_suffix() {
        let (v, t) = path("▁开|始|▁Re|po|rt|s|。", -1.);
        assert!(prefix(&v, &t).is_none());
        let (v, t) = path("▁开|始|的|▁Re|po|rt|s|。", -1.);
        let suffix = prefix(&v, &t).unwrap();
        assert_eq!(suffix, ["reports"]);
        assert!(candidate("▁Daily|▁reports|?", &suffix, 1.0));
        for s in [
            "reports",
            "daily|reports",
            "Daily|▁Report",
            "日常|▁reports",
            "2|▁reports",
            "OK|▁reports",
        ] {
            assert!(!candidate(s, &suffix, -1.), "{s}");
        }
    }

    #[test]
    fn threshold_tightens_for_short_alternatives() {
        for (text, limit) in [
            ("▁Sure", 1.),
            ("▁I|▁agree", 2.5),
            ("▁That|'s|▁very|▁good", 4.5),
        ] {
            assert!(candidate(text, &[], limit));
            assert!(!candidate(text, &[], limit + 0.001));
            assert!(!candidate(text, &[], f32::NAN));
        }
    }
}
