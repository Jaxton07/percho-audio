//! Percho: let terms heard in this conversation survive local TDT pruning.
//! A partial spelling earns temporary credit. The original token logp is
//! still used to check the completed word against the ordinary final path.
use crate::Token;
use alloc::{string::String, vec::Vec};

const LIMIT: usize = 20;
const REWARD: f32 = 3.5;

fn partial(words: &[&str], prefix: &[u8]) -> f32 {
    if prefix.is_empty() {
        return 0.;
    }
    let mut score = 0.;
    for word in words {
        let w = word.as_bytes();
        if w.len() >= prefix.len() && w[..prefix.len()].eq_ignore_ascii_case(prefix) {
            if w.len() == prefix.len() {
                return REWARD;
            }
            score = REWARD * (prefix.len() as f32 * 0.18).min(0.8);
        }
    }
    score
}

pub(super) fn bonus(words: &[&str], pieces: &[String], path: &[Token], next: &str) -> f32 {
    // The suffix cannot be longer than any term. Keep this allocation-free
    // even for a long path and for a word emitted one character at a time.
    let mut buf = [0; LIMIT * 2];
    let mut start = LIMIT;
    for c in path
        .iter()
        .rev()
        .flat_map(|t| pieces[t.id as usize].bytes().rev())
    {
        if !c.is_ascii_alphabetic() {
            break;
        }
        if start == 0 {
            break;
        }
        start -= 1;
        buf[start] = c;
    }
    let prev = partial(words, &buf[start..LIMIT]);
    let boundary = !next.starts_with(|c: char| c.is_ascii_alphabetic());
    if boundary {
        start = LIMIT;
    }
    let refund = if boundary && prev == REWARD { 0. } else { prev };
    let letters = next.strip_prefix('▁').unwrap_or(next).as_bytes();
    if LIMIT - start + letters.len() > LIMIT || !letters.iter().all(u8::is_ascii_alphabetic) {
        return -refund;
    }
    buf[LIMIT..LIMIT + letters.len()].copy_from_slice(letters);
    partial(words, &buf[start..LIMIT + letters.len()]) - refund
}

pub(super) fn needed(pieces: &[String], path: &[Token]) -> bool {
    path.iter().any(|t| {
        t.logp <= -0.35 && pieces[t.id as usize].contains(|c: char| c.is_ascii_alphabetic())
    })
}

struct Unit {
    text: String,
    first: usize,
    end: usize,
}

// Preserve punctuation, numbers and Han pieces in both anchors. An isolated
// SentencePiece separator begins a word just like a piece prefixed with it.
fn split(pieces: &[String], path: &[Token]) -> Vec<Unit> {
    let mut out: Vec<Unit> = Vec::new();
    for (i, t) in path.iter().enumerate() {
        let piece = &pieces[t.id as usize];
        let word = piece.strip_prefix('▁').unwrap_or(piece);
        if word.is_empty() {
            continue;
        }
        if !piece.starts_with('▁')
            && letters(word)
            && let Some(prev) = out.last_mut()
            && prev.end == i
            && letters(&prev.text)
        {
            prev.text.push_str(word);
            prev.end += 1;
        } else {
            out.push(Unit {
                text: String::from(word),
                first: i,
                end: i + 1,
            });
        }
    }
    out
}

fn letters(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_alphabetic())
}

fn confidence(tokens: &[Token]) -> Option<(f32, f32)> {
    let mut low = 0f32;
    let mut total = 0.;
    for t in tokens {
        if !t.logp.is_finite() {
            return None;
        }
        low = low.min(t.logp);
        total += t.logp;
    }
    Some((low, total / tokens.len() as f32))
}

// The letters of an identifier or contraction may be separate BPE pieces.
fn attached(pieces: &[String], path: &[Token], span: &[Unit]) -> bool {
    let first = span[0].first;
    let end = span[span.len() - 1].end;
    let piece = |i: usize| &pieces[path[i].id as usize];
    let joins = |c: char| c.is_ascii_digit() || matches!(c, '_' | '-' | '/' | '@' | '\'' | '’');
    (first > 0 && !piece(first).starts_with('▁') && piece(first - 1).ends_with(joins))
        || (end < path.len() && piece(end).starts_with(joins))
}

pub(super) fn accept(words: &[&str], pieces: &[String], old: &[Token], new: &[Token]) -> bool {
    let a = split(pieces, old);
    let b = split(pieces, new);
    let start = a
        .iter()
        .zip(&b)
        .take_while(|(x, y)| x.text == y.text)
        .count();
    let (a, b) = (&a[start..], &b[start..]);
    let tail = a
        .iter()
        .rev()
        .zip(b.iter().rev())
        .take_while(|(x, y)| x.text == y.text)
        .count();
    let (a, b) = (&a[..a.len() - tail], &b[..b.len() - tail]);
    let known = |u: &Unit| words.iter().any(|w| w.eq_ignore_ascii_case(&u.text));
    if !(1..=2).contains(&a.len())
        || !(1..=2).contains(&b.len())
        || !a.iter().chain(b).all(|u| letters(&u.text))
        || !b.iter().all(known)
        || attached(pieces, old, a)
        || attached(pieces, new, b)
    {
        return false;
    }
    let joined = |xs: &[Unit]| {
        xs.iter()
            .map(|u| u.text.as_str())
            .collect::<String>()
            .to_ascii_lowercase()
    };
    let (from, to) = (joined(a), joined(b));
    // Do not delete a neighbour, change a suffix or override another
    // remembered word. A split or join must preserve all letters.
    if from.len() < 4
        || (from == to && a.len() == b.len())
        || (from != to
            && (a.len() != 1
                || b.len() != 1
                || a.iter().any(known)
                || from.starts_with(&to)
                || to.starts_with(&from)))
    {
        return false;
    }
    let left = &old[a[0].first..a[a.len() - 1].end];
    let right = &new[b[0].first..b[b.len() - 1].end];
    let Some((weak, before)) = confidence(left) else {
        return false;
    };
    let Some((low, after)) = confidence(right) else {
        return false;
    };
    weak <= -0.35
        && low >= -3.5
        && after >= -1.15
        && after >= before - 0.4
        && left[0].frame.abs_diff(right[0].frame) <= 8
        && left[left.len() - 1]
            .frame
            .abs_diff(right[right.len() - 1].frame)
            <= 8
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(parts: &[&str]) -> (Vec<String>, Vec<Token>) {
        let text = parts.iter().copied().map(String::from).collect();
        let tokens = (0..parts.len() as u32)
            .map(|id| Token {
                id,
                frame: id * 3,
                logp: -0.55,
            })
            .collect();
        (text, tokens)
    }

    #[test]
    fn partial_reward_is_refunded_on_failed_completion_or_end() {
        let (pieces, t) = sample(&["▁Cy", "cle", "s"]);
        let score = |i, piece| bonus(&["cycle"], &pieces, &t[..i], piece);
        let first = score(0, "▁Cy");
        assert!(first > 0.);
        assert_eq!(first + score(1, ""), 0.);
        assert_eq!(first + score(1, "ber"), 0.);
        let full = first + score(1, "cle");
        assert_eq!(full, REWARD);
        assert_eq!(full + score(2, "s"), 0.);
        assert_eq!(score(2, "，"), 0.);
        assert_eq!(score(2, "▁Cy"), first);
    }

    #[test]
    fn word_review_preserves_surrounding_text_and_checks_timing() {
        let (pieces, tokens) = sample(&["用", "▁fi", "le", "。", "▁ph", "ial", "!", "3"]);
        let old = &tokens[..4];
        let mut new = [tokens[0], tokens[4], tokens[5], tokens[3]];
        let check = |v: &[Token]| accept(&["phial"], &pieces, old, v);
        assert!(!check(&new));
        new[1].frame = 3;
        new[2].frame = 6;
        assert!(check(&new));
        assert!(!accept(&["file", "phial"], &pieces, old, &new));
        assert!(!accept(&[], &pieces, old, &new));
        assert!(!check(&new[..3]));
        new[3] = tokens[6];
        assert!(!check(&new));
        new[3] = tokens[7];
        assert!(!check(&new));
        new[3] = tokens[3];
        new[1].logp = -2.;
        assert!(!check(&new));
        new[1].logp = f32::NAN;
        assert!(!check(&new));
    }

    #[test]
    fn no_suffix_override_or_deleting_a_neighbour() {
        let check = |left: &[&str], right: &[&str], terms: &[&str]| {
            let (p, t) = sample(&[left, right].concat());
            let mut other = t[left.len()..].to_vec();
            for (i, v) in other.iter_mut().enumerate() {
                v.frame = i as u32 * 3;
            }
            accept(terms, &p, &t[..left.len()], &other)
        };
        assert!(!check(&["▁road"], &["▁roads"], &["roads"]));
        assert!(!check(&["▁wrong", "▁word"], &["▁world"], &["world"]));
        assert!(!check(&["▁"], &["▁world"], &["world"]));
        assert!(!check(&["▁it", "在"], &["▁item"], &["item"]));
        assert!(check(
            &["▁", "note", "book"],
            &["▁note", "▁book"],
            &["note", "book"]
        ));
        assert!(!check(&["▁notebook"], &["▁note", "▁book"], &["book"]));
        assert!(!check(&["▁send", "42"], &["▁sand", "42"], &["sand"]));
        assert!(!check(
            &["▁get", "_", "name"],
            &["▁get", "_", "game"],
            &["game"]
        ));
        assert!(!check(
            &["▁fast", "'", "s"],
            &["▁last", "'", "s"],
            &["last"]
        ));
    }
}
