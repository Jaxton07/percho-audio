//! Read-only adapter for the three jieba-rs operations used by Mili.
//!
//! The embedded lexicon is already sorted by word. Keep its UTF-8 text and
//! one offset per line. For each request the original segmenter needs only
//! words that occur as substrings, plus the original total frequency.
use std::io::{self, BufRead};

pub struct Jieba {
    text: String,
    offsets: Vec<u32>,
    total: usize,
}

pub struct Tag<'a> {
    pub word: &'a str,
    pub tag: String,
}

fn invalid() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        "expected sorted Mili dictionary",
    )
}

impl Jieba {
    pub fn with_dict(reader: &mut impl BufRead) -> io::Result<Self> {
        let mut text = String::new();
        reader.read_to_string(&mut text)?;
        let end = u32::try_from(text.len()).map_err(|_| invalid())?;
        let mut offsets = Vec::with_capacity(text.lines().count() + 1);
        let mut total = 0usize;
        let mut previous = "";
        let mut pos = 0;
        for row in text.split_inclusive('\n') {
            let mut fields = row.split_whitespace();
            let word = fields.next().ok_or_else(invalid)?;
            let freq = fields
                .next()
                .and_then(|s| s.parse::<usize>().ok())
                .ok_or_else(invalid)?;
            if word <= previous || freq == 0 || fields.next().is_none() || fields.next().is_some() {
                return Err(invalid());
            }
            total = total.checked_add(freq).ok_or_else(invalid)?;
            offsets.push(pos);
            pos += row.len() as u32;
            previous = word;
        }
        if offsets.is_empty() {
            return Err(invalid());
        }
        offsets.push(end);
        Ok(Self {
            text,
            offsets,
            total,
        })
    }

    fn row(&self, i: usize) -> &str {
        &self.text[self.offsets[i] as usize..self.offsets[i + 1] as usize]
    }

    // Every prefix strictly extending a shorter prefix sorts after it.
    // Reuse the previous lower bound, including a possible longer match.
    fn lower_bound(&self, start: usize, prefix: &str) -> usize {
        let entries = &self.offsets[start..self.offsets.len() - 1];
        start
            + entries.partition_point(|&offset| {
                self.text[offset as usize..]
                    .split_whitespace()
                    .next()
                    .unwrap()
                    < prefix
            })
    }

    pub fn has_word(&self, word: &str) -> bool {
        let i = self.lower_bound(0, word);
        i + 1 < self.offsets.len() && self.row(i).split_whitespace().next() == Some(word)
    }

    fn segmenter(&self, text: &str) -> upstream::Jieba {
        // Collect all candidates before segmentation, including overlapping words.
        let mut hits = Vec::new();
        for (start, _) in text.char_indices() {
            let suffix = &text[start..];
            let mut i = 0;
            for (k, ch) in suffix.char_indices() {
                let prefix = &suffix[..k + ch.len_utf8()];
                i = self.lower_bound(i, prefix);
                if i + 1 >= self.offsets.len() {
                    break;
                }
                let word = self.row(i).split_whitespace().next().unwrap();
                if !word.starts_with(prefix) {
                    break;
                }
                if word == prefix {
                    hits.push(i);
                }
            }
        }
        // A repeated word contributes its frequency only once.
        hits.sort_unstable();
        hits.dedup();
        let mut segmenter = upstream::Jieba::empty();
        let mut remaining = self.total;
        for i in hits {
            let mut fields = self.row(i).split_whitespace();
            let word = fields.next().unwrap();
            let freq = fields.next().unwrap().parse::<usize>().unwrap();
            remaining -= freq;
            segmenter.add_word(word, Some(freq), fields.next());
        }
        // Jieba subtracts ln(total) on every edge. A NUL is never part of
        // a matched block, so this preserves every score without adding an edge.
        if remaining > 0 {
            segmenter.add_word("\0", Some(remaining), Some("x"));
        }
        segmenter
    }

    pub fn cut<'a>(&self, text: &'a str, hmm: bool) -> Vec<upstream::Token<'a>> {
        self.segmenter(text).cut(text, hmm)
    }

    pub fn tag<'a>(&self, text: &'a str, hmm: bool) -> Vec<Tag<'a>> {
        self.segmenter(text)
            .tag(text, hmm)
            .into_iter()
            .map(|t| Tag {
                word: &text[t.byte_start..t.byte_end],
                tag: t.tag.to_owned(),
            })
            .collect()
    }
}

#[cfg(test)]
mod tests;
