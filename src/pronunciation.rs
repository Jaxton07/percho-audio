//! Expand numeric English before applying the Chinese FSTs. Spell missing words.
use crate::Result;
use regex::{Captures, Regex};
use std::{collections::HashSet, fs, path::Path};

const SMALL: [&str; 20] = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
];
const TENS: [&str; 10] = [
    "zero", "ten", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
];
fn cardinal(n: usize) -> String {
    if n < 20 {
        return SMALL[n].into();
    }
    let unit = if n < 100 {
        10
    } else if n < 1000 {
        100
    } else {
        1000
    };
    let head = n / unit;
    let mut text = match unit {
        10 => TENS[head].to_string(),
        100 => format!("{} hundred", SMALL[head]),
        _ => format!("{} thousand", SMALL[head]),
    };
    if !n.is_multiple_of(unit) {
        text.push(' ');
        text.push_str(&cardinal(n % unit));
    }
    text
}
fn number(n: &str) -> String {
    n.replace(',', "")
        .split('.')
        .enumerate()
        .map(|(i, v)| {
            if i == 0 && v.len() <= 4 && !v.starts_with('0') {
                cardinal(v.parse().unwrap())
            } else {
                v.bytes()
                    .map(|d| SMALL[(d - b'0') as usize])
                    .collect::<Vec<_>>()
                    .join(" ")
            }
        })
        .collect::<Vec<_>>()
        .join(" point ")
}
pub struct Words {
    dict: HashSet<String>,
    numbers: Regex,
    words: Regex,
}
impl Words {
    pub fn load(dir: &Path) -> Result<Self> {
        let data = fs::read_to_string(dir.join("lexicon.txt"))?;
        let dict = data
            .lines()
            .filter_map(|l| l.split_whitespace().next())
            .filter(|w| w.is_ascii())
            .map(str::to_ascii_lowercase)
            .collect();
        Ok(Self {
            dict,
            numbers: Regex::new(r"(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)*")?,
            words: Regex::new(r"(?i-u:node\.js)|[A-Za-z]+(?:'[A-Za-z]+)*")?,
        })
    }
    pub fn expand(&self, text: &str, en: bool) -> String {
        let mut line = text.replace('’', "'");
        if en {
            line = self
                .numbers
                .replace_all(&line, |m: &Captures| format!(" {} ", number(&m[0])))
                .replace('%', " percent");
        }
        self.words
            .replace_all(&line, |caps: &Captures| {
                let key = caps[0].to_ascii_lowercase();
                if self.dict.contains(&key) {
                    return caps[0].to_string();
                }
                match key.as_str() {
                    "node.js" => "node J S".into(),
                    "github" => "git hub".into(),
                    "openai" => "open A I".into(),
                    "percho" => "perch oh".into(),
                    "typescript" => "type script".into(),
                    "javascript" => "java script".into(),
                    "chatgpt" => "chat G P T".into(),
                    _ => caps[0]
                        .chars()
                        .filter(|c| c.is_ascii_alphabetic())
                        .map(|c| c.to_string())
                        .collect::<Vec<_>>()
                        .join(" "),
                }
            })
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
    }
}
#[test]
fn reads_versions() {
    assert_eq!(number("3.05"), "three point zero five");
    assert_eq!(number("1,042"), "one thousand forty two");
}
