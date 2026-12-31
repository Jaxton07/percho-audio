//! Read pronunciations on demand and apply the pack's date, phone and number rules.
use crate::{RULES, Result, lexicon::tokenize_with, normalizer::Rule};
use regex::{Captures, Regex};
use std::{
    fs::File,
    hash::{DefaultHasher, Hash, Hasher},
    io::{BufRead, BufReader, Seek, SeekFrom},
    path::Path,
};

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
// Keep eight bytes per entry in RAM and fetch the phonemes only on a hit.
// Hash collisions are resolved by checking the full key in the dictionary.
struct Dictionary {
    reader: BufReader<File>,
    index: Vec<(u32, u32)>,
}

fn fingerprint(key: &str) -> u32 {
    let mut hash = DefaultHasher::new();
    key.hash(&mut hash);
    hash.finish() as u32
}

impl Dictionary {
    fn open(path: &Path) -> Result<Self> {
        let mut reader = BufReader::new(File::open(path)?);
        let mut index = Vec::new();
        let mut offset = 0;
        let mut line = String::new();
        loop {
            line.clear();
            let size = reader.read_line(&mut line)?;
            if size == 0 {
                break;
            }
            if let Some(word) = line.split_whitespace().next() {
                let hash = if word.bytes().any(|b| b.is_ascii_uppercase()) {
                    fingerprint(&word.to_ascii_lowercase())
                } else {
                    fingerprint(word)
                };
                index.push((hash, u32::try_from(offset)?));
            }
            offset += size;
        }
        index.sort_unstable();
        Ok(Self { reader, index })
    }

    fn lookup(&mut self, key: &str) -> Result<Option<Vec<String>>> {
        let hash = fingerprint(key);
        let start = self.index.partition_point(|&(h, _)| h < hash);
        for &(h, offset) in &self.index[start..] {
            if h != hash {
                break;
            }
            self.reader.seek(SeekFrom::Start(u64::from(offset)))?;
            let mut line = String::new();
            self.reader.read_line(&mut line)?;
            let mut fields = line.split_whitespace();
            if fields
                .next()
                .is_some_and(|word| word.eq_ignore_ascii_case(key))
            {
                let phones: Vec<_> = fields.map(str::to_owned).collect();
                if phones.is_empty() {
                    return Err("empty pronunciation".into());
                }
                return Ok(Some(phones));
            }
        }
        Ok(None)
    }

    fn pronounce(&mut self, key: &str, derive: bool) -> Result<Option<Vec<String>>> {
        if let Some(phones) = self.lookup(key)? {
            return Ok(Some(phones));
        }
        if !derive || key.len() < 5 || !key.bytes().all(|b| b.is_ascii_lowercase()) {
            return Ok(None);
        }
        let (stem, alternate, past) = if let Some(stem) = key.strip_suffix("ed") {
            (stem, key.strip_suffix('d'), true)
        } else if let Some(stem) = key.strip_suffix('s') {
            (stem, stem.strip_suffix('e'), false)
        } else {
            return Ok(None);
        };
        let mut base = self.lookup(stem)?;
        if base.is_none()
            && let Some(other) = alternate
        {
            base = self.lookup(other)?;
        }
        let Some(mut phones) = base else {
            return Ok(None);
        };
        // Derive regular endings from the final sound.
        let last = phones.last().ok_or("empty pronunciation")?.as_str();
        let ending = match (past, last) {
            (true, "t" | "d") => "ᵻ d",
            (true, "p" | "k" | "f" | "θ" | "s" | "ʃ" | "ʧ") => "t",
            (true, _) => "d",
            (false, "s" | "z" | "ʃ" | "ʒ" | "ʧ" | "ʤ") => "ᵻ z",
            (false, "p" | "t" | "k" | "f" | "θ") => "s",
            (false, _) => "z",
        };
        phones.extend(ending.split_whitespace().map(str::to_owned));
        Ok(Some(phones))
    }
}

pub struct Words {
    dictionary: Dictionary,
    rules: Option<Vec<Rule>>,
    numbers: Regex,
    percent: Regex,
    version: Regex,
    words: Regex,
    sequence: Regex,
}
impl Words {
    pub fn load(dir: &Path) -> Result<Self> {
        Ok(Self {
            dictionary: Dictionary::open(&dir.join("lexicon.txt"))?,
            rules: RULES
                .iter()
                .map(|name| Rule::load(&dir.join(name)))
                .collect(),
            numbers: Regex::new(r"(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)*")?,
            percent: Regex::new(r"([0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?)\s*[%％]")?,
            version: Regex::new(r"[0-9]+(?:\.[0-9]+){2,}")?,
            words: Regex::new(r"(?i-u:node\.js)|[A-Za-z]+(?:'[A-Za-z]+)*")?,
            sequence: Regex::new(r"(先[一-龥]{3,12})(再[一-龥]{2,})")?,
        })
    }

    pub fn tokens(&mut self, text: &str, en: bool) -> Result<Option<Vec<String>>> {
        let mut line = self.expand(text, en, true)?;
        if line.bytes().any(|c| c.is_ascii_digit()) {
            line = self
                .percent
                .replace_all(&line, |m: &Captures| {
                    format!("百分之{}", m[1].replace(',', ""))
                })
                .into_owned();
            line = self
                .version
                .replace_all(&line, |m: &Captures| m[0].replace('.', "点"))
                .into_owned();
            let Some(rules) = &self.rules else {
                return Ok(None);
            };
            for rule in rules {
                let Some(next) = rule.apply(&line) else {
                    return Ok(None);
                };
                line = next;
            }
        }
        let line = line
            .replace(['、', '：', ':'], ",")
            .replace('…', "...")
            .replace(['“', '”', '‘', '"'], "")
            .replace(
                [
                    '-', '/', '／', '（', '）', '(', ')', '[', ']', '【', '】', '《', '》',
                ],
                " ",
            );
        let line = self.sequence.replace_all(&line, "$1 $2");
        let line = split_long_clauses(&line);
        let Some(mut phones) = tokenize_with(&line, |word| self.dictionary.pronounce(word, true))?
        else {
            return Ok(None);
        };
        reduce_articles(&mut phones);
        Ok(Some(phones))
    }

    pub fn expand(&mut self, text: &str, en: bool, derive: bool) -> Result<String> {
        let mut line = text.replace('’', "'");
        if en {
            line = self
                .numbers
                .replace_all(&line, |m: &Captures| format!(" {} ", number(&m[0])))
                .replace(['%', '％'], " percent");
        }
        let mut expanded = String::new();
        let mut start = 0;
        for matched in self.words.find_iter(&line) {
            let word = matched.as_str();
            let key = word.to_ascii_lowercase();
            let inflect = derive && !word.bytes().all(|b| b.is_ascii_uppercase());
            if self.dictionary.pronounce(&key, inflect)?.is_some() {
                continue;
            }
            expanded.push_str(&line[start..matched.start()]);
            let replacement: String = match key.as_str() {
                "node.js" => "node J S".into(),
                "github" => "git hub".into(),
                "openai" => "open A I".into(),
                "percho" => "perch oh".into(),
                "typescript" => "type script".into(),
                "javascript" => "java script".into(),
                "chatgpt" => "chat G P T".into(),
                _ => word
                    .chars()
                    .filter(|c| c.is_ascii_alphabetic())
                    .map(|c| c.to_string())
                    .collect::<Vec<_>>()
                    .join(" "),
            };
            expanded.push_str(&replacement);
            start = matched.end();
        }
        expanded.push_str(&line[start..]);
        Ok(expanded.split_whitespace().collect::<Vec<_>>().join(" "))
    }
}

// The token interface splits only at punctuation. Recover the native
// 20-word bound for long English sentences and spelled-out numbers.
fn split_long_clauses(line: &str) -> std::borrow::Cow<'_, str> {
    const LIMIT: usize = 20;
    if line.split_whitespace().nth(LIMIT).is_none() {
        return line.into();
    }
    let words: Vec<_> = line.split_whitespace().collect();
    let mut rest = words.as_slice();
    let mut out = String::with_capacity(line.len());
    while rest.len() > LIMIT {
        let target = rest.len().div_ceil(rest.len().div_ceil(LIMIT));
        let punct = |i: usize| rest[i - 1].ends_with([',', ';', '.', '!', '?', '，', '。']);
        let cut = (target - 3..=(target + 3).min(LIMIT))
            .min_by_key(|&i| {
                let conjunction = matches!(rest[i], "and" | "or" | "but" | "because" | "so");
                (!punct(i), !conjunction, i.abs_diff(target))
            })
            .unwrap();
        out.push_str(&rest[..cut].join(" "));
        if !punct(cut) {
            out.push(',');
        }
        out.push(' ');
        rest = &rest[cut..];
    }
    out.push_str(&rest.join(" "));
    out.into()
}

#[test]
fn long_clauses_use_existing_punctuation_or_conjunctions() {
    let sentence = "The quick brown fox jumps over the lazy dog and wants to play with another fox at the corner of the road.";
    let divided = sentence.replace("dog and", "dog, and");
    assert_eq!(split_long_clauses(sentence), divided);
    assert_eq!(split_long_clauses(&divided), divided);
    let many = "one ".repeat(110);
    assert!(
        split_long_clauses(&many)
            .split(',')
            .all(|s| s.split_whitespace().count() <= 20)
    );
}

// Matcha's dictionary gives "the" its strong form even before a consonant.
fn reduce_articles(phones: &mut [String]) {
    for i in 0..phones.len().saturating_sub(3) {
        if phones[i] != "ð" || phones[i + 1] != "i" || phones[i + 2] != " " {
            continue;
        }
        if i > 0
            && !matches!(
                phones[i - 1].as_str(),
                " " | "." | "!" | "?" | "," | ";" | ":"
            )
        {
            continue;
        }
        let onset = phones[i + 3].as_str();
        if onset.chars().count() == 1 && "bdfɡhjklmnpɹstvwzʃʒʧʤθð".contains(onset) {
            phones[i + 1] = "ə".into();
        }
    }
}
#[test]
fn reads_versions() {
    assert_eq!(number("3.05"), "three point zero five");
    assert_eq!(number("1,042"), "one thousand forty two");
}

#[test]
fn word_endings_and_articles() -> Result<()> {
    let path = std::env::temp_dir().join(format!("percho-words-{}", std::process::id()));
    std::fs::create_dir(&path)?;
    let file = path.join("lexicon.txt");
    std::fs::write(
        &file,
        "the ð i\nwatch w ɑ ʧ\nopen ˈ O p ə n\nshare ʃ ɛ ɹ\nstart s t ɑ ɹ t\n",
    )?;
    let mut words = Words::load(&path)?;
    let result = words.tokens("The watches. The open. Shared. Started.", true)?;
    assert_eq!(
        words.tokens("The（watch）", true)?,
        words.tokens("The watch", true)?
    );
    assert_eq!(
        words.tokens("watch/open", true)?.unwrap(),
        words.tokens("watch open", true)?.unwrap()
    );
    drop(words);
    std::fs::remove_file(file)?;
    std::fs::remove_dir(path)?;
    assert_eq!(
        result.unwrap(),
        [
            "ð", "ə", " ", "w", "ɑ", "ʧ", "ᵻ", "z", ".", "ð", "i", " ", "ˈ", "O", "p", "ə", "n",
            ".", "ʃ", "ɛ", "ɹ", "d", ".", "s", "t", "ɑ", "ɹ", "t", "ᵻ", "d", ".",
        ]
    );
    Ok(())
}
