//! Compact Matcha pronunciation table. Offsets and token IDs are decoded on demand.
use std::{fs, path::Path};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

pub struct Lexicon {
    bytes: Vec<u8>,
    count: usize,
    start: usize,
    labels: Vec<String>,
}

fn read32(bytes: &[u8], p: usize) -> Result<usize> {
    Ok(u32::from_le_bytes(bytes.get(p..p + 4).ok_or("truncated index")?.try_into()?) as usize)
}

impl Lexicon {
    pub fn open(pack: &Path) -> Result<Self> {
        Self::parse(
            fs::read(pack.join("lexicon.bin"))?,
            &fs::read_to_string(pack.join("tokens.txt"))?,
        )
    }
    fn parse(bytes: Vec<u8>, text: &str) -> Result<Self> {
        let count = read32(&bytes, 0)?;
        let start = count
            .checked_mul(4)
            .and_then(|v| v.checked_add(8))
            .ok_or("bad index length")?;
        if start > bytes.len()
            || count == 0
            || read32(&bytes, 4)? != 0
            || read32(&bytes, start - 4)? != bytes.len() - start
        {
            return Err("invalid dictionary header".into());
        }
        let mut labels = vec![String::new()];
        for row in text.lines() {
            let (label, id) = row.rsplit_once(' ').ok_or("bad token line")?;
            if id.parse::<usize>()? != labels.len() || label.is_empty() || label.contains('\0') {
                return Err("invalid token table".into());
            }
            labels.push(label.to_string());
        }
        Ok(Self {
            bytes,
            count,
            start,
            labels,
        })
    }
    fn lookup(&self, key: &str) -> Result<Option<Vec<String>>> {
        let mut lo = 0;
        let mut hi = self.count;
        let data = &self.bytes[self.start..];
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let i = read32(&self.bytes, 4 + 4 * mid)?;
            let j = read32(&self.bytes, 8 + 4 * mid)?;
            let row = data.get(i..j).ok_or("bad record offset")?;
            let nul = row
                .iter()
                .position(|&x| x == 0)
                .ok_or("missing word boundary")?;
            match key.as_bytes().cmp(&row[..nul]) {
                std::cmp::Ordering::Less => hi = mid,
                std::cmp::Ordering::Greater => lo = mid + 1,
                std::cmp::Ordering::Equal => {
                    let mut values = row[nul + 1..].iter().copied();
                    let mut phones = Vec::new();
                    while let Some(a) = values.next() {
                        let id = if a < 128 {
                            a as usize
                        } else {
                            let b = values.next().ok_or("truncated token")?;
                            usize::from(a & 127) + (usize::from(b) << 7)
                        };
                        let label = self
                            .labels
                            .get(id)
                            .filter(|s| !s.is_empty())
                            .ok_or("invalid token")?;
                        phones.push(label.clone());
                    }
                    if phones.is_empty() {
                        return Err("empty pronunciation".into());
                    }
                    return Ok(Some(phones));
                }
            }
        }
        Ok(None)
    }

    /// Only normalized Han, English and basic punctuation. Unknown words are explicit errors.
    pub fn tokenize(&self, text: &str) -> Result<Vec<String>> {
        let input: Vec<char> = text
            .trim()
            .chars()
            .map(|c| match c {
                '，' => ',',
                '。' => '.',
                '！' => '!',
                '？' => '?',
                '；' => ';',
                '：' => ':',
                other => other.to_ascii_lowercase(),
            })
            .collect();
        let mut pos = 0;
        let mut out = Vec::new();
        while pos < input.len() {
            let c = input[pos];
            if c.is_whitespace() {
                if pos > 0 && !input[pos - 1].is_whitespace() && !",.!?;:".contains(input[pos - 1])
                {
                    out.push(" ".into());
                }
                pos += 1;
            } else if ",.!?;:".contains(c) {
                out.push(c.to_string());
                pos += 1;
            } else if c.is_ascii_alphabetic() {
                let start = pos;
                while pos < input.len()
                    && (input[pos].is_ascii_alphabetic()
                        || input[pos] == '\''
                            && input.get(pos + 1).is_some_and(char::is_ascii_alphabetic))
                {
                    pos += 1;
                }
                let word: String = input[start..pos].iter().collect();
                out.extend(
                    self.lookup(&word)?
                        .ok_or_else(|| format!("unknown word {word}"))?,
                );
            } else {
                let mut end = (pos + 10).min(input.len());
                loop {
                    let word: String = input[pos..end].iter().collect();
                    if let Some(phones) = self.lookup(&word)? {
                        out.extend(phones);
                        pos = end;
                        break;
                    }
                    end -= 1;
                    if end == pos {
                        return Err(format!("normalize or provide pronunciation for {c}").into());
                    }
                }
            }
        }
        if out.is_empty() {
            return Err("empty text".into());
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn table() -> Lexicon {
        let mut bytes = vec![];
        for number in [3u32, 0, 4, 9, 17] {
            bytes.extend(number.to_le_bytes())
        }
        bytes.extend_from_slice(b"go\0\x02");
        bytes.extend_from_slice("一\0".as_bytes());
        bytes.push(3);
        bytes.extend_from_slice("一次\0".as_bytes());
        bytes.push(4);
        Lexicon::parse(bytes, "  1\ng 2\nyi1 3\nci4 4\n").unwrap()
    }
    #[test]
    fn longest_match_and_spaces() {
        assert_eq!(
            table().tokenize("GO 一次， 一").unwrap(),
            ["g", " ", "ci4", ",", "yi1"]
        );
    }
    #[test]
    fn reject_oov_and_bad_records() {
        assert!(table().tokenize("missing").is_err());
        assert!(Lexicon::parse(vec![1, 2, 3], "").is_err());
        let mut lex = table();
        lex.bytes.pop();
        assert!(lex.lookup("一次").is_err());
    }
}
