//! Protocol v1 shared by the full and standalone ASR workers.
#[cfg(feature = "xasr")]
pub mod xasr;
pub mod xasr_stream;
use std::io::{self, BufRead, Read, Write};

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

pub fn frames(mut process: impl FnMut(&[u8]) -> Result<Vec<u8>>) -> Result<()> {
    let mut stdin = io::stdin().lock();
    let mut stdout = io::stdout().lock();
    while !stdin.fill_buf()?.is_empty() {
        let mut header = [0; 4];
        stdin.read_exact(&mut header)?;
        let len = u32::from_le_bytes(header) as usize;
        if !(1..=16384).contains(&len) {
            return Err("invalid frame size".into());
        }
        let mut input = vec![0; len];
        stdin.read_exact(&mut input)?;
        let data = process(&input)?;
        stdout.write_all(&u32::try_from(data.len())?.to_le_bytes())?;
        stdout.write_all(&data)?;
        stdout.flush()?;
    }
    Ok(())
}
