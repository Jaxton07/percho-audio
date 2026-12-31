//! Standalone offline X-ASR worker. No sherpa-onnx or ONNX Runtime.
use crate::{Result, xasr_stream};
use sha2::{Digest, Sha256};
use std::{env, fs::File, io::Seek, path::Path};
use tinyasr::{Xasr, XasrStream};

struct Native<'a> {
    stream: XasrStream<'a>,
    previous_len: usize,
}

impl xasr_stream::Stream for Native<'_> {
    fn accept(&mut self, samples: &[f32], end: bool) {
        self.stream.feed(samples, end);
    }
    fn decode(&mut self) -> Option<String> {
        // Streaming output only appends. Avoid rebuilding unchanged previews.
        let text = self.stream.text();
        if self.previous_len == text.len() {
            return None;
        }
        self.previous_len = text.len();
        Some(text.to_owned())
    }
    fn reset(&mut self) {
        self.previous_len = 0;
        self.stream.reset();
    }
}

pub fn serve(dir: &Path) -> Result<()> {
    let mut file = File::open(dir.join("xasr.pxa"))?;
    let mut hash = Sha256::new();
    std::io::copy(&mut file, &mut hash)?;
    let mixed = match format!("{:x}", hash.finalize()).as_str() {
        "bcf5d06cce84f267963536e084a2f63ffcfbb41251e91e1f6f4b4ccd25599e85" => false,
        "9dd435899b4b9b5a03a05db359ca0afcf7851d2ba62d33b1fe24c57eee431a85" => true,
        _ => return Err("expected a complete X-ASR 480 ms INT8 or mixed Rust pack".into()),
    };
    let search = match env::var("PERCHO_XASR_SEARCH").as_deref() {
        Ok("0") => false,
        Ok("1") => true,
        Err(env::VarError::NotPresent) => mixed,
        _ => return Err("PERCHO_XASR_SEARCH must be 0 or 1".into()),
    };
    file.rewind()?;
    let model = Xasr::from_file(file)?;
    xasr_stream::serve(|| Native {
        stream: model.stream().with_search(search),
        previous_len: 0,
    })
}
