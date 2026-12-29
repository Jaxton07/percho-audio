//! Streaming recognition. Keep at most three quiet input blocks before speech.
use crate::Result;
use sherpa_onnx::{OnlineRecognizer, OnlineRecognizerConfig, OnlineStream};
use std::{collections::VecDeque, path::Path};

fn clean(input: &str) -> String {
    let mut out = String::new();
    let mut space = false;
    let mut last = ' ';
    let han = |c| ('\u{3400}'..='\u{9fff}').contains(&c);
    for c in input.trim().chars() {
        if c.is_whitespace() {
            space = true;
            continue;
        }
        let between_han = han(c) && han(last);
        if space
            && !"，。、？！：；,.!?;:".contains(c)
            && !"，。、？！：；".contains(last)
            && !between_han
        {
            out.push(' ');
        }
        out.push(c);
        last = c;
        space = false;
    }
    out
}

#[derive(Default)]
struct Session {
    stream: Option<OnlineStream>,
    pre: VecDeque<Vec<f32>>,
    active: bool,
    quiet: usize,
    committed: String,
    partial: String,
}

impl Session {
    fn decode(&mut self, rec: &OnlineRecognizer, samples: Option<Vec<f32>>) -> String {
        let silent = samples
            .as_ref()
            .is_some_and(|s| s.iter().map(|x| x * x).sum::<f32>() < s.len() as f32 * 1e-6);
        if !self.active {
            if samples.is_none() {
                return self.committed.clone();
            }
            if silent {
                if self.pre.len() == 3 {
                    self.pre.pop_front();
                }
                self.pre.push_back(samples.unwrap());
                return self.committed.clone();
            }
            self.active = true;
        }
        let stream = self.stream.get_or_insert_with(|| rec.create_stream());
        for block in self.pre.drain(..) {
            stream.accept_waveform(16000, &block);
        }
        if let Some(data) = &samples {
            self.quiet = if silent { self.quiet + data.len() } else { 0 };
            stream.accept_waveform(16000, data);
        } else {
            stream.accept_waveform(16000, &[0.; 15360]);
            stream.input_finished();
        }
        if rec.is_ready(stream) {
            while rec.is_ready(stream) {
                rec.decode(stream);
            }
            if let Some(result) = rec.get_result(stream) {
                self.partial = clean(&result.text);
            }
        }
        let text = format!("{} {}", self.committed, self.partial)
            .trim()
            .to_string();
        if samples.is_none() || self.quiet >= 20480 {
            if samples.is_some() {
                rec.reset(stream);
            }
            self.committed.clone_from(&text);
            self.partial.clear();
            self.active = false;
            self.quiet = 0;
        }
        text
    }
}

pub fn serve(dir: &Path) -> Result<()> {
    let path = |file: &str| Some(dir.join(file).to_string_lossy().into_owned());
    let mut cfg = OnlineRecognizerConfig {
        decoding_method: Some("greedy_search".into()),
        ..Default::default()
    };
    cfg.model_config.tokens = path("tokens.txt");
    let m = &mut cfg.model_config.transducer;
    m.encoder = path("encoder.int8.onnx");
    m.decoder = path("decoder.onnx");
    m.joiner = path("joiner.int8.onnx");
    let rec = OnlineRecognizer::create(&cfg).ok_or("could not load X-ASR")?;
    let mut session = None;
    crate::frames(|input| {
        let text = match input {
            b"start" if session.is_none() => {
                session = Some(Session::default());
                String::new()
            }
            b"finish" => session.take().ok_or("no active stream")?.decode(&rec, None),
            data if data.len().is_multiple_of(4) => {
                let samples: Vec<_> = data
                    .chunks_exact(4)
                    .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
                    .collect();
                if !samples.iter().all(|x| x.is_finite()) {
                    return Err("invalid PCM".into());
                }
                session
                    .as_mut()
                    .ok_or("no active stream")?
                    .decode(&rec, Some(samples))
            }
            _ => return Err("invalid ASR frame".into()),
        };
        Ok(text.into_bytes())
    })
}

#[test]
fn punctuation() {
    assert_eq!(clean(" 请 测 试   new code ! "), "请测试 new code!");
}
