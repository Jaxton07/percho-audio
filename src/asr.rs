//! Streaming recognition. Keep at most three quiet input blocks before speech.
use crate::Result;
use percho_audio::xasr_stream;
use sherpa_onnx::{OnlineRecognizer, OnlineRecognizerConfig, OnlineStream};
use std::path::Path;

struct Sherpa<'a> {
    rec: &'a OnlineRecognizer,
    stream: OnlineStream,
}

impl xasr_stream::Stream for Sherpa<'_> {
    fn accept(&mut self, samples: &[f32], end: bool) {
        self.stream.accept_waveform(16000, samples);
        if end {
            self.stream.input_finished();
        }
    }
    fn decode(&mut self) -> Option<String> {
        if !self.rec.is_ready(&self.stream) {
            return None;
        }
        while self.rec.is_ready(&self.stream) {
            self.rec.decode(&self.stream);
        }
        self.rec.get_result(&self.stream).map(|r| r.text)
    }
    fn reset(&mut self) {
        self.rec.reset(&self.stream);
    }
}

pub fn serve(dir: &Path) -> Result<()> {
    if dir.join("xasr.pxa").exists() {
        return percho_audio::xasr::serve(dir);
    }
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
    xasr_stream::serve(|| Sherpa {
        rec: &rec,
        stream: rec.create_stream(),
    })
}
