//! Mili v0.3.1 bilingual Linxi pack. No Matcha-specific post-processing.
use mili_web::Mili;
use percho_audio::Result;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{fs, path::Path, sync::LazyLock};

pub const RATE: usize = 24_000;
const TRUNK: &str = "mili-tts-zh-en-v0.3.0-trunk-pn1p0-q8_0.gguf";
const VOICE: &str = "mili-tts-zh-en-v0.3.0-linxi-pn1p0-q8_0.film.gguf";
const YOMI: &str = "mili-yomi-zh-q4_1.gguf";
pub const FILES: [&str; 3] = [TRUNK, VOICE, YOMI];

pub fn is_pack(dir: &Path) -> bool {
    FILES.iter().any(|name| dir.join(name).exists())
}

pub struct Linxi {
    engine: Mili,
    adapter: usize,
}

impl Linxi {
    pub fn load(dir: &Path) -> Result<Self> {
        #[cfg(target_os = "macos")]
        crate::linxi_buffers::enable();
        let hashes: Value = serde_json::from_str(include_str!("../models/mili-linxi.json"))?;
        let read = |name: &str| -> Result<Vec<u8>> {
            let path = dir.join(name);
            let meta = path.symlink_metadata()?;
            if !meta.is_file() || meta.len() > 8_000_000 {
                return Err(format!("invalid Mili file {name}").into());
            }
            let bytes = fs::read(path)?;
            if hashes[name] != format!("{:x}", Sha256::digest(&bytes)) {
                return Err(format!("Mili checksum mismatch for {name}").into());
            }
            Ok(bytes)
        };
        let mut engine = Mili::new();
        engine.load_yomi_bytes(&read(YOMI)?)?;
        // The native API borrows static weights. A worker loads one immutable
        // pack at startup, never per request. It exits on model changes.
        engine.load_trunk_static(read(TRUNK)?.leak())?;
        let adapter = engine.load_adapter_static(read(VOICE)?.leak())?;
        if engine.sample_rate() as usize != RATE {
            return Err("unexpected Mili sample rate".into());
        }
        Ok(Self { engine, adapter })
    }

    pub fn synthesize(&self, text: &str, speed: f32) -> Result<Vec<f32>> {
        let mut pcm = Vec::new();
        for (i, part) in self.engine.read_bilingual(text).into_iter().enumerate() {
            if i > 0 {
                pcm.resize(pcm.len() + RATE / 5, 0.0);
            }
            let speech = self.engine.synthesize_with_adapter(
                &part.symbols,
                &part.tones,
                self.adapter,
                part.default_speed * speed,
                0.0,
                1337 + i as u32,
            )?;
            pcm.extend(speech.audio());
            if pcm.len() > RATE * 180 {
                return Err("speech exceeds 180 seconds".into());
            }
        }
        if pcm.is_empty() || !pcm.iter().all(|x| x.is_finite()) {
            return Err("invalid Mili audio".into());
        }
        Ok(pcm)
    }
}

pub fn requested_rate(request: &Value) -> Result<usize> {
    match request.get("sampleRate") {
        None => Ok(16_000), // Protocol 1 workers send raw PCM without a header.
        Some(rate) if rate == 16_000 => Ok(16_000),
        Some(rate) if rate == RATE => Ok(RATE),
        _ => Err("unsupported speech sample rate".into()),
    }
}

// 24 -> 16 kHz for legacy clients. Output sample positions alternate between
// integer and half-integer input indices. Centre both FIR phases on those
// positions to avoid a time offset. Low-pass before decimation to avoid aliasing.
const RADIUS: isize = 48;
static PHASES: LazyLock<[Vec<f32>; 2]> = LazyLock::new(|| {
    use std::f64::consts::PI;
    let cutoff = 7600.0 / RATE as f64;
    [0.0, 0.5].map(|phase| {
        let mut taps: Vec<f32> = (-RADIUS..=RADIUS)
            .map(|i| {
                let x = i as f64 - phase;
                if x.abs() >= RADIUS as f64 {
                    return 0.0;
                }
                if x == 0.0 {
                    return (2.0 * cutoff) as f32;
                }
                let a = PI * x / RADIUS as f64;
                let window = 0.42 + 0.5 * a.cos() + 0.08 * (2.0 * a).cos();
                (window * (2.0 * PI * cutoff * x).sin() / (PI * x)) as f32
            })
            .collect();
        let sum: f32 = taps.iter().sum();
        taps.iter_mut().for_each(|t| *t /= sum);
        taps
    })
});

pub fn legacy_pcm(pcm: &[f32]) -> Vec<f32> {
    (0..(pcm.len() * 2 + 1) / 3)
        .map(|i| {
            let start = (3 * i / 2) as isize - RADIUS;
            let mut sample = 0.0;
            for (k, &tap) in PHASES[i % 2].iter().enumerate() {
                if let Some(x) = pcm.get((start + k as isize) as usize) {
                    sample += x * tap;
                }
            }
            sample.clamp(-1.0, 1.0)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn rate_is_opt_in() {
        assert_eq!(requested_rate(&json!({})).unwrap(), 16_000);
        assert_eq!(
            requested_rate(&json!({"sampleRate":16000})).unwrap(),
            16_000
        );
        assert_eq!(requested_rate(&json!({"sampleRate":24000})).unwrap(), RATE);
        for rate in [json!(null), json!(44100), json!("24000")] {
            assert!(requested_rate(&json!({"sampleRate":rate})).is_err());
        }
    }

    #[test]
    fn legacy_rate_preserves_duration_pitch_and_rejects_aliasing() {
        use std::f32::consts::TAU;
        for hz in [1000.0, 6000.0, 9600.0] {
            let tone = |i: usize, rate: usize| 0.5 * (TAU * hz * i as f32 / rate as f32).sin();
            let x: Vec<_> = (0..RATE / 10).map(|i| tone(i, RATE)).collect();
            let y = legacy_pcm(&x);
            assert_eq!(y.len(), 1600);
            for i in 40..y.len() - 40 {
                let expected = if hz < 8000.0 { tone(i, 16_000) } else { 0.0 };
                assert!((y[i] - expected).abs() < 0.002);
            }
        }
    }
}
