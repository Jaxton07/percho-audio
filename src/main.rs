//! Local, offline speech worker.
mod asr;
mod clarity;
mod lexicon;
#[cfg(target_os = "macos")]
mod linxi_buffers;
mod mili;
mod normalizer;
mod pronunciation;
use lexicon::Lexicon;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use sherpa_onnx::{GenerationConfig, OfflineTts, OfflineTtsConfig};
use std::{
    env, fs,
    io::{self, BufRead},
    path::Path,
    time::Instant,
};

use percho_audio::{Result, frames};
const AM: &str = "model-steps-3.onnx";
const VOC: &str = "vocos-16khz-univ.onnx";
const EXTERNAL: [&str; 2] = ["model-steps-3.data", "vocos-16khz-univ.data"];
const RULES: [&str; 3] = ["date-zh.fst", "phone-zh.fst", "number-zh.fst"];

fn pack_files(dir: &Path) -> Result<Vec<&'static str>> {
    let mut names = vec![AM, VOC, "tokens.txt"];
    if EXTERNAL.iter().any(|file| dir.join(file).exists()) {
        names.extend(EXTERNAL);
    }
    match (
        dir.join("lexicon.bin").is_file(),
        dir.join("lexicon.txt").is_file(),
    ) {
        (true, false) => names.push("lexicon.bin"),
        (false, true) => {
            names.push("lexicon.txt");
            names.extend(RULES)
        }
        _ => return Err("expected one pronunciation dictionary".into()),
    }
    for name in &names {
        let meta = dir.join(name).symlink_metadata()?;
        if !meta.is_file() || meta.len() == 0 {
            return Err(format!("bad asset {name}").into());
        }
    }
    Ok(names)
}

fn manifest(dir: &Path) -> Result<Value> {
    let mut files = vec![];
    let linxi = mili::is_pack(dir);
    let names = if linxi {
        mili::FILES.to_vec()
    } else {
        pack_files(dir)?
    };
    for name in names {
        let mut file = fs::File::open(dir.join(name))?;
        let mut digest = Sha256::new();
        let bytes = io::copy(&mut file, &mut digest)?;
        files.push(json!({"path":name,"bytes":bytes,"sha256":format!("{:x}",digest.finalize())}));
    }
    if linxi {
        return Ok(
            json!({"schema":1,"engine":"mili-tts","runtime":"0.3.1","kind":"mili-linxi",
            "sampleRate":mili::RATE,"languages":["zh","en"],"frontend":"mili-yomi-zh","files":files}),
        );
    }
    Ok(
        json!({"schema":1,"engine":"sherpa-onnx","runtime":"2.0.4","kind":"matcha","sampleRate":16000,
        "languages":["zh","en"],"frontend":if dir.join("lexicon.bin").is_file(){"indexed-v1"}else{"native"},
        "files":files}),
    )
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn peak_bytes() -> Option<u64> {
    let mut stats = std::mem::MaybeUninit::<libc::rusage>::uninit();
    // SAFETY: getrusage initializes the entire value on success.
    if unsafe { libc::getrusage(libc::RUSAGE_SELF, stats.as_mut_ptr()) } != 0 {
        return None;
    }
    let peak = unsafe { stats.assume_init() }.ru_maxrss as u64;
    Some(if cfg!(target_os = "macos") {
        peak
    } else {
        peak * 1024
    })
}
#[cfg(not(any(target_os = "macos", target_os = "linux")))]
fn peak_bytes() -> Option<u64> {
    None
}

fn load(dir: &Path, native: bool) -> Result<OfflineTts> {
    let path = |name: &str| dir.join(name).to_string_lossy().into_owned();
    let mut cfg = OfflineTtsConfig {
        max_num_sentences: 1,
        silence_scale: 0.2,
        ..Default::default()
    };
    cfg.model.provider = Some("cpu".into());
    cfg.model.num_threads = 2;
    let m = &mut cfg.model.matcha;
    m.acoustic_model = Some(path(AM));
    m.vocoder = Some(path(VOC));
    m.tokens = Some(path("tokens.txt"));
    // Match the Node addon. Rust's binding defaults to a different noise scale.
    m.noise_scale = 0.667;
    if native {
        if dir.to_string_lossy().contains(',') {
            return Err("native FST paths cannot contain commas".into());
        }
        m.lexicon = Some(path("lexicon.txt"));
        cfg.rule_fsts = Some(RULES.map(path).join(","));
    }
    let tts = OfflineTts::create(&cfg).ok_or("could not load Matcha")?;

    if tts.sample_rate() != 16000 {
        return Err("unexpected sample rate".into());
    }
    Ok(tts)
}

fn requests(mut generate: impl FnMut(&Value, &str, f32) -> Result<Vec<u8>>) -> Result<()> {
    frames(|input| {
        let req: Value = serde_json::from_slice(input)?;
        let text = req["text"].as_str().ok_or("missing text")?;
        let speed = req["speed"].as_f64().ok_or("missing speed")? as f32;
        if text.trim().is_empty()
            || text.contains('\0')
            || text.chars().count() > 120
            || !(0.8..=1.2).contains(&speed)
        {
            return Err("invalid segment".into());
        }
        generate(&req, text, speed)
    })
}

fn speak(dir: &Path) -> Result<()> {
    if mili::is_pack(dir) {
        let voice = mili::Linxi::load(dir)?;
        return requests(|req, text, speed| {
            let rate = mili::requested_rate(req)?;
            let mut samples = voice.synthesize(text, speed)?;
            if rate == 16_000 {
                samples = mili::legacy_pcm(&samples);
            }
            Ok(samples.into_iter().flat_map(f32::to_le_bytes).collect())
        });
    }
    if !pack_files(dir)?.contains(&"lexicon.txt") {
        return Err("serve requires native dictionary".into());
    }
    let mut words = pronunciation::Words::load(dir)?;
    let mut tts = None;
    let mut native = false;
    requests(|req, text, speed| {
        let en = req["lang"] == "en";
        let tokens = words.tokens(text, en)?;
        // Unrecognized input can still use the original frontend. Drop the
        // compact instance first, then reuse the native engine for both paths.
        if tokens.is_none() && !native {
            tts = None;
            native = true;
        }
        if tts.is_none() {
            tts = Some(load(dir, native)?);
        }
        let input = if tokens.is_some() {
            String::new()
        } else {
            words.expand(text, en, false)?
        };
        let opts = GenerationConfig {
            sid: 0,
            speed,
            silence_scale: 0.45,
            extra: tokens.as_ref().map(|phones| {
                // The token path counts phonemes, including punctuation. Keep
                // short English clauses together as the word-based frontend did.
                let minimum = if en
                    && text.split_whitespace().count() < 10
                    && phones.iter().filter(|p| *p == " ").nth(9).is_none()
                {
                    phones.len() + 1
                } else if en {
                    5
                } else {
                    6
                };
                std::collections::HashMap::from([("min_words_in_sentence".into(), json!(minimum))])
            }),
            tokens: tokens.map(|t| vec![t]),
            ..Default::default()
        };
        let audio = tts
            .as_ref()
            .unwrap()
            .generate_with_config(&input, &opts, None::<fn(&[f32], f32) -> bool>)
            .ok_or("synthesis failed")?;
        let samples = audio.samples();
        if samples.is_empty()
            || samples.len() > 16000 * 180
            || !samples.iter().all(|x| x.is_finite())
        {
            return Err("invalid audio".into());
        }
        if req["clarity"].as_bool().unwrap_or(!en) {
            let mut pcm = samples.to_vec();
            drop(audio);
            clarity::enhance(&mut pcm);
            return Ok(pcm
                .into_iter()
                .map(f32::to_le_bytes)
                .collect::<Vec<_>>()
                .into_flattened());
        }
        Ok(samples.iter().flat_map(|x| x.to_le_bytes()).collect())
    })
}

fn render(dir: &Path, out: &Path) -> Result<()> {
    let start = Instant::now();
    if mili::is_pack(dir) {
        let voice = mili::Linxi::load(dir)?;
        return render_lines(start, out, mili::RATE, |text| voice.synthesize(text, 1.0));
    }
    let files = pack_files(dir)?;
    let lex = files
        .contains(&"lexicon.bin")
        .then(|| Lexicon::open(dir))
        .transpose()?;
    let tts = load(dir, lex.is_none())?;
    render_lines(start, out, 16_000, |text| {
        let tokens = lex
            .as_ref()
            .map(|l| l.tokenize(text).map(|phones| vec![phones]))
            .transpose()?;
        let opts = GenerationConfig {
            sid: 0,
            speed: 0.95,
            silence_scale: 0.45,
            tokens,
            ..Default::default()
        };
        let audio = tts
            .generate_with_config(text, &opts, None::<fn(&[f32], f32) -> bool>)
            .ok_or("failed synthesis")?;
        Ok(audio.samples().to_vec())
    })
}

fn render_lines(
    start: Instant,
    out: &Path,
    rate: usize,
    mut synthesize: impl FnMut(&str) -> Result<Vec<f32>>,
) -> Result<()> {
    let load = start.elapsed().as_secs_f64() * 1000.0;
    fs::create_dir(out)?;
    let mut elapsed = Vec::new();
    let mut samples = 0u64;
    for line in io::stdin().lock().lines() {
        let text = line?;
        if text.trim().is_empty() || text.contains('\0') || text.chars().count() > 1000 {
            return Err("provide one nonempty short sentence per line".into());
        }
        let t = Instant::now();
        let audio = synthesize(&text)?;
        let ms = t.elapsed().as_secs_f64() * 1000.0;
        if audio.is_empty() || !audio.iter().all(|x| x.is_finite()) {
            return Err("invalid audio".into());
        }
        samples += audio.len() as u64;
        let file = out.join(format!("{}.wav", elapsed.len()));
        if !sherpa_onnx::write(
            file.to_str().ok_or("invalid output path")?,
            &audio,
            rate as i32,
        ) {
            return Err("failed WAV write".into());
        }
        elapsed.push(ms);
    }
    let first = elapsed.first().ok_or("stdin was empty")? + load;
    println!(
        "{}",
        json!({"count":elapsed.len(),"load":load,"first":first,
        "total":elapsed.iter().sum::<f64>(),"seconds":samples as f64/rate as f64,"sampleRate":rate,
        "peak":peak_bytes().map(|n|n as f64/1048576.)})
    );
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    match args.as_slice(){
        [cmd,dir] if cmd=="tts"=>speak(Path::new(dir))?,
        [cmd,dir] if cmd=="asr"=>asr::serve(Path::new(dir))?,
        [cmd] if cmd=="version"=>println!("percho-audio {} protocol 1",env!("CARGO_PKG_VERSION")),
        [cmd,dir] if cmd=="manifest"=>println!("{}",serde_json::to_string_pretty(&manifest(Path::new(dir))?)?),
        [cmd,dir,expected] if cmd=="verify"=>{
            let descriptor:Value=serde_json::from_slice(&fs::read(expected)?)?;
            if manifest(Path::new(dir))?!=descriptor{return Err("manifest mismatch".into())}
            println!("OK");
        },
        [cmd,dir,out] if cmd=="render"=>render(Path::new(dir),Path::new(out))?,
        _=>return Err("usage: percho-audio tts PACK | asr PACK | manifest PACK | verify PACK MANIFEST | render PACK NEW_DIR < lines.txt".into()),
    }
    Ok(())
}
