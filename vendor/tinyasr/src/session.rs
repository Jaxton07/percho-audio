//! Live recognition: the logic of the web demo's worker (asr/tinyzipf/web/demo_template.html).
//!
//! One streaming pass (320 ms chunks) over all the audio gives the live text; the "open" region (after the last
//! frozen sentence) is re-decoded with full context at every short pause and every 0.32 s of new audio (less often on a
//! slow device), with left context before it. Speech / silence: Silero VAD. A sentence ends when the model's
//! end-of-turn head says the speaker has finished (read at 0.24 s of silence, from a second pass over the turn; a "no"
//! again at 0.48 s), after 3 s of silence anyway, or when the re-decode writes . ? ! and the next sentence has already
//! started; `finish` freezes everything (the last sentence's end: see `close_last`). The language is fixed for the
//! session: to change it, start another one.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::model::Token;

#[cfg(not(feature = "std"))]
use crate::compat::F64Ext;
use crate::text::{W, balance_quotes, cap, end_mark, is_end, norm, show_quotes, spans, trim_trail, units, words};
use crate::vad::{CHUNK, VadState};
use crate::{Event, Models, Options, Word};

pub(crate) const SR: i64 = 16000;
/// 40 ms frames: the unit of all cuts and of the VAD flags.
pub(crate) const FR: i64 = 640;
/// Left context of every re-decode.
const CTX: i64 = 4 * SR;
/// Frames of quiet that count as a pause (0.32 s).
const PAUSE: i64 = 8;
/// Silence the end-of-turn head is asked after (0.24 s).
pub(crate) const PAD: i64 = 6;
/// Re-decode at least this often (0.32 s) while there is new audio: the stream's words are often corrected by the
/// re-decode, so this is how soon the right word shows. A slow device re-decodes less often: the gap after each one is
/// twice its time (at most ~1/3 of real time).
const REFRESH: i64 = 5120;
/// Frames of speech (0.2 s) a re-decode waits for when a sound begins.
const ONSET: usize = 5;
/// Frames of speech (0.4 s) behind words that stay when the next re-decode writes nothing.
const HEARD: usize = 10;
/// Audio a re-decode must have heard after a sentence end it writes before that sentence is frozen (s).
const SURE: f64 = 1.5;
/// Re-decoded length that forces a cut at the longest pause.
pub(crate) const CAP: i64 = 20 * SR;
/// Silence after the audio of a full pass (the model writes the last word only once it has heard some).
pub(crate) const TAIL: usize = 12800;

pub struct Session<'m> {
    m: &'m Models,
    opt: Options,
    // Percho extension. Only the final, compressed copy may be transformed.
    duration_review: bool,
    recover_gaps: bool,
    final_transform: Option<fn(&mut Vec<f32>, &mut Vec<i64>)>,
    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    t_start: std::time::Instant,
    lang: usize, // its place among the model's languages
    stream: crate::model::Stream<'m>,
    stoks: Vec<Token>,
    pending: Vec<f32>, // input not making a whole frame yet
    aud: Vec<f32>,     // kept audio, whole frames
    vf: Vec<bool>,     // their voiced flags
    last_end: f64,     // end of the last committed word (s)
    aud0: i64,         // sample of aud[0]
    pos: i64,          // samples received (whole frames)
    open0: i64,
    open: Vec<W>,
    sure: Vec<W>, // the words of `open` that the re-decode before it wrote too
    heard: usize, // frames of speech the last re-decode that wrote words had
    full_at: i64,
    full_dirty: bool,
    quiet: i64,
    vbuf: Vec<f32>,
    vst: VadState,
    v_on: bool,
    spoke: bool,
    eou: bool,
    turn0: i64,
    gap: f64,
    ctx_len: i64,
    ended: bool,
    ntok: usize,
    dec_len: i64,
    last_shown: String,
    finished: bool,
    ev: Vec<Event>,
    unfinished: bool, // in a pause the end-of-turn head says the speaker goes on after
    skip_stream: bool, // second-pass only (enabled dynamically when falling behind)
    stream_secs: f64,  // cumulative wall time spent in stream.accept()
    stream_aud: i64,   // cumulative samples passed to stream.accept()
    open_ends: Vec<(f64, String)>, // sentence ends the last re-decode wrote (end s, word)
    prev_ends: Vec<(f64, String)>, // and the one before it
    last_frozen: Vec<(f64, String)>, // last few frozen words (end s, norm) to dedup late stream tail after freeze
    committed: Vec<Vec<Word>>, // kept only when tinypar is set, to format with full context at finish()
    ctx_graph: Option<crate::context::ContextGraph>, // context biasing for full-context re-decodes
}

impl<'m> Session<'m> {
    /// `lang`: the one language to recognize in: a code of [`Models::langs`], or a plain language the model has variants
    /// of ("uz": its first, "uz-Latn"). No language (""), a list, or a language the model does not have is an
    /// error: to choose among several, run [`crate::lid::Model::detect`] first and pass its answer.
    pub fn new(m: &'m Models, lang: &str, opt: Options) -> Result<Session<'m>, String> {
        let lang = m.one_lang(lang)?;
        Ok(Session {
            m,
            #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
            t_start: std::time::Instant::now(),
            opt,
            final_transform: None,
            duration_review: false,
            recover_gaps: false,
            lang,
            stream: m.asr.stream(lang),
            stoks: Vec::new(),
            pending: Vec::new(),
            aud: Vec::new(),
            vf: Vec::new(),
            last_end: 0.0,
            aud0: 0,
            pos: 0,
            open0: 0,
            open: Vec::new(),
            sure: Vec::new(),
            heard: 0,
            full_at: 0,
            full_dirty: false,
            quiet: 0,
            vbuf: Vec::new(),
            vst: VadState::new(),
            v_on: false,
            spoke: false,
            eou: false,
            turn0: 0,
            gap: 0.0,
            ctx_len: 0,
            ended: true,
            ntok: 0,
            dec_len: 0,
            last_shown: String::new(),
            finished: false,
            ev: Vec::new(),
            unfinished: false,
            skip_stream: false,
            stream_secs: 0.0,
            stream_aud: 0,
            open_ends: Vec::new(),
            prev_ends: Vec::new(),
            last_frozen: Vec::new(),
            committed: Vec::new(),
            ctx_graph: None,
        })
    }

    /// Percho: allow an alternate duration distribution at finish only.
    pub fn set_duration_review(&mut self, enabled: bool) {
        self.duration_review = enabled;
    }

    /// Percho: check for untranscribed speech during final passes only.
    pub fn set_gap_recovery(&mut self, enabled: bool) {
        self.recover_gaps = enabled;
    }

    /// Bias full-context re-decodes toward rare / OOV words automatically extracted from prioritized raw text sources
    /// `(text, weight)`. Pass `score <= 0.0` for [`crate::DEFAULT_CONTEXT_SCORE`], or empty `sources` to clear.
    pub fn set_context(&mut self, sources: &[(&str, f32)], score: f32) {
        if sources.is_empty() || sources.iter().all(|(s, w)| s.trim().is_empty() || *w <= 0.0) {
            self.ctx_graph = None;
            return;
        }
        self.ctx_graph = self.m.asr.build_context(self.lang, sources, score);
    }

    /// Bias full-context re-decodes toward explicit hotword phrases. Pass empty `phrases` to clear.
    pub fn set_context_phrases(&mut self, phrases: &[&str], score: f32) {
        if phrases.is_empty() {
            self.ctx_graph = None;
            return;
        }
        self.ctx_graph = self.m.asr.build_context_phrases(self.lang, phrases, score);
    }

    /// The session's language: the model's own code for the one given.
    pub fn lang(&self) -> &str {
        self.m.code(self.lang)
    }

    /// Adjust only the final pass input, updating its map from 40 ms decoder
    /// frames to the original recording. The audio includes trailing silence.
    pub fn set_final_transform(&mut self, f: fn(&mut Vec<f32>, &mut Vec<i64>)) {
        self.final_transform = Some(f);
    }

    /// Feed 16 kHz audio (any length); returns what changed.
    pub fn push(&mut self, x: &[f32]) -> Vec<Event> {
        let m = self.m;
        m.with_threads(|| self.push_here(x))
    }

    fn push_here(&mut self, x: &[f32]) -> Vec<Event> {
        if self.finished {
            return Vec::new();
        }
        self.pending.extend_from_slice(x);
        let n = self.pending.len() / FR as usize * FR as usize;
        let frames: Vec<f32> = self.pending.drain(..n).collect();
        for f in frames.chunks_exact(FR as usize) {
            self.frame(f);
        }
        core::mem::take(&mut self.ev)
    }

    /// End of audio: everything is frozen (the last `Commit`), then nothing more happens.
    #[cold]
    pub fn finish(&mut self) -> Vec<Event> {
        self.finish_with_words(None, &[])
    }

    /// Percho: retain boundary means and any requested window means.
    /// Leave them empty for already committed speech.
    pub fn finish_with_edges(&mut self, edges: &mut crate::EncoderEdges) -> Vec<Event> {
        self.finish_with_words(Some(edges), &[])
    }

    /// Percho: optional English terms from previous final transcripts of this
    /// conversation. The session neither retains them nor uses them for previews.
    pub fn finish_with_words(&mut self, mut edges: Option<&mut crate::EncoderEdges>, words: &[&str]) -> Vec<Event> {
        if let Some(e) = edges.as_deref_mut() {
            *e = if e.windows.is_some() {
                crate::EncoderEdges::with_windows()
            } else {
                crate::EncoderEdges::default()
            };
        }
        let m = self.m;
        m.with_threads(|| self.finish_here(edges, words))
    }

    fn finish_here(&mut self, edges: Option<&mut crate::EncoderEdges>, recent: &[&str]) -> Vec<Event> {
        if self.finished {
            return Vec::new();
        }
        if !self.pending.is_empty() {
            let rest = core::mem::take(&mut self.pending);
            self.frame(&rest);
        }
        self.finished = true;
        if !self.skip_stream {
            self.stream.finish();
        }
        self.redecode(true, edges.filter(|_| self.open0 == 0), recent);
        self.close_last();
        self.commit(true);
        self.stoks.clear();
        self.display();
        if let Some(ref para) = self.m.para {
            let pieces = core::mem::take(&mut self.committed);
            let total_chars: usize = pieces.iter().map(|ws| crate::tinypar::ParaState::split_texts(ws).iter().map(|s| s.chars().count()).sum::<usize>()).sum();
            if pieces.len() >= 2 && total_chars >= crate::tinypar::MIN_PARA_CHARS {
                let formatted = para.format_all(pieces, self.m.code(self.lang));
                self.ev.push(Event::Replace(formatted));
            }
        }
        core::mem::take(&mut self.ev)
    }

    fn now(&self) -> Option<f64> {
        if let Some(c) = &self.opt.clock {
            return Some(c());
        }
        // std::time::Instant panics on wasm32-unknown-unknown: the browser passes its clock
        #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
        return Some(self.t_start.elapsed().as_secs_f64());
        #[cfg(not(all(feature = "std", not(target_arch = "wasm32"))))]
        None
    }

    /// Words out with the given texts, timed by [`spans`] from `from` (s).
    fn out(&self, ws: &[W], texts: impl Iterator<Item = String>, from: f64) -> Vec<Word> {
        let f0 = self.aud0 / FR;
        // the given texts (capitals) on the words; Khmer words cut into timed syllables, Chinese into characters
        let mut ws: Vec<W> = ws.iter().zip(texts).map(|(w, text)| W { w: text, ..w.clone() }).collect();
        ws = units(ws, self.m.asr.langs[self.lang].units);
        let sp = spans(&ws, from, |f| usize::try_from(f - f0).ok().and_then(|i| self.vf.get(i).copied()));
        ws.into_iter().zip(sp).map(|(w, (start, end))| Word { text: show_quotes(w.w, &self.m.asr.langs[self.lang]), start, end, join: w.join }).collect()
    }

    fn stream_words(&self) -> Vec<W> {
        words(&self.m.asr.pieces, &self.stoks, 0.0)
    }

    /// Frames [a, b) of the kept buffer, with their voiced flags. Clamped: at a sentence end the current frame's
    /// flag is not stored yet (it then counts as unvoiced).
    fn frames(&self, a: i64, b: i64) -> (&[f32], &[bool]) {
        let f0 = self.aud0 / FR;
        let (na, nv) = (self.aud.len() / FR as usize, self.vf.len());
        let (i, j) = ((a - f0) as usize, ((b - f0) as usize).min(na));
        (&self.aud[i * FR as usize..j * FR as usize], &self.vf[i.min(nv)..j.min(nv)])
    }

    /// Samples [a, b) from the kept buffer.
    fn audio(&self, a: i64, b: i64) -> &[f32] {
        let lo = (a - self.aud0).clamp(0, self.aud.len() as i64) as usize;
        let hi = (b - self.aud0).clamp(lo as i64, self.aud.len() as i64) as usize;
        &self.aud[lo..hi]
    }

    /// Keep only the audio a re-decode can still need (open region + left context).
    fn trim(&mut self) {
        let keep = (self.open0 - CTX).max(0);
        let k = ((keep - self.aud0) / FR).max(0) as usize;
        let k = k.min(self.aud.len() / FR as usize);
        self.aud.drain(..k * FR as usize);
        self.vf.drain(..k.min(self.vf.len()));
        self.aud0 += k as i64 * FR;
        // stream tokens before that too, up to a word start (the words after it come out the same)
        let first = |t: &Token| t.frame as i64 * FR >= keep;
        let word = |t: &Token| self.m.asr.pieces.get(t.id as usize).is_some_and(|p| p.starts_with('▁'));
        if let Some(j) = self.stoks.iter().position(first).and_then(|i| (1..=i).rev().find(|&j| word(&self.stoks[j]))) {
            self.stoks.drain(..j);
            self.ntok = self.ntok.saturating_sub(j);
        }
    }

    /// Capital after . ? ! (the re-decode sees the frozen sentence as left context and often continues it in
    /// lowercase).
    fn cap_first(&self, ws: &[W]) -> Vec<Word> {
        self.out(ws, ws.iter().enumerate().map(|(i, w)| if i == 0 && self.ended { cap(&w.w) } else { w.w.clone() }), self.last_end)
    }

    /// Frozen words go out once (commit); the open region and the live tail on every change.
    #[cold]
    fn display(&mut self) {
        // stream words after the last word the re-decode wrote (not after the audio it saw: if it wrote nothing for
        // the end, the stream's words stay)
        let o0 = self.open0 as f64 / SR as f64;
        let after = self.open.last().map_or(o0, |w| w.te + 0.04);
        let mut tw: Vec<W> = self.stream_words().into_iter().filter(|w| w.t >= after && w.t >= o0).collect();
        // the full pass times a word earlier than the stream: the stream's copy of the re-decode's last words (or
        // a partial word piece like "дума" after "думаешь?") can pass the time filter and show twice. Stream words
        // that repeat or prefix-match the last open (or just-frozen) words within 0.8 s go
        let (lw_te, last): (Option<f64>, Vec<String>) = if let Some(lw) = self.open.last() {
            (Some(lw.te), self.open[self.open.len().saturating_sub(3)..].iter().map(|w| norm(&w.w)).collect())
        } else if let Some((te, _)) = self.last_frozen.last() {
            (Some(*te), self.last_frozen.iter().map(|(_, w)| w.clone()).collect())
        } else {
            (None, Vec::new())
        };
        if let Some(lw_te) = lw_te {
            let (mut k, mut j) = (0, 0);
            while k < tw.len() && tw[k].t < lw_te + 0.8 {
                let nt = norm(&tw[k].w);
                let Some(i) = last[j.min(last.len())..].iter().position(|w| {
                    *w == nt || (!w.is_empty() && nt.chars().count() >= 2 && (w.starts_with(&nt) || nt.starts_with(w.as_str())))
                }) else {
                    break;
                };
                j += i + 1;
                k += 1;
            }
            tw.drain(..k);
        }
        // the tail's first letter is capitalized as one string (the first word with a letter)
        let mut open = self.cap_first(&self.open);
        let from = open.last().map_or(self.last_end, |w| w.end as f64); // the tail goes on after the open words
        let mut tail: Vec<Word> = self.out(&tw, tw.iter().map(|w| w.w.clone()), from);
        if self.open.is_empty() && self.ended {
            if let Some(w) = tail.iter_mut().find(|w| w.text.chars().any(|c| c.is_alphanumeric())) {
                w.text = cap(&w.text);
            }
        }
        // a pause the end-of-turn head says the speaker goes on after: "..." on the last word shown (no mark or a
        // plain full stop) until speech comes back; shown only, never committed
        let lang = &self.m.asr.langs[self.lang];
        if let Some(w) = if tail.is_empty() { open.last_mut() } else { tail.last_mut() }.filter(|w| self.unfinished && open_end(&w.text, lang)) {
            w.text = close(&w.text, false, lang);
        }
        let mut key = String::new();
        for w in open.iter().chain([Word { text: "\0".into(), start: 0.0, end: 0.0, join: false }].iter()).chain(&tail) {
            key.push_str(&w.text);
            key.push(' ');
        }
        if key != self.last_shown {
            self.last_shown = key;
            self.ev.push(Event::Partial { open, tail });
        }
    }

    fn redecode(&mut self, final_pass: bool, edges: Option<&mut crate::EncoderEdges>, recent: &[&str]) {
        // Left context: none after an end of utterance, 1 s after a dot,
        // 4 s after a forced cut or a Latin-to-Han sentence boundary.
        let a = self.aud0.max(self.open0 - self.ctx_len) / FR;
        let b = self.pos / FR; // frames (cuts and the buffer are frame aligned)
        if b * FR - self.open0 < SR / 5 {
            return;
        }
        let (mut x, mut map) = {
            let (fr, v) = self.frames(a, b);
            compress(fr, v, a)
        };
        self.dec_len = map.len() as i64 * FR;
        if map.is_empty() {
            return;
        }
        let t0 = self.now();
        if final_pass {
            if let Some(transform) = self.final_transform {
                transform(&mut x, &mut map);
                if map.is_empty() { return; }
            }
        }
        // the search on this thread: other threads sleep through its small steps (fewer cycles, a few ms later);
        // in low_cpu mode, mid-sentence live refreshes use greedy (beam 1), while sentence-end / finish use opt.beam
        let beam = if self.opt.low_cpu && !final_pass { 1 } else { self.opt.beam };
        // Modified by Percho Audio: reserve optional lexical revision for final passes.
        let tk = if final_pass {
            let window = self.recover_gaps.then(|| crate::recall::Window {
                start: map.partition_point(|&f| f * FR < self.open0),
                end: map.len(),
            });
            let mut edges = edges.filter(|_| map.first() == Some(&0));
            let tk = self.m.asr.refine(&x, self.lang, beam, self.ctx_graph.as_ref(), window, edges.as_deref_mut(), self.duration_review && self.finished, recent);
            if let Some(e) = edges {
                e.locate(&self.m.asr.pieces, &tk, map.len());
            }
            tk
        } else {
            self.m.asr.full(&x, self.lang, beam, true, self.ctx_graph.as_ref())
        };
        let secs = match (t0, self.now()) {
            (Some(a), Some(b)) => b - a,
            _ => x.len() as f64 / SR as f64 * self.opt.decode_rtf as f64,
        };
        if !self.skip_stream && x.len() >= SR as usize {
            let rtf = secs / (x.len() as f64 / SR as f64);
            if rtf > 0.45 {
                self.skip_stream = true;
                self.stoks.clear();
            }
        }
        let mult = if self.skip_stream { 1.5 } else if self.opt.low_cpu { 3.0 } else { 2.0 };
        self.gap = mult * secs * SR as f64;
        // output frames are 40 ms = one input frame: back to the original timeline
        let tk: Vec<Token> = tk.iter().map(|t| Token { frame: map[(t.frame as usize).min(map.len() - 1)] as u32, ..*t }).collect();
        let mut all = words(&self.m.asr.pieces, &tk, 0.0);
        let prev = core::mem::take(&mut self.open);
        // the left context's own words are dropped
        let o0 = self.open0 as f64 / SR as f64 - 0.02;
        let last = self.last_frozen.last().map(|(_, word)| word.as_str());
        // At finish, a single merged Han span can extend a confirmed draft
        // after an English sentence. Without a matching cut, after_context
        // would discard the entire span and only the short draft would survive.
        if self.finished && self.ended && self.heard >= HEARD
            && let ([word], [draft], Some(last)) = (all.as_mut_slice(), prev.as_slice(), last)
            && let Some(index) = extended_han_cut(word, o0, last, draft)
        {
            trim_context(word, index);
        }
        let mut open: Vec<W> = all.into_iter().filter_map(|w| after_context(w, o0, last, prev.first())).collect();
        // a re-decode never takes away words that two in a row wrote: if it wrote fewer words than the last one, those
        // before its first word stay. A word only one of them wrote goes: over the first moments of a sound the model
        // often guesses words nobody said, and the next re-decode, hearing more, writes others. One that writes nothing at
        // all says nothing about them (the model goes blank on some short sentences): they stay, if they came from
        // enough speech
        let wrote = !open.is_empty();
        let near = |w: &W, l: &[W]| l.iter().any(|o| (o.te - w.te).abs() < 0.5 && norm(&o.w) == norm(&w.w));
        if open.len() < prev.len() {
            let t1 = open.first().map_or(f64::INFINITY, |w| w.t - 0.1);
            let mut keep: Vec<W> = prev.iter().filter(|w| w.te < t1 && (near(w, &self.sure) || (open.is_empty() && self.heard >= HEARD))).cloned().collect();
            keep.extend(open);
            open = keep;
        }
        if wrote {
            self.heard = self.frames(a, b).1.iter().filter(|v| **v).count();
        }
        self.sure = open.iter().filter(|w| near(w, &prev)).cloned().collect();
        let ends = open.iter().filter(|w| is_end(&w.w, &self.m.asr.langs[self.lang])).map(|w| (w.te, norm(&w.w))).collect();
        self.prev_ends = core::mem::replace(&mut self.open_ends, ends);
        self.open = open;
        self.full_at = b * FR;
        self.full_dirty = false;
        self.ntok = self.stoks.len();
        self.commit(false);
    }

    /// The first n open words are final; the open region restarts at sample `cut`, with `ctx` samples of left context.
    fn freeze(&mut self, n: usize, cut: i64, ctx: i64) {
        if n == 0 {
            return;
        }
        let mut ws = self.open[..n].to_vec();
        if self.ended {
            ws[0].w = cap(&ws[0].w);
        }
        let ws = balance_quotes(ws);
        let words = self.out(&ws, ws.iter().map(|w| w.w.clone()), self.last_end);
        if let Some(w) = words.last() {
            self.last_end = w.end as f64;
        }
        if self.m.para.is_some() {
            self.committed.push(words.clone());
        }
        self.ev.push(Event::Commit(words));
        self.ended = is_end(&self.open[n - 1].w, &self.m.asr.langs[self.lang]);
        let start = n.saturating_sub(3);
        self.last_frozen = self.open[start..n].iter().map(|w| (w.te, norm(&w.w))).collect();
        let b = (cut as f64 / FR as f64).round() as i64 * FR;
        self.open.drain(..n);
        self.open0 = b;
        self.ctx_len = ctx;
        self.trim();
    }

    fn commit(&mut self, all: bool) {
        let ws = &self.open;
        if all {
            self.freeze(ws.len(), self.pos, 0);
            return;
        }
        let at = |j: usize| ((ws[j].te + ws[j + 1].t) / 2.0 * SR as f64).round() as i64;
        // a sentence end that the next sentence has already followed, once the re-decode heard SURE of audio after it
        // and the one before wrote it there too (one over a short stretch can end a sentence at a pause that more
        // audio shows to go on; the open text is on screen either way)
        if let Some(j) = (0..ws.len().saturating_sub(1)).rev().find(|&j| is_end(&ws[j].w, &self.m.asr.langs[self.lang])) {
            let heard = (self.full_at as f64 / SR as f64 - ws[j].te) >= SURE;
            if !heard || !self.prev_ends.iter().any(|(te, w)| (te - ws[j].te).abs() < 0.12 && *w == norm(&ws[j].w)) {
                return;
            }
            let cut = at(j);
            self.freeze(j + 1, cut, sentence_context(&ws[j].w, &ws[j + 1].w));
            return;
        }
        // no dot: when the re-decoded audio passes CAP, cut at the longest pause between words
        if self.dec_len > CAP && ws.len() > 1 {
            if let Some(j) = longest_pause(ws) {
                let cut = at(j);
                self.freeze(j + 1, cut, CTX);
            }
        }
    }

    /// The sentence is over (end of utterance): freeze the open text, words the re-decode did not give taken from the
    /// stream; a dot is added if the model wrote none.
    fn end_sentence(&mut self) {
        let p0 = self.pos - self.quiet * FR; // where the pause began
        if self.full_dirty || self.full_at < self.pos - FR {
            self.redecode(true, None, &[]);
        }
        let o0 = self.open0 as f64 / SR as f64;
        let after = self.open.last().map_or(o0, |w| w.te + 0.04);
        let lim = p0 as f64 / SR as f64 + 0.5;
        let extra: Vec<W> = self.stream_words().into_iter().filter(|w| w.t >= after && w.t >= o0 && w.t < lim).collect();
        self.open.extend(extra);
        self.spoke = false;
        self.unfinished = false;
        self.turn0 = self.pos;
        let Some(last) = self.open.last_mut() else {
            // nothing said (a noise the VAD took for speech): done with this audio, as in file mode; left in the open
            // region, it would be decoded again with the next sentence, and the model writes words on it
            self.open0 = self.pos - FR;
            self.ctx_len = 0;
            self.trim();
            return;
        };
        if !is_end(&last.w, &self.m.asr.langs[self.lang]) {
            last.w = crate::compat::cat_char(trim_trail(&last.w, &self.m.asr.langs[self.lang]), end_mark(&self.m.asr.langs[self.lang]));
        }
        self.freeze(self.open.len(), self.pos - FR, 0);
    }

    /// End of audio with the last sentence open: if it ends with no mark or a plain full stop, the end-of-turn head
    /// (on the turn with at least 0.24 s of silence after it, as it hears a pause) decides: the speaker had finished,
    /// a full stop (kept, or added); they were cut off mid-thought, "..." (the model writes a full stop on cut-off
    /// speech too: the audio it decodes ends in silence). ? ! and "..." stay. Without the head the text stays.
    fn close_last(&mut self) {
        let lang = &self.m.asr.langs[self.lang];
        if self.open.last().is_none_or(|w| !open_end(&w.w, lang)) {
            return;
        }
        let eou_win = if self.opt.low_cpu { 10 * SR } else { 30 * SR };
        let from = self.aud0.max(self.turn0).max(self.pos - eou_win);
        let mut turn = self.audio(from, self.pos).to_vec();
        turn.resize(turn.len() + (PAD - self.quiet.min(PAD)) as usize * FR as usize, 0.0);
        let Some(p) = self.m.eou(&turn, self.lang) else { return };
        self.ev.push(Event::Eou { at: self.pos as f32 / SR as f32, p });
        if let Some(last) = self.open.last_mut() {
            last.w = close(&last.w, p > 0.5, &self.m.asr.langs[self.lang]);
        }
    }

    /// One 40 ms frame (the last one of the audio may be shorter; it is zero padded).
    fn frame(&mut self, fr: &[f32]) {
        let mut f = vec![0.0; FR as usize];
        f[..fr.len()].copy_from_slice(fr);
        self.aud.extend_from_slice(&f);
        self.pos += FR;
        if !self.skip_stream {
            let t0 = self.now();
            let new = self.stream.accept(fr);
            self.stoks.extend(new);
            if let (Some(a), Some(b)) = (t0, self.now()) {
                self.stream_secs += b - a;
                self.stream_aud += FR;
                // if streaming alone takes >55% of real time over >= 1 s of audio, we can't keep up running both
                // passes: drop streaming and rely on the full-context second pass directly
                if self.stream_aud >= SR && self.stream_secs / (self.stream_aud as f64 / SR as f64) > 0.55 {
                    self.skip_stream = true;
                    self.stoks.clear();
                }
            }
        }
        // Silero, 32 ms chunks; speech from p > vad_on until p <= vad_off
        let (vad_on, vad_off) = (self.m.asr.vad_on, self.m.asr.vad_off);
        self.vbuf.extend_from_slice(&f);
        while self.vbuf.len() >= CHUNK {
            let p = self.m.vad.chunk(&mut self.vst, &self.vbuf[..CHUNK]);
            self.vbuf.drain(..CHUNK);
            self.v_on = p > vad_on || (self.v_on && p > vad_off);
        }
        let voiced = self.v_on;
        // end of utterance: the end-of-turn head at 0.24 s of silence (it was trained on 0-0.5 s of silence after the
        // speech), from a second pass over the turn so far (<= 30 s); ended at P > 0.5, frozen at 0.48 s of silence so
        // the re-decode hears the word's end (speech before that cancels it); a "no" is asked again at 0.48 s; or
        // after 3 s of silence anyway (without the head: 1.6 s)
        if voiced {
            self.spoke = true;
            self.eou = false;
            self.unfinished = false;
        } else if self.spoke {
            let q = self.quiet + 1;
            self.quiet = q; // end_sentence reads where the pause began
            let head = self.m.asr.has_head();
            let eou_win = if self.opt.low_cpu { 10 * SR } else { 30 * SR };
            if head && !self.opt.low_cpu && q == 6 {
                let from = self.aud0.max(self.turn0).max(self.pos - eou_win);
                if let Some(p) = self.m.eou(self.audio(from, self.pos), self.lang) {
                    self.ev.push(Event::Eou { at: self.pos as f32 / SR as f32, p });
                    if p > 0.5 {
                        self.eou = true;
                    } else {
                        self.unfinished = true;
                    }
                }
            } else if head && q == 12 {
                // a "not done" at 0.24 s is asked again on the longer silence (still inside the head's 0-0.5 s);
                // in low_cpu mode this is the single EOU check per pause, and its time counts toward `self.gap`
                let mut end = self.eou;
                if !end {
                    let from = self.aud0.max(self.turn0).max(self.pos - eou_win);
                    let t0 = if self.opt.low_cpu { self.now() } else { None };
                    let x = self.audio(from, self.pos);
                    if let Some(p) = self.m.eou(x, self.lang) {
                        if self.opt.low_cpu {
                            let secs = match (t0, self.now()) {
                                (Some(a), Some(b)) => b - a,
                                _ => x.len() as f64 / SR as f64 * self.opt.decode_rtf as f64,
                            };
                            self.gap += 3.0 * secs * SR as f64;
                        }
                        self.ev.push(Event::Eou { at: self.pos as f32 / SR as f32, p });
                        end = p > 0.5;
                        self.unfinished = !end;
                    }
                }
                self.eou = false;
                if end {
                    self.end_sentence();
                }
            } else if q == if head { 75 } else { 40 } {
                self.end_sentence();
            }
            self.quiet = q - 1;
        }
        self.quiet = if voiced { 0 } else { self.quiet + 1 };
        self.vf.push(voiced);
        if voiced {
            self.full_dirty = true;
        }
        if self.stoks.len() > self.ntok {
            self.full_dirty = true; // the stream heard something even if the VAD did not say so
        }
        // at most ~1/3 of real time on re-decodes (1/4 in low_cpu): the next one waits for 2x (3x) the audio the last one took
        let refresh = if self.opt.low_cpu { REFRESH * 2 } else { REFRESH };
        // not on the first moments of a sound: the model guesses whole words from 40 ms of it
        let onset = voiced && self.vf.iter().rev().take(ONSET).any(|v| !v);
        if self.full_dirty
            && !onset
            && (self.pos - self.full_at) as f64 >= self.gap
            && (self.quiet >= PAUSE || self.pos - self.full_at >= refresh)
        {
            self.redecode(false, None, &[]);
        }
        self.display();
    }
}

fn is_han(c: char) -> bool {
    ('\u{3400}'..='\u{9fff}').contains(&c)
}

// Percho: a short left context can change the last English word or
// move the next phrase back across the cut. Reuse the existing full
// context window for a transition into Han text.
fn sentence_context(last: &str, next: &str) -> i64 {
    if last.chars().any(|c| c.is_ascii_alphabetic()) && next.chars().any(is_han) {
        CTX
    } else {
        SR
    }
}

/// Percho: preserve a confirmed Han span or strip a matching committed
/// prefix when the re-decode has joined the two without a space.
fn after_context(mut word: W, start: f64, frozen: Option<&str>, pending: Option<&W>) -> Option<W> {
    if word.t >= start {
        return Some(word);
    }
    let last = frozen?;
    if word.tw < start || last.is_empty() {
        return None;
    }
    // A separate Han span can move one encoder frame across the cut.
    // Only restore the entire first uncommitted span, confirmed by both
    // decodes, when its end still lines up and the frozen word is Latin.
    let frame = FR as f64 / SR as f64;
    if word.t >= start - frame && word.w.starts_with(is_han)
        && last.bytes().all(|b| b.is_ascii_alphabetic())
        && pending.is_some_and(|p| p.t >= start && (p.tw - word.tw).abs() <= 2.0 * frame && norm(&p.w) == norm(&word.w))
    {
        return Some(word);
    }
    let first = word.ts.iter().position(|&(offset, time)| {
        time >= start && word.w[offset..].starts_with(is_han)
    })?;
    let index = if norm(&word.w[..word.ts[first].0]) == last {
        first
    } else {
        // A new pass can hear the frozen English as Han and merge it with
        // the next phrase. Keep only a complete pending phrase confirmed
        // at both ends, starting on a real token after the cut.
        let p = pending?;
        if !last.bytes().all(|b| b.is_ascii_alphabetic()) || p.t < start || (p.tw - word.tw).abs() > 2. * frame {
            return None;
        }
        let previous = norm(&p.w);
        if previous.chars().count() < 2 || !previous.chars().all(is_han) {
            return None;
        }
        let full = norm(&word.w);
        if full == previous || !full.chars().all(is_han) || !full.ends_with(&previous) {
            return None;
        }
        word.ts.iter().enumerate().skip(first).find(|&(_, &(offset, time))|
            (time - p.t).abs() <= 2. * frame && word.w[offset..].starts_with(is_han)
                && norm(&word.w[offset..]) == previous
        )?.0
    };
    trim_context(&mut word, index);
    Some(word)
}

fn trim_context(word: &mut W, index: usize) {
    let (cut, time) = word.ts[index];
    word.w.drain(..cut);
    word.t = time;
    word.ts.drain(..index);
    for (offset, _) in &mut word.ts {
        *offset -= cut;
    }
}

// Only extend at the first Han token after the cut. Both ends of the
// entire pending phrase must align with actual emissions (two frames).
fn extended_han_cut(word: &W, start: f64, last: &str, draft: &W) -> Option<usize> {
    let tolerance = 2. * FR as f64 / SR as f64 + 1e-6;
    if last.is_empty() || !last.bytes().all(|b| b.is_ascii_alphabetic())
        || word.t >= start || draft.t < start || word.tw <= draft.tw + tolerance
    {
        return None;
    }
    let first = word.ts.iter().position(|&(i, t)| t >= start && word.w[i..].starts_with(is_han))?;
    let (offset, t) = word.ts[first];
    if (t - draft.t).abs() > tolerance || !norm(&word.w).chars().all(is_han) { return None; }
    let anchor = norm(&draft.w);
    if anchor.chars().count() < 4 { return None; }
    word.ts[first..].windows(2).any(|pair| {
        (pair[0].1 - draft.tw).abs() <= tolerance
            && word.w[pair[0].0..pair[1].0].contains(is_han)
            && norm(&word.w[offset..pair[1].0]) == anchor
            && word.w[pair[1].0..].contains(is_han)
    }).then_some(first)
}

/// What a full pass sees of frames starting at frame `a`: silence before the first speech cut to 1 s, pauses over
/// 1.6 s to 0.8 + 0.8 s (Silero can mark speech ~0.5 s late; ~2 s of leading silence made the model write nothing for a
/// whole sentence), and 0.8 s of silence after. Returns the audio and the original frame of each kept frame.
pub(crate) fn compress(fr: &[f32], v: &[bool], a: i64) -> (Vec<f32>, Vec<i64>) {
    let n = fr.len() / FR as usize;
    let voiced = |i: usize| v.get(i).copied().unwrap_or(false);
    let first = (0..n).find(|&i| voiced(i));
    let mut keep = Vec::new();
    let mut i = 0;
    while i < n {
        if voiced(i) {
            keep.push(i);
            i += 1;
            continue;
        }
        let mut j = i;
        while j < n && !voiced(j) {
            j += 1;
        }
        let lead = first.is_none_or(|f| i < f);
        for k in i..j {
            let ok = if lead { j - k <= 25 } else { j - i <= 40 || k - i < 20 || j - k <= 20 };
            if ok || (j == n && k - i < 20) {
                keep.push(k);
            }
        }
        i = j;
    }
    let mut x = Vec::with_capacity(keep.len() * FR as usize + TAIL);
    for &k in &keep {
        x.extend_from_slice(&fr[k * FR as usize..(k + 1) * FR as usize]);
    }
    x.resize(x.len() + TAIL, 0.0);
    (x, keep.into_iter().map(|k| a + k as i64).collect())
}

/// Index j of the longest gap between word j and j + 1.
pub(crate) fn longest_pause(ws: &[W]) -> Option<usize> {
    let mut best = None;
    let mut g = 0.0;
    for j in 0..ws.len().saturating_sub(1) {
        let d = ws[j + 1].t - ws[j].te;
        if d > g {
            g = d;
            best = Some(j);
        }
    }
    best
}

/// A last word the end-of-turn head may still close: no . ? ! or a plain full stop (not "..."). Not Khmer: its chat
/// style has no mark at the end of a message (and no "...").
pub(crate) fn open_end(w: &str, lang: &crate::model::LangInfo) -> bool {
    lang.code != "km" && (!is_end(w, lang) || (w.ends_with(end_mark(lang)) && !w.ends_with("...")))
}

/// The last word of the audio closed: a full stop if the speaker had finished, else "..." (a full stop taken off).
pub(crate) fn close(w: &str, finished: bool, lang: &crate::model::LangInfo) -> String {
    let base = trim_trail(w.trim_end_matches(end_mark(lang)), lang);
    if finished { crate::compat::cat_char(base, end_mark(lang)) } else { crate::compat::cat2(base, "...") }
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::LangInfo;

    #[test]
    fn keep_new_han_tokens_attached_to_frozen_context() {
        let merged = W {
            w: "Meeting，明天。".into(), t: 1.0, tw: 2.4, te: 2.6,
            ts: vec![(0, 1.0), (4, 1.3), (7, 2.0), (10, 2.2), (13, 2.4), (16, 2.6)],
            ..W::default()
        };
        let tail = after_context(merged.clone(), 1.9, Some("meeting"), None).unwrap();
        assert_eq!(tail.w, "明天。");
        assert_eq!(tail.ts, [(0, 2.2), (3, 2.4), (6, 2.6)]);
        assert_eq!((tail.t, tail.tw, tail.te), (2.2, 2.4, 2.6));
        assert!(after_context(merged.clone(), 1.9, Some("meet"), None).is_none());
        assert!(after_context(merged.clone(), 2.5, Some("meeting明天"), None).is_none());
        assert_eq!(after_context(merged, 0.8, None, None).unwrap().w, "Meeting，明天。");
    }

    #[test]
    fn recover_only_a_confirmed_han_span_that_moved_one_frame() {
        let pending = W { w: "明天见。".into(), t: 1.12, tw: 1.48, ..W::default() };
        let span = W { w: "明天见".into(), t: 1.0, tw: 1.52, ..W::default() };
        let keep = |w: W, last| after_context(w, 1.02, Some(last), Some(&pending)).is_some();
        assert!(keep(span.clone(), "meeting"));
        assert!(!keep(span.clone(), "明天见"));
        assert!(!keep(W { w: "明天走".into(), ..span.clone() }, "meeting"));
        assert!(!keep(W { t: 0.96, ..span.clone() }, "meeting"));
        assert!(!keep(W { tw: 1.28, ..span.clone() }, "meeting"));
        assert!(after_context(span, 1.02, Some("meeting"), None).is_none());
    }

    #[test]
    fn keep_a_timed_han_suffix_even_if_the_frozen_english_was_reinterpreted() {
        let merged = W {
            w: "今天，见明天。".into(), t: 0.4, tw: 2.3, te: 2.6,
            ts: vec![(0, 0.4), (3, 0.7), (6, 1.), (9, 1.6), (12, 2.), (15, 2.3), (18, 2.6)],
            ..W::default()
        };
        let p = W { w: "明天".into(), t: 2.04, tw: 2.26, ..W::default() };
        let check = |last, prev| after_context(merged.clone(), 1.5, Some(last), prev);
        let tail = check("today", Some(&p)).unwrap();
        assert_eq!(tail.w, "明天。");
        assert_eq!(tail.ts, [(0, 2.), (3, 2.3), (6, 2.6)]);
        assert_eq!((tail.t, tail.tw, tail.te), (2., 2.3, 2.6));
        // An exact frozen prefix still wins and preserves every new token.
        assert_eq!(check("今天", Some(&p)).unwrap().w, "见明天。");
        assert!(check("昨天", Some(&p)).is_none());
        assert!(check("today", None).is_none());
        for prev in [
            W { w: "明年".into(), ..p.clone() },
            W { w: "天".into(), t: 2.3, ..p.clone() },
            W { t: 1.86, ..p.clone() },
            W { tw: 2.2, ..p.clone() },
        ] {
            assert!(after_context(merged.clone(), 1.5, Some("today"), Some(&prev)).is_none());
        }
        let mut joined = merged;
        joined.ts.remove(4); // no token boundary at the start of the matching text
        assert!(after_context(joined, 1.5, Some("today"), Some(&p)).is_none());
    }

    #[test]
    fn recover_only_a_complete_timed_han_anchor_after_english() {
        // A committed English word became Han text on the next pass. The
        // same pending phrase now has a continuation after its punctuation.
        let joined = W {
            w: "的，会议结束，回家。".into(), t: 0.4, tw: 3.0, te: 3.1,
            ts: vec![(0, 0.4), (3, 0.8), (6, 1.2), (12, 1.6), (15, 1.8),
                     (18, 2.0), (21, 2.6), (24, 3.0), (27, 3.1)],
            ..W::default()
        };
        let draft = W { w: "会议结束。".into(), t: 1.24, tw: 1.88, ..W::default() };
        let cut = extended_han_cut(&joined, 1.1, "the", &draft).unwrap();
        let mut kept = joined.clone();
        trim_context(&mut kept, cut);
        assert_eq!(kept.w, "会议结束，回家。");
        assert_eq!((kept.t, kept.tw, kept.te), (1.2, 3., 3.1));
        assert_eq!(kept.ts[0], (0, 1.2));
        assert_eq!(kept.ts.last(), Some(&(21, 3.1)));
        for other in [
            W { w: "会议开始。".into(), ..draft.clone() },
            W { w: "会议结".into(), tw: 1.6, ..draft.clone() },
            W { t: 1.32, ..draft.clone() },
            W { tw: 1.92, ..draft.clone() },
        ] {
            assert!(extended_han_cut(&joined, 1.1, "the", &other).is_none());
        }
        for last in ["", "中文", "a1"] {
            assert!(extended_han_cut(&joined, 1.1, last, &draft).is_none());
        }
        let mut fused = joined;
        fused.ts.remove(2);
        assert!(extended_han_cut(&fused, 1.1, "the", &draft).is_none());
    }

    #[test]
    fn longer_left_context_only_for_latin_to_han_transitions() {
        assert_eq!(sentence_context("meeting.", "明天见"), CTX);
        assert_eq!(sentence_context("meeting.", "OK，明天见"), CTX);
        assert_eq!(sentence_context("meeting.", "Goodbye."), SR);
        assert_eq!(sentence_context("散会。", "明天见"), SR);
        assert_eq!(sentence_context("散会。", "Thank"), SR);
    }

    #[test]
    fn never_emit_a_suffix_of_a_latin_word() {
        let overlap = W {
            w: "Reading.".into(), t: 1.0, tw: 2.4, te: 2.6,
            ts: vec![(0, 1.0), (4, 2.4), (7, 2.6)], ..W::default()
        };
        assert!(after_context(overlap, 1.9, Some("read"), None).is_none());
    }

    /// The end-of-turn rules' marks: no mark or a plain full stop is closed ("..." or the full stop); ? ! "..." stay;
    /// Khmer is never closed.
    #[test]
    fn closing_marks() {
        let (ru, km) = (LangInfo::new("ru"), LangInfo { full_stop: '។', ..LangInfo::new("km") });
        for w in ["идея", "идея.", "идея,", "идея;"] {
            assert!(open_end(w, &ru), "{w}");
            assert_eq!(close(w, false, &ru), "идея...", "{w}");
            assert_eq!(close(w, true, &ru), "идея.", "{w}");
        }
        for w in ["идея?", "идея!", "идея...", "идея…", "«идея?»"] {
            assert!(!open_end(w, &ru), "{w}");
        }
        for w in ["ទៅ", "ទៅ។"] {
            assert!(!open_end(w, &km), "{w}");
        }
    }
}
