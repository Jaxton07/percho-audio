//! Identical protocol, pre-roll, segmentation and text cleanup for both X-ASR backends.
use crate::{Result, frames};
use std::collections::VecDeque;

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

pub trait Stream {
    fn accept(&mut self, samples: &[f32], end: bool);
    fn decode(&mut self) -> Option<String>;
    fn reset(&mut self);
}

struct Session<S> {
    stream: Option<S>,
    pre: VecDeque<Vec<f32>>,
    active: bool,
    quiet: usize,
    committed: String,
    partial: String,
}

impl<S: Stream> Session<S> {
    fn new() -> Self {
        Self {
            stream: None,
            pre: VecDeque::new(),
            active: false,
            quiet: 0,
            committed: String::new(),
            partial: String::new(),
        }
    }

    fn decode(&mut self, make: &impl Fn() -> S, samples: Option<Vec<f32>>) -> String {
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
        let stream = self.stream.get_or_insert_with(make);
        for block in self.pre.drain(..) {
            stream.accept(&block, false);
        }
        if let Some(data) = &samples {
            self.quiet = if silent { self.quiet + data.len() } else { 0 };
            stream.accept(data, false);
        } else {
            stream.accept(&[0.; 15360], true);
        }
        if let Some(result) = stream.decode() {
            self.partial = clean(&result);
        }
        let text = format!("{} {}", self.committed, self.partial)
            .trim()
            .to_string();
        if samples.is_none() || self.quiet >= 20480 {
            if samples.is_some() {
                stream.reset();
            }
            self.committed.clone_from(&text);
            self.partial.clear();
            self.active = false;
            self.quiet = 0;
        }
        text
    }
}

pub fn serve<S: Stream>(make: impl Fn() -> S) -> Result<()> {
    let mut session = None;
    frames(|input| {
        let text = match input {
            b"start" if session.is_none() => {
                session = Some(Session::new());
                String::new()
            }
            b"finish" => session
                .take()
                .ok_or("no active stream")?
                .decode(&make, None),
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
                    .decode(&make, Some(samples))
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

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct Recorder {
        frames: Vec<(usize, bool)>,
        resets: usize,
    }
    impl Stream for Recorder {
        fn accept(&mut self, samples: &[f32], end: bool) {
            self.frames.push((samples.len(), end));
        }
        fn decode(&mut self) -> Option<String> {
            Some(if self.resets == 0 { "你 好" } else { "world" }.into())
        }
        fn reset(&mut self) {
            self.resets += 1;
        }
    }
    #[test]
    fn quiet_only_never_opens_the_encoder() {
        let mut s = Session::<Recorder>::new();
        for _ in 0..8 {
            assert_eq!(s.decode(&Recorder::default, Some(vec![0.; 2048])), "");
        }
        assert_eq!(s.decode(&Recorder::default, None), "");
        assert!(s.stream.is_none());
    }
    #[test]
    fn pre_roll_pause_and_tail_padding() {
        let mut s = Session::new();
        for n in 1..=5 {
            s.decode(&Recorder::default, Some(vec![0.; n]));
        }
        assert_eq!(s.decode(&Recorder::default, Some(vec![0.1; 1500])), "你好");
        assert_eq!(
            s.stream.as_ref().unwrap().frames,
            [(3, false), (4, false), (5, false), (1500, false)]
        );
        for _ in 0..10 {
            s.decode(&Recorder::default, Some(vec![0.; 2048]));
        }
        assert_eq!(s.stream.as_ref().unwrap().resets, 1);
        assert_eq!(
            s.decode(&Recorder::default, Some(vec![0.1; 500])),
            "你好 world"
        );
        assert_eq!(s.decode(&Recorder::default, None), "你好 world");
        assert_eq!(s.stream.unwrap().frames.last(), Some(&(15360, true)));
    }
}
