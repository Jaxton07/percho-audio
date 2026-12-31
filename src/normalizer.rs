//! The three Matcha text rules are byte transducers. Running them before
//! tokenization avoids loading a second synthesizer to read a date or phone.
use std::{fs, path::Path};

struct Arc {
    input: u8,
    output: u8,
    cost: f32,
    next: usize,
}

struct State {
    final_cost: f32,
    arcs: Vec<Arc>,
}

pub struct Rule {
    start: usize,
    states: Vec<State>,
}

fn read<const N: usize>(data: &mut &[u8]) -> Option<[u8; N]> {
    let (head, tail) = data.split_first_chunk()?;
    *data = tail;
    Some(*head)
}

impl Rule {
    pub fn load(path: &Path) -> Option<Self> {
        Self::parse(&fs::read(path).ok()?)
    }

    // Only OpenFst VectorFst v2, standard arcs, no symbol tables. Other
    // formats remain the responsibility of the native text frontend.
    fn parse(mut data: &[u8]) -> Option<Self> {
        data = data.strip_prefix(b"\xd6\xfd\xb2\x7e\x06\0\0\0vector\x08\0\0\0standard")?;
        let version = u32::from_le_bytes(read(&mut data)?);
        let flags = u32::from_le_bytes(read(&mut data)?);
        let _properties = read::<8>(&mut data)?;
        let start = usize::try_from(u64::from_le_bytes(read(&mut data)?)).ok()?;
        let count = usize::try_from(u64::from_le_bytes(read(&mut data)?)).ok()?;
        let _arcs = read::<8>(&mut data)?;
        if version != 2 || flags != 0 || start >= count || count > data.len() / 12 {
            return None;
        }
        let mut states = Vec::with_capacity(count);
        for _ in 0..count {
            let final_cost = f32::from_le_bytes(read(&mut data)?);
            let size = usize::try_from(u64::from_le_bytes(read(&mut data)?)).ok()?;
            if final_cost.is_nan() || final_cost < 0.0 || size > data.len() / 16 {
                return None;
            }
            let mut arcs = Vec::with_capacity(size);
            for _ in 0..size {
                let input = u8::try_from(u32::from_le_bytes(read(&mut data)?)).ok()?;
                let output = u8::try_from(u32::from_le_bytes(read(&mut data)?)).ok()?;
                let cost = f32::from_le_bytes(read(&mut data)?);
                let next = u32::from_le_bytes(read(&mut data)?) as usize;
                if next >= count || !cost.is_finite() || cost < 0.0 {
                    return None;
                }
                arcs.push(Arc {
                    input,
                    output,
                    cost,
                    next,
                });
            }
            states.push(State { final_cost, arcs });
        }
        data.is_empty().then_some(Self { start, states })
    }

    pub fn apply(&self, text: &str) -> Option<String> {
        // Viterbi over input bytes. Label zero consumes no input. At each
        // position only the cheapest path reaching a state can improve it.
        let mut current = vec![(self.start, 0.0, Vec::new())];
        let mut next = Vec::new();
        let mut costs = vec![f32::INFINITY; self.states.len()];
        for byte in text.bytes().chain([0]) {
            costs.fill(f32::INFINITY);
            let mut i = 0;
            while i < current.len() {
                let (state, cost, _) = current[i];
                if cost < costs[state] {
                    costs[state] = cost;
                    for arc in &self.states[state].arcs {
                        if arc.input != 0 && arc.input != byte {
                            continue;
                        }
                        let mut out = current[i].2.clone();
                        if arc.output != 0 {
                            out.push(arc.output);
                        }
                        let path = (arc.next, cost + arc.cost, out);
                        if arc.input == 0 {
                            current.push(path);
                        } else {
                            next.push(path);
                        }
                    }
                }
                i += 1;
            }
            if byte == 0 {
                let best = current
                    .into_iter()
                    .filter_map(|(state, cost, out)| {
                        let total = cost + self.states[state].final_cost;
                        total.is_finite().then_some((total, out))
                    })
                    .min_by(|a, b| a.0.total_cmp(&b.0))?;
                return String::from_utf8(best.1).ok();
            }
            current.clear();
            std::mem::swap(&mut current, &mut next);
        }
        None
    }
}

#[test]
fn lowest_cost_path_includes_epsilon_output_and_final_weight() {
    let start = State {
        final_cost: f32::INFINITY,
        arcs: vec![
            Arc {
                input: b'1',
                output: b'1',
                cost: 0.0,
                next: 1,
            },
            Arc {
                input: b'1',
                output: b'h',
                cost: 1.0,
                next: 2,
            },
        ],
    };
    let reject = State {
        final_cost: 3.0,
        arcs: vec![],
    };
    let suffix = State {
        final_cost: f32::INFINITY,
        arcs: vec![Arc {
            input: 0,
            output: b'i',
            cost: 0.0,
            next: 3,
        }],
    };
    let end = State {
        final_cost: 0.0,
        arcs: vec![],
    };
    let rule = Rule {
        start: 0,
        states: vec![start, reject, suffix, end],
    };
    assert_eq!(rule.apply("1").as_deref(), Some("hi"));
    assert_eq!(rule.apply("2"), None);
    assert!(Rule::parse(&[0; 8]).is_none());
}
