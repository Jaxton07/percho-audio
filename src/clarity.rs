//! Presence shaping for the 16 kHz Matcha voice. State belongs to one utterance.

const BLOCK: usize = 80; // 5 ms at 16 kHz

struct Peak {
    b0: f32,
    b1: f32,
    b2: f32,
    a2: f32,
    z1: f32,
    z2: f32,
}

impl Peak {
    fn new(hz: f32, q: f32, db: f32) -> Self {
        let gain = 10.0_f32.powf(db / 40.0);
        let phase = std::f32::consts::TAU * hz / 16000.0;
        let alpha = phase.sin() / (2.0 * q);
        let a0 = 1.0 + alpha / gain;
        Self {
            b0: (1.0 + alpha * gain) / a0,
            b1: -2.0 * phase.cos() / a0,
            b2: (1.0 - alpha * gain) / a0,
            a2: (1.0 - alpha / gain) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    fn filter(&mut self, x: f32) -> f32 {
        let y = self.b0 * x + self.z1;
        // The normalized peaking filter has a1 == b1.
        self.z1 = self.b1 * (x - y) + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }
}

pub fn enhance(samples: &mut [f32]) {
    let mut low_mid = Peak::new(370.0, 0.85, -1.8);
    let mut presence = Peak::new(2700.0, 0.7, 4.2);
    let mut detail = [0.0; BLOCK];
    let mut mix = 0.0;
    let mut original_energy = 0.0_f64;
    let mut output_energy = 0.0_f64;
    let mut peak = 0.0_f32;

    for block in samples.chunks_mut(BLOCK) {
        let mut energy = 0.0;
        let mut detail_energy = 0.0;
        for (sample, delta) in block.iter_mut().zip(&mut detail) {
            original_energy += f64::from(*sample).powi(2);
            *sample = low_mid.filter(*sample);
            *delta = presence.filter(*sample) - *sample;
            energy += *sample * *sample;
            detail_energy += *delta * *delta;
        }

        // Back off on sibilants and quiet gaps. Ramp the mix to avoid clicks.
        let ratio = (detail_energy / (energy + 1e-6)).sqrt();
        let speech = ((energy - 0.0001) / 0.003).clamp(0.0, 1.0);
        let target = (1.25 - 3.2 * ratio).clamp(0.12, 1.0) * speech;
        let step = (target - mix) / block.len() as f32;
        for (sample, delta) in block.iter_mut().zip(&detail) {
            mix += step;
            *sample += mix * delta;
            peak = peak.max(sample.abs());
            output_energy += f64::from(*sample).powi(2);
        }
        mix = target;
    }

    if peak > 0.0 {
        let gain = ((original_energy / output_energy).sqrt() as f32).min(0.98 / peak);
        for sample in samples {
            *sample *= gain;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_silence_and_bounds_short_blocks() {
        let mut silence = [0.0; BLOCK + 1];
        enhance(&mut silence);
        assert_eq!(silence, [0.0; BLOCK + 1]);
        let mut impulse = [0.0; BLOCK + 3];
        impulse[BLOCK - 1] = 1.0;
        enhance(&mut impulse);
        assert!(impulse.iter().all(|x| x.abs() <= 0.980001));
        assert!(impulse[BLOCK - 1] > 0.5);
    }

    #[test]
    fn increases_presence_without_increasing_total_energy() {
        let tone = |hz: f32, i: usize| (std::f32::consts::TAU * hz * i as f32 / 16000.0).sin();
        let mut signal: Vec<_> = (0..3200)
            .map(|i| 0.2 * tone(370.0, i) + 0.02 * tone(2700.0, i))
            .collect();
        let energy = |x: &[f32]| x.iter().map(|v| v * v).sum::<f32>();
        let presence = |x: &[f32]| {
            x.iter()
                .enumerate()
                .map(|(i, v)| v * tone(2700.0, i))
                .sum::<f32>()
        };
        let before = (energy(&signal), presence(&signal));
        enhance(&mut signal);
        assert!((energy(&signal) / before.0 - 1.0).abs() < 1e-4);
        assert!(presence(&signal) > before.1 * 1.3);
    }
}
