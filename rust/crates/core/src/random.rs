//! The random numbers the particle filter draws.
//!
//! They come through a trait, so that a test can hand the filter numbers that Python wrote down.
//! With the same draws both must give the same answer, which checks every line of arithmetic.

use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::{Rng, SeedableRng};

pub trait Draws {
    /// From a Gaussian with mean 0 and standard deviation 1.
    fn gaussian(&mut self) -> f64;
    /// Between 0 and 1, never 1 itself.
    fn uniform(&mut self) -> f64;
    /// Swaps `count` random entries of the deck to its front, each entry at most once.
    fn pick(&mut self, deck: &mut [usize], count: usize);
}

/// The real thing. The same seed always gives the same flight, on every machine.
#[derive(Debug, Clone)]
pub struct Noise {
    source: ChaCha8Rng,
    spare: Option<f64>,
}

impl Noise {
    pub fn new(seed: u64) -> Noise {
        Noise { source: ChaCha8Rng::seed_from_u64(seed), spare: None }
    }
}

impl Draws for Noise {
    fn gaussian(&mut self) -> f64 {
        if let Some(spare) = self.spare.take() {
            return spare;
        }
        // Marsaglia's polar method: a random point inside the unit circle gives two independent
        // Gaussian numbers. One is returned, the other kept for the next call.
        loop {
            let (a, b) = (2.0 * self.uniform() - 1.0, 2.0 * self.uniform() - 1.0);
            let squared = a * a + b * b;
            if squared > 0.0 && squared < 1.0 {
                let stretch = (-2.0 * squared.ln() / squared).sqrt();
                self.spare = Some(b * stretch);
                return a * stretch;
            }
        }
    }

    fn uniform(&mut self) -> f64 {
        // A f64 holds 53 binary digits, so take the top 53 of 64 random ones and divide by 2^53.
        (self.source.next_u64() >> 11) as f64 / (1_u64 << 53) as f64
    }

    fn pick(&mut self, deck: &mut [usize], count: usize) {
        for front in 0..count.min(deck.len()) {
            let left = deck.len() - front;
            let chosen = front + (self.uniform() * left as f64) as usize;
            deck.swap(front, chosen);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gaussian_numbers_have_the_right_shape() {
        let mut noise = Noise::new(1);
        let count = 200_000;
        let drawn: Vec<f64> = (0..count).map(|_| noise.gaussian()).collect();
        let share =
            |limit: f64| drawn.iter().filter(|x| x.abs() < limit).count() as f64 / f64::from(count);
        let mean = drawn.iter().sum::<f64>() / f64::from(count);
        assert!(mean.abs() < 0.01);
        // From the tables: 68.27%, 95.45% and 99.73% within one, two and three deviations.
        for (limit, expected) in [(1.0, 0.6827), (2.0, 0.9545), (3.0, 0.9973)] {
            assert!((share(limit) - expected).abs() < 0.005);
        }
    }

    #[test]
    fn picks_are_fair_and_never_repeat() {
        let (mut noise, mut deck) = (Noise::new(2), [0, 1, 2, 3, 4]);
        let mut times = [0_u32; 5];
        for _ in 0..50_000 {
            noise.pick(&mut deck, 2);
            assert_ne!(deck[0], deck[1]);
            times[deck[0]] += 1;
            times[deck[1]] += 1;
        }
        // Each of the five should come up in two draws out of five.
        assert!(times.iter().all(|&n| n.abs_diff(20_000) < 600), "{times:?}");
    }
}
