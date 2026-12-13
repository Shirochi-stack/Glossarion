use std::collections::VecDeque;
use std::time::Instant;

/// Sliding-window ETA estimator that resets cleanly per job and never lags at 100%.
#[derive(Debug, Default)]
pub struct EtaEstimator {
    window: usize,
    samples: VecDeque<(Instant, usize)>,
}

impl EtaEstimator {
    pub fn new(window: usize) -> Self {
        Self {
            window: window.max(2),
            samples: VecDeque::new(),
        }
    }

    pub fn with_start(window: usize, initial_completed: usize) -> Self {
        let mut samples = VecDeque::new();
        samples.push_back((Instant::now(), initial_completed));
        Self {
            window: window.max(2),
            samples,
        }
    }

    pub fn reset(&mut self) {
        self.samples.clear();
    }

    pub fn update(&mut self, completed: usize, total: usize) -> Option<f64> {
        if total == 0 || completed >= total {
            return None;
        }
        let now = Instant::now();
        if let Some(&(_, last_done)) = self.samples.back() {
            if completed <= last_done {
                return self.estimate(completed, total);
            }
        }
        self.samples.push_back((now, completed));
        while self.samples.len() > self.window {
            self.samples.pop_front();
        }
        self.estimate(completed, total)
    }

    fn estimate(&self, completed: usize, total: usize) -> Option<f64> {
        if self.samples.len() < 2 || completed >= total {
            return None;
        }
        let (t0, c0) = *self.samples.front()?;
        let (t1, c1) = *self.samples.back()?;
        let dt = t1.duration_since(t0).as_secs_f64();
        let dc = c1.saturating_sub(c0);
        if dt <= 0.1 || dc == 0 {
            return None;
        }
        let rate = dc as f64 / dt;
        let remaining = total.saturating_sub(completed) as f64;
        Some(remaining / rate)
    }
}
