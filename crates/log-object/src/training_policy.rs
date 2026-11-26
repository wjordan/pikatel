//! Drift evidence for database training policy.
pub const MIN_FIT_ROWS: u64 = 32;
pub const DEFAULT_RESIDUAL_RETRAIN: f64 = 0.05;

/// Message rows and bytes encoded by a model, including residuals used to trigger retraining.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PlanFit {
    pub rows: u64,
    pub residual_rows: u64,
    pub bytes: u64,
    pub residual_bytes: u64,
}

impl PlanFit {
    pub fn add(&mut self, o: &PlanFit) {
        self.rows += o.rows;
        self.residual_rows += o.residual_rows;
        self.bytes += o.bytes;
        self.residual_bytes += o.residual_bytes;
    }

    /// The larger of the residual row and byte shares; 0 when empty.
    pub fn residual_rate(&self) -> f64 {
        let share = |part: u64, all: u64| if all == 0 { 0.0 } else { part as f64 / all as f64 };
        share(self.residual_rows, self.rows).max(share(self.residual_bytes, self.bytes))
    }
}
