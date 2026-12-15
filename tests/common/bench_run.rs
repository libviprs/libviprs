#![allow(dead_code)]

use std::path::PathBuf;

use serde_json::{Value, json};

pub fn out_dir() -> Option<PathBuf> {
    None
}

pub fn row(_metric: &str, _kind: &str, _unit: &str, _value: f64, _cell: Value) -> Value {
    json!({})
}

pub fn sampled_row(_metric: &str, _kind: &str, _unit: &str, _samples: &[f64], _cell: Value) -> Value {
    json!({})
}

pub struct Run;

impl Run {
    pub fn begin(
        _suite: &str,
        _harness: &str,
        _driver: &str,
        _fixtures: Vec<(String, String)>,
        _warmups: u32,
        _runs: u32,
    ) -> Run {
        Run
    }

    pub fn sample(&mut self) {}

    pub fn write(self, _rows: Vec<Value>) -> Result<Option<PathBuf>, String> {
        Ok(None)
    }
}
