use crate::engine::EngineConfig;
use crate::planner::{PyramidPlan, TileCoord};

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[non_exhaustive]
pub struct JobDescriptor {
    pub job_id: String,
    pub plan: PyramidPlan,
    pub config: EngineConfig,
    pub source: String,
}

impl JobDescriptor {
    pub fn new(job_id: String, plan: PyramidPlan, config: EngineConfig, source: String) -> Self {
        Self {
            job_id,
            plan,
            config,
            source,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[non_exhaustive]
pub struct TileBatch {
    pub job_id: String,
    pub batch_index: u32,
    pub tiles: Vec<TileCoord>,
}

impl TileBatch {
    pub fn new(job_id: String, batch_index: u32, tiles: Vec<TileCoord>) -> Self {
        Self {
            job_id,
            batch_index,
            tiles,
        }
    }
}
