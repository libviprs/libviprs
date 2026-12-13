use crate::engine::EngineConfig;
use crate::planner::{PyramidPlan, TileCoord};

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct JobDescriptor {
    pub job_id: String,
    pub plan: PyramidPlan,
    pub config: EngineConfig,
    pub source: String,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct TileBatch {
    pub job_id: String,
    pub batch_index: u32,
    pub tiles: Vec<TileCoord>,
}
