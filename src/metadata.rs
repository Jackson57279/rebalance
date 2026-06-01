//! Checkpoint metadata representation.

use serde::{Deserialize, Serialize};

/// Metadata for a sharded checkpoint.
///
/// Tracks the world size, shard assignments, and tensor mappings.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckpointMetadata {
    /// Original world size when checkpoint was saved.
    pub world_size: usize,
    /// Number of shards (usually equals world_size).
    pub num_shards: usize,
    /// Tensor names and their shard assignments.
    pub tensor_map: Vec<TensorMapping>,
}

/// Mapping of a tensor to its shard location.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TensorMapping {
    /// Tensor name.
    pub name: String,
    /// Shard index containing this tensor.
    pub shard_idx: usize,
    /// Offset within the shard.
    pub offset: usize,
    /// Size in bytes.
    pub size: usize,
}

impl CheckpointMetadata {
    /// Create metadata for a uniform checkpoint.
    pub fn uniform(world_size: usize, tensor_names: Vec<String>) -> Self {
        let mut tensor_map = Vec::new();
        for (i, name) in tensor_names.iter().enumerate() {
            tensor_map.push(TensorMapping {
                name: name.clone(),
                shard_idx: i % world_size,
                offset: 0,
                size: 1024, // Simplified
            });
        }
        Self {
            world_size,
            num_shards: world_size,
            tensor_map,
        }
    }

    /// Serialize to JSON.
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).unwrap()
    }

    /// Deserialize from JSON.
    pub fn from_json(json: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(json)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_metadata_roundtrip() {
        let meta = CheckpointMetadata::uniform(
            4,
            vec![
                "layer1.weight".to_string(),
                "layer1.bias".to_string(),
                "layer2.weight".to_string(),
            ],
        );

        let json = meta.to_json();
        let restored = CheckpointMetadata::from_json(&json).unwrap();

        assert_eq!(restored.world_size, 4);
        assert_eq!(restored.tensor_map.len(), 3);
    }
}
