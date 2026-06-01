//! Core rebalancer logic.

use crate::metadata::CheckpointMetadata;
use crate::shard::Shard;

/// Rebalances FSDP checkpoint shards across arbitrary world sizes.
///
/// # Example
/// ```
/// use rebalance::Rebalancer;
///
/// let mut rebalancer = Rebalancer::new();
/// rebalancer.add_shard(0, vec![1.0, 2.0, 3.0]);
/// rebalancer.add_shard(1, vec![4.0, 5.0, 6.0]);
///
/// let new_shards = rebalancer.to_world_size(4).unwrap();
/// assert_eq!(new_shards.len(), 4);
/// ```
#[derive(Debug)]
pub struct Rebalancer {
    shards: Vec<Shard>,
}

impl Rebalancer {
    /// Create a new rebalancer.
    pub fn new() -> Self {
        Self { shards: Vec::new() }
    }

    /// Add a shard with the given index and data.
    pub fn add_shard(
        &mut self,
        idx: usize,
        data: Vec<f32>,
    ) {
        let mut shard = Shard::new(idx);
        shard.extend(&data);
        self.shards.push(shard);
    }

    /// Current number of shards.
    pub fn num_shards(&self) -> usize {
        self.shards.len()
    }

    /// Total elements across all shards.
    pub fn total_elements(&self) -> usize {
        self.shards.iter().map(|s| s.len()).sum()
    }

    /// Rebalance to a new world size.
    ///
    /// Returns new shards where each shard contains roughly equal data.
    /// Time complexity: O(n) where n is total elements.
    pub fn to_world_size(&self,
        new_size: usize,
    ) -> Result<Vec<Shard>, String> {
        if new_size == 0 {
            return Err("world_size cannot be 0".to_string());
        }
        if self.shards.is_empty() {
            return Err("no shards to rebalance".to_string());
        }

        // Flatten all data
        let mut all_data: Vec<f32> = Vec::new();
        for shard in &self.shards {
            all_data.extend_from_slice(shard.data());
        }

        // Split into new_size chunks
        let chunk_size = (all_data.len() + new_size - 1) / new_size;
        let mut new_shards = Vec::new();

        for i in 0..new_size {
            let start = i * chunk_size;
            let end = ((i + 1) * chunk_size).min(all_data.len());

            let mut shard = Shard::new(i);
            if start < all_data.len() {
                shard.extend(&all_data[start..end]);
            }
            new_shards.push(shard);
        }

        Ok(new_shards)
    }

    /// Generate metadata for the rebalanced checkpoint.
    pub fn generate_metadata(
        &self,
        new_size: usize,
        tensor_names: Vec<String>,
    ) -> CheckpointMetadata {
        CheckpointMetadata::uniform(new_size, tensor_names)
    }
}

impl Default for Rebalancer {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rebalance_2_to_4() {
        let mut rebalancer = Rebalancer::new();
        rebalancer.add_shard(0, vec![1.0, 2.0, 3.0]);
        rebalancer.add_shard(1, vec![4.0, 5.0, 6.0]);

        let new_shards = rebalancer.to_world_size(4).unwrap();
        assert_eq!(new_shards.len(), 4);
        assert_eq!(new_shards[0].data(), &[1.0, 2.0]);
        assert_eq!(new_shards[1].data(), &[3.0, 4.0]);
        assert_eq!(new_shards[2].data(), &[5.0, 6.0]);
        assert!(new_shards[3].is_empty());
    }

    #[test]
    fn test_rebalance_4_to_2() {
        let mut rebalancer = Rebalancer::new();
        rebalancer.add_shard(0, vec![1.0, 2.0]);
        rebalancer.add_shard(1, vec![3.0, 4.0]);
        rebalancer.add_shard(2, vec![5.0, 6.0]);
        rebalancer.add_shard(3, vec![7.0, 8.0]);

        let new_shards = rebalancer.to_world_size(2).unwrap();
        assert_eq!(new_shards.len(), 2);
        assert_eq!(new_shards[0].data(), &[1.0, 2.0, 3.0, 4.0]);
        assert_eq!(new_shards[1].data(), &[5.0, 6.0, 7.0, 8.0]);
    }

    #[test]
    fn test_rebalance_preserves_total() {
        let mut rebalancer = Rebalancer::new();
        rebalancer.add_shard(0, vec![1.0; 100]);
        rebalancer.add_shard(1, vec![2.0; 100]);

        let original_total = rebalancer.total_elements();

        let new_shards = rebalancer.to_world_size(8).unwrap();
        let new_total: usize = new_shards.iter().map(|s| s.len()).sum();

        assert_eq!(original_total, new_total);
    }

    #[test]
    fn test_invalid_world_size() {
        let rebalancer = Rebalancer::new();
        assert!(rebalancer.to_world_size(0).is_err());
    }

    #[test]
    fn test_metadata_generation() {
        let mut rebalancer = Rebalancer::new();
        rebalancer.add_shard(0, vec![1.0, 2.0, 3.0]);

        let meta = rebalancer.generate_metadata(
            2,
            vec!["layer1.weight".to_string()],
        );

        assert_eq!(meta.world_size, 2);
        assert_eq!(meta.tensor_map.len(), 1);
    }
}
