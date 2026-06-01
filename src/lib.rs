#![warn(missing_docs)]

//! Rebalance — FSDP checkpoint shard rebalancer for arbitrary world sizes.
//!
//! Loading FSDP sharded checkpoints across the same number of ranks forces
//! each rank to read files from other nodes, requiring the entire checkpoint
//! to be downloaded N times for an N-node job. This tool rebalances shards
//! so each node only downloads what it needs.
//!
//! # Example
//! ```
//! use rebalance::Rebalancer;
//!
//! let mut rebalancer = Rebalancer::new();
//! rebalancer.add_shard(0, vec![1.0, 2.0, 3.0]);
//! rebalancer.add_shard(1, vec![4.0, 5.0, 6.0]);
//!
//! let new_shards = rebalancer.to_world_size(4).unwrap();
//! assert_eq!(new_shards.len(), 4);
//! ```

mod metadata;
mod rebalancer;
mod shard;

pub use metadata::CheckpointMetadata;
pub use rebalancer::Rebalancer;
pub use shard::Shard;
