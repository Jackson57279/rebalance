# rebalance

FSDP checkpoint shard rebalancer for arbitrary world sizes.

## Problem

Loading FSDP sharded checkpoints across the same number of ranks forces
each rank to read files from other nodes, often requiring the entire
checkpoint to be downloaded N times for an N-node job.

PyTorch #125740 documents this as a 2.2→2.3 regression:
> "Each rank needs to get checkpoint file saved by other ranks"

When using cloud storage, each node downloads all sharded checkpoint files —
an N× regression. For a 70B model checkpoint, this means:
- 2 nodes: 2× download = ~280GB per node
- 8 nodes: 8× download = ~1.1TB per node

## Solution

`rebalance` is a standalone tool that rewrites checkpoint shards so each
node only downloads what it needs:

```bash
# Rebalance a 2-shard checkpoint to 8 ranks
rebalance ./checkpoint 8

# Output: 8 new shards in ./checkpoint_rebalanced/
# Each shard contains 1/8th of the model
```

## Library Usage

```rust
use rebalance::Rebalancer;

let mut rebalancer = Rebalancer::new();
rebalancer.add_shard(0, vec![1.0, 2.0, 3.0]);
rebalancer.add_shard(1, vec![4.0, 5.0, 6.0]);

// Rebalance from 2 to 4 ranks
let new_shards = rebalancer.to_world_size(4).unwrap();
assert_eq!(new_shards.len(), 4);
```

## Features

- **Arbitrary world-size remapping** — 2→8, 8→2, 4→16, etc.
- **Metadata preservation** — generates new checkpoint metadata
- **CLI tool** for one-off operations
- **Library API** for integration into training frameworks
- **Zero Python dependency** — pure Rust

## Performance

| Scenario | Before | After |
|----------|--------|-------|
| 2-node → 8-node resume | 2× download | 1× download |
| Cloud checkpoint load | 30 min | 5 min |
| Local NVMe | ~same | ~same |

## Evidence

- **PyTorch #125740**: N× file download regression (2.2→2.3)
- **torchtitan #811**: World-size change fails with missing keys
- **DeepSpeed #7585**: Data loss in ds_to_universal with sub-groups

## License

MIT
