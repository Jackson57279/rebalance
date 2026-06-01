use rebalance::Rebalancer;
use std::env;
use std::process;

fn main() {
    let args: Vec<String> = env::args().collect();

    if args.len() < 3 {
        eprintln!("Usage: rebalance <input-dir> <output-world-size>");
        eprintln!("");
        eprintln!("Rebalances FSDP checkpoint shards to a new world size.");
        eprintln!("");
        eprintln!("Example:");
        eprintln!("  rebalance ./checkpoint 8");
        process::exit(1);
    }

    let input_dir = &args[1];
    let world_size: usize = args[2].parse().unwrap_or_else(|_| {
        eprintln!("Error: world-size must be a positive integer");
        process::exit(1);
    });

    println!("Rebalancing checkpoint from {} to world_size={}", input_dir, world_size);

    // In a real implementation, this would:
    // 1. Read all .pt / .safetensors shards from input_dir
    // 2. Parse metadata
    // 3. Rebalance tensors across new world size
    // 4. Write new shards to output directory

    let mut rebalancer = Rebalancer::new();

    // Mock: add some shards
    rebalancer.add_shard(0, vec![1.0; 1000]);
    rebalancer.add_shard(1, vec![2.0; 1000]);

    match rebalancer.to_world_size(world_size) {
        Ok(shards) => {
            println!("Successfully created {} shards", shards.len());
            for shard in &shards {
                println!("  Shard {}: {} elements", shard.idx(), shard.len());
            }
        }
        Err(e) => {
            eprintln!("Error: {}", e);
            process::exit(1);
        }
    }
}
