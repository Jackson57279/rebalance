//! Shard representation and I/O.

/// A single shard of checkpoint data.
///
/// Contains tensor data for a subset of the model.
#[derive(Debug, Clone)]
pub struct Shard {
    idx: usize,
    data: Vec<f32>,
}

impl Shard {
    /// Create a new shard with the given index.
    pub fn new(idx: usize) -> Self {
        Self {
            idx,
            data: Vec::new(),
        }
    }

    /// Shard index.
    pub fn idx(&self) -> usize {
        self.idx
    }

    /// Shard data.
    pub fn data(&self) -> &[ f32] {
        &self.data
    }

    /// Add data to this shard.
    pub fn extend(&mut self, data: &[ f32]) {
        self.data.extend_from_slice(data);
    }

    /// Total elements in this shard.
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Is this shard empty?
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Split this shard into N roughly equal parts.
    pub fn split(&self, n: usize) -> Vec<Shard> {
        if n == 0 || self.data.is_empty() {
            return vec![Shard::new(self.idx)];
        }

        let chunk_size = (self.data.len() + n - 1) / n;
        let mut result = Vec::new();

        for i in 0..n {
            let start = i * chunk_size;
            let end = ((i + 1) * chunk_size).min(self.data.len());

            if start < self.data.len() {
                let mut shard = Shard::new(self.idx * n + i);
                shard.extend(&self.data[start..end]);
                result.push(shard);
            }
        }

        result
    }

    /// Merge multiple shards into one.
    pub fn merge(shards: &[Shard]) -> Shard {
        if shards.is_empty() {
            return Shard::new(0);
        }

        let mut result = Shard::new(shards[0].idx);
        for shard in shards {
            result.extend(&shard.data);
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_shard_split() {
        let mut shard = Shard::new(0);
        shard.extend(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);

        let parts = shard.split(3);
        assert_eq!(parts.len(), 3);
        assert_eq!(parts[0].data(), &[1.0, 2.0]);
        assert_eq!(parts[1].data(), &[3.0, 4.0]);
        assert_eq!(parts[2].data(), &[5.0, 6.0]);
    }

    #[test]
    fn test_shard_merge() {
        let mut s1 = Shard::new(0);
        s1.extend(&[1.0, 2.0]);
        let mut s2 = Shard::new(1);
        s2.extend(&[3.0, 4.0]);

        let merged = Shard::merge(&[s1, s2]);
        assert_eq!(merged.data(), &[1.0, 2.0, 3.0, 4.0]);
    }
}
