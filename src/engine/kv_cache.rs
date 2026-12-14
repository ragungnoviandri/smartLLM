/// Number of tokens stored per contiguous PagedAttention KV-Cache block.
pub const KV_BLOCK_SIZE: usize = 16;

/// Pre-allocated block-paged KV-Cache (vLLM PagedAttention style) preventing VRAM/RAM
/// fragmentation across variable-length sequences.
pub struct PagedKvCache {
    num_layers: usize,
    num_kv_heads: usize,
    head_dim: usize,
    max_blocks: usize,
    /// Flat pre-allocated pools: `[layer][block_id][slot_in_block * kv_dim ..]`
    k_blocks: Vec<Vec<Vec<f32>>>,
    v_blocks: Vec<Vec<Vec<f32>>>,
    /// Logical block table mapping logical block index -> physical block index.
    block_table: Vec<usize>,
    seq_len: usize,
}

impl PagedKvCache {
    pub fn new(num_layers: usize, num_kv_heads: usize, head_dim: usize, max_seq_len: usize) -> Self {
        let max_blocks = max_seq_len.div_ceil(KV_BLOCK_SIZE).max(1);
        let block_elems = KV_BLOCK_SIZE * num_kv_heads * head_dim;

        let mut k_blocks = Vec::with_capacity(num_layers);
        let mut v_blocks = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            k_blocks.push(vec![vec![0.0_f32; block_elems]; max_blocks]);
            v_blocks.push(vec![vec![0.0_f32; block_elems]; max_blocks]);
        }

        let block_table: Vec<usize> = (0..max_blocks).collect();
        Self {
            num_layers,
            num_kv_heads,
            head_dim,
            max_blocks,
            k_blocks,
            v_blocks,
            block_table,
            seq_len: 0,
        }
    }

    pub fn kv_dim(&self) -> usize {
        self.num_kv_heads * self.head_dim
    }

    pub fn max_seq_len(&self) -> usize {
        self.max_blocks * KV_BLOCK_SIZE
    }

    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    /// Resets sequence length to 0 without deallocating any blocks.
    pub fn reset(&mut self) {
        self.seq_len = 0;
    }

    /// Writes `k` and `v` vectors (each of length `num_kv_heads * head_dim`) for `layer` at `pos`.
    pub fn append(&mut self, layer: usize, pos: usize, k: &[f32], v: &[f32]) {
        debug_assert!(layer < self.num_layers);
        let kv_dim = self.kv_dim();
        debug_assert_eq!(k.len(), kv_dim);
        debug_assert_eq!(v.len(), kv_dim);

        let logical_block = pos / KV_BLOCK_SIZE;
        let offset_in_block = (pos % KV_BLOCK_SIZE) * kv_dim;
        assert!(
            logical_block < self.max_blocks,
            "KV-Cache overflow: pos={pos} >= max_seq_len={}",
            self.max_seq_len()
        );

        let phys_block = self.block_table[logical_block];
        self.k_blocks[layer][phys_block][offset_in_block..offset_in_block + kv_dim]
            .copy_from_slice(k);
        self.v_blocks[layer][phys_block][offset_in_block..offset_in_block + kv_dim]
            .copy_from_slice(v);

        if pos + 1 > self.seq_len {
            self.seq_len = pos + 1;
        }
    }

    /// Returns references to `(k_vec, v_vec)` stored for `layer` at token position `pos`.
    pub fn get(&self, layer: usize, pos: usize) -> (&[f32], &[f32]) {
        let kv_dim = self.kv_dim();
        let logical_block = pos / KV_BLOCK_SIZE;
        let offset_in_block = (pos % KV_BLOCK_SIZE) * kv_dim;
        let phys_block = self.block_table[logical_block];
        (
            &self.k_blocks[layer][phys_block][offset_in_block..offset_in_block + kv_dim],
            &self.v_blocks[layer][phys_block][offset_in_block..offset_in_block + kv_dim],
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_paged_kv_cache_multi_block_and_reset() {
        let mut cache = PagedKvCache::new(2, 2, 4, 48);
        for pos in 0..20usize {
            let k = vec![pos as f32; 8];
            let v = vec![(pos as f32) * 2.0; 8];
            cache.append(0, pos, &k, &v);
        }
        assert_eq!(cache.seq_len(), 20);
        let (k19, v19) = cache.get(0, 19);
        assert_eq!(k19[0], 19.0);
        assert_eq!(v19[0], 38.0);

        cache.reset();
        assert_eq!(cache.seq_len(), 0);
    }
}
