import torch
from typing import Optional, Set


class StaticRingKVState:
    """
    Zero-CPU-sync, zero-copy fixed-shape 2-slot circular Ring KV Cache.
    Exploits the exact geometry of Matrix-Game 2.0 (local_attn_size=6, num_frame_per_block=3):
      - Visual KV capacity = 6 * 880 = 5280 tokens = 2 contiguous slots of 2640 tokens.
      - Action KV capacity = 6 frames = 2 contiguous slots of 3 frames.
    Because 3D RoPE is applied to Keys BEFORE writing into the cache, self-attention is
    permutation-invariant across cached slots, eliminating all .clone() shifts and .item() syncs.
    """

    def __init__(
        self,
        num_layers: int,
        action_layers: Set[int],
        batch_size: int = 1,
        frame_seqlen: int = 880,
        num_frame_per_block: int = 3,
        local_attn_size: int = 6,
        num_heads: int = 12,
        head_dim: int = 128,
        action_heads: int = 16,
        action_head_dim: int = 64,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device = torch.device("cuda"),
    ):
        assert local_attn_size == 2 * num_frame_per_block, (
            f"Expected 2-slot ring (local_attn_size={local_attn_size} == 2*{num_frame_per_block})"
        )
        self.num_layers = num_layers
        self.action_layers = set(action_layers)
        self.batch_size = batch_size
        self.frame_seqlen = frame_seqlen
        self.chunk_frames = num_frame_per_block
        self.chunk_tokens = num_frame_per_block * frame_seqlen  # 2640
        self.kv_tokens = local_attn_size * frame_seqlen         # 5280
        self.kv_frames = local_attn_size                        # 6
        self.total_vis_tokens = self.kv_tokens
        self.dtype = dtype
        self.device = device

        # Visual self-attention KV caches: [B, 5280, 12, 128]
        self.vis_k = [
            torch.zeros((batch_size, self.total_vis_tokens, num_heads, head_dim), dtype=dtype, device=device)
            for _ in range(num_layers)
        ]
        self.vis_v = [
            torch.zeros((batch_size, self.total_vis_tokens, num_heads, head_dim), dtype=dtype, device=device)
            for _ in range(num_layers)
        ]

        # Cross-attention CLIP visual context cache: [B, 257, 12, 128] (computed once per session)
        self.cross_k = [None] * num_layers
        self.cross_v = [None] * num_layers
        self.cross_ready = False

        # Mouse temporal KV caches: [B * 880, 6, 16, 64]
        self.mouse_k = {
            i: torch.zeros((batch_size * frame_seqlen, self.kv_frames, action_heads, action_head_dim), dtype=dtype, device=device)
            for i in self.action_layers
        }
        self.mouse_v = {
            i: torch.zeros((batch_size * frame_seqlen, self.kv_frames, action_heads, action_head_dim), dtype=dtype, device=device)
            for i in self.action_layers
        }

        # Keyboard temporal KV caches: [B, 6, 16, 64] (NO 880x repeat!)
        self.key_k = {
            i: torch.zeros((batch_size, self.kv_frames, action_heads, action_head_dim), dtype=dtype, device=device)
            for i in self.action_layers
        }
        self.key_v = {
            i: torch.zeros((batch_size, self.kv_frames, action_heads, action_head_dim), dtype=dtype, device=device)
            for i in self.action_layers
        }

        # Precomputed constant index tables for Slot 0 and Slot 1 (GPU-resident)
        self._vis_idx_slots = (
            torch.arange(0, self.chunk_tokens, device=device, dtype=torch.long),
            torch.arange(self.chunk_tokens, self.kv_tokens, device=device, dtype=torch.long),
        )
        self._act_idx_slots = (
            torch.arange(0, self.chunk_frames, device=device, dtype=torch.long),
            torch.arange(self.chunk_frames, self.kv_frames, device=device, dtype=torch.long),
        )

        # Additive attention masks (0.0 for valid, -inf for empty slot 1)
        mask_vis_first = torch.zeros((1, 1, 1, self.total_vis_tokens), dtype=dtype, device=device)
        mask_vis_first[..., self.chunk_tokens:] = float("-inf")
        mask_vis_full = torch.zeros((1, 1, 1, self.total_vis_tokens), dtype=dtype, device=device)
        self._vis_masks = (mask_vis_first, mask_vis_full)

        mask_act_first = torch.zeros((1, 1, 1, self.kv_frames), dtype=dtype, device=device)
        mask_act_first[..., self.chunk_frames:] = float("-inf")
        mask_act_full = torch.zeros((1, 1, 1, self.kv_frames), dtype=dtype, device=device)
        self._act_masks = (mask_act_first, mask_act_full)

        # Mutable GPU control registers (updated via copy_() before CUDA Graph replay)
        self.vis_write_idx = self._vis_idx_slots[0].clone()
        self.act_write_idx = self._act_idx_slots[0].clone()
        self.vis_attn_mask = self._vis_masks[0].clone()
        self.act_attn_mask = self._act_masks[0].clone()
        self.start_frame_gpu = torch.zeros((1,), dtype=torch.long, device=device)

    def reset(self):
        """Zero caches for a new interactive session without reallocating memory."""
        for i in range(self.num_layers):
            self.vis_k[i].zero_()
            self.vis_v[i].zero_()
        for i in self.action_layers:
            self.mouse_k[i].zero_()
            self.mouse_v[i].zero_()
            self.key_k[i].zero_()
            self.key_v[i].zero_()
        self.cross_ready = False

    def set_chunk(
        self,
        chunk_idx: int,
    ):
        """
        Configure GPU control registers for `chunk_idx` (0, 1, 2, ...).
        Pure GPU copy_(), zero allocations, CUDA-Graph safe.
        """
        slot = chunk_idx & 1
        is_full = 1 if chunk_idx >= 1 else 0
        self.vis_write_idx.copy_(self._vis_idx_slots[slot])
        self.act_write_idx.copy_(self._act_idx_slots[slot])
        self.vis_attn_mask.copy_(self._vis_masks[is_full])
        self.act_attn_mask.copy_(self._act_masks[is_full])
        self.start_frame_gpu.fill_(chunk_idx * self.chunk_frames)
