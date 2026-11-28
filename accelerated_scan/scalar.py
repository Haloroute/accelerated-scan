import functools
import warnings

import torch
from torch import Tensor
from torch.library import custom_op

import triton
import triton.language as tl


@triton.jit
def combine1(xl, fl, xr, fr):
    """
    First order associative op. See https://www.cs.cmu.edu/~guyb/papers/Ble93.pdf Section 1.4.1
    """
    x = xl * fr + xr
    f = fl * fr
    return x, f


@triton.jit
def forward_scan(
    forget,
    inputs,
    states,
    seqlen,
    BLOCK: tl.constexpr = 2048,
):
    nblocks = tl.cdiv(seqlen, BLOCK)
    bsz, chan = tl.program_id(axis=0), tl.program_id(axis=1)
    sequence_id = tl.num_programs(axis=1) * bsz + chan
    seq_start = sequence_id.to(tl.int64) * seqlen
    idx = tl.arange(0, BLOCK)
    last_idx = tl.full((1,), BLOCK - 1, dtype=tl.int32)
    h0 = tl.zeros((), dtype=tl.float32)

    for block_id in tl.range(0, nblocks):
        t = block_id * BLOCK + idx
        offset = seq_start + t
        mask = t < seqlen

        i = tl.load(inputs + offset, mask=mask, other=0.0).to(tl.float32)
        f = tl.load(forget + offset, mask=mask, other=1.0).to(tl.float32)

        h, f_scan = tl.associative_scan((i, f), axis=0, combine_fn=combine1)

        block_h = tl.sum(tl.gather(h, last_idx, axis=0), axis=0)
        block_f = tl.sum(tl.gather(f_scan, last_idx, axis=0), axis=0)

        h = h + h0 * f_scan
        tl.store(states + offset, h, mask=mask)

        h0 = block_h + h0 * block_f


@triton.jit
def backward_scan(
    forget,
    states,
    d_output,
    d_inputs,
    d_forget,
    seqlen,
    BLOCK: tl.constexpr = 2048,
):
    nblocks = tl.cdiv(seqlen, BLOCK)
    bsz, chan = tl.program_id(axis=0), tl.program_id(axis=1)
    sequence_id = tl.num_programs(axis=1) * bsz + chan
    seq_start = sequence_id.to(tl.int64) * seqlen
    idx = tl.arange(0, BLOCK)
    first_idx = tl.zeros((1,), dtype=tl.int32)
    h0 = tl.zeros((), dtype=tl.float32)

    for block_id in tl.range(0, nblocks):
        reverse_block = nblocks - 1 - block_id
        t = reverse_block * BLOCK + idx
        offset = seq_start + t
        mask = t < seqlen

        do = tl.load(d_output + offset, mask=mask, other=0.0).to(tl.float32)
        shifted_f = tl.load(forget + offset + 1, mask=t < seqlen - 1, other=1.0).to(tl.float32)

        di, f_scan = tl.associative_scan((do, shifted_f), axis=0, combine_fn=combine1, reverse=True)

        block_di = tl.sum(tl.gather(di, first_idx, axis=0), axis=0)
        block_f = tl.sum(tl.gather(f_scan, first_idx, axis=0), axis=0)

        di = di + h0 * f_scan
        tl.store(d_inputs + offset, di, mask=mask)

        shifted_states = tl.load(states + offset - 1, mask=(t > 0) & mask, other=0.0).to(tl.float32)
        tl.store(d_forget + offset, shifted_states * di, mask=mask)

        h0 = block_di + h0 * block_f


# ---------------------------------------------------------------------------
# Specialized high-throughput kernels (hardware-agnostic via @triton.autotune)
# ---------------------------------------------------------------------------

def _prune_short_2d_configs(configs, named_args, **kwargs):
    block_t = kwargs.get("BLOCK_T", named_args.get("BLOCK_T", 512))
    num_seqs = named_args.get("num_seqs", kwargs.get("num_seqs", 1))
    pruned = [
        cfg for cfg in configs
        if cfg.kwargs["BLOCK_C"] * block_t <= 4096
        and (num_seqs > 64 or cfg.kwargs["BLOCK_C"] <= 4)
    ]
    return pruned or configs[:1]


_SHORT_2D_CONFIGS = [
    triton.Config({"BLOCK_C": 1}, num_warps=2),
    triton.Config({"BLOCK_C": 4}, num_warps=2),
    triton.Config({"BLOCK_C": 8}, num_warps=4),
    triton.Config({"BLOCK_C": 16}, num_warps=4),
    triton.Config({"BLOCK_C": 32}, num_warps=4),
    triton.Config({"BLOCK_C": 64}, num_warps=4),
]

_MULTI_1D_CONFIGS = [
    triton.Config({"BLOCK": 512}, num_warps=4),
    triton.Config({"BLOCK": 512}, num_warps=8),
    triton.Config({"BLOCK": 1024}, num_warps=4),
    triton.Config({"BLOCK": 1024}, num_warps=8),
    triton.Config({"BLOCK": 2048}, num_warps=8),
]


@triton.autotune(
    configs=_SHORT_2D_CONFIGS,
    key=["BLOCK_T", "num_seqs_bucket"],
    prune_configs_by={"early_config_prune": _prune_short_2d_configs},
)
@triton.jit
def _fwd_short_2d(
    forget_ptr,
    inputs_ptr,
    states_ptr,
    num_seqs,
    seqlen,
    num_seqs_bucket,
    BLOCK_C: tl.constexpr,
    BLOCK_T: tl.constexpr,
    FULL_T: tl.constexpr,
):
    pid = tl.program_id(0)
    c_offs = pid * BLOCK_C + tl.arange(0, BLOCK_C)
    t_offs = tl.arange(0, BLOCK_T)
    mask_c = c_offs < num_seqs
    if FULL_T:
        mask = mask_c[:, None]
    else:
        mask = mask_c[:, None] & (t_offs[None, :] < seqlen)
    offs = c_offs[:, None].to(tl.int64) * seqlen + t_offs[None, :]
    f = tl.load(forget_ptr + offs, mask=mask, other=1.0).to(tl.float32)
    i = tl.load(inputs_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    h, _ = tl.associative_scan((i, f), axis=1, combine_fn=combine1)
    tl.store(states_ptr + offs, h, mask=mask)


@triton.autotune(
    configs=_SHORT_2D_CONFIGS,
    key=["BLOCK_T", "num_seqs_bucket"],
    prune_configs_by={"early_config_prune": _prune_short_2d_configs},
)
@triton.jit
def _bwd_short_2d(
    forget_ptr,
    states_ptr,
    d_out_ptr,
    d_in_ptr,
    d_f_ptr,
    num_seqs,
    seqlen,
    num_seqs_bucket,
    BLOCK_C: tl.constexpr,
    BLOCK_T: tl.constexpr,
    FULL_T: tl.constexpr,
):
    pid = tl.program_id(0)
    c_offs = pid * BLOCK_C + tl.arange(0, BLOCK_C)
    t_offs = tl.arange(0, BLOCK_T)
    mask_c = c_offs < num_seqs
    if FULL_T:
        mask = mask_c[:, None]
    else:
        mask = mask_c[:, None] & (t_offs[None, :] < seqlen)
    offs = c_offs[:, None].to(tl.int64) * seqlen + t_offs[None, :]

    do = tl.load(d_out_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    f = tl.load(forget_ptr + offs, mask=mask, other=1.0).to(tl.float32)
    s = tl.load(states_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    idx_next = tl.broadcast_to(tl.minimum(t_offs + 1, BLOCK_T - 1)[None, :], (BLOCK_C, BLOCK_T))
    f_next = tl.gather(f, idx_next, axis=1)
    shifted_f = tl.where(t_offs[None, :] < seqlen - 1, f_next, 1.0)

    di, _ = tl.associative_scan((do, shifted_f), axis=1, combine_fn=combine1, reverse=True)
    tl.store(d_in_ptr + offs, di, mask=mask)

    idx_prev = tl.broadcast_to(tl.maximum(t_offs - 1, 0)[None, :], (BLOCK_C, BLOCK_T))
    s_prev = tl.gather(s, idx_prev, axis=1)
    shifted_s = tl.where(t_offs[None, :] > 0, s_prev, 0.0)
    tl.store(d_f_ptr + offs, shifted_s * di, mask=mask)


@triton.jit
def _fwd_single_1d(
    forget_ptr,
    inputs_ptr,
    states_ptr,
    seqlen,
    BLOCK: tl.constexpr,
    FULL: tl.constexpr,
):
    pid = tl.program_id(0)
    idx = tl.arange(0, BLOCK)
    offs = pid.to(tl.int64) * seqlen + idx
    if FULL:
        f = tl.load(forget_ptr + offs).to(tl.float32)
        i = tl.load(inputs_ptr + offs).to(tl.float32)
        h, _ = tl.associative_scan((i, f), axis=0, combine_fn=combine1)
        tl.store(states_ptr + offs, h)
    else:
        mask = idx < seqlen
        f = tl.load(forget_ptr + offs, mask=mask, other=1.0).to(tl.float32)
        i = tl.load(inputs_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        h, _ = tl.associative_scan((i, f), axis=0, combine_fn=combine1)
        tl.store(states_ptr + offs, h, mask=mask)


@triton.jit
def _bwd_single_1d(
    forget_ptr,
    states_ptr,
    d_out_ptr,
    d_in_ptr,
    d_f_ptr,
    seqlen,
    BLOCK: tl.constexpr,
    FULL: tl.constexpr,
):
    pid = tl.program_id(0)
    idx = tl.arange(0, BLOCK)
    offs = pid.to(tl.int64) * seqlen + idx
    idx_next = tl.minimum(idx + 1, BLOCK - 1)
    idx_prev = tl.maximum(idx - 1, 0)
    if FULL:
        do = tl.load(d_out_ptr + offs).to(tl.float32)
        f = tl.load(forget_ptr + offs).to(tl.float32)
        s = tl.load(states_ptr + offs).to(tl.float32)
        sf = tl.where(idx < seqlen - 1, tl.gather(f, idx_next, axis=0), 1.0)
        di, _ = tl.associative_scan((do, sf), axis=0, combine_fn=combine1, reverse=True)
        tl.store(d_in_ptr + offs, di)
        ss = tl.where(idx > 0, tl.gather(s, idx_prev, axis=0), 0.0)
        tl.store(d_f_ptr + offs, ss * di)
    else:
        mask = idx < seqlen
        do = tl.load(d_out_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        f = tl.load(forget_ptr + offs, mask=mask, other=1.0).to(tl.float32)
        s = tl.load(states_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        sf = tl.where(idx < seqlen - 1, tl.gather(f, idx_next, axis=0), 1.0)
        di, _ = tl.associative_scan((do, sf), axis=0, combine_fn=combine1, reverse=True)
        tl.store(d_in_ptr + offs, di, mask=mask)
        ss = tl.where(idx > 0, tl.gather(s, idx_prev, axis=0), 0.0)
        tl.store(d_f_ptr + offs, ss * di, mask=mask)


@triton.autotune(
    configs=_MULTI_1D_CONFIGS,
    key=["seqlen_bucket", "num_seqs_bucket"],
)
@triton.jit
def _fwd_multi_1d(
    forget_ptr,
    inputs_ptr,
    states_ptr,
    seqlen,
    seqlen_bucket,
    num_seqs_bucket,
    BLOCK: tl.constexpr,
    VEC: tl.constexpr,
):
    pid = tl.program_id(0)
    seq_start = pid.to(tl.int64) * seqlen
    head_pad = (seq_start & (VEC - 1)).to(tl.int32)
    aligned_start = tl.multiple_of(seq_start - head_pad, VEC)
    total_elems = head_pad + seqlen
    idx = tl.arange(0, BLOCK)
    last_idx = tl.full((1,), BLOCK - 1, dtype=tl.int32)

    h0 = tl.zeros((), dtype=tl.float32)
    n_full = total_elems // BLOCK

    if head_pad == 0:
        for b in tl.range(0, n_full):
            offs = aligned_start + b * BLOCK + idx
            f = tl.load(forget_ptr + offs).to(tl.float32)
            i = tl.load(inputs_ptr + offs).to(tl.float32)
            h, f_scan = tl.associative_scan((i, f), axis=0, combine_fn=combine1)
            bh = tl.sum(tl.gather(h, last_idx, axis=0), axis=0)
            bf = tl.sum(tl.gather(f_scan, last_idx, axis=0), axis=0)
            tl.store(states_ptr + offs, h + h0 * f_scan)
            h0 = bh + h0 * bf
    else:
        if n_full > 0:
            offs0 = aligned_start + idx
            mask0 = idx >= head_pad
            f = tl.load(forget_ptr + offs0, mask=mask0, other=1.0).to(tl.float32)
            i = tl.load(inputs_ptr + offs0, mask=mask0, other=0.0).to(tl.float32)
            h, f_scan = tl.associative_scan((i, f), axis=0, combine_fn=combine1)
            bh = tl.sum(tl.gather(h, last_idx, axis=0), axis=0)
            bf = tl.sum(tl.gather(f_scan, last_idx, axis=0), axis=0)
            tl.store(states_ptr + offs0, h, mask=mask0)
            h0 = bh
            for b in tl.range(1, n_full):
                offs = aligned_start + b * BLOCK + idx
                f = tl.load(forget_ptr + offs).to(tl.float32)
                i = tl.load(inputs_ptr + offs).to(tl.float32)
                h, f_scan = tl.associative_scan((i, f), axis=0, combine_fn=combine1)
                bh = tl.sum(tl.gather(h, last_idx, axis=0), axis=0)
                bf = tl.sum(tl.gather(f_scan, last_idx, axis=0), axis=0)
                tl.store(states_ptr + offs, h + h0 * f_scan)
                h0 = bh + h0 * bf

    rem = total_elems % BLOCK
    if rem > 0:
        g = n_full * BLOCK + idx
        offs = aligned_start + g
        mask = (g >= head_pad) & (g < total_elems)
        f = tl.load(forget_ptr + offs, mask=mask, other=1.0).to(tl.float32)
        i = tl.load(inputs_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        h, f_scan = tl.associative_scan((i, f), axis=0, combine_fn=combine1)
        tl.store(states_ptr + offs, h + h0 * f_scan, mask=mask)


@triton.autotune(
    configs=_MULTI_1D_CONFIGS,
    key=["seqlen_bucket", "num_seqs_bucket"],
)
@triton.jit
def _bwd_multi_1d(
    forget_ptr,
    states_ptr,
    d_out_ptr,
    d_in_ptr,
    d_f_ptr,
    seqlen,
    seqlen_bucket,
    num_seqs_bucket,
    BLOCK: tl.constexpr,
    VEC: tl.constexpr,
):
    pid = tl.program_id(0)
    seq_start = pid.to(tl.int64) * seqlen
    head_pad = (seq_start & (VEC - 1)).to(tl.int32)
    aligned_start = tl.multiple_of(seq_start - head_pad, VEC)
    total_elems = head_pad + seqlen

    idx = tl.arange(0, BLOCK)
    idx_next = tl.minimum(idx + 1, BLOCK - 1)
    idx_prev = tl.maximum(idx - 1, 0)
    first_idx = tl.zeros((1,), dtype=tl.int32)
    nblocks = tl.cdiv(total_elems, BLOCK)

    h0 = tl.zeros((), dtype=tl.float32)

    # Tail block (reverse block nblocks - 1)
    tail_start = (nblocks - 1) * BLOCK
    g = tail_start + idx
    offs = aligned_start + g
    mask = (g >= head_pad) & (g < total_elems)
    do = tl.load(d_out_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    f = tl.load(forget_ptr + offs, mask=mask, other=1.0).to(tl.float32)
    s = tl.load(states_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    f0 = tl.sum(tl.gather(f, first_idx, axis=0), axis=0)
    sf = tl.where(g < total_elems - 1, tl.gather(f, idx_next, axis=0), 1.0)
    di, f_scan = tl.associative_scan((do, sf), axis=0, combine_fn=combine1, reverse=True)
    b_di = tl.sum(tl.gather(di, first_idx, axis=0), axis=0)
    b_f = tl.sum(tl.gather(f_scan, first_idx, axis=0), axis=0)
    di = di + h0 * f_scan
    tl.store(d_in_ptr + offs, di, mask=mask)
    s_prev_elem = tl.load(states_ptr + aligned_start + tail_start - 1, mask=(tail_start > head_pad), other=0.0).to(tl.float32)
    ss = tl.where(idx > 0, tl.gather(s, idx_prev, axis=0), s_prev_elem)
    tl.store(d_f_ptr + offs, ss * di, mask=mask)
    h0 = b_di + h0 * b_f
    prev_f0 = f0

    # Full interior blocks
    last_full = 1 if head_pad > 0 else 0
    for block_id in tl.range(1, nblocks - last_full):
        rev = nblocks - 1 - block_id
        blk_start = rev * BLOCK
        offs = aligned_start + blk_start + idx
        do = tl.load(d_out_ptr + offs).to(tl.float32)
        f = tl.load(forget_ptr + offs).to(tl.float32)
        s = tl.load(states_ptr + offs).to(tl.float32)
        f0 = tl.sum(tl.gather(f, first_idx, axis=0), axis=0)
        sf = tl.where(idx < BLOCK - 1, tl.gather(f, idx_next, axis=0), prev_f0)
        di, f_scan = tl.associative_scan((do, sf), axis=0, combine_fn=combine1, reverse=True)
        b_di = tl.sum(tl.gather(di, first_idx, axis=0), axis=0)
        b_f = tl.sum(tl.gather(f_scan, first_idx, axis=0), axis=0)
        di = di + h0 * f_scan
        tl.store(d_in_ptr + offs, di)
        s_prev_elem = tl.load(states_ptr + aligned_start + blk_start - 1, mask=(blk_start > head_pad), other=0.0).to(tl.float32)
        ss = tl.where(idx > 0, tl.gather(s, idx_prev, axis=0), s_prev_elem)
        tl.store(d_f_ptr + offs, ss * di)
        h0 = b_di + h0 * b_f
        prev_f0 = f0

    if (head_pad > 0) & (nblocks > 1):
        offs0 = aligned_start + idx
        mask0 = idx >= head_pad
        do = tl.load(d_out_ptr + offs0, mask=mask0, other=0.0).to(tl.float32)
        f = tl.load(forget_ptr + offs0, mask=mask0, other=1.0).to(tl.float32)
        s = tl.load(states_ptr + offs0, mask=mask0, other=0.0).to(tl.float32)
        sf = tl.where(idx < BLOCK - 1, tl.gather(f, idx_next, axis=0), prev_f0)
        di, f_scan = tl.associative_scan((do, sf), axis=0, combine_fn=combine1, reverse=True)
        di = di + h0 * f_scan
        tl.store(d_in_ptr + offs0, di, mask=mask0)
        ss = tl.where(idx > head_pad, tl.gather(s, idx_prev, axis=0), 0.0)
        tl.store(d_f_ptr + offs0, ss * di, mask=mask0)


@triton.jit
def _fwd_decoupled(
    forget_ptr,
    inputs_ptr,
    states_ptr,
    counters_ptr,
    status_ptr,
    agg_x_ptr,
    agg_f_ptr,
    incl_x_ptr,
    seqlen,
    n_tiles,
    BLOCK: tl.constexpr,
):
    seq_id = tl.program_id(1)
    tile_id = tl.atomic_add(counters_ptr + seq_id, 1, sem="relaxed", scope="gpu")
    base_slot = seq_id.to(tl.int64) * n_tiles
    slot = base_slot + tile_id

    seq_start = seq_id.to(tl.int64) * seqlen
    idx = tl.arange(0, BLOCK)
    t = tile_id.to(tl.int64) * BLOCK + idx
    offs = seq_start + t
    mask = t < seqlen

    if tile_id < n_tiles - 1:
        f = tl.load(forget_ptr + offs).to(tl.float32)
        i = tl.load(inputs_ptr + offs).to(tl.float32)
    else:
        f = tl.load(forget_ptr + offs, mask=mask, other=1.0).to(tl.float32)
        i = tl.load(inputs_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    h, f_scan = tl.associative_scan((i, f), axis=0, combine_fn=combine1)

    last_idx = tl.full((1,), BLOCK - 1, dtype=tl.int32)
    agg_x = tl.sum(tl.gather(h, last_idx, axis=0), axis=0)
    agg_f = tl.sum(tl.gather(f_scan, last_idx, axis=0), axis=0)

    h0 = tl.zeros((), dtype=tl.float32)
    if tile_id == 0:
        if n_tiles > 1:
            tl.store(incl_x_ptr + slot, agg_x)
            tl.atomic_xchg(status_ptr + slot, 2, sem="release", scope="gpu")
    else:
        if tile_id < n_tiles - 1:
            tl.store(agg_x_ptr + slot, agg_x)
            tl.store(agg_f_ptr + slot, agg_f)
            tl.atomic_xchg(status_ptr + slot, 1, sem="release", scope="gpu")

        lb_x = tl.zeros((), dtype=tl.float32)
        lb_f = tl.full((), 1.0, dtype=tl.float32)
        j = tile_id - 1
        done = 0
        while (j >= 0) & (done == 0):
            st = tl.atomic_add(status_ptr + base_slot + j, 0, sem="acquire", scope="gpu")
            while st == 0:
                st = tl.atomic_add(status_ptr + base_slot + j, 0, sem="acquire", scope="gpu")
            if st == 2:
                pred_incl = tl.load(incl_x_ptr + base_slot + j, cache_modifier=".cg")
                h0 = pred_incl * lb_f + lb_x
                done = 1
            else:
                p_x = tl.load(agg_x_ptr + base_slot + j, cache_modifier=".cg")
                p_f = tl.load(agg_f_ptr + base_slot + j, cache_modifier=".cg")
                lb_x = p_x * lb_f + lb_x
                lb_f = p_f * lb_f
                j -= 1
        if tile_id < n_tiles - 1:
            tl.store(incl_x_ptr + slot, h0 * agg_f + agg_x)
            tl.atomic_xchg(status_ptr + slot, 2, sem="release", scope="gpu")

    h_out = h + h0 * f_scan
    if tile_id < n_tiles - 1:
        tl.store(states_ptr + offs, h_out)
    else:
        tl.store(states_ptr + offs, h_out, mask=mask)


@triton.jit
def _bwd_decoupled(
    forget_ptr,
    states_ptr,
    d_out_ptr,
    d_in_ptr,
    d_f_ptr,
    counters_ptr,
    status_ptr,
    agg_x_ptr,
    agg_f_ptr,
    incl_x_ptr,
    seqlen,
    n_tiles,
    BLOCK: tl.constexpr,
):
    seq_id = tl.program_id(1)
    tile_id = tl.atomic_add(counters_ptr + seq_id, 1, sem="relaxed", scope="gpu")
    base_slot = seq_id.to(tl.int64) * n_tiles
    slot = base_slot + tile_id

    rev_tile = n_tiles - 1 - tile_id
    seq_start = seq_id.to(tl.int64) * seqlen
    idx = tl.arange(0, BLOCK)
    idx_next = tl.minimum(idx + 1, BLOCK - 1)
    idx_prev = tl.maximum(idx - 1, 0)
    first_idx = tl.zeros((1,), dtype=tl.int32)

    blk_start = rev_tile.to(tl.int64) * BLOCK
    t = blk_start + idx
    offs = seq_start + t
    mask = t < seqlen

    if tile_id > 0:
        do = tl.load(d_out_ptr + offs).to(tl.float32)
        f = tl.load(forget_ptr + offs).to(tl.float32)
        s = tl.load(states_ptr + offs).to(tl.float32)
        f_next_blk = tl.load(forget_ptr + seq_start + blk_start + BLOCK).to(tl.float32)
        sf = tl.where(idx < BLOCK - 1, tl.gather(f, idx_next, axis=0), f_next_blk)
    else:
        do = tl.load(d_out_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        f = tl.load(forget_ptr + offs, mask=mask, other=1.0).to(tl.float32)
        s = tl.load(states_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        sf = tl.where(t < seqlen - 1, tl.gather(f, idx_next, axis=0), 1.0)

    di, f_scan = tl.associative_scan((do, sf), axis=0, combine_fn=combine1, reverse=True)
    agg_x = tl.sum(tl.gather(di, first_idx, axis=0), axis=0)
    agg_f = tl.sum(tl.gather(f_scan, first_idx, axis=0), axis=0)

    h0 = tl.zeros((), dtype=tl.float32)
    if tile_id == 0:
        if n_tiles > 1:
            tl.store(incl_x_ptr + slot, agg_x)
            tl.atomic_xchg(status_ptr + slot, 2, sem="release", scope="gpu")
    else:
        if tile_id < n_tiles - 1:
            tl.store(agg_x_ptr + slot, agg_x)
            tl.store(agg_f_ptr + slot, agg_f)
            tl.atomic_xchg(status_ptr + slot, 1, sem="release", scope="gpu")

        lb_x = tl.zeros((), dtype=tl.float32)
        lb_f = tl.full((), 1.0, dtype=tl.float32)
        j = tile_id - 1
        done = 0
        while (j >= 0) & (done == 0):
            st = tl.atomic_add(status_ptr + base_slot + j, 0, sem="acquire", scope="gpu")
            while st == 0:
                st = tl.atomic_add(status_ptr + base_slot + j, 0, sem="acquire", scope="gpu")
            if st == 2:
                pred_incl = tl.load(incl_x_ptr + base_slot + j, cache_modifier=".cg")
                h0 = pred_incl * lb_f + lb_x
                done = 1
            else:
                p_x = tl.load(agg_x_ptr + base_slot + j, cache_modifier=".cg")
                p_f = tl.load(agg_f_ptr + base_slot + j, cache_modifier=".cg")
                lb_x = p_x * lb_f + lb_x
                lb_f = p_f * lb_f
                j -= 1
        if tile_id < n_tiles - 1:
            tl.store(incl_x_ptr + slot, h0 * agg_f + agg_x)
            tl.atomic_xchg(status_ptr + slot, 2, sem="release", scope="gpu")

    di_out = di + h0 * f_scan
    s_prev_elem = tl.load(states_ptr + seq_start + blk_start - 1, mask=(blk_start > 0), other=0.0).to(tl.float32)
    ss = tl.where(idx > 0, tl.gather(s, idx_prev, axis=0), s_prev_elem)
    df_out = ss * di_out
    if tile_id > 0:
        tl.store(d_in_ptr + offs, di_out)
        tl.store(d_f_ptr + offs, df_out)
    else:
        tl.store(d_in_ptr + offs, di_out, mask=mask)
        tl.store(d_f_ptr + offs, df_out, mask=mask)


# ---------------------------------------------------------------------------
# Host dispatch helpers
# ---------------------------------------------------------------------------

@functools.lru_cache(maxsize=16)
def _get_sm_count(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


_WARNED_BF16_DEVICES: set[int] = set()


def _maybe_warn_bf16(tensor: Tensor) -> None:
    if tensor.dtype != torch.bfloat16:
        return
    dev_idx = tensor.device.index or 0
    if dev_idx not in _WARNED_BF16_DEVICES:
        major, _ = torch.cuda.get_device_capability(dev_idx)
        if major < 8:
            _WARNED_BF16_DEVICES.add(dev_idx)
            warnings.warn(
                f"bfloat16 on CUDA device {dev_idx} (SM {major}.x < 8.0) uses software emulation.",
                UserWarning,
                stacklevel=3,
            )


def _num_seqs_bucket(num_seqs: int) -> int:
    if num_seqs <= 64:
        return 64
    if num_seqs <= 1024:
        return 1024
    return 8192


def _seqlen_bucket(seqlen: int) -> int:
    if seqlen <= 4096:
        return 4096
    if seqlen <= 16384:
        return 16384
    return 65536


def _use_decoupled(num_seqs: int, seqlen: int, device_index: int) -> bool:
    sm_count = _get_sm_count(device_index)
    if num_seqs < 4 * sm_count and seqlen > 4096:
        return True
    if num_seqs <= 512 and seqlen >= 65536:
        return True
    return False


def _validate_inputs(a: Tensor, b: Tensor, c: Tensor | None = None) -> None:
    torch._check(a.ndim == 3)
    torch._check(a.shape == b.shape)
    torch._check(a.device == b.device)
    torch._check(a.is_cuda)
    torch._check(b.is_cuda)
    torch._check(a.dtype == b.dtype)
    if c is not None:
        torch._check(a.shape == c.shape)
        torch._check(a.device == c.device)
        torch._check(c.is_cuda)
        torch._check(a.dtype == c.dtype)


@custom_op("accelerated_scan::scalar_forward", mutates_args=())
def scalar_forward(forget: Tensor, inputs: Tensor) -> Tensor:
    _validate_inputs(forget, inputs)

    B, C, T = forget.shape
    forget = forget.contiguous()
    inputs = inputs.contiguous()

    if B == 0 or C == 0 or T == 0:
        return torch.empty_like(inputs, memory_format=torch.contiguous_format)
    if T == 1:
        return inputs.clone()

    states = torch.empty_like(inputs)
    num_seqs = B * C
    is_fp32 = forget.dtype == torch.float32
    _maybe_warn_bf16(forget)

    if T <= 512:
        block_t = triton.next_power_of_2(max(T, 16))
        grid = lambda meta: (triton.cdiv(num_seqs, meta["BLOCK_C"]),)
        _fwd_short_2d[grid](
            forget, inputs, states, num_seqs, T, _num_seqs_bucket(num_seqs),
            BLOCK_T=block_t, FULL_T=(T == block_t),
            enable_fp_fusion=False,
        )
    elif T <= 2048 and (T & (T - 1)) == 0:
        _fwd_single_1d[(num_seqs,)](
            forget, inputs, states, T,
            BLOCK=T, FULL=True,
            num_warps=16, enable_fp_fusion=False,
        )
    elif 2048 < T <= 4096 and num_seqs < 4 * _get_sm_count(forget.device.index or 0):
        _fwd_single_1d[(num_seqs,)](
            forget, inputs, states, T,
            BLOCK=4096, FULL=(T == 4096),
            num_warps=16, enable_fp_fusion=False,
        )
    elif _use_decoupled(num_seqs, T, forget.device.index or 0):
        if num_seqs <= 64:
            block = 4096 if T >= 16384 else 2048
        else:
            block = 1024 if T <= 65536 else 2048
        n_tiles = triton.cdiv(T, block)
        ctrl = torch.zeros((num_seqs + num_seqs * n_tiles,), device=forget.device, dtype=torch.int32)
        buf = torch.empty((3, num_seqs * n_tiles), device=forget.device, dtype=torch.float32)
        _fwd_decoupled[(n_tiles, num_seqs)](
            forget, inputs, states,
            ctrl, ctrl[num_seqs:], buf[0], buf[1], buf[2],
            T, n_tiles, BLOCK=block, num_warps=8, enable_fp_fusion=False,
        )
    else:
        vec = 4 if is_fp32 else 8
        aligned16 = (
            (forget.data_ptr() % 16 == 0)
            and (inputs.data_ptr() % 16 == 0)
            and (states.data_ptr() % 16 == 0)
        )
        _fwd_multi_1d[(num_seqs,)](
            forget, inputs, states, T, _seqlen_bucket(T), _num_seqs_bucket(num_seqs),
            VEC=(vec if aligned16 else 1),
            enable_fp_fusion=False,
        )

    return states


@scalar_forward.register_fake
def _(forget: Tensor, inputs: Tensor) -> Tensor:
    _validate_inputs(forget, inputs)
    return torch.empty_like(inputs, memory_format=torch.contiguous_format)


# backward scan is a padded reverse scan
# See https://arxiv.org/abs/1709.04057 Section 2.2
@custom_op("accelerated_scan::scalar_backward", mutates_args=())
def scalar_backward(states: Tensor, forget: Tensor, d_output: Tensor) -> tuple[Tensor, Tensor]:
    _validate_inputs(states, forget, d_output)

    B, C, T = states.shape
    d_output = d_output.contiguous()
    states = states.contiguous()
    forget = forget.contiguous()

    if B == 0 or C == 0 or T == 0:
        return (
            torch.empty_like(forget, memory_format=torch.contiguous_format),
            torch.empty_like(states, memory_format=torch.contiguous_format),
        )
    if T == 1:
        return torch.zeros_like(forget), d_output.clone()

    d_forget = torch.empty_like(forget)
    d_inputs = torch.empty_like(states)
    num_seqs = B * C
    is_fp32 = states.dtype == torch.float32
    _maybe_warn_bf16(states)

    if T <= 512:
        block_t = triton.next_power_of_2(max(T, 16))
        grid = lambda meta: (triton.cdiv(num_seqs, meta["BLOCK_C"]),)
        _bwd_short_2d[grid](
            forget, states, d_output, d_inputs, d_forget, num_seqs, T, _num_seqs_bucket(num_seqs),
            BLOCK_T=block_t, FULL_T=(T == block_t),
            enable_fp_fusion=False,
        )
    elif T <= 2048:
        block = 1024 if T <= 1024 else 2048
        _bwd_single_1d[(num_seqs,)](
            forget, states, d_output, d_inputs, d_forget, T,
            BLOCK=block, FULL=(T == block),
            num_warps=8, enable_fp_fusion=False,
        )
    elif 2048 < T <= 4096 and num_seqs < 4 * _get_sm_count(states.device.index or 0):
        _bwd_single_1d[(num_seqs,)](
            forget, states, d_output, d_inputs, d_forget, T,
            BLOCK=4096, FULL=(T == 4096),
            num_warps=8, enable_fp_fusion=False,
        )
    elif _use_decoupled(num_seqs, T, states.device.index or 0):
        block = 2048 if num_seqs <= 64 else 1024
        n_tiles = triton.cdiv(T, block)
        ctrl = torch.zeros((num_seqs + num_seqs * n_tiles,), device=states.device, dtype=torch.int32)
        buf = torch.empty((3, num_seqs * n_tiles), device=states.device, dtype=torch.float32)
        _bwd_decoupled[(n_tiles, num_seqs)](
            forget, states, d_output, d_inputs, d_forget,
            ctrl, ctrl[num_seqs:], buf[0], buf[1], buf[2],
            T, n_tiles, BLOCK=block, num_warps=8, enable_fp_fusion=False,
        )
    else:
        vec = 4 if is_fp32 else 8
        aligned16 = (
            (forget.data_ptr() % 16 == 0)
            and (states.data_ptr() % 16 == 0)
            and (d_output.data_ptr() % 16 == 0)
            and (d_inputs.data_ptr() % 16 == 0)
            and (d_forget.data_ptr() % 16 == 0)
        )
        _bwd_multi_1d[(num_seqs,)](
            forget, states, d_output, d_inputs, d_forget, T, _seqlen_bucket(T), _num_seqs_bucket(num_seqs),
            VEC=(vec if aligned16 else 1),
            enable_fp_fusion=False,
        )

    return d_forget, d_inputs


@scalar_backward.register_fake
def _(states: Tensor, forget: Tensor, d_output: Tensor) -> tuple[Tensor, Tensor]:
    _validate_inputs(states, forget, d_output)
    return (
        torch.empty_like(forget, memory_format=torch.contiguous_format),
        torch.empty_like(states, memory_format=torch.contiguous_format),
    )


def _setup_context(ctx, inputs, output):
    forget, _inputs = inputs
    ctx.save_for_backward(output, forget)


def _backward(ctx, d_output):
    states, forget = ctx.saved_tensors
    return scalar_backward(states, forget, d_output)


scalar_forward.register_autograd(_backward, setup_context=_setup_context)


def scan(forget, inputs):
    """Solve a first-order recurrence relation:

    .. math::
        x_t = a_t x_{t-1} + b_t

    where :math:`a_t` ("forget") and :math:`b_t` ("inputs") are sequences of vectors.

    Arguments:
        forget (torch.Tensor): shape (B, C, T), must be contiguous.  T can be any length.
        inputs (torch.Tensor): shape (B, C, T), must be contiguous.

    Returns:
        (torch.Tensor): same shape as inputs
    """
    return scalar_forward(forget, inputs)
