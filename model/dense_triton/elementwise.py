"""Instinct Dense elementwise kernels; no PyTorch or TorchAO dependency."""
import triton
import triton.language as tl


@triton.jit
def cast(X, Y, SIZE: tl.constexpr, BLOCK: tl.constexpr = 256):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    # No `other=...`: masked-out lanes are never stored (same mask), and Triton 3.4
    # cannot implicitly convert an int32 fill to fp8 element types.
    tl.store(Y + i, tl.load(X + i, i < SIZE), i < SIZE)


@triton.jit
def _rms_forward(X, W, Y, R, N: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    x = tl.load(X + row * N + col, col < N, other=0).to(tl.float32)
    w = tl.load(W + col, col < N, other=0).to(tl.float32)
    r = tl.rsqrt(tl.sum(x * x, axis=0) / N + EPS)
    tl.store(Y + row * N + col, x * r * w, col < N)
    tl.store(R + row, r)


@triton.jit
def _rms_backward(X, W, R, DY, DX, PARTIAL_DW, M: tl.constexpr,
                  N: tl.constexpr, GROUPS: tl.constexpr, BLOCK: tl.constexpr):
    group = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    w = tl.load(W + col, col < N, other=0).to(tl.float32)
    dw = tl.full((BLOCK,), 0, tl.float32)
    for base in range(0, M, GROUPS):
        row = base + group
        valid = (col < N) & (row < M)
        x = tl.load(X + row * N + col, valid, other=0).to(tl.float32)
        dy = tl.load(DY + row * N + col, valid, other=0).to(tl.float32)
        r = tl.load(R + row, row < M, other=0)
        xhat = x * r
        dxhat = dy * w
        dot = tl.sum(dxhat * xhat, axis=0) / N
        tl.store(DX + row * N + col, r * (dxhat - xhat * dot), valid)
        dw += dy * xhat
    tl.store(PARTIAL_DW + group * N + col, dw, col < N)


@triton.jit
def _rms_reduce_dw(PARTIAL_DW, DW, N: tl.constexpr, GROUPS: tl.constexpr,
                   BLOCK_G: tl.constexpr, BLOCK_N: tl.constexpr):
    g = tl.arange(0, BLOCK_G)
    col = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    values = tl.load(PARTIAL_DW + g[:, None] * N + col[None, :],
                     (g[:, None] < GROUPS) & (col[None, :] < N), other=0)
    tl.store(DW + col, tl.sum(values, axis=0), col < N)


@triton.jit
def _swiglu_forward(G, U, Y, SIZE: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    g = tl.load(G + offsets, offsets < SIZE, other=0).to(tl.float32)
    u = tl.load(U + offsets, offsets < SIZE, other=0).to(tl.float32)
    sig = 1.0 / (1.0 + tl.exp(-g))
    tl.store(Y + offsets, g * sig * u, offsets < SIZE)


@triton.jit
def _swiglu_backward(G, U, DY, DG, DU, SIZE: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < SIZE
    g = tl.load(G + offsets, mask, other=0).to(tl.float32)
    u = tl.load(U + offsets, mask, other=0).to(tl.float32)
    dy = tl.load(DY + offsets, mask, other=0).to(tl.float32)
    sig = 1.0 / (1.0 + tl.exp(-g))
    tl.store(DG + offsets, dy * u * sig * (1.0 + g * (1.0 - sig)), mask)
    tl.store(DU + offsets, dy * g * sig, mask)


@triton.jit
def add(A, B, OUT, SIZE: tl.constexpr, BLOCK: tl.constexpr = 256):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    a = tl.load(A + i, i < SIZE, other=0).to(tl.float32)
    b = tl.load(B + i, i < SIZE, other=0).to(tl.float32)
    tl.store(OUT + i, a + b, i < SIZE)


@triton.jit
def rotary(X, COS, SIN, Y, SEQ: tl.constexpr, HEADS: tl.constexpr,
           DIM: tl.constexpr, START: tl.constexpr = 0,
           BACKWARD: tl.constexpr = False, BLOCK: tl.constexpr = 128):
    """[batch, sequence, heads, dim], split-half RoPE, including its transpose.

    COS/SIN contain the duplicated half frequencies used by Instinct. Tables
    are provided externally, so existing theta/YaRN tables can also be used.
    """
    row = tl.program_id(0)
    d = tl.arange(0, BLOCK)
    pos = (row // HEADS) % SEQ + START
    other_d = (d + DIM // 2) % DIM
    x = tl.load(X + row * DIM + d, d < DIM, other=0).to(tl.float32)
    other = tl.load(X + row * DIM + other_d, d < DIM, other=0).to(tl.float32)
    cos = tl.load(COS + pos * DIM + d, d < DIM, other=0).to(tl.float32)
    if BACKWARD:
        sin = tl.load(SIN + pos * DIM + other_d, d < DIM, other=0).to(tl.float32)
        sign = tl.where(d < DIM // 2, 1.0, -1.0)
    else:
        sin = tl.load(SIN + pos * DIM + d, d < DIM, other=0).to(tl.float32)
        sign = tl.where(d < DIM // 2, -1.0, 1.0)
    tl.store(Y + row * DIM + d, x * cos + sign * other * sin, d < DIM)


@triton.jit
def embedding(IDS, W, Y, TOKENS: tl.constexpr, DIM: tl.constexpr,
              VOCAB: tl.constexpr, BLOCK: tl.constexpr = 256):
    row = tl.program_id(0)
    d = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    token = tl.load(IDS + row)
    valid = (token >= 0) & (token < VOCAB)
    value = tl.load(W + token * DIM + d, valid & (d < DIM), other=0)
    tl.store(Y + row * DIM + d, value, d < DIM)


@triton.jit
def embedding_backward(IDS, DY, DW, TOKENS: tl.constexpr, DIM: tl.constexpr,
                       VOCAB: tl.constexpr, BLOCK: tl.constexpr = 256):
    """Accumulates into initialized FP32 DW, including an existing tied-head dW.

    Atomic additions handle duplicate token IDs; their order is nondeterministic.
    """
    row = tl.program_id(0)
    d = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    token = tl.load(IDS + row)
    dy = tl.load(DY + row * DIM + d, d < DIM, other=0).to(tl.float32)
    tl.atomic_add(DW + token * DIM + d, dy,
                  (token >= 0) & (token < VOCAB) & (d < DIM), sem="relaxed")


@triton.jit
def cross_entropy(LOGITS, LABELS, LOSSES, VALID, DLOGITS,
                   VOCAB: tl.constexpr, BLOCK: tl.constexpr,
                   STORE_GRAD: tl.constexpr = True):
    """Per-row CE and *unreduced* dlogits; labels must already be shifted.

    Caller divides the gradient and sum(losses) by sum(VALID), excluding -100.
    An all-ignored batch returns zeros here; caller must skip that update.
    """
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    label = tl.load(LABELS + row)
    valid = (label >= 0) & (label < VOCAB)
    if VOCAB <= BLOCK:
        x = tl.load(LOGITS + row * VOCAB + col, col < VOCAB, other=-float("inf")).to(tl.float32)
        m = tl.max(x, 0)
        exp = tl.exp(x - m)
        total = tl.sum(exp, 0)
        target = tl.sum(tl.where(col == label, x, 0), 0)
        loss = tl.where(valid, m + tl.log(total) - target, 0)
        tl.store(LOSSES + row, loss)
        tl.store(VALID + row, valid.to(tl.int32))
        if STORE_GRAD:
            grad = tl.where(valid, exp / total - (col == label).to(tl.float32), 0)
            tl.store(DLOGITS + row * VOCAB + col, grad, col < VOCAB)
    else:
        m = tl.full((), -float("inf"), tl.float32)
        total = tl.full((), 0.0, tl.float32)
        target = tl.full((), 0.0, tl.float32)
        for start in range(0, VOCAB, BLOCK):
            offs = start + col
            mask = offs < VOCAB
            x = tl.load(LOGITS + row * VOCAB + offs, mask, other=-float("inf")).to(tl.float32)
            tile_m = tl.max(x, 0)
            new_m = tl.maximum(m, tile_m)
            total = tl.where(total > 0.0, total * tl.exp(m - new_m), 0.0) + tl.sum(tl.exp(x - new_m), 0)
            m = new_m
            target += tl.sum(tl.where(mask & (offs == label), x, 0.0), 0)
        loss = tl.where(valid, m + tl.log(total) - target, 0.0)
        tl.store(LOSSES + row, loss)
        tl.store(VALID + row, valid.to(tl.int32))
        if STORE_GRAD:
            for start in range(0, VOCAB, BLOCK):
                offs = start + col
                mask = offs < VOCAB
                x = tl.load(LOGITS + row * VOCAB + offs, mask, other=-float("inf")).to(tl.float32)
                grad = tl.where(valid, tl.exp(x - m) / total - (offs == label).to(tl.float32), 0.0)
                tl.store(DLOGITS + row * VOCAB + offs, grad, mask)


@triton.jit
def cross_entropy_scaled(LOGITS, LABELS, LOSSES, DLOGITS, DENOM, G, TEACHER_LP,
                         VOCAB: tl.constexpr, BLOCK: tl.constexpr,
                         STORE_GRAD: tl.constexpr = True,
                         HAS_G: tl.constexpr = False,
                         Z_LOSS_COEF: tl.constexpr = 0.0,
                         HAS_TEACHER_LP: tl.constexpr = False,
                         CAL_ALPHA_MIN: tl.constexpr = 1.0,
                         CAL_BETA: tl.constexpr = 1.5,
                         CAL_MARGIN: tl.constexpr = 0.25):
    """Per-row CE (+ optional logit z-loss & teacher log-prob calibration) and scaled dlogits.

    Safe to alias DLOGITS == LOGITS (in-place) when shapes and dtypes match:
    when VOCAB <= BLOCK all logits are held in registers before writing; when
    VOCAB > BLOCK pass 1 computes (m, total, target) and pass 2 overwrites each
    tile only after loading it.

    When `HAS_TEACHER_LP` is True and `TEACHER_LP[row] <= 0.0` (values > 0 act as a
    missing sentinel falling back to exact standard CE), applies smooth teacher-ceiling
    calibrated CE:
        L_cal = alpha_min * (-s_lp) + ((1 - alpha_min) / beta) * softplus(beta * (t_lp + margin - s_lp))
    whose exact gradient w.r.t. logits is `w * (prob - 1[v == label])`, where
        w = alpha_min + (1 - alpha_min) * sigmoid(beta * (t_lp + margin - s_lp)).
    """
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    label = tl.load(LABELS + row)
    valid = (label >= 0) & (label < VOCAB)
    if VOCAB <= BLOCK:
        x = tl.load(LOGITS + row * VOCAB + col, col < VOCAB, other=-float("inf")).to(tl.float32)
        m = tl.max(x, 0)
        exp = tl.exp(x - m)
        total = tl.sum(exp, 0)
        lse = m + tl.log(total)
        target = tl.sum(tl.where(col == label, x, 0.0), 0)
        ce_loss = lse - target
        if HAS_TEACHER_LP:
            t_lp = tl.load(TEACHER_LP + row).to(tl.float32)
            has_t = t_lp <= 0.0
            s_lp = -ce_loss
            u = CAL_BETA * ((t_lp + CAL_MARGIN) - s_lp)
            abs_u = tl.abs(u)
            exp_neg = tl.exp(-abs_u)
            sp = tl.maximum(u, 0.0) + tl.log(1.0 + exp_neg)
            sig = tl.where(u >= 0.0, 1.0 / (1.0 + exp_neg), exp_neg / (1.0 + exp_neg))
            cal_loss = CAL_ALPHA_MIN * ce_loss + ((1.0 - CAL_ALPHA_MIN) / CAL_BETA) * sp
            loss = tl.where(has_t, cal_loss, ce_loss)
            w = tl.where(has_t, CAL_ALPHA_MIN + (1.0 - CAL_ALPHA_MIN) * sig, 1.0)
        else:
            loss = ce_loss
            w = 1.0
        if Z_LOSS_COEF != 0.0:
            loss = loss + Z_LOSS_COEF * lse * lse
        tl.store(LOSSES + row, tl.where(valid, loss, 0.0))
        if STORE_GRAD:
            scale = (tl.load(G).to(tl.float32) if HAS_G else 1.0) / tl.maximum(tl.load(DENOM).to(tl.float32), 1.0)
            p_coeff = w + (2.0 * Z_LOSS_COEF * lse if Z_LOSS_COEF != 0.0 else 0.0)
            prob_term = (exp / total) * p_coeff
            grad = tl.where(valid, (prob_term - w * (col == label).to(tl.float32)) * scale, 0.0)
            tl.store(DLOGITS + row * VOCAB + col, grad, col < VOCAB)
    else:
        m = tl.full((), -float("inf"), tl.float32)
        total = tl.full((), 0.0, tl.float32)
        target = tl.full((), 0.0, tl.float32)
        for start in range(0, VOCAB, BLOCK):
            offs = start + col
            mask = offs < VOCAB
            x = tl.load(LOGITS + row * VOCAB + offs, mask, other=-float("inf")).to(tl.float32)
            tile_m = tl.max(x, 0)
            new_m = tl.maximum(m, tile_m)
            total = tl.where(total > 0.0, total * tl.exp(m - new_m), 0.0) + tl.sum(tl.exp(x - new_m), 0)
            m = new_m
            target += tl.sum(tl.where(mask & (offs == label), x, 0.0), 0)
        lse = m + tl.log(total)
        ce_loss = lse - target
        if HAS_TEACHER_LP:
            t_lp = tl.load(TEACHER_LP + row).to(tl.float32)
            has_t = t_lp <= 0.0
            s_lp = -ce_loss
            u = CAL_BETA * ((t_lp + CAL_MARGIN) - s_lp)
            abs_u = tl.abs(u)
            exp_neg = tl.exp(-abs_u)
            sp = tl.maximum(u, 0.0) + tl.log(1.0 + exp_neg)
            sig = tl.where(u >= 0.0, 1.0 / (1.0 + exp_neg), exp_neg / (1.0 + exp_neg))
            cal_loss = CAL_ALPHA_MIN * ce_loss + ((1.0 - CAL_ALPHA_MIN) / CAL_BETA) * sp
            loss = tl.where(has_t, cal_loss, ce_loss)
            w = tl.where(has_t, CAL_ALPHA_MIN + (1.0 - CAL_ALPHA_MIN) * sig, 1.0)
        else:
            loss = ce_loss
            w = 1.0
        if Z_LOSS_COEF != 0.0:
            loss = loss + Z_LOSS_COEF * lse * lse
        tl.store(LOSSES + row, tl.where(valid, loss, 0.0))
        if STORE_GRAD:
            scale = (tl.load(G).to(tl.float32) if HAS_G else 1.0) / tl.maximum(tl.load(DENOM).to(tl.float32), 1.0)
            p_scale = (w + (2.0 * Z_LOSS_COEF * lse if Z_LOSS_COEF != 0.0 else 0.0)) / total
            for start in range(0, VOCAB, BLOCK):
                offs = start + col
                mask = offs < VOCAB
                x = tl.load(LOGITS + row * VOCAB + offs, mask, other=-float("inf")).to(tl.float32)
                prob_term = tl.exp(x - m) * p_scale
                grad = tl.where(valid, (prob_term - w * (offs == label).to(tl.float32)) * scale, 0.0)
                tl.store(DLOGITS + row * VOCAB + offs, grad, mask)


@triton.jit
def scale_inplace(X, G, SIZE: tl.constexpr, BLOCK: tl.constexpr = 1024):
    """Multiply tensor X in-place by scalar G[0]."""
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < SIZE
    g = tl.load(G).to(tl.float32)
    x = tl.load(X + i, mask, other=0.0).to(tl.float32)
    tl.store(X + i, x * g, mask)
