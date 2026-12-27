"""Inference-only fused kernels shared across native model layers.

Compile stable numerical kernels, leaving streaming, cache growth and Python
control flow outside Dynamo. Parameters/state_dict and training remain intact.

Mode ``full`` additionally compiles the whole Transformer trunk with dynamic
shapes and warms up the prefill and decode graphs at load time. CUDA graphs
(``reduce-overhead``) are deliberately NOT used: the decode loop grows the KV
cache with ``torch.cat`` every step, which cannot be captured.
"""
import os
import sys
import torch
import torch.nn.functional as F
from torch import nn

from model.grouped_mm import inference_backend
from model.moe_dispatch import refresh_inference_stacks
from model.static_cache import STATIC_CACHE_INITIAL_DECODE_TOKENS

# Warm only the initial decode bucket.  The output limit is preserved by
# growing to larger buckets if a response actually reaches this headroom.
WARMUP_MAX_NEW_TOKENS = STATIC_CACHE_INITIAL_DECODE_TOKENS


def rms_kernel(x, weight, eps):
    value = x.float()
    return (weight * (value * torch.rsqrt(value.square().mean(-1, keepdim=True) + eps))).to(x.dtype)


def swiglu_kernel(gate, up):
    return F.silu(gate) * up


class FusedKernel:
    def __init__(self, function, compiler=None):
        self.function = function
        self.compiler = compiler or torch.compile
        self.compiled = None
        self.failed = False

    def __call__(self, *args):
        if not self.failed:
            try:
                if self.compiled is None:
                    self.compiled = self.compiler(self.function, fullgraph=True, dynamic=True)
                return self.compiled(*args)
            except torch.cuda.OutOfMemoryError:
                raise
            except Exception as exc:
                self.failed = True
                self.compiled = None
                print(f'[Inference] {self.function.__name__} compile unavailable; using eager: {type(exc).__name__}: {str(exc)[:200]}', flush=True)
        return self.function(*args)


def select_inference_dtype(device: str) -> torch.dtype:
    """BF16 on Ampere+ CUDA GPUs, FP16 elsewhere (the previous default).

    MoE decode needs BF16 weights to stay on the grouped-GEMM expert path:
    FP16 silently falls back to the per-expert loop, which synchronizes with
    the host once per expert per decoded token.
    """
    if device.startswith("cuda") and torch.cuda.get_device_capability(device)[0] >= 8:
        return torch.bfloat16
    return torch.float16


class CompiledTrunk(nn.Module):
    """Whole-trunk torch.compile wrapper that keeps diagnostic hooks eager.

    Per-call Python callbacks (the chat logit-lens ``layer_callback`` closures,
    ``exit_check_fn``) re-key Dynamo's guards and would burn the recompile
    limit; ``return_intermediate`` changes the output structure outright.
    Those calls fall back to the original module; normal generation stays on
    the compiled path. ``forward`` itself is compiler-disabled so Dynamo only
    ever traces the wrapped InstinctModel, never this dispatch branch.
    """

    _EAGER_KWARGS = ("layer_callback", "exit_check_fn", "return_intermediate")

    def __init__(self, compiled, original):
        super().__init__()
        self.compiled = compiled
        self.original = original

    @torch.compiler.disable
    def forward(self, *args, **kwargs):
        if any(key in kwargs for key in self._EAGER_KWARGS):
            return self.original(*args, **kwargs)
        return self.compiled(*args, **kwargs)


def _trunk_compile_eligible(config) -> bool:
    """Full-trunk compilation is only validated on the standard topology."""
    return (
        getattr(config, "model_architecture", "standard") == "standard"
        and getattr(config, "residual_type", "standard") == "standard"
    )


def warmup_decode(model):
    """Compile the decode step at load time, and record its CUDA graph.

    The prompt shape is deliberately left to the first real call. It is dynamic in
    length, and Inductor re-specializes for short prompts (a 16-token prompt and a
    256-token one compile separately, ~90 s each on the 512-dim MoE), so warming a
    fake prompt only adds compiles the session never reuses.
    """
    device = next(model.parameters()).device
    vocab = getattr(model.config, "vocab_size", 6400)
    prompt = torch.randint(3, max(vocab - 100, 4), (1, 1), device=device)
    with torch.inference_mode():
        state = model._decode_state_for(prompt, None, WARMUP_MAX_NEW_TOKENS,
                                       use_cache=True, early_exit=False, kwargs={})
        if state is None:
            return
        forward_kwargs = {'logits_to_keep': 1}
        state.step_ids.fill_(int(prompt[0, 0]))
        state.step_position.fill_(0)
        model(state.step_ids, None, state.cache, use_cache=True,
              position_ids=state.step_position, **forward_kwargs)
        if state.graph is None and not state.capture_failed:
            recorded = model._capture_decode_step(state.cache, state.step_ids,
                                                  state.step_position, forward_kwargs)
            if recorded is None:
                state.capture_failed = True
            else:
                state.graph = recorded


def _compile_model_trunk(model, mode='full') -> bool:
    """Compile the Transformer trunk; restore the eager module on any failure.

    ``reduce-overhead`` captures the compiled trunk as a CUDA graph. That is only
    viable because generation now writes into a fixed-shape KV cache: a graph
    that grows with ``torch.cat`` every step would need a fresh capture per
    length. Prompt shapes stay symbolic, so Inductor is told to skip capturing
    them instead of accumulating one pool per prompt length.
    """
    original = model.model
    compile_kwargs = {'dynamic': True}
    if mode == 'reduce-overhead':
        compile_kwargs['mode'] = 'reduce-overhead'
        torch._inductor.config.triton.cudagraph_skip_dynamic_graphs = True
    try:
        model.model = CompiledTrunk(torch.compile(original, **compile_kwargs), original)
        warmup_decode(model)
        return True
    except Exception as exc:
        model.model = original
        print(f"[Inference] full-trunk compile unavailable "
              f"({type(exc).__name__}: {str(exc)[:160]}); using fused kernels only.",
              flush=True)
        return False


def _prime_traced_path(model):
    """Settle one-time probes that would otherwise break the compiled graph.

    Both the flash-attn probe and the RoPE-cache check run inside the traced
    trunk: the failed import breaks the graph once per attention layer, and the
    tensor-conditioned cache check breaks it once per forward. Doing them eagerly
    keeps the graph whole, which is what the MoE decode path needs.
    """
    from model.flash_attn_4 import resolve_flash_attn

    resolve_flash_attn()
    trunk = getattr(model.model, "original", model.model)
    ensure = getattr(trunk, "ensure_rope_caches", None)
    if ensure is not None:
        ensure()


def _trunk_compute_dtype(model) -> torch.dtype:
    """Return the hidden Linear projection dtype (handles mixed FP32-embed / BF16-trunk RLVR)."""
    trunk = getattr(model, 'model', None)
    trunk = getattr(trunk, 'original', trunk)
    layers = getattr(trunk, 'layers', None)
    if layers:
        attn = getattr(layers[0], 'self_attn', None)
        q_proj = getattr(attn, 'q_proj', None)
        if q_proj is not None and getattr(q_proj, 'weight', None) is not None:
            return q_proj.weight.dtype
    return next(model.parameters()).dtype


def install_fused_decode_projections(model) -> tuple[int, int]:
    """Preallocate packed QKV and Gate+Up weight buffers for eval/decode GEMM fusion.

    Only plain bias-free nn.Linear projections with matching dtypes are packed;
    LoRA/FP8 wrappers are skipped automatically. In mixed-precision training
    (FP32 embeddings/LM head with BF16/FP16 hidden trunk), also preallocates
    BF16/FP16 decode copies of embed_tokens/lm_head (shared when tied) so eval
    decode avoids per-token FP32->BF16 casts. Training always uses the original
    nn.Linear/nn.Embedding modules. Call ``refresh_fused_decode_projections(model)``
    after any in-place weight update (e.g. RLVR optimizer.step) to copy new
    weights into the same GPU addresses without invalidating captured CUDA graphs.
    """
    qkv_count = gate_up_count = 0
    # Routed MoE experts using grouped-MM stacks never read _fused_gate_up_w;
    # skipping them avoids duplicating all routed gate/up weights in VRAM while
    # keeping shared_expert fused.
    skip_routed_ff_ids = set()
    for module in model.modules():
        if (type(module).__name__ == 'MOEFeedForward'
                and getattr(module, '_inference_backend', None) in ('native', 'triton')):
            for expert in module.experts:
                skip_routed_ff_ids.add(id(expert))
    for module in model.modules():
        tname = type(module).__name__
        if tname == 'Attention' and type(module).__module__.startswith('model.model_instinct'):
            q, k, v = module.q_proj, module.k_proj, module.v_proj
            if (type(q) is nn.Linear and type(k) is nn.Linear and type(v) is nn.Linear
                    and q.bias is None and k.bias is None and v.bias is None
                    and q.weight.dtype == k.weight.dtype == v.weight.dtype):
                with torch.inference_mode(False), torch.no_grad():
                    module._fused_qkv_w = torch.cat(
                        (q.weight.detach(), k.weight.detach(), v.weight.detach()), dim=0
                    ).contiguous().clone()
                    module._fused_qkv_splits = (q.weight.shape[0], k.weight.shape[0], v.weight.shape[0])
                qkv_count += 1
        elif (tname == 'FeedForward' and type(module).__module__.startswith('model.model_instinct')
              and id(module) not in skip_routed_ff_ids):
            g, u = module.gate_proj, module.up_proj
            if (type(g) is nn.Linear and type(u) is nn.Linear
                    and g.bias is None and u.bias is None
                    and g.weight.dtype == u.weight.dtype):
                with torch.inference_mode(False), torch.no_grad():
                    module._fused_gate_up_w = torch.cat(
                        (g.weight.detach(), u.weight.detach()), dim=0
                    ).contiguous().clone()
                    module._fused_gate_up_split = g.weight.shape[0]
                gate_up_count += 1
    compute_dtype = _trunk_compute_dtype(model)
    trunk = getattr(model, 'model', None)
    trunk = getattr(trunk, 'original', trunk)
    embed = getattr(trunk, 'embed_tokens', None)
    lm_head = getattr(model, 'lm_head', None)
    if compute_dtype in (torch.bfloat16, torch.float16):
        with torch.inference_mode(False), torch.no_grad():
            if isinstance(embed, nn.Embedding) and embed.weight.dtype != compute_dtype:
                trunk._fused_embed_w = embed.weight.detach().to(compute_dtype).contiguous().clone()
            if isinstance(lm_head, nn.Linear) and lm_head.bias is None and lm_head.weight.dtype != compute_dtype:
                if (isinstance(embed, nn.Embedding)
                        and getattr(trunk, '_fused_embed_w', None) is not None
                        and lm_head.weight.data_ptr() == embed.weight.data_ptr()):
                    model._fused_lm_head_w = trunk._fused_embed_w
                else:
                    model._fused_lm_head_w = lm_head.weight.detach().to(compute_dtype).contiguous().clone()
    return qkv_count, gate_up_count


def refresh_fused_decode_projections(model) -> None:
    """In-place copy of updated Q/K/V, Gate/Up, and mixed-precision embed/LM-head weights.

    Preserves exact GPU buffer addresses so previously captured CUDA decode graphs
    remain valid across RLVR optimizer steps.
    """
    if getattr(model, '_unfused_eval_released', False):
        raise RuntimeError(
            'Cannot refresh fused decode projections after release_unfused_eval_projections()'
        )
    with torch.no_grad():
        for module in model.modules():
            w_qkv = getattr(module, '_fused_qkv_w', None)
            if w_qkv is not None:
                q_n, k_n, _ = module._fused_qkv_splits
                w_qkv[:q_n].copy_(module.q_proj.weight.data)
                w_qkv[q_n:q_n + k_n].copy_(module.k_proj.weight.data)
                w_qkv[q_n + k_n:].copy_(module.v_proj.weight.data)
            w_gu = getattr(module, '_fused_gate_up_w', None)
            if w_gu is not None:
                g_n = module._fused_gate_up_split
                w_gu[:g_n].copy_(module.gate_proj.weight.data)
                w_gu[g_n:].copy_(module.up_proj.weight.data)
        trunk = getattr(model, 'model', None)
        trunk = getattr(trunk, 'original', trunk)
        w_emb = getattr(trunk, '_fused_embed_w', None)
        if w_emb is not None and getattr(trunk, 'embed_tokens', None) is not None:
            w_emb.copy_(trunk.embed_tokens.weight.data)
        w_lm = getattr(model, '_fused_lm_head_w', None)
        if w_lm is not None and w_lm is not w_emb and getattr(model, 'lm_head', None) is not None:
            w_lm.copy_(model.lm_head.weight.data)
        stack_modules = getattr(model, '_inference_stack_modules', None)
        if stack_modules:
            refresh_inference_stacks(stack_modules, in_place=True, force_refresh=True)


def release_unfused_eval_projections(model) -> int:
    """Free redundant unfused Q/K/V and Gate/Up weight tensors during standalone read-only eval.

    Only call on an eval-mode model that will never train, save checkpoints, or call
    ``refresh_fused_decode_projections()``. Reclaims ~1.22 GiB VRAM on Instinct V3 1B.
    Returns total bytes freed.
    """
    if model.training:
        raise RuntimeError('release_unfused_eval_projections() requires model.eval()')
    freed = 0
    with torch.no_grad():
        for module in model.modules():
            if getattr(module, '_fused_qkv_w', None) is not None:
                for proj in (module.q_proj, module.k_proj, module.v_proj):
                    if proj.weight.numel() > 0:
                        freed += proj.weight.numel() * proj.weight.element_size()
                        proj.weight = nn.Parameter(
                            torch.empty(0, dtype=proj.weight.dtype, device=proj.weight.device),
                            requires_grad=False,
                        )
            if getattr(module, '_fused_gate_up_w', None) is not None:
                for proj in (module.gate_proj, module.up_proj):
                    if proj.weight.numel() > 0:
                        freed += proj.weight.numel() * proj.weight.element_size()
                        proj.weight = nn.Parameter(
                            torch.empty(0, dtype=proj.weight.dtype, device=proj.weight.device),
                            requires_grad=False,
                        )
            if (type(module).__name__ == 'MOEFeedForward'
                    and getattr(module, '_inference_backend', None) in ('native', 'triton')
                    and getattr(module, '_inference_stacked', None) is not None
                    and all(
                        t.is_cuda and t.dtype == torch.bfloat16 and t.grad_fn is None and not t.requires_grad
                        for t in module._inference_stacked
                    )):
                first_exp = module.experts[0] if len(module.experts) else None
                can_grouped = (
                    first_exp is not None
                    and first_exp.gate_proj.in_features % 16 == 0
                    and first_exp.gate_proj.out_features % 16 == 0
                    and torch.cuda.is_available()
                    and torch.cuda.get_device_capability(module._inference_stacked[0].device)[0] >= 8
                )
                if can_grouped:
                    for expert in module.experts:
                        for proj in (expert.gate_proj, expert.up_proj, expert.down_proj):
                            if proj.weight.numel() > 0:
                                freed += proj.weight.numel() * proj.weight.element_size()
                                proj.weight.data.untyped_storage().resize_(0)
                                proj.weight = nn.Parameter(
                                    torch.empty(0, dtype=proj.weight.dtype, device=proj.weight.device),
                                    requires_grad=False,
                                )
                    # Freeze cached stacks so InstinctForCausalLM.forward skips re-stacking empty weights.
                    module.experts._inference_stack_cache = None
        if getattr(model, '_inference_stack_modules', None):
            # Keep only layers whose unfused expert weights were NOT released.
            remaining = [
                m for m in model._inference_stack_modules
                if getattr(m.experts, '_inference_stack_cache', None) is not None
            ]
            model._inference_stack_modules = remaining or None
    if freed:
        model._unfused_eval_released = True
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return freed


def optimize_inference(model, mode='auto'):
    if mode == 'off' or next(model.parameters()).device.type != 'cuda':
        return model
    if not type(model).__module__.startswith('model.model_instinct'):
        return model
    if sys.platform == 'win32' and not sys.flags.utf8_mode:
        print('[Inference] Windows compilation requires PYTHONUTF8=1 before launch; using eager.', flush=True)
        return model
    rms, gate = FusedKernel(rms_kernel), FusedKernel(swiglu_kernel)
    norms = gates = stacks = 0
    parameters = next(model.parameters())
    stack_modules = []
    for layer in model.modules():
        if type(layer).__name__ == 'RMSNorm' and type(layer).__module__.startswith('model.model_instinct'):
            layer._inference_norm = rms
            norms += 1
        if type(layer).__name__ == 'FeedForward' and getattr(model.config, 'hidden_act', '') == 'silu':
            layer._inference_gate = gate
            gates += 1
        if type(layer).__name__ == 'MOEFeedForward':
            # Marks the expert list for moe_dispatch's stacked-weight cache.
            # Trainers never call optimize_inference, so training keeps
            # rebuilding the stack inside the autograd graph.
            layer.experts._inference_stack_cache = {}
            # Both are resolved here rather than in the forward: the backend
            # lookup must not run inside Dynamo's traced region, and the
            # version-counter check that validates the stacks cannot be guarded
            # there at all. The eager forward refreshes them every token.
            layer._inference_backend = inference_backend(parameters.device, parameters.dtype)
            refresh_inference_stacks([layer])
            stack_modules.append(layer)
            stacks += 1
    # Kept on the wrapper (never inside the compiled trunk) for the per-forward
    # refresh in InstinctForCausalLM.forward.
    model._inference_stack_modules = stack_modules or None
    detail = f', {stacks} expert-weight stacks' if stacks else ''
    compute_dtype = _trunk_compute_dtype(model)
    if os.environ.get('INSTINCT_FUSE_DECODE_PROJ', '1') != '0':
        qkv_fused, gu_fused = install_fused_decode_projections(model)
        if qkv_fused or gu_fused:
            detail += f', {qkv_fused} fused-QKV, {gu_fused} fused-GateUp'
    if (mode == 'auto' and type(model).__module__ == 'model.model_instinct'
            and compute_dtype in (torch.bfloat16, torch.float16)
            and os.environ.get('INSTINCT_FUSED_DECODE_KERNELS', '1') != '0'):
        try:
            from model.inference_kernels import (
                fused_add_rmsnorm,
                fused_qk_norm_rope,
                fused_qkv_norm_rope_store_mxfp8,
            )
        except ImportError:
            pass
        else:
            trunk = getattr(model.model, 'original', model.model)
            if (getattr(model.config, 'residual_type', 'standard') == 'standard'
                    and not getattr(model.config, 'use_moe', False)):
                trunk._fused_add_rmsnorm = fused_add_rmsnorm
            for layer in trunk.layers:
                attn = getattr(layer, 'self_attn', None)
                if attn is not None and type(attn).__name__ == 'Attention':
                    if getattr(attn, 'use_qk_norm', True):
                        attn._fused_qk_norm_rope = fused_qk_norm_rope
                    attn._fused_qkv_norm_rope_store_mxfp8 = fused_qkv_norm_rope_store_mxfp8
            detail += ', fused-QKNormRoPE+AddNorm'
    _prime_traced_path(model)
    # Fixed-shape decode: generate() uses a preallocated in-place cache so every
    # step has the same shape, which is what the captured graph needs. Only
    # inference-optimized models opt in; trainers and eval scripts keep the
    # growing cache until they call this.
    model._static_cache_ok = True
    config = model.config
    kv_heads = config.num_key_value_heads or config.num_attention_heads
    if (mode == 'auto' and type(model).__module__ == 'model.model_instinct'
            and config.flash_attn and torch.version.cuda
            and compute_dtype in (torch.bfloat16, torch.float16)
            and torch.cuda.get_device_capability(parameters.device)[0] >= 8
            and 16 <= config.head_dim <= 128 and config.head_dim % 16 == 0
            and config.num_attention_heads % kv_heads == 0
            and config.num_attention_heads // kv_heads <= 16
            and os.environ.get('INSTINCT_STATIC_GQA_DECODE', '1') != '0'):
        try:
            from model.static_gqa_decode import static_gqa_attention
        except ImportError:
            pass
        else:
            model._static_gqa_attention = static_gqa_attention
            detail += ', length-aware static attention'
    trunk = mode in ('full', 'reduce-overhead') and _trunk_compile_eligible(model.config) and _compile_model_trunk(model, mode)
    if trunk:
        captured = ' (decode step captured as a CUDA graph)' if mode == 'reduce-overhead' else ''
        print(f'[Inference] Compiled kernels enabled: {norms} RMSNorm, {gates} SwiGLU{detail}, '
              f'full-trunk torch.compile (prefill+decode warmed up){captured}.', flush=True)
    else:
        print(f'[Inference] Compiled kernels enabled: {norms} RMSNorm, {gates} SwiGLU{detail}; first use compiles/caches kernels.', flush=True)
    return model
