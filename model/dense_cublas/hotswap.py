"""ECHS (Elastic Cross-Fade Hot-Swap) core engine for Torch-free native training.

Stage 0 minimal core:
- Unifies single-source hot-swap, cosine cross-fade, live pool reweighting,
  pool injection, and instant quarantine via ``ElasticMixStream``.
- Uses deterministic Smooth Weighted Round-Robin (O(1) discrepancy) deficit
  scheduling across pools so gradient-accumulation windows have low variance
  and stay lockstep across DDP ranks.
- Supports exact 1-batch pushback for ``DevicePrefetch.drop_following()``,
  bounded ``/dev/shm`` ring-buffer prefetch sharing, two-phase validate-before-
  mutate transactions, atomic JSON control plane, and lossless checkpoint
  ledger serialization.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import time
from typing import Any, Callable, Iterator, Optional

import numpy as np

from .xz_data import ShardedXZPretrain, _normalize_xz_cursor

HOTSWAP_VERSION = 1
VALID_OPS = ("swap", "reweight", "inject", "quarantine", "tune")
VALID_EXHAUST = ("retire", "cycle")


class HotSwapValidationError(ValueError):
    """Raised during Phase 1 validation; live training must remain uninterrupted."""


def atomic_write_json(path: Path | str, payload: dict[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=target.name + ".", suffix=".tmp", dir=target.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, sort_keys=True, ensure_ascii=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, target)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def request_file(checkpoint_dir: Path | str) -> Path:
    return Path(checkpoint_dir) / ".hotswap_request.json"


def ack_file(checkpoint_dir: Path | str) -> Path:
    return Path(checkpoint_dir) / ".hotswap_ack.json"


def read_request_bytes(checkpoint_dir: Path | str) -> Optional[bytes]:
    req = request_file(checkpoint_dir)
    if not req.is_file():
        return None
    try:
        return req.read_bytes()
    except OSError:
        return None


def clear_request_file(checkpoint_dir: Path | str) -> None:
    req = request_file(checkpoint_dir)
    try:
        req.unlink()
    except FileNotFoundError:
        pass


def normalize_weights(weights: dict[str, float], *, allow_zero: bool = True) -> dict[str, float]:
    out: dict[str, float] = {}
    total = 0.0
    for name, val in weights.items():
        w = float(val)
        if not math.isfinite(w) or w < 0.0:
            raise HotSwapValidationError(f"pool {name!r} weight must be finite and >= 0, got {val!r}")
        if w == 0.0 and not allow_zero:
            continue
        out[str(name)] = w
        total += w
    if total <= 0.0:
        raise HotSwapValidationError("total active pool weight must be > 0")
    return {k: v / total for k, v in out.items()}


def cosine_alpha(update_idx: int, start_update: int, fade_updates: int) -> float:
    if fade_updates <= 0:
        return 1.0
    elapsed = update_idx - start_update
    if elapsed <= 0:
        return 0.0
    if elapsed >= fade_updates:
        return 1.0
    return 0.5 * (1.0 - math.cos(math.pi * (elapsed / fade_updates)))


class PoolState:
    """One named streaming source with exact cursor, exhaustion policy, and 1-item pushback."""

    def __init__(
        self,
        name: str,
        loader: Any,
        *,
        weight: float = 1.0,
        cursor: Any = (0, 0),
        pool_epoch: int = 0,
        on_exhaust: str = "retire",
        tokens_consumed: int = 0,
    ) -> None:
        if on_exhaust not in VALID_EXHAUST:
            raise ValueError(f"invalid on_exhaust={on_exhaust!r}; expected one of {VALID_EXHAUST}")
        self.name = str(name)
        self.loader = loader
        self.weight = float(weight)
        sc = _normalize_xz_cursor(cursor)
        self.cursor: list[int] = [int(sc[0]), int(sc[1])]
        self.pool_epoch = int(pool_epoch)
        self.on_exhaust = str(on_exhaust)
        self.tokens_consumed = int(tokens_consumed)
        self.exhausted = False
        self._iter: Optional[Iterator[tuple[dict[str, Any], tuple[np.ndarray, ...]]]] = None
        self._pushback: list[tuple[dict[str, Any], tuple[np.ndarray, ...]]] = []

    def _ensure_iter(self) -> Iterator[tuple[dict[str, Any], tuple[np.ndarray, ...]]]:
        if self._iter is None:
            self._iter = iter(self.loader.batches(self.pool_epoch, self.cursor))
        return self._iter

    def next_batch(self) -> Optional[tuple[dict[str, Any], tuple[np.ndarray, ...]]]:
        if self._pushback:
            after, batch = self._pushback.pop()
            self.cursor = [int(after["shard_idx"]), int(after["token_offset"])]
            self.tokens_consumed += int(after.get("valid_tokens", 0))
            return after, batch
        if self.exhausted:
            return None
        for _ in range(2):
            it = self._ensure_iter()
            item = next(it, None)
            if item is not None:
                after, batch = item
                after = dict(after)
                after["_pool_name"] = self.name
                after["_pool_epoch"] = self.pool_epoch
                after["_prev_cursor"] = list(self.cursor)
                self.cursor = [int(after["shard_idx"]), int(after["token_offset"])]
                self.tokens_consumed += int(after.get("valid_tokens", 0))
                return after, batch
            self._close_iter()
            if self.on_exhaust == "cycle":
                self.pool_epoch += 1
                self.cursor = [0, 0]
                print(
                    f"[HotSwap] pool={self.name!r} completed epoch {self.pool_epoch} -> cycling to [0, 0]",
                    flush=True,
                )
                continue
            self.exhausted = True
            return None
        self.exhausted = True
        return None

    def push_back(self, item: tuple[dict[str, Any], tuple[np.ndarray, ...]]) -> None:
        after, _ = item
        prev = after.get("_prev_cursor")
        if prev is not None and len(prev) == 2:
            self.cursor = [int(prev[0]), int(prev[1])]
        self.tokens_consumed = max(0, self.tokens_consumed - int(after.get("valid_tokens", 0)))
        self._pushback.append(item)

    def _close_iter(self) -> None:
        if self._iter is not None:
            close_fn = getattr(self._iter, "close", None)
            if callable(close_fn):
                close_fn()
            self._iter = None

    def close(self) -> None:
        self._pushback.clear()
        self._close_iter()
        exit_fn = getattr(self.loader, "__exit__", None)
        if callable(exit_fn):
            exit_fn(None, None, None)
        owned_cache = getattr(self.loader, "_echs_owned_cache_dir", None)
        if owned_cache is not None:
            shutil.rmtree(owned_cache, ignore_errors=True)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": None if getattr(self.loader, "source", None) is None else str(self.loader.source),
            "relay_base_url": getattr(self.loader, "relay_base_url", None),
            "fingerprint": self.loader.fingerprint,
            "cursor": [int(self.cursor[0]), int(self.cursor[1])],
            "pool_epoch": int(self.pool_epoch),
            "on_exhaust": self.on_exhaust,
            "weight": float(self.weight),
            "tokens_consumed": int(self.tokens_consumed),
            "total_tokens": int(self.loader.plan["tokens"]),
        }


class TransitionState:
    """Cosine homotopy ramp from ``start_weights`` to ``target_weights``."""

    def __init__(
        self,
        *,
        active: bool = False,
        start_update: int = 0,
        fade_updates: int = 0,
        start_weights: Optional[dict[str, float]] = None,
        target_weights: Optional[dict[str, float]] = None,
    ) -> None:
        self.active = bool(active)
        self.start_update = int(start_update)
        self.fade_updates = int(fade_updates)
        self.start_weights = dict(start_weights or {})
        self.target_weights = dict(target_weights or {})

    def weights_at(self, update_idx: int) -> tuple[dict[str, float], bool]:
        if not self.active:
            return dict(self.target_weights), True
        alpha = cosine_alpha(update_idx, self.start_update, self.fade_updates)
        keys = sorted(set(self.start_weights) | set(self.target_weights))
        blended = {
            k: (1.0 - alpha) * self.start_weights.get(k, 0.0) + alpha * self.target_weights.get(k, 0.0)
            for k in keys
        }
        finished = alpha >= 1.0 or (self.fade_updates <= 0) or (update_idx >= self.start_update + self.fade_updates)
        return blended, finished

    def to_dict(self) -> dict[str, Any]:
        return {
            "active": self.active,
            "start_update": self.start_update,
            "fade_updates": self.fade_updates,
            "start_weights": dict(self.start_weights),
            "target_weights": dict(self.target_weights),
        }

    @classmethod
    def from_dict(cls, raw: Optional[dict[str, Any]]) -> "TransitionState":
        if not raw:
            return cls()
        return cls(
            active=bool(raw.get("active", False)),
            start_update=int(raw.get("start_update", 0)),
            fade_updates=int(raw.get("fade_updates", 0)),
            start_weights={str(k): float(v) for k, v in (raw.get("start_weights") or {}).items()},
            target_weights={str(k): float(v) for k, v in (raw.get("target_weights") or {}).items()},
        )


class ValidatedTransaction:
    """Result of Phase 1 non-destructive validation, ready for atomic Phase 2 commit."""

    def __init__(
        self,
        *,
        request_id: str,
        op: str,
        fade_updates: int,
        momentum_damp: Any,
        adam_embed_lr_scale: Optional[float],
        weight_decay: Optional[float],
        grad_clip: Optional[float],
        snapshot_before_swap: bool,
        new_pools: dict[str, PoolState],
        target_weights: dict[str, float],
        raw_request: dict[str, Any],
    ) -> None:
        self.request_id = request_id
        self.op = op
        self.fade_updates = fade_updates
        self.momentum_damp = momentum_damp
        self.adam_embed_lr_scale = adam_embed_lr_scale
        self.weight_decay = weight_decay
        self.grad_clip = grad_clip
        self.snapshot_before_swap = snapshot_before_swap
        self.new_pools = new_pools
        self.target_weights = target_weights
        self.raw_request = raw_request

    def abort(self) -> None:
        for pool in self.new_pools.values():
            pool.close()
        self.new_pools.clear()


def _pool_cache_dir(base_cache_dir: Optional[str | Path], pool_name: str) -> Path:
    root = Path(base_cache_dir) if base_cache_dir is not None else (Path(tempfile.gettempdir()) / f"instinct_echs_{os.getpid()}")
    safe = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in pool_name)[:32] or "pool"
    uniq = hashlib.sha1(f"{pool_name}:{time.time_ns()}:{os.getpid()}".encode("utf-8")).hexdigest()[:8]
    return root / f"pool_{safe}_{uniq}"


def _default_xz_factory(
    *,
    source: Optional[str],
    relay_base_url: Optional[str],
    bearer_token: Optional[str],
    seq_len: int,
    batch_size: int,
    cache_dir: Optional[str | Path],
    prefetch_shards: int,
    packed_attention: bool,
    rank: int,
    world_size: int,
    expected_vocab_size: Optional[int],
    pool_name: str = "pool",
) -> ShardedXZPretrain:
    pdir = _pool_cache_dir(cache_dir, pool_name)
    loader = ShardedXZPretrain(
        source,
        relay_base_url=relay_base_url,
        bearer_token=bearer_token,
        seq_len=seq_len,
        batch_size=batch_size,
        cache_dir=pdir,
        prefetch_shards=prefetch_shards,
        packed_attention=packed_attention,
        rank=rank,
        world_size=world_size,
        expected_vocab_size=expected_vocab_size,
    )
    loader._echs_owned_cache_dir = pdir
    return loader


class ElasticMixStream:
    """Multi-pool hot-swappable streaming wrapper compatible with ``train_cublas.py``."""

    streaming = True
    is_xz_shards = True

    def __init__(
        self,
        pools: dict[str, PoolState],
        *,
        prefetch_budget: int = 2,
        cache_dir: Optional[str | Path] = None,
        expected_vocab_size: Optional[int] = None,
        rank: int = 0,
        world_size: int = 1,
        source_factory: Optional[Callable[..., Any]] = None,
        transition: Optional[TransitionState] = None,
        deficits: Optional[dict[str, float]] = None,
        history: Optional[list[dict[str, Any]]] = None,
        has_hotswapped: bool = False,
        active_segment_id: int = 0,
        accumulation_steps: Optional[int] = None,
        drawn_microsteps: int = 0,
        pending_deferred_auto_damp: bool = False,
    ) -> None:
        if not pools:
            raise ValueError("ElasticMixStream requires at least one pool")
        self.pools: dict[str, PoolState] = dict(pools)
        self.prefetch_budget = max(0, int(prefetch_budget))
        self.cache_dir = None if cache_dir is None else Path(cache_dir)
        self.expected_vocab_size = expected_vocab_size
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.source_factory = source_factory or _default_xz_factory

        first = next(iter(self.pools.values())).loader
        self.max_length = int(first.max_length)
        self.batch_size = int(first.batch_size)
        self.token_budget = self.batch_size * self.max_length
        self.packed_attention = bool(first.packed_attention)
        self.stride = max(1, getattr(first, "stride", self.max_length - 1))
        self.mode = "pretrain"
        self.serial_rng = False
        self.shards = None
        self.pause_at_shard_end = False

        norm_w = normalize_weights({k: p.weight for k, p in self.pools.items()})
        for k, w in norm_w.items():
            self.pools[k].weight = w

        self.transition = transition or TransitionState(
            active=False,
            start_update=0,
            fade_updates=0,
            start_weights=dict(norm_w),
            target_weights=dict(norm_w),
        )
        self.deficits: dict[str, float] = {k: float((deficits or {}).get(k, 0.0)) for k in self.pools}
        self.history: list[dict[str, Any]] = list(history or [])
        self.has_hotswapped = bool(has_hotswapped or len(self.pools) > 1 or bool(self.history))
        self.active_segment_id = int(active_segment_id)
        self.accumulation_steps: Optional[int] = None if accumulation_steps is None else max(1, int(accumulation_steps))
        self._drawn_microsteps: int = max(0, int(drawn_microsteps))
        self._pending_deferred_auto_damp: bool = bool(pending_deferred_auto_damp)
        self._current_update: int = 0
        self._last_draw: Optional[tuple[str, dict[str, float]]] = None
        self._last_consumed_state: Optional[dict[str, Any]] = None
        self._rebalance_prefetch_budget()
        self._refresh_metadata()

    @classmethod
    def from_single(
        cls,
        loader: Any,
        *,
        name: str = "main",
        prefetch_budget: int = 2,
        cache_dir: Optional[str | Path] = None,
        expected_vocab_size: Optional[int] = None,
        source_factory: Optional[Callable[..., Any]] = None,
    ) -> "ElasticMixStream":
        pool = PoolState(name, loader, weight=1.0, cursor=(0, 0), on_exhaust="retire")
        return cls(
            {name: pool},
            prefetch_budget=prefetch_budget,
            cache_dir=cache_dir,
            expected_vocab_size=expected_vocab_size,
            rank=int(getattr(loader, "rank", 0)),
            world_size=int(getattr(loader, "world_size", 1)),
            source_factory=source_factory,
            has_hotswapped=False,
        )

    def sync_rank(self, rank: int, world_size: int) -> None:
        self.rank, self.world_size = int(rank), int(world_size)
        for pool in self.pools.values():
            pool.loader.rank = self.rank
            pool.loader.world_size = self.world_size

    def set_update_index(self, update_idx: int) -> None:
        self._current_update = int(update_idx)

    def configure_accumulation(
        self,
        accumulation_steps: int,
        *,
        updates: int = 0,
        accumulated: int = 0,
    ) -> None:
        """Align microstep->update mapping so copy_prefetch matches unprefetched cross-fade bit-for-bit."""
        self.accumulation_steps = max(1, int(accumulation_steps))
        self._drawn_microsteps = max(0, int(updates) * self.accumulation_steps + int(accumulated))
        self._current_update = int(updates) + 1

    def _effective_update_index(self) -> int:
        if self.accumulation_steps is not None:
            return (self._drawn_microsteps // self.accumulation_steps) + 1
        return self._current_update

    def consume_deferred_auto_damp(self, update_idx: Optional[int] = None) -> bool:
        """Fire a deferred fade>0 auto-damp probe once the new mix reaches alpha >= 0.25."""
        if not self._pending_deferred_auto_damp:
            return False
        if not self.transition.active:
            self._pending_deferred_auto_damp = False
            return True
        u = self._effective_update_index() if update_idx is None else int(update_idx)
        alpha = cosine_alpha(u, self.transition.start_update, self.transition.fade_updates)
        if alpha >= 0.25:
            self._pending_deferred_auto_damp = False
            return True
        return False

    def _capture_committed_state(self) -> dict[str, Any]:
        return {
            "active_segment_id": int(self.active_segment_id),
            "pools": {k: p.to_dict() for k, p in sorted(self.pools.items())},
            "transition": self.transition.to_dict(),
            "deficits": {k: float(v) for k, v in sorted(self.deficits.items())},
            "drawn_microsteps": int(self._drawn_microsteps),
            "pending_deferred_auto_damp": bool(self._pending_deferred_auto_damp),
            "prune_cutoffs": {
                k: int(p.cursor[0])
                for k, p in self.pools.items()
                if p.on_exhaust != "cycle"
                and getattr(p.loader, "relay_base_url", None) is None
                and getattr(p.loader, "source", None) is not None
            },
        }

    def record_consumed(self, begin: Optional[dict[str, Any]]) -> None:
        """Record the committed mix state for the batch that just finished training."""
        if isinstance(begin, dict) and "_committed_state" in begin:
            self._last_consumed_state = begin["_committed_state"]

    @property
    def source(self) -> Optional[Path]:
        if len(self.pools) == 1:
            return getattr(next(iter(self.pools.values())).loader, "source", None)
        return None

    @property
    def manifest(self) -> Any:
        if len(self.pools) == 1:
            return getattr(next(iter(self.pools.values())).loader, "manifest", None)
        return None

    def _rebalance_prefetch_budget(self) -> None:
        n_active = max(1, len(self.pools))
        per_pool = max(0, self.prefetch_budget // n_active)
        for pool in self.pools.values():
            if hasattr(pool.loader, "prefetch_shards"):
                pool.loader.prefetch_shards = per_pool
            active_reader = getattr(pool.loader, "_active_reader", None)
            if active_reader is not None and hasattr(active_reader, "prefetch_shards"):
                active_reader.prefetch_shards = per_pool

    def _refresh_metadata(self) -> None:
        if len(self.pools) == 1 and not self.has_hotswapped:
            only = next(iter(self.pools.values())).loader
            self.logical_path = only.logical_path
            self.path = only.path
            self.group_end = only.group_end
            self.plan = dict(only.plan)
            self.fingerprint = only.fingerprint
            return
        total_tokens = sum(int(p.loader.plan["tokens"]) for p in self.pools.values())
        total_rows = sum(int(p.loader.plan["rows"]) for p in self.pools.values())
        total_shards = sum(int(p.loader.plan["shards"]) for p in self.pools.values())
        self.logical_path = "mix://" + ",".join(sorted(self.pools.keys()))
        self.path = Path(".")
        self.group_end = max(1, total_shards)
        self.plan = {
            "format": "instinct-echs-mix-v1",
            "tokens": int(total_tokens),
            "rows": int(total_rows),
            "shards": int(total_shards),
        }
        ident = {k: {"fp": p.loader.fingerprint, "w": round(p.weight, 6)} for k, p in sorted(self.pools.items())}
        self.fingerprint = hashlib.sha256(json.dumps(ident, sort_keys=True).encode("utf-8")).hexdigest()

    def __len__(self) -> int:
        return int(self.plan["rows"])

    def __enter__(self) -> "ElasticMixStream":
        return self

    def __exit__(self, *exc) -> None:
        for pool in list(self.pools.values()):
            pool.close()

    def current_weights(self, update_idx: Optional[int] = None) -> dict[str, float]:
        u = self._current_update if update_idx is None else int(update_idx)
        if not self.transition.active:
            return {k: p.weight for k, p in self.pools.items()}
        blended, finished = self.transition.weights_at(u)
        live = {k: max(0.0, blended.get(k, 0.0)) for k in self.pools}
        if finished:
            self.transition.active = False
            to_drop = [k for k in list(self.pools) if self.transition.target_weights.get(k, 0.0) <= 0.0]
            for k in to_drop:
                self._retire_pool(k, reason="crossfade_complete")
            live = {k: self.transition.target_weights.get(k, self.pools[k].weight) for k in self.pools}
        if live and sum(live.values()) > 0.0:
            live = normalize_weights(live)
            for k, w in live.items():
                if k in self.pools:
                    self.pools[k].weight = w
        return live

    def _retire_pool(self, name: str, *, reason: str) -> None:
        pool = self.pools.pop(name, None)
        if pool is not None:
            pool.close()
        self.deficits.pop(name, None)
        self._rebalance_prefetch_budget()
        if self.pools:
            rem = normalize_weights({k: max(p.weight, 1e-9) for k, p in self.pools.items()})
            for k, w in rem.items():
                self.pools[k].weight = w
            if self.transition.active:
                self.transition.start_weights.pop(name, None)
                self.transition.target_weights.pop(name, None)
                if sum(self.transition.start_weights.values()) > 0:
                    self.transition.start_weights = normalize_weights(self.transition.start_weights)
                if sum(self.transition.target_weights.values()) > 0:
                    self.transition.target_weights = normalize_weights(self.transition.target_weights)
                else:
                    self.transition.active = False
        self._refresh_metadata()
        print(f"[HotSwap] retired pool={name!r} ({reason}); active={sorted(self.pools.keys())}", flush=True)

    def _pick_pool(self) -> Optional[str]:
        if not self.pools:
            return None
        weights = self.current_weights(self._effective_update_index())
        eligible = sorted(k for k, w in weights.items() if k in self.pools and w > 0.0)
        if not eligible:
            return None
        if len(eligible) == 1:
            chosen = eligible[0]
            self._last_draw = (chosen, dict(self.deficits))
            self.deficits[chosen] = 0.0
            return chosen
        prev_deficits = dict(self.deficits)
        for name in eligible:
            self.deficits[name] = self.deficits.get(name, 0.0) + weights[name]
        # Deterministic tie-break by sorted pool name
        chosen = max(eligible, key=lambda n: (self.deficits[n], -eligible.index(n)))
        self.deficits[chosen] -= 1.0
        self._last_draw = (chosen, prev_deficits)
        return chosen

    def push_back(self, item: Optional[tuple[dict[str, Any], tuple[np.ndarray, ...]]]) -> None:
        """Return an unconsumed prefetched batch cleanly before mutating pools."""
        if item is None:
            return
        after, _ = item
        pname = after.get("_pool_name")
        if self._last_draw is not None and self._last_draw[0] == pname:
            self.deficits = dict(self._last_draw[1])
            self._last_draw = None
        self._drawn_microsteps = max(0, self._drawn_microsteps - 1)
        if pname in self.pools:
            self.pools[pname].push_back(item)

    def prune_consumed_shards(
        self,
        persisted_shard_idx: int,
        *,
        step: Optional[int] = None,
        quiet: bool = False,
    ) -> tuple[list[str], int]:
        if len(self.pools) == 1:
            only = next(iter(self.pools.values()))
            if only.on_exhaust == "cycle":
                return [], 0
            return only.loader.prune_consumed_shards(persisted_shard_idx, step=step, quiet=quiet)
        return [], 0

    def make_prune_callback(self, *, step: int, epoch_completed: bool) -> Optional[Callable[[], None]]:
        """Capture immutable (loader, cutoff) pairs using committed cursors (never lookahead)."""
        committed_cutoffs = (
            self._last_consumed_state.get("prune_cutoffs")
            if isinstance(self._last_consumed_state, dict)
            else None
        )
        targets: list[tuple[Any, int]] = []
        for name, pool in self.pools.items():
            if pool.on_exhaust == "cycle":
                continue
            if getattr(pool.loader, "relay_base_url", None) is not None or getattr(pool.loader, "source", None) is None:
                continue
            if epoch_completed:
                cutoff = len(pool.loader.manifest.shards)
            elif committed_cutoffs is not None and name in committed_cutoffs:
                cutoff = int(committed_cutoffs[name])
            else:
                cutoff = int(pool.cursor[0])
            if cutoff > 0:
                targets.append((pool.loader, cutoff))
        if not targets:
            return None

        def _prune() -> None:
            for loader, cutoff in targets:
                loader.prune_consumed_shards(cutoff, step=step)

        return _prune

    def batches(self, epoch: int, cursor: Any = None) -> Iterator[tuple[dict[str, Any], tuple[np.ndarray, ...]]]:
        del epoch
        if cursor is not None and len(self.pools) == 1 and not self.has_hotswapped:
            only = next(iter(self.pools.values()))
            sc = _normalize_xz_cursor(cursor)
            only.cursor = [int(sc[0]), int(sc[1])]
        while self.pools:
            chosen = self._pick_pool()
            if chosen is None:
                break
            pool = self.pools[chosen]
            item = pool.next_batch()
            if item is None:
                # Revert the deficit step of the exhausted draw, then retire pool.
                if self._last_draw is not None and self._last_draw[0] == chosen:
                    self.deficits = dict(self._last_draw[1])
                    self._last_draw = None
                self._retire_pool(chosen, reason="exhausted")
                continue
            self._drawn_microsteps += 1
            after, batch = item
            after = dict(after)
            after["_committed_state"] = self._capture_committed_state()
            # Signal last_batch (group >= group_end) whenever only one retiring pool remains;
            # while multiple pools or cycling pools exist, keep group < group_end.
            if len(self.pools) == 1 and pool.on_exhaust == "retire":
                if self.has_hotswapped:
                    pool_end = max(1, int(getattr(pool.loader, "group_end", 1)))
                    after["group"] = (
                        self.group_end
                        if int(after.get("group", 0)) >= pool_end
                        else min(int(after.get("group", 0)), max(0, self.group_end - 1))
                    )
                yield after, batch
            else:
                after["group"] = min(int(after.get("group", 0)), max(0, self.group_end - 1))
                yield after, batch

    def validate_request(self, raw: dict[str, Any]) -> ValidatedTransaction:
        if not isinstance(raw, dict):
            raise HotSwapValidationError("hotswap request must be a JSON object")
        op = str(raw.get("op", "")).strip().lower()
        if op not in VALID_OPS:
            raise HotSwapValidationError(f"unsupported op={op!r}; expected one of {VALID_OPS}")
        req_id = str(raw.get("request_id") or f"{op}_{int(time.time() * 1000)}")
        if any(h.get("id") == req_id for h in self.history):
            raise HotSwapValidationError(f"duplicate request_id={req_id!r} already applied")

        fade_updates = int(raw.get("fade_updates", 0 if op in ("quarantine", "tune") else 64))
        if fade_updates < 0:
            raise HotSwapValidationError(f"fade_updates must be >= 0, got {fade_updates}")

        # Empirical Stage 0 rule: smooth cross-fades (fade_updates > 0) rotate momentum
        # cleanly without damping (default 1.0); hard swaps (fade_updates == 0) default to 'auto'.
        default_damp: Any = 1.0 if (op == "tune" or fade_updates > 0) else "auto"
        momentum_damp = raw.get("momentum_damp", default_damp)
        if isinstance(momentum_damp, dict):
            gm = float(momentum_damp.get("muon", 1.0))
            ga = float(momentum_damp.get("adam", gm))
            if not (math.isfinite(gm) and 0.0 <= gm <= 1.0 and math.isfinite(ga) and 0.0 <= ga <= 1.0):
                raise HotSwapValidationError(f"momentum_damp dict values must be in [0, 1], got {momentum_damp!r}")
            momentum_damp = {"muon": gm, "adam": ga}
        elif momentum_damp != "auto":
            val = float(momentum_damp)
            if not (math.isfinite(val) and 0.0 <= val <= 1.0):
                raise HotSwapValidationError(f"momentum_damp must be 'auto', a dict, or in [0, 1], got {momentum_damp!r}")
            momentum_damp = val

        def _opt_nonneg(key: str) -> Optional[float]:
            if key not in raw or raw[key] is None:
                return None
            v = float(raw[key])
            if not (math.isfinite(v) and v >= 0.0):
                raise HotSwapValidationError(f"{key} must be finite and >= 0, got {raw[key]!r}")
            return v

        embed_scale = _opt_nonneg("adam_embed_lr_scale")
        weight_decay = _opt_nonneg("weight_decay")
        grad_clip = _opt_nonneg("grad_clip")
        snapshot_before_swap = bool(raw.get("snapshot_before_swap", op != "tune"))

        new_pools: dict[str, PoolState] = {}
        cur_weights = self.current_weights(self._current_update)
        target_weights: dict[str, float] = dict(cur_weights)

        def _probe_pool(name: str, spec: dict[str, Any], weight: float) -> PoolState:
            src = spec.get("source")
            relay = spec.get("relay_base_url")
            token = spec.get("bearer_token")
            on_exhaust = str(spec.get("on_exhaust", "retire"))
            if on_exhaust not in VALID_EXHAUST:
                raise HotSwapValidationError(f"invalid on_exhaust={on_exhaust!r} for pool {name!r}")
            cursor = _normalize_xz_cursor(spec.get("cursor", (0, 0)))
            try:
                fkw = dict(
                    source=src,
                    relay_base_url=relay,
                    bearer_token=token,
                    seq_len=self.max_length,
                    batch_size=self.batch_size,
                    cache_dir=self.cache_dir,
                    prefetch_shards=0,
                    packed_attention=self.packed_attention,
                    rank=self.rank,
                    world_size=self.world_size,
                    expected_vocab_size=self.expected_vocab_size,
                )
                if self.source_factory is _default_xz_factory:
                    fkw["pool_name"] = name
                loader = self.source_factory(**fkw)
            except Exception as exc:
                raise HotSwapValidationError(f"failed to probe source for pool {name!r}: {exc}") from exc
            if int(loader.max_length) != self.max_length or int(loader.batch_size) != self.batch_size:
                loader.__exit__(None, None, None)
                raise HotSwapValidationError(
                    f"shape mismatch on pool {name!r}: got ({loader.batch_size}, {loader.max_length}), "
                    f"expected ({self.batch_size}, {self.max_length})"
                )
            return PoolState(name, loader, weight=weight, cursor=cursor, on_exhaust=on_exhaust)

        try:
            if op == "swap":
                new_name = str(raw.get("name") or f"seg{self.active_segment_id + 1}")
                if new_name in self.pools:
                    new_name = f"{new_name}_s{self.active_segment_id + 1}"
                pool = _probe_pool(new_name, raw, weight=0.0 if fade_updates > 0 else 1.0)
                new_pools[new_name] = pool
                target_weights = {k: 0.0 for k in self.pools}
                target_weights[new_name] = 1.0
            elif op == "inject":
                new_name = str(raw.get("name") or "").strip()
                if not new_name:
                    raise HotSwapValidationError("inject requires non-empty 'name'")
                if new_name in self.pools:
                    raise HotSwapValidationError(f"pool {new_name!r} already exists; use swap or reweight")
                w_new = float(raw.get("weight", 0.0))
                if not (math.isfinite(w_new) and 0.0 < w_new <= 1.0):
                    raise HotSwapValidationError(f"inject weight must be in (0, 1], got {w_new!r}")
                pool = _probe_pool(new_name, raw, weight=0.0 if fade_updates > 0 else w_new)
                new_pools[new_name] = pool
                scale = 1.0 - w_new
                target_weights = {k: v * scale for k, v in cur_weights.items()}
                target_weights[new_name] = w_new
            elif op == "reweight":
                req_w = raw.get("weights")
                if not isinstance(req_w, dict) or not req_w:
                    raise HotSwapValidationError("reweight requires non-empty 'weights' dict")
                unknown = [k for k in req_w if k not in self.pools]
                if unknown:
                    raise HotSwapValidationError(f"reweight references unknown pool(s): {unknown}")
                norm = normalize_weights({k: float(req_w.get(k, 0.0)) for k in self.pools})
                target_weights = norm
            elif op == "quarantine":
                drop_name = str(raw.get("name") or "").strip()
                if drop_name not in self.pools:
                    raise HotSwapValidationError(f"quarantine unknown pool {drop_name!r}")
                remaining = {k: v for k, v in cur_weights.items() if k != drop_name}
                if not remaining or sum(remaining.values()) <= 0.0:
                    raise HotSwapValidationError("cannot quarantine the only active pool")
                norm_rem = normalize_weights(remaining)
                target_weights = {**norm_rem, drop_name: 0.0}
            elif op == "tune":
                target_weights = dict(cur_weights)
        except BaseException:
            for p in new_pools.values():
                p.close()
            raise

        return ValidatedTransaction(
            request_id=req_id,
            op=op,
            fade_updates=fade_updates,
            momentum_damp=momentum_damp,
            adam_embed_lr_scale=embed_scale,
            weight_decay=weight_decay,
            grad_clip=grad_clip,
            snapshot_before_swap=snapshot_before_swap,
            new_pools=new_pools,
            target_weights=target_weights,
            raw_request=dict(raw),
        )

    def commit_transaction(
        self,
        tx: ValidatedTransaction,
        *,
        update_idx: int,
        step: int,
        processed_tokens: int,
        preswap_snapshot: Optional[str] = None,
    ) -> dict[str, Any]:
        self._current_update = int(update_idx)
        if self.accumulation_steps is not None:
            self._drawn_microsteps = max(0, int(update_idx) * self.accumulation_steps)
        start_w = self.current_weights(update_idx)
        for name, pool in tx.new_pools.items():
            self.pools[name] = pool
            start_w.setdefault(name, 0.0)
            self.deficits.setdefault(name, 0.0)

        self._pending_deferred_auto_damp = False
        if tx.op != "tune":
            self.has_hotswapped = True
            self.active_segment_id += 1
            if tx.fade_updates <= 0:
                self.transition = TransitionState(
                    active=False,
                    start_update=update_idx,
                    fade_updates=0,
                    start_weights=dict(start_w),
                    target_weights=dict(tx.target_weights),
                )
                for k in [k for k in list(self.pools) if tx.target_weights.get(k, 0.0) <= 0.0]:
                    self._retire_pool(k, reason=f"{tx.op}_immediate")
                live = normalize_weights({k: tx.target_weights[k] for k in self.pools})
                for k, w in live.items():
                    self.pools[k].weight = w
                self.deficits = {k: 0.0 for k in self.pools}
            else:
                self.transition = TransitionState(
                    active=True,
                    start_update=update_idx,
                    fade_updates=tx.fade_updates,
                    start_weights=dict(start_w),
                    target_weights=dict(tx.target_weights),
                )
                if tx.momentum_damp == "auto":
                    self._pending_deferred_auto_damp = True
            self._rebalance_prefetch_budget()
            self._refresh_metadata()

        if self._last_consumed_state is not None:
            self._last_consumed_state = self._capture_committed_state()

        record = {
            "id": tx.request_id,
            "op": tx.op,
            "step": int(step),
            "update": int(update_idx),
            "tokens": int(processed_tokens),
            "fade_updates": int(tx.fade_updates),
            "momentum_damp": tx.momentum_damp,
            "target_weights": {k: round(float(v), 6) for k, v in sorted(tx.target_weights.items())},
            "preswap_snapshot": preswap_snapshot,
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        self.history.append(record)
        return record

    def to_ledger(self) -> dict[str, Any]:
        snap = self._last_consumed_state if self._last_consumed_state is not None else self._capture_committed_state()
        return {
            "hotswap_version": HOTSWAP_VERSION,
            "active_segment_id": int(snap["active_segment_id"]),
            "active_mix": {
                "pools": snap["pools"],
                "transition": snap["transition"],
                "deficits": snap["deficits"],
                "drawn_microsteps": int(snap.get("drawn_microsteps", 0)),
                "pending_deferred_auto_damp": bool(snap.get("pending_deferred_auto_damp", False)),
            },
            "hotswap_history": list(self.history),
        }

    @classmethod
    def from_ledger(
        cls,
        progress: dict[str, Any],
        *,
        seq_len: int,
        batch_size: int,
        packed_attention: bool,
        cache_dir: Optional[str | Path],
        prefetch_budget: int,
        rank: int,
        world_size: int,
        expected_vocab_size: Optional[int],
        bearer_token: Optional[str] = None,
        source_factory: Optional[Callable[..., Any]] = None,
    ) -> "ElasticMixStream":
        if int(progress.get("hotswap_version", 0)) != HOTSWAP_VERSION:
            raise ValueError(f"unsupported hotswap_version={progress.get('hotswap_version')!r}")
        mix = progress.get("active_mix") or {}
        raw_pools = mix.get("pools") or {}
        if not raw_pools:
            raise ValueError("checkpoint active_mix has no pools")
        factory = source_factory or _default_xz_factory
        per_pool_prefetch = max(0, int(prefetch_budget) // max(1, len(raw_pools)))
        pools: dict[str, PoolState] = {}
        try:
            for name, info in raw_pools.items():
                fkw = dict(
                    source=info.get("source"),
                    relay_base_url=info.get("relay_base_url"),
                    bearer_token=bearer_token,
                    seq_len=seq_len,
                    batch_size=batch_size,
                    cache_dir=cache_dir,
                    prefetch_shards=per_pool_prefetch,
                    packed_attention=packed_attention,
                    rank=rank,
                    world_size=world_size,
                    expected_vocab_size=expected_vocab_size,
                )
                if factory is _default_xz_factory:
                    fkw["pool_name"] = str(name)
                loader = factory(**fkw)
                expected_fp = info.get("fingerprint")
                if expected_fp and loader.fingerprint != expected_fp:
                    loader.__exit__(None, None, None)
                    raise ValueError(
                        f"pool {name!r} fingerprint changed since resume checkpoint: "
                        f"{loader.fingerprint} != {expected_fp}"
                    )
                pools[str(name)] = PoolState(
                    str(name),
                    loader,
                    weight=float(info.get("weight", 1.0)),
                    cursor=info.get("cursor", (0, 0)),
                    pool_epoch=int(info.get("pool_epoch", 0)),
                    on_exhaust=str(info.get("on_exhaust", "retire")),
                    tokens_consumed=int(info.get("tokens_consumed", 0)),
                )
        except BaseException:
            for p in pools.values():
                p.close()
            raise
        return cls(
            pools,
            prefetch_budget=prefetch_budget,
            cache_dir=cache_dir,
            expected_vocab_size=expected_vocab_size,
            rank=rank,
            world_size=world_size,
            source_factory=factory,
            transition=TransitionState.from_dict(mix.get("transition")),
            deficits=mix.get("deficits") or {},
            history=progress.get("hotswap_history") or [],
            has_hotswapped=True,
            active_segment_id=int(progress.get("active_segment_id", 0)),
            drawn_microsteps=int(mix.get("drawn_microsteps", 0)),
            pending_deferred_auto_damp=bool(mix.get("pending_deferred_auto_damp", False)),
        )


def load_mix_config(
    config_path: str | Path,
    *,
    seq_len: int,
    batch_size: int,
    packed_attention: bool,
    cache_dir: Optional[str | Path],
    prefetch_budget: int,
    rank: int,
    world_size: int,
    expected_vocab_size: Optional[int],
    bearer_token: Optional[str] = None,
    source_factory: Optional[Callable[..., Any]] = None,
) -> ElasticMixStream:
    """Construct an initial multi-pool ``ElasticMixStream`` from a JSON mix file."""
    raw = json.loads(Path(config_path).read_text(encoding="utf-8"))
    raw_pools = raw.get("pools") if isinstance(raw, dict) else None
    if not isinstance(raw_pools, dict) or not raw_pools:
        raise ValueError("data_mix_config JSON must contain a non-empty 'pools' dict")
    factory = source_factory or _default_xz_factory
    per_pool_prefetch = max(0, int(prefetch_budget) // max(1, len(raw_pools)))
    pools: dict[str, PoolState] = {}
    try:
        for name, spec in raw_pools.items():
            fkw = dict(
                source=spec.get("source"),
                relay_base_url=spec.get("relay_base_url"),
                bearer_token=spec.get("bearer_token", bearer_token),
                seq_len=seq_len,
                batch_size=batch_size,
                cache_dir=cache_dir,
                prefetch_shards=per_pool_prefetch,
                packed_attention=packed_attention,
                rank=rank,
                world_size=world_size,
                expected_vocab_size=expected_vocab_size,
            )
            if factory is _default_xz_factory:
                fkw["pool_name"] = str(name)
            loader = factory(**fkw)
            pools[str(name)] = PoolState(
                str(name),
                loader,
                weight=float(spec.get("weight", 1.0)),
                cursor=spec.get("cursor", (0, 0)),
                on_exhaust=str(spec.get("on_exhaust", "retire")),
            )
    except BaseException:
        for p in pools.values():
            p.close()
        raise
    return ElasticMixStream(
        pools,
        prefetch_budget=prefetch_budget,
        cache_dir=cache_dir,
        expected_vocab_size=expected_vocab_size,
        rank=rank,
        world_size=world_size,
        source_factory=factory,
        has_hotswapped=True,
    )
