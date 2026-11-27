"""Immutable checkpoints, sparse parameter deltas, optimizer/plasticity rollback, and hash-chained journals."""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn


def state_dict_sha256(state_dict: Mapping[str, torch.Tensor]) -> str:
    """Deterministic SHA-256 digest of a PyTorch state_dict."""
    h = hashlib.sha256()
    for k in sorted(state_dict.keys()):
        t = state_dict[k].detach().cpu().contiguous()
        h.update(k.encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(str(t.dtype).encode("utf-8"))
        h.update(t.numpy().tobytes())
    return h.hexdigest()


@dataclass(frozen=True)
class SparseTensorDelta:
    """Sparse representation of parameter updates relative to an immutable base checkpoint."""
    key: str
    shape: Tuple[int, ...]
    flat_indices: np.ndarray
    values: np.ndarray

    def nnz(self) -> int:
        return int(self.values.size)


@dataclass(frozen=True)
class ImmutableCheckpoint:
    """Immutable snapshot of weights, optimizer state, and plasticity/homeostatic state."""
    checkpoint_id: str
    module_id: str
    created_at_utc: float
    seed: int
    weights_sha256: str
    parent_checkpoint_id: Optional[str]
    _frozen_weights: Dict[str, torch.Tensor] = field(repr=False)
    _frozen_optimizer: Optional[Dict[str, Any]] = field(default=None, repr=False)
    _frozen_plasticity: Dict[str, Any] = field(default_factory=dict, repr=False)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def capture(
        cls,
        checkpoint_id: str,
        module: nn.Module,
        module_id: str,
        seed: int,
        optimizer: Optional[torch.optim.Optimizer] = None,
        plasticity_state: Optional[Mapping[str, Any]] = None,
        parent_checkpoint_id: Optional[str] = None,
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> "ImmutableCheckpoint":
        frozen_w = {
            k: v.detach().cpu().clone()
            for k, v in module.state_dict().items()
        }
        for t in frozen_w.values():
            t.requires_grad_(False)
        w_hash = state_dict_sha256(frozen_w)
        frozen_opt = copy.deepcopy(optimizer.state_dict()) if optimizer is not None else None
        frozen_plast = copy.deepcopy(dict(plasticity_state)) if plasticity_state is not None else {}
        return cls(
            checkpoint_id=str(checkpoint_id),
            module_id=str(module_id),
            created_at_utc=time.time(),
            seed=int(seed),
            weights_sha256=w_hash,
            parent_checkpoint_id=parent_checkpoint_id,
            _frozen_weights=frozen_w,
            _frozen_optimizer=frozen_opt,
            _frozen_plasticity=frozen_plast,
            metadata=dict(metadata or {}),
        )

    def verify_integrity(self) -> bool:
        """Verify that stored frozen weights still match their creation SHA-256."""
        return state_dict_sha256(self._frozen_weights) == self.weights_sha256

    def restore(
        self,
        module: nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
    ) -> Dict[str, Any]:
        """Exact rollback of module weights, optimizer state, and plasticity state."""
        if not self.verify_integrity():
            raise RuntimeError(f"Checkpoint {self.checkpoint_id} failed SHA-256 integrity verification!")
        cloned = {k: v.clone() for k, v in self._frozen_weights.items()}
        module.load_state_dict(cloned, strict=True)
        if optimizer is not None and self._frozen_optimizer is not None:
            optimizer.load_state_dict(copy.deepcopy(self._frozen_optimizer))
        if hasattr(module, "load_plasticity_state"):
            module.load_plasticity_state(copy.deepcopy(self._frozen_plasticity))
        return copy.deepcopy(self._frozen_plasticity)

    def compute_sparse_delta(
        self,
        current_module: nn.Module,
        tol: float = 1e-7,
    ) -> Dict[str, SparseTensorDelta]:
        """Compute sparse parameter delta (cur - base) without mutating the base checkpoint."""
        cur_sd = current_module.state_dict()
        deltas: Dict[str, SparseTensorDelta] = {}
        for k, base_t in self._frozen_weights.items():
            if k not in cur_sd:
                continue
            diff = (cur_sd[k].detach().cpu() - base_t).reshape(-1).numpy()
            nz = np.flatnonzero(np.abs(diff) > tol)
            if nz.size > 0:
                deltas[k] = SparseTensorDelta(
                    key=k,
                    shape=tuple(base_t.shape),
                    flat_indices=nz.astype(np.int32),
                    values=diff[nz].astype(np.float32),
                )
        return deltas

    def save_to_disk(self, path: str | Path) -> Dict[str, Any]:
        """Save immutable checkpoint and manifest receipt to disk."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "checkpoint_id": self.checkpoint_id,
            "module_id": self.module_id,
            "created_at_utc": self.created_at_utc,
            "seed": self.seed,
            "weights_sha256": self.weights_sha256,
            "parent_checkpoint_id": self.parent_checkpoint_id,
            "weights": self._frozen_weights,
            "optimizer": self._frozen_optimizer,
            "plasticity": self._frozen_plasticity,
            "metadata": self.metadata,
        }
        torch.save(payload, p)
        file_sha = hashlib.sha256(p.read_bytes()).hexdigest()
        receipt = {
            "checkpoint_id": self.checkpoint_id,
            "module_id": self.module_id,
            "seed": self.seed,
            "weights_sha256": self.weights_sha256,
            "file_sha256": file_sha,
            "size_bytes": p.stat().st_size,
            "parent_checkpoint_id": self.parent_checkpoint_id,
            "metadata": self.metadata,
        }
        p.with_suffix(p.suffix + ".json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        return receipt

    @classmethod
    def load_from_disk(cls, path: str | Path) -> "ImmutableCheckpoint":
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        ckpt = cls(
            checkpoint_id=payload["checkpoint_id"],
            module_id=payload["module_id"],
            created_at_utc=payload["created_at_utc"],
            seed=payload["seed"],
            weights_sha256=payload["weights_sha256"],
            parent_checkpoint_id=payload.get("parent_checkpoint_id"),
            _frozen_weights=payload["weights"],
            _frozen_optimizer=payload.get("optimizer"),
            _frozen_plasticity=payload.get("plasticity", {}),
            metadata=payload.get("metadata", {}),
        )
        if not ckpt.verify_integrity():
            raise RuntimeError(f"Loaded checkpoint {path} failed SHA-256 verification!")
        return ckpt


class AppendOnlyJournal:
    """Cryptographically hash-chained append-only JSONL journal for lineage, negotiation, and interventions."""

    def __init__(self, path: Optional[str | Path] = None) -> None:
        self.path = Path(path) if path is not None else None
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._entries: List[Dict[str, Any]] = []
        self._prev_hash: str = "0" * 64

    @property
    def entries(self) -> List[Dict[str, Any]]:
        return list(self._entries)

    def append(self, event_type: str, payload: Mapping[str, Any]) -> Dict[str, Any]:
        record = {
            "seq": len(self._entries),
            "timestamp_utc": time.time(),
            "event_type": str(event_type),
            "prev_hash": self._prev_hash,
            "payload": dict(payload),
        }
        canonical = json.dumps(record, sort_keys=True, default=str).encode("utf-8")
        entry_hash = hashlib.sha256(canonical).hexdigest()
        record["entry_hash"] = entry_hash
        self._prev_hash = entry_hash
        self._entries.append(record)
        if self.path is not None:
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, default=str) + "\n")
        return record

    def verify_chain(self) -> bool:
        prev = "0" * 64
        for rec in self._entries:
            if rec.get("prev_hash") != prev:
                return False
            copy_rec = {k: v for k, v in rec.items() if k != "entry_hash"}
            expected = hashlib.sha256(
                json.dumps(copy_rec, sort_keys=True, default=str).encode("utf-8")
            ).hexdigest()
            if expected != rec.get("entry_hash"):
                return False
            prev = expected
        return True
