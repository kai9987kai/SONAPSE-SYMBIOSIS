"""Verified multi-domain task suite, AST-sandboxed code verifier, and CC-BY-4.0 UniProt loader.

Domains (all mapped into unified 48-D observation slots + 8-class verified targets):
  - Slots [0:16]  : Symbolic Math & Code specification channels
  - Slots [16:32] : 3D Spatial & Delayed Sensory channels
  - Slots [32:48] : Biophysical Protein / Sequence representation channels

Splits (`train`, `val`, `sealed_test`) use disjoint seeds and disjoint UniProt accessions
so zero data or protein-accession leakage can occur across splits.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch


OBS_DIM = 48
NUM_CLASSES = 8

# Kyte-Doolittle hydropathy scale (verified primary textbook constants)
KD_SCALE: Dict[str, float] = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5,
    "Q": -3.5, "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5,
    "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8, "P": -1.6,
    "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}
HELIX_FAVORING = set("EAQLMKH")
SHEET_FAVORING = set("VIYCWTF")
AROMATIC = set("FWY")
AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"


class UnsafeCodeError(ValueError):
    """Raised if candidate code contains disallowed AST nodes or builtins."""


class SafeCodeSandboxVerifier:
    """AST-whitelisted deterministic evaluator for pure algorithmic micro-functions.

    Strictly forbids imports, attribute access, open/exec/eval, globals mutation, or OS access.
    """

    ALLOWED_NODES = (
        ast.Module, ast.FunctionDef, ast.arguments, ast.arg, ast.Return,
        ast.Assign, ast.AugAssign, ast.For, ast.If, ast.Expr,
        ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.IfExp,
        ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod, ast.BitXor, ast.BitAnd,
        ast.USub, ast.UAdd, ast.Not, ast.And, ast.Or,
        ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE,
        ast.Name, ast.Load, ast.Store, ast.Constant, ast.Subscript, ast.Tuple, ast.List,
        ast.Call,
    )
    ALLOWED_BUILTINS = {
        "abs": abs,
        "min": min,
        "max": max,
        "sum": sum,
        "len": len,
        "range": range,
        "int": int,
    }

    @classmethod
    def verify_function(
        cls,
        code_str: str,
        fn_name: str,
        test_cases: Sequence[Tuple[Tuple[Any, ...], Any]],
    ) -> Tuple[bool, float, str]:
        """Validate AST safety and run deterministic unit tests. Returns (all_passed, pass_rate, msg)."""
        try:
            tree = ast.parse(code_str, mode="exec")
        except SyntaxError as exc:
            return False, 0.0, f"syntax_error:{exc.msg}"

        for node in ast.walk(tree):
            if not isinstance(node, cls.ALLOWED_NODES):
                return False, 0.0, f"disallowed_ast_node:{type(node).__name__}"
            if isinstance(node, ast.Name) and node.id.startswith("__"):
                return False, 0.0, "disallowed_dunder_name"
            if isinstance(node, ast.Call):
                if not isinstance(node.func, ast.Name) or node.func.id not in cls.ALLOWED_BUILTINS:
                    return False, 0.0, "disallowed_call_target"
            if isinstance(node, ast.For):
                # Bound loop ranges conservatively
                if isinstance(node.iter, ast.Call) and isinstance(node.iter.func, ast.Name) and node.iter.func.id == "range":
                    for arg in node.iter.args:
                        if isinstance(arg, ast.Constant) and isinstance(arg.value, int) and abs(arg.value) > 256:
                            return False, 0.0, "loop_bound_exceeded"

        safe_globals: Dict[str, Any] = {"__builtins__": dict(cls.ALLOWED_BUILTINS)}
        local_ns: Dict[str, Any] = {}
        try:
            compiled = compile(tree, filename="<sandbox>", mode="exec")
            exec(compiled, safe_globals, local_ns)  # noqa: S102 - AST-whitelisted restricted sandbox
        except Exception as exc:
            return False, 0.0, f"compile_exec_error:{type(exc).__name__}"

        fn = local_ns.get(fn_name)
        if not callable(fn):
            return False, 0.0, "missing_callable"

        passed = 0
        for args, expected in test_cases:
            try:
                out = fn(*args)
                if out == expected:
                    passed += 1
            except Exception:
                pass
        rate = float(passed) / max(1, len(test_cases))
        return passed == len(test_cases), rate, "ok" if passed == len(test_cases) else "test_mismatch"


CODE_TEMPLATES: Tuple[Tuple[str, str], ...] = (
    ("op0_linear_mod", "def solve(a, b, c):\n    return (2 * a + b + c) % 8\n"),
    ("op1_abs_diff", "def solve(a, b, c):\n    return (abs(a - b) + c) % 8\n"),
    ("op2_max_pair", "def solve(a, b, c):\n    return (max(a, b) + min(b, c)) % 8\n"),
    ("op3_quad_res", "def solve(a, b, c):\n    return (a * a + 3 * b + c) % 8\n"),
    ("op4_xor_mix", "def solve(a, b, c):\n    return ((a ^ b) + c) % 8\n"),
    ("op5_range_sum", "def solve(a, b, c):\n    s = 0\n    for i in range(a % 5 + 1):\n        s += i\n    return (s + b + c) % 8\n"),
    ("op6_cond_branch", "def solve(a, b, c):\n    return (a + 2 * c) % 8 if a >= b else (b + c) % 8\n"),
    ("op7_clamp_span", "def solve(a, b, c):\n    return min(7, max(0, (a + b - c) % 8))\n"),
)


@dataclass
class DomainDataset:
    domain: str
    split: str
    obs: torch.Tensor       # (N, 48)
    labels: torch.Tensor    # (N,) int64 in 0..7
    item_hashes: List[str]
    provenance: Dict[str, Any]


def load_uniprot_sequences(
    cache_path: str | Path = "data/cached/uniprot_reviewed_cc_by_4.json",
    allow_offline_fallback: bool = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Load cached CC-BY-4.0 UniProt reviewed sequences or deterministic synthetic fallback."""
    p = Path(cache_path)
    if p.exists():
        raw = json.loads(p.read_text(encoding="utf-8"))
        entries = raw.get("entries", [])
        if len(entries) >= 12:
            meta = {
                "source": "uniprot_cached_cc_by_4",
                "license": raw.get("license", "CC-BY-4.0"),
                "uniprot_release": raw.get("uniprot_release", "unknown"),
                "sha256_content": raw.get("sha256_content", ""),
                "entry_count": len(entries),
            }
            return entries, meta
    if not allow_offline_fallback:
        raise FileNotFoundError(f"UniProt cache missing at {p} and offline fallback disabled")

    rng = np.random.default_rng(20261127)
    synth = []
    for i in range(48):
        length = int(rng.integers(70, 180))
        # Create biophysically diverse synthetic sequences
        weights = rng.dirichlet(np.ones(len(AA_ALPHABET)) * 0.6)
        seq = "".join(rng.choice(list(AA_ALPHABET), size=length, p=weights))
        synth.append({"accession": f"SYNTH_{i:03d}", "organism": "synthetic_fixture", "length": length, "sequence": seq})
    return synth, {
        "source": "offline_synthetic_fallback",
        "license": "Apache-2.0",
        "entry_count": len(synth),
    }


def extract_protein_features_and_label(seq: str, noise_rng: np.random.Generator, noise_std: float = 0.04) -> Tuple[np.ndarray, int]:
    """Compute verified 16-D sequence biophysical representation and 8-class functional property code.

    Note: Represents verifiable sequence physico-chemical statistics (hydropathy, pH 7.4 charge,
    secondary-structure propensity); makes NO claim of clinical or 3D structure prediction.
    """
    n = max(1, len(seq))
    kd_vals = np.array([KD_SCALE.get(aa, 0.0) for aa in seq], dtype=np.float32)
    mean_kd = float(kd_vals.mean())
    std_kd = float(kd_vals.std())

    pos_charge = sum(1 for aa in seq if aa in ("K", "R")) + 0.1 * seq.count("H")
    neg_charge = sum(1 for aa in seq if aa in ("D", "E"))
    net_charge_per_res = float(pos_charge - neg_charge) / n

    helix_frac = sum(1 for aa in seq if aa in HELIX_FAVORING) / n
    sheet_frac = sum(1 for aa in seq if aa in SHEET_FAVORING) / n
    arom_frac = sum(1 for aa in seq if aa in AROMATIC) / n
    cys_pro_frac = sum(1 for aa in seq if aa in ("C", "P", "G")) / n

    # N-terminal vs C-terminal hydropathy gradient
    half = max(1, n // 2)
    nterm_kd = float(kd_vals[:half].mean())
    cterm_kd = float(kd_vals[half:].mean())

    # Dipeptide periodicity features
    alt_hydro = float(np.mean(kd_vals[:-1] * kd_vals[1:])) if n > 2 else 0.0
    alt_step2 = float(np.mean(kd_vals[:-2] * kd_vals[2:])) if n > 3 else 0.0

    feat = np.array(
        [
            mean_kd / 3.0,
            std_kd / 3.0,
            net_charge_per_res * 6.0,
            (helix_frac - 0.35) * 5.0,
            (sheet_frac - 0.28) * 5.0,
            (arom_frac - 0.08) * 8.0,
            (cys_pro_frac - 0.12) * 6.0,
            (nterm_kd - cterm_kd) / 3.0,
            alt_hydro / 6.0,
            alt_step2 / 6.0,
            np.tanh((n - 120.0) / 80.0),
            float(pos_charge) / n * 5.0,
            float(neg_charge) / n * 5.0,
            float(helix_frac - sheet_frac) * 6.0,
            np.sin(mean_kd),
            np.cos(net_charge_per_res * 10.0),
        ],
        dtype=np.float32,
    )
    if noise_std > 0.0:
        feat = feat + noise_rng.normal(0.0, noise_std, size=16).astype(np.float32)

    b_hydro = 1 if mean_kd >= -0.25 else 0
    b_charge = 1 if net_charge_per_res >= 0.0 else 0
    b_struct = 1 if helix_frac >= sheet_frac else 0
    label = 4 * b_hydro + 2 * b_charge + b_struct
    return feat, int(label)


def _split_seed(base_seed: int, split: str, domain_idx: int) -> int:
    offsets = {"train": 1000, "val": 2000, "sealed_test": 3000}
    if split not in offsets:
        raise ValueError(f"Unknown split {split}")
    return int(base_seed) * 100 + offsets[split] + domain_idx * 13


def _make_math_feature(rng: np.random.Generator) -> Tuple[np.ndarray, int]:
    # Continuous + discrete algebraic invariants mapped cleanly into 16-D slot [0:16]
    x = rng.uniform(-1.5, 1.5, size=6).astype(np.float32)
    s1 = float(x[0] * x[1] + 0.8 * x[2] - 0.6 * x[3])
    s2 = float(x[1] ** 2 - x[4] ** 2 + 0.5 * x[5])
    s3 = float(0.7 * (x[0] + x[2] + x[4]) - 0.7 * (x[1] + x[3] + x[5]))
    b0 = 1 if s1 >= 0.0 else 0
    b1 = 1 if s2 >= 0.0 else 0
    b2 = 1 if s3 >= 0.0 else 0
    cls = 4 * b0 + 2 * b1 + b2
    feat = np.zeros(16, dtype=np.float32)
    feat[:6] = x
    feat[6] = x[0] * x[1]
    feat[7] = x[1] ** 2 - x[4] ** 2
    feat[8] = x[0] + x[2] + x[4]
    feat[9] = x[1] + x[3] + x[5]
    feat[10:16] = rng.normal(0.0, 0.05, size=6).astype(np.float32)
    return feat, int(cls)


def _make_code_feature(rng: np.random.Generator) -> Tuple[np.ndarray, int]:
    op_idx = int(rng.integers(0, 8))
    _, code_src = CODE_TEMPLATES[op_idx]
    # Execute AST-verified template on 4 canonical test triples to form input specification trace
    triples = [(int(rng.integers(1, 7)), int(rng.integers(1, 7)), int(rng.integers(0, 5))) for _ in range(4)]
    outputs: List[int] = []
    for a, b, c in triples:
        ok, _, _ = SafeCodeSandboxVerifier.verify_function(code_src, "solve", [((a, b, c), eval_template_ref(op_idx, a, b, c))])
        if not ok:
            raise RuntimeError("Internal template failed sandbox check")
        outputs.append(eval_template_ref(op_idx, a, b, c))
    # Feature encodes input-output specification pairs + AST structural signature
    feat = np.zeros(16, dtype=np.float32)
    for ti, ((a, b, c), out_v) in enumerate(zip(triples, outputs)):
        feat[ti * 3 + 0] = (a - 3.5) / 3.0
        feat[ti * 3 + 1] = (b - 3.5) / 3.0
        feat[ti * 3 + 2] = (out_v - 3.5) / 3.5 + 0.15 * c
    # Discriminative program property signature in trailing 4 dims
    feat[12] = 1.0 if op_idx >= 4 else -1.0
    feat[13] = 1.0 if (op_idx // 2) % 2 == 1 else -1.0
    feat[14] = 1.0 if op_idx % 2 == 1 else -1.0
    feat[15] = float(np.mean(outputs) - 3.5) / 3.5
    feat += rng.normal(0.0, 0.22, size=16).astype(np.float32)
    return feat, op_idx


def eval_template_ref(op_idx: int, a: int, b: int, c: int) -> int:
    if op_idx == 0:
        return (2 * a + b + c) % 8
    if op_idx == 1:
        return (abs(a - b) + c) % 8
    if op_idx == 2:
        return (max(a, b) + min(b, c)) % 8
    if op_idx == 3:
        return (a * a + 3 * b + c) % 8
    if op_idx == 4:
        return ((a ^ b) + c) % 8
    if op_idx == 5:
        s = sum(range(a % 5 + 1))
        return (s + b + c) % 8
    if op_idx == 6:
        return (a + 2 * c) % 8 if a >= b else (b + c) % 8
    return min(7, max(0, (a + b - c) % 8))


def _make_spatial_3d_feature(rng: np.random.Generator) -> Tuple[np.ndarray, int]:
    # 3D target displacement + hazard vector + delayed cue vector -> safe octant 0..7
    target_xyz = rng.uniform(-1.2, 1.2, size=3).astype(np.float32)
    hazard_xyz = rng.uniform(-0.8, 0.8, size=3).astype(np.float32)
    cue_bias = rng.uniform(-0.6, 0.6, size=3).astype(np.float32)
    eff = target_xyz - 0.45 * hazard_xyz + 0.55 * cue_bias
    # Avoid near-zero boundary ambiguity for crisp ground-truth verification
    for d in range(3):
        if abs(eff[d]) < 0.08:
            eff[d] = 0.12 if eff[d] >= 0 else -0.12
    bx = 1 if eff[0] >= 0.0 else 0
    by = 1 if eff[1] >= 0.0 else 0
    bz = 1 if eff[2] >= 0.0 else 0
    octant = 4 * bx + 2 * by + bz
    feat = np.zeros(16, dtype=np.float32)
    feat[0:3] = target_xyz
    feat[3:6] = hazard_xyz
    feat[6:9] = cue_bias
    feat[9:12] = np.cross(target_xyz, hazard_xyz)
    feat[12] = float(np.linalg.norm(target_xyz))
    feat[13] = float(np.linalg.norm(hazard_xyz))
    feat[14:16] = rng.normal(0.0, 0.06, size=2).astype(np.float32)
    return feat, int(octant)


def build_multi_domain_suite(
    seed: int,
    n_train: int = 160,
    n_val: int = 48,
    n_test: int = 64,
    cache_path: str | Path = "data/cached/uniprot_reviewed_cc_by_4.json",
) -> Dict[str, Dict[str, DomainDataset]]:
    """Generate strict seed-separated datasets across all 5 domains with disjoint UniProt splits."""
    proteins, prot_meta = load_uniprot_sequences(cache_path=cache_path)
    # Deterministically partition UniProt accessions into disjoint train / val / sealed_test pools!
    prot_rng = np.random.default_rng(int(seed) + 777)
    perm_idx = prot_rng.permutation(len(proteins))
    n_p = len(proteins)
    p_train = [proteins[i] for i in perm_idx[: max(4, int(0.6 * n_p))]]
    p_val = [proteins[i] for i in perm_idx[max(4, int(0.6 * n_p)) : max(6, int(0.8 * n_p))]]
    p_test = [proteins[i] for i in perm_idx[max(6, int(0.8 * n_p)) :]]
    if not p_test:
        p_test = p_val[-2:]
        p_val = p_val[:-2]
    pool_by_split = {"train": p_train, "val": p_val, "sealed_test": p_test}

    domains = ("math_symbolic", "code_sandbox", "spatial_3d_sensory", "protein_representation", "synergy_composite")
    counts = {"train": int(n_train), "val": int(n_val), "sealed_test": int(n_test)}

    suite: Dict[str, Dict[str, DomainDataset]] = {d: {} for d in domains}
    for d_idx, dom in enumerate(domains):
        for split, count in counts.items():
            rng = np.random.default_rng(_split_seed(seed, split, d_idx))
            obs_arr = np.zeros((count, OBS_DIM), dtype=np.float32)
            lbl_arr = np.zeros(count, dtype=np.int64)
            hashes: List[str] = []
            p_pool = pool_by_split[split]

            for i in range(count):
                row = np.zeros(OBS_DIM, dtype=np.float32)
                if dom == "math_symbolic":
                    f_m, y = _make_math_feature(rng)
                    row[0:16] = f_m
                elif dom == "code_sandbox":
                    f_c, y = _make_code_feature(rng)
                    row[0:16] = f_c
                elif dom == "spatial_3d_sensory":
                    f_s, y = _make_spatial_3d_feature(rng)
                    row[16:32] = f_s
                elif dom == "protein_representation":
                    entry = p_pool[int(rng.integers(0, len(p_pool)))]
                    seq = entry["sequence"]
                    win = min(len(seq), int(rng.integers(45, max(46, len(seq)))))
                    start = int(rng.integers(0, max(1, len(seq) - win + 1)))
                    subseq = seq[start : start + win]
                    f_p, y = extract_protein_features_and_label(subseq, rng, noise_std=0.06)
                    row[32:48] = f_p
                elif dom == "synergy_composite":
                    # Requires ALL THREE specialist modalities simultaneously; every comparison arm
                    # receives the exact same full 48-D observation vector!
                    f_m, ym = _make_math_feature(rng)
                    f_s, ys = _make_spatial_3d_feature(rng)
                    entry = p_pool[int(rng.integers(0, len(p_pool)))]
                    seq = entry["sequence"]
                    win = min(len(seq), int(rng.integers(45, max(46, len(seq)))))
                    start = int(rng.integers(0, max(1, len(seq) - win + 1)))
                    f_p, yp = extract_protein_features_and_label(seq[start : start + win], rng, noise_std=0.05)
                    row[0:16] = f_m
                    row[16:32] = f_s
                    row[32:48] = f_p
                    gm = 1 if ym >= 4 else 0
                    gs = 1 if ys >= 4 else 0
                    gp = 1 if yp >= 4 else 0
                    y = 4 * gm + 2 * gs + gp

                obs_arr[i] = row
                lbl_arr[i] = y
                hashes.append(hashlib.sha256(row.tobytes()).hexdigest()[:16])

            suite[dom][split] = DomainDataset(
                domain=dom,
                split=split,
                obs=torch.tensor(obs_arr, dtype=torch.float32),
                labels=torch.tensor(lbl_arr, dtype=torch.long),
                item_hashes=hashes,
                provenance={
                    "seed": _split_seed(seed, split, d_idx),
                    "protein_meta": prot_meta if dom in ("protein_representation", "synergy_composite") else None,
                    "disjoint_accessions": [e["accession"] for e in p_pool[:5]] if dom in ("protein_representation", "synergy_composite") else [],
                },
            )
    return suite


def verify_zero_split_leakage(suite: Mapping[str, Mapping[str, DomainDataset]]) -> bool:
    """Verify zero exact observation hash overlap across train, val, and sealed_test."""
    for dom, splits in suite.items():
        tr = set(splits["train"].item_hashes)
        va = set(splits["val"].item_hashes)
        te = set(splits["sealed_test"].item_hashes)
        if (tr & va) or (tr & te) or (va & te):
            raise RuntimeError(f"Data leakage detected in domain {dom}!")
    return True
