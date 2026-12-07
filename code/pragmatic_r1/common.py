# -*- coding: utf-8 -*-
"""Shared data contract, SHA-256 input verification, and repo-relative directory layout for PCS-GL."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
CONTROL_ROOT = Path(os.environ.get("PCSGL_CONTROL_ROOT", str(REPO_ROOT)))
DATA_ROOT = Path(os.environ.get("PCSGL_DATA_ROOT", str(REPO_ROOT / "data")))
V5_RUNTIME_ROOT = Path(os.environ.get("PCSGL_WORKSPACE_ROOT", str(REPO_ROOT / "outputs")))
RUNTIME_ROOT = Path(os.environ.get("PCSGL_RUNTIME_ROOT", str(V5_RUNTIME_ROOT / "pragmatic_r1")))
TABLES_ROOT = Path(os.environ.get("PCSGL_TABLES_ROOT", str(V5_RUNTIME_ROOT / "tables_out")))

SPLITS: Dict[str, Tuple[int, int, int, int]] = {
    "ST-EVCDP": (0, 6048, 6912, 8640),
    "UrbanEV": (0, 3040, 3475, 4344),
}

BUDGETS: Dict[str, Dict[str, int]] = {
    "ST-EVCDP": {"B_L": 9500, "B_H": 18900},
    "UrbanEV": {"B_L": 4800},
}

SEQ_LEN = 12
HORIZON = 12
SEG_LEN = SEQ_LEN + HORIZON


def setup_cuda_dlls() -> None:
    """Optionally register an extra CUDA DLL directory on Windows via PCSGL_CUDA_DLL_DIR."""
    dll_env = os.environ.get("PCSGL_CUDA_DLL_DIR", "").strip()
    if dll_env:
        dll_dir = Path(dll_env)
        if dll_dir.is_dir():
            os.environ["PATH"] = str(dll_dir) + os.pathsep + os.environ.get("PATH", "")
            if hasattr(os, "add_dll_directory"):
                os.add_dll_directory(str(dll_dir))


def ensure_output_dirs() -> None:
    for sub in ("generators", "predictors", "predictions", "diagnostics", "logs"):
        (RUNTIME_ROOT / sub).mkdir(parents=True, exist_ok=True)
    (TABLES_ROOT / "tables").mkdir(parents=True, exist_ok=True)
    (TABLES_ROOT / "json").mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_frozen_inputs(dataset: str) -> Dict[str, str]:
    base = DATA_ROOT / dataset
    if not base.is_dir():
        raise FileNotFoundError(
            f"Dataset folder not found: {base}. See docs/DATA_PREPARATION.md to place {dataset} files under data/{dataset}/."
        )
    hash_cfg = REPO_ROOT / "configs" / "frozen_input_sha256.json"
    expected: Dict[str, str] = {}
    if hash_cfg.is_file():
        payload = json.loads(hash_cfg.read_text(encoding="utf-8"))
        expected = payload.get(dataset, {}).get("files", {})

    skip_check = os.environ.get("PCSGL_SKIP_HASH_CHECK", "0") == "1"
    hashes: Dict[str, str] = {}
    for name in ("demand.npy", "price.csv", "adj.csv", "adj_poi.csv"):
        p = base / name
        if not p.is_file():
            raise FileNotFoundError(f"Missing required input file: {p}")
        digest = sha256_file(p)
        if not skip_check and name in expected and expected[name] != digest:
            raise ValueError(
                f"SHA-256 mismatch for {p}: got {digest}, expected {expected[name]}. "
                f"Set PCSGL_SKIP_HASH_CHECK=1 if using custom-preprocessed CSV files."
            )
        hashes[name] = digest
    return hashes


def load_dataset_splits(dataset: str, include_test: bool = False) -> Dict[str, object]:
    """Load strictly partitioned chronological 70/10/20 splits without exposing test unless requested."""
    hashes = verify_frozen_inputs(dataset)
    s0, t_end, v_end, total = SPLITS[dataset]
    base = DATA_ROOT / dataset

    read_end = total if include_test else v_end
    dem_all = np.load(base / "demand.npy", mmap_mode="r", allow_pickle=False)
    if dem_all.shape[0] != total:
        raise ValueError(f"Unexpected total steps for {dataset}: {dem_all.shape}")

    prc_df = pd.read_csv(base / "price.csv", index_col=0, nrows=read_end)
    adj_df = pd.read_csv(base / "adj.csv", index_col=0)
    poi_df = pd.read_csv(base / "adj_poi.csv", index_col=0)

    nodes = tuple(str(c) for c in prc_df.columns)
    if tuple(str(c) for c in adj_df.columns) != nodes or tuple(str(c) for c in poi_df.columns) != nodes:
        raise ValueError(f"Node column order mismatch in {dataset}")

    prc_arr = prc_df.to_numpy(dtype=np.float32)
    adj_phy = adj_df.to_numpy(dtype=np.float32)
    adj_phy = ((adj_phy + adj_phy.T) > 0).astype(np.float32)
    adj_func = poi_df.to_numpy(dtype=np.float32)

    train_d = np.array(dem_all[s0:t_end], dtype=np.float32, copy=True)
    train_p = np.array(prc_arr[s0:t_end], dtype=np.float32, copy=True)
    val_d = np.array(dem_all[t_end:v_end], dtype=np.float32, copy=True)
    val_p = np.array(prc_arr[t_end:v_end], dtype=np.float32, copy=True)

    # Train-only statistics (strict zero leakage)
    p_mean = float(train_p.mean(dtype=np.float64))
    p_std = float(train_p.std(dtype=np.float64)) + 1e-6
    q90, q95 = [float(x) for x in np.quantile(train_d[SEG_LEN - 1:].ravel(), [0.90, 0.95])]
    p_q33, p_q67 = [float(x) for x in np.quantile(train_p.ravel(), [1.0 / 3.0, 2.0 / 3.0])]

    out: Dict[str, object] = {
        "dataset": dataset,
        "intervals": (s0, t_end, v_end, total),
        "num_nodes": len(nodes),
        "nodes": nodes,
        "hashes": hashes,
        "train_demand": train_d,
        "train_price": train_p,
        "val_demand": val_d,
        "val_price": val_p,
        "adj_phy": adj_phy,
        "adj_func": adj_func,
        "price_mean": p_mean,
        "price_std": p_std,
        "target_q90_q95": (q90, q95),
        "price_terciles": (p_q33, p_q67),
        "eligible_starts": np.arange(SEQ_LEN, len(train_d) - SEG_LEN + 1, dtype=np.int64),
    }
    if include_test:
        out["test_demand"] = np.array(dem_all[v_end:total], dtype=np.float32, copy=True)
        out["test_price"] = np.array(prc_arr[v_end:total], dtype=np.float32, copy=True)
    return out


def save_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
    tmp.replace(path)
