# -*- coding: utf-8 -*-
"""Clean, fast, leak-free PCS-GA (Full + E3 Ablations A1-A9) for Pragmatic R1."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from time import perf_counter
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_CODE = Path(__file__).resolve().parents[1]
if str(REPO_CODE) not in sys.path:
    sys.path.insert(0, str(REPO_CODE))

from models.pcs_ga import (
    AdaptiveDependencyGraph,
    GraphDependencyEncoder,
    LocalVolatilityDiscriminator,
    PCSGADiscriminator,
    SoftPriorGraphMixer,
    TemporalSmoothingRefiner,
    dependency_pattern_loss,
    frequency_loss,
    gradient_penalty,
    graph_autoencoder_loss,
    graph_contrastive_loss,
    graph_smooth_refinement_loss,
    latent_graph_matching_loss,
    price_regime_fidelity_loss,
    row_normalize,
    stat_fidelity_loss,
    temporal_transition_loss,
    volatility_fidelity_loss,
)
from pragmatic_r1.common import (
    RUNTIME_ROOT,
    SEG_LEN,
    SEQ_LEN,
    load_dataset_splits,
    save_json,
    sha256_file,
)


VARIANT_SPECS: Dict[str, Dict[str, object]] = {
    "Full": {"desc": "PCS-GA Full (all price, temporal, and multi-prior structural modules active)"},
    "A1": {"omit_gen_price": True, "desc": "w/o Explicit Price Input in G (price loss retained)"},
    "A2": {"zero_losses": ["regime"], "desc": "w/o Price-Regime Fidelity Loss (explicit price input retained)"},
    "A3": {"omit_gen_price": True, "zero_losses": ["regime"], "desc": "w/o Both Explicit Price Input and Price Loss"},
    "A4": {"price_shuffled": True, "desc": "Price-Shuffled Counterfactual (frozen Full checkpoint, permuted 24-step price windows)"},
    "A5": {"omit_adaptive": True, "desc": "w/o Adaptive Dependency Graph (physical + functional priors only)"},
    "A6": {"omit_physical": True, "desc": "w/o Physical Adjacency Prior (mask M updated to functional support + fresh encoder)"},
    "A7": {"omit_functional": True, "desc": "w/o Functional POI Prior (mask M updated to physical support + fresh encoder)"},
    "A8": {"omit_temporal": True, "zero_losses": ["local_adv", "diff", "vol", "freq"], "desc": "w/o Temporal Volatility Critic, Smoothing Refiner, and Temporal Losses"},
    "A9": {"omit_structural": True, "zero_losses": ["sc", "gs", "glat", "gcon", "gae"], "desc": "w/o Spatial Graph Propagation, Graph Encoder, and Structural Losses"},
}

BASE_LOSS_WEIGHTS: Dict[str, float] = {
    "adv": 0.05,
    "local_adv": 0.05,
    "rec": 9.0,
    "diff": 3.0,
    "vol": 1.2,
    "freq": 0.5,
    "stat": 0.5,
    "regime": 2.5,
    "sc": 0.6,
    "gs": 0.05,
    "glat": 1.0,
    "gcon": 0.25,
    "gae": 2.0,
}


class ZeroAdaptiveGraph(nn.Module):
    def __init__(self, num_nodes: int):
        super().__init__()
        self.register_buffer("zero", torch.zeros(num_nodes, num_nodes))

    def forward(self) -> torch.Tensor:
        return self.zero


class IdentityGraphMixer(nn.Module):
    def __init__(self, num_nodes: int):
        super().__init__()
        self.register_buffer("eye", torch.eye(num_nodes))

    def forward(self, _a_adp: torch.Tensor) -> torch.Tensor:
        return self.eye

    def candidate_mask(self) -> torch.Tensor:
        return self.eye


class PragmaticPCSGAGenerator(nn.Module):
    """Price-FiLM, history-aligned, multi-prior graph-temporal generator."""

    def __init__(
        self,
        num_nodes: int,
        segment_len: int = 24,
        seq_len: int = 12,
        noise_dim: int = 16,
        hidden_dim: int = 64,
        h_ctx: int = 16,
        use_refiner: bool = True,
        hist_dropout: float = 0.25,
    ):
        super().__init__()
        self.num_nodes = int(num_nodes)
        self.segment_len = int(segment_len)
        self.seq_len = int(seq_len)
        self.noise_dim = int(noise_dim)
        self.hidden_dim = int(hidden_dim)
        self.h_ctx = int(h_ctx)
        self.use_refiner = bool(use_refiner)

        self.node_emb = nn.Parameter(torch.randn(num_nodes, 16) * 0.05)
        self.hist_enc = nn.Sequential(
            nn.Linear(seq_len, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, segment_len * h_ctx),
        )
        self.hist_drop = nn.Dropout(p=hist_dropout)

        self.price_film = nn.Sequential(
            nn.Linear(2, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, hidden_dim * 2),
        )
        in_dim = noise_dim + h_ctx + 16 + 5
        self.input_proj = nn.Linear(in_dim, hidden_dim)
        self.graph_proj1 = nn.Linear(hidden_dim, hidden_dim)
        self.graph_proj2 = nn.Linear(hidden_dim, hidden_dim)
        self.tconv1 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=2)
        self.tconv2 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, dilation=2, padding=4)
        self.tconv3 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, dilation=4, padding=4)
        self.out_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.base_logit_proj = nn.Linear(2, 1)
        with torch.no_grad():
            self.base_logit_proj.weight.copy_(torch.tensor([[2.0, 1.0]]))
            self.base_logit_proj.bias.fill_(-1.5)
        self.refiner = TemporalSmoothingRefiner(hidden_dim=hidden_dim // 2, kernel_size=5)

    def forward(
        self,
        z: torch.Tensor,
        price_std: torch.Tensor,
        hist_demand: torch.Tensor,
        graph: torch.Tensor,
        omit_price: bool = False,
    ) -> torch.Tensor:
        b, n, s, _ = z.shape
        h_seq = self.hist_drop(self.hist_enc(hist_demand).view(b, n, s, self.h_ctx))
        anchor_last = hist_demand[:, :, -1:].expand(-1, -1, s)
        anchor_mean = hist_demand.mean(dim=-1, keepdim=True).expand(-1, -1, s)
        t_lin = torch.linspace(0.0, 1.0, s, device=z.device, dtype=z.dtype).view(1, 1, s).expand(b, n, s)
        t_sin = torch.sin(2.0 * math.pi * t_lin)
        t_cos = torch.cos(2.0 * math.pi * t_lin)
        n_emb = self.node_emb.view(1, n, 1, 16).expand(b, n, s, 16)

        x = torch.cat([
            z, h_seq, n_emb,
            anchor_last.unsqueeze(-1), anchor_mean.unsqueeze(-1),
            t_lin.unsqueeze(-1), t_sin.unsqueeze(-1), t_cos.unsqueeze(-1),
        ], dim=-1)
        h = F.gelu(self.input_proj(x))

        if not omit_price:
            p_diff = torch.cat([price_std[:, :, :1] * 0.0, price_std[:, :, 1:] - price_std[:, :, :-1]], dim=-1)
            p_feat = torch.stack([price_std, p_diff], dim=-1)
            gamma, beta = self.price_film(p_feat).chunk(2, dim=-1)
            h = h * (1.0 + 0.6 * torch.tanh(gamma)) + 0.6 * beta

        hg1 = torch.einsum("ij,bjsh->bish", graph, h)
        h = F.gelu(self.graph_proj1(h + hg1))

        ht = h.reshape(b * n, s, self.hidden_dim).transpose(1, 2)
        ht = F.gelu(self.tconv1(ht))
        ht = F.gelu(self.tconv2(ht))
        ht = F.gelu(self.tconv3(ht))
        h = h + ht.transpose(1, 2).reshape(b, n, s, self.hidden_dim)

        hg2 = torch.einsum("ij,bjsh->bish", graph, h)
        h = h + F.gelu(self.graph_proj2(hg2))

        base_in = torch.stack([anchor_last, anchor_mean], dim=-1)
        raw = torch.sigmoid(self.base_logit_proj(base_in).squeeze(-1) + self.out_head(h).squeeze(-1))
        if self.use_refiner:
            raw = self.refiner(raw)
        return torch.clamp(raw, 0.0, 1.0)


def _prep_norm_prior(mat: np.ndarray, zero_out: bool) -> torch.Tensor:
    t = torch.from_numpy(mat).float().cuda()
    if zero_out:
        return torch.eye(mat.shape[0], device="cuda", dtype=torch.float32)
    t = torch.clamp(t, min=0.0)
    if torch.count_nonzero(t.diag()) == 0:
        t = t + torch.eye(mat.shape[0], device="cuda", dtype=torch.float32)
    return row_normalize(t)


def build_pcsga_bundle(num_nodes: int, adj_phy: np.ndarray, adj_func: np.ndarray, variant: str) -> Dict[str, object]:
    spec = VARIANT_SPECS[variant]
    omit_adp = bool(spec.get("omit_adaptive", False))
    omit_phy = bool(spec.get("omit_physical", False))
    omit_func = bool(spec.get("omit_functional", False))
    omit_temp = bool(spec.get("omit_temporal", False))
    omit_struct = bool(spec.get("omit_structural", False))

    if omit_struct:
        adp = ZeroAdaptiveGraph(num_nodes).cuda()
        mixer = IdentityGraphMixer(num_nodes).cuda()
    else:
        adp = (ZeroAdaptiveGraph(num_nodes) if omit_adp else AdaptiveDependencyGraph(num_nodes, 16, 20)).cuda()
        a_phy = _prep_norm_prior(adj_phy, omit_phy)
        a_func = _prep_norm_prior(adj_func, omit_func)
        l_phy = 0.0 if omit_phy else 0.7
        l_func = 0.0 if omit_func else 0.3
        mixer = SoftPriorGraphMixer(a_phy, a_func, lambda_phy=l_phy, lambda_func=l_func, topk=20).cuda()

    gen = PragmaticPCSGAGenerator(
        num_nodes=num_nodes,
        segment_len=SEG_LEN,
        seq_len=SEQ_LEN,
        noise_dim=16,
        hidden_dim=64,
        h_ctx=16,
        use_refiner=not omit_temp,
        hist_dropout=0.25,
    ).cuda()
    disc = PCSGADiscriminator(num_nodes, 64).cuda()
    ldisc = None if omit_temp else LocalVolatilityDiscriminator(64).cuda()
    enc = None if omit_struct else GraphDependencyEncoder(64, 32).cuda()

    weights = dict(BASE_LOSS_WEIGHTS)
    for k in spec.get("zero_losses", []):
        weights[k] = 0.0

    return {
        "variant": variant,
        "spec": spec,
        "weights": weights,
        "adp": adp,
        "mixer": mixer,
        "gen": gen,
        "disc": disc,
        "ldisc": ldisc,
        "enc": enc,
    }


@torch.no_grad()
def sample_pcsga_windows(
    bundle: Dict[str, object],
    hist_arr: np.ndarray,
    prc_arr: np.ndarray,
    p_mean: float,
    p_std: float,
    sample_seed: int = 81723,
    noise_scale: float = 0.30,
    batch_size: int = 128,
) -> Tuple[np.ndarray, float]:
    gen: PragmaticPCSGAGenerator = bundle["gen"]
    adp = bundle["adp"]
    mixer = bundle["mixer"]
    omit_price = bool(bundle["spec"].get("omit_gen_price", False))
    gen.eval()
    adp.eval()
    mixer.eval()

    n_win, n_nodes, _ = hist_arr.shape
    s_len = prc_arr.shape[2]
    out = np.empty((n_win, n_nodes, s_len), dtype=np.float32)
    rng = torch.Generator(device="cuda").manual_seed(sample_seed)
    torch.cuda.synchronize()
    t0 = perf_counter()
    graph = mixer(adp())
    for i in range(0, n_win, batch_size):
        h_b = torch.from_numpy(np.ascontiguousarray(hist_arr[i:i + batch_size])).cuda()
        p_b = torch.from_numpy(np.ascontiguousarray(prc_arr[i:i + batch_size])).cuda()
        p_std_b = (p_b - p_mean) / p_std
        z = torch.randn(len(h_b), n_nodes, s_len, gen.noise_dim, device="cuda", generator=rng) * noise_scale
        y = gen(z, p_std_b, h_b, graph, omit_price=omit_price)
        out[i:i + len(h_b)] = y.cpu().numpy()
    torch.cuda.synchronize()
    return out, perf_counter() - t0


def train_or_load_pcsga(
    dataset: str,
    variant: str = "Full",
    seed: int = 2023,
    g_steps: Optional[int] = None,
    batch_size: int = 32,
    noise_scale: float = 0.30,
    sample_seed: int = 81723,
) -> Dict[str, object]:
    assert variant in VARIANT_SPECS, f"Unknown variant {variant}"
    if g_steps is None:
        g_steps = 1800 if dataset == "ST-EVCDP" else 1500

    out_dir = RUNTIME_ROOT / "generators" / f"{dataset}_PCSGA_{variant}_seed{seed}"
    meta_file = out_dir / "meta.json"
    if meta_file.is_file() and (out_dir / "generated.npy").is_file():
        return json.loads(meta_file.read_text(encoding="utf-8"))

    if variant == "A4":
        return _materialize_a4_price_shuffled(dataset, seed, noise_scale, sample_seed)

    out_dir.mkdir(parents=True, exist_ok=True)
    ds = load_dataset_splits(dataset, include_test=False)
    tr_d, tr_p = ds["train_demand"], ds["train_price"]
    phy, func = ds["adj_phy"], ds["adj_func"]
    eligible = ds["eligible_starts"]
    p_mean, p_std = float(ds["price_mean"]), float(ds["price_std"])
    n_nodes = int(ds["num_nodes"])

    idx_s = eligible[:, None] + np.arange(SEG_LEN)
    idx_h = eligible[:, None] - SEQ_LEN + np.arange(SEQ_LEN)
    hist_np = np.ascontiguousarray(tr_d[idx_h].transpose(0, 2, 1))
    prc_np = np.ascontiguousarray(tr_p[idx_s].transpose(0, 2, 1))
    real_np = np.ascontiguousarray(tr_d[idx_s].transpose(0, 2, 1))

    all_real = torch.from_numpy(real_np).cuda()
    all_hist = torch.from_numpy(hist_np).cuda()
    all_prc_raw = torch.from_numpy(prc_np).cuda()
    all_prc_std = (all_prc_raw - p_mean) / p_std

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    bundle = build_pcsga_bundle(n_nodes, phy, func, variant)
    gen, adp, mixer = bundle["gen"], bundle["adp"], bundle["mixer"]
    disc, ldisc, enc = bundle["disc"], bundle["ldisc"], bundle["enc"]
    w = bundle["weights"]
    omit_price = bool(bundle["spec"].get("omit_gen_price", False))

    g_params = list(gen.parameters()) + list(adp.parameters())
    opt_g = torch.optim.Adam(g_params, lr=8e-4, betas=(0.5, 0.9))
    opt_d = torch.optim.Adam(disc.parameters(), lr=4e-4, betas=(0.5, 0.9))
    opt_ld = torch.optim.Adam(ldisc.parameters(), lr=4e-4, betas=(0.5, 0.9)) if ldisc is not None else None
    opt_ge = torch.optim.Adam(enc.parameters(), lr=4e-4, betas=(0.5, 0.9)) if enc is not None else None
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=g_steps, eta_min=1e-4)

    mask = mixer.candidate_mask()
    support_count = int(torch.count_nonzero(mask).item())
    param_count = sum(p.numel() for m in (gen, adp, disc, ldisc, enc) if m is not None for p in m.parameters())

    rng = torch.Generator(device="cuda").manual_seed(seed)
    perm = torch.randperm(len(all_real), generator=rng, device="cuda")
    cur = 0

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = perf_counter()

    for step in range(1, g_steps + 1):
        gen.train()
        if cur + batch_size > len(all_real):
            perm = torch.randperm(len(all_real), generator=rng, device="cuda")
            cur = 0
        b = perm[cur:cur + batch_size]
        cur += batch_size
        real_b, hist_b, p_std_b, p_raw_b = all_real[b], all_hist[b], all_prc_std[b], all_prc_raw[b]

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            with torch.no_grad():
                g_fix = mixer(adp())
                z_d = torch.randn(batch_size, n_nodes, SEG_LEN, gen.noise_dim, device="cuda", generator=rng) * noise_scale
                fake_d = gen(z_d, p_std_b, hist_b, g_fix, omit_price=omit_price).float()
        g_fix_f = g_fix.float()
        d_loss = disc(fake_d, p_std_b, g_fix_f).mean() - disc(real_b, p_std_b, g_fix_f).mean()
        if step % 8 == 0:
            d_loss = d_loss + 8.0 * gradient_penalty(lambda x, p, g: disc(x, p, g), real_b, fake_d, p_std_b, g_fix_f, lambda_gp=10.0)
        opt_d.zero_grad(set_to_none=True)
        d_loss.backward()
        opt_d.step()

        if ldisc is not None and opt_ld is not None:
            ld_loss = ldisc(fake_d, p_std_b).mean() - ldisc(real_b, p_std_b).mean()
            if step % 8 == 0:
                ld_loss = ld_loss + 8.0 * gradient_penalty(lambda x, p: ldisc(x, p), real_b, fake_d, p_std_b, lambda_gp=10.0)
            opt_ld.zero_grad(set_to_none=True)
            ld_loss.backward()
            opt_ld.step()

        if enc is not None and opt_ge is not None and w["gae"] > 0 and step % 2 == 0:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                g_det = mixer(adp()).detach()
                ge_loss = w["gae"] * graph_autoencoder_loss(enc, real_b, p_std_b, g_det, mask.detach())
            opt_ge.zero_grad(set_to_none=True)
            ge_loss.backward()
            opt_ge.step()

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            g_cur = mixer(adp())
            z_g = torch.randn(batch_size, n_nodes, SEG_LEN, gen.noise_dim, device="cuda", generator=rng) * noise_scale
            fake = gen(z_g, p_std_b, hist_b, g_cur, omit_price=omit_price)
            fake_f, g_cur_f = fake.float(), g_cur.float()

            g_loss = -w["adv"] * disc(fake_f, p_std_b, g_cur_f).mean()
            if ldisc is not None and w["local_adv"] > 0:
                g_loss = g_loss - w["local_adv"] * ldisc(fake_f, p_std_b).mean()

            g_loss = g_loss + w["rec"] * F.smooth_l1_loss(fake_f, real_b, beta=0.04)
            g_loss = g_loss + w["stat"] * stat_fidelity_loss(real_b, fake_f)
            if w["diff"] > 0:
                g_loss = g_loss + w["diff"] * temporal_transition_loss(real_b, fake_f)
            if w["vol"] > 0:
                g_loss = g_loss + w["vol"] * volatility_fidelity_loss(real_b, fake_f)
            if w["freq"] > 0:
                g_loss = g_loss + w["freq"] * frequency_loss(real_b, fake_f)
            if w["regime"] > 0:
                g_loss = g_loss + w["regime"] * price_regime_fidelity_loss(real_b, fake_f, p_raw_b)
                if not omit_price:
                    # Counterfactual price-shift sensitivity regularizer: higher tariff should not raise demand
                    z_cf = z_g.detach()
                    p_hi = p_std_b + 0.75
                    fake_hi = gen(z_cf, p_hi, hist_b, g_cur.detach(), omit_price=False).float()
                    g_loss = g_loss + 0.5 * F.relu(fake_hi - fake_f + 0.015).mean()
            if w["sc"] > 0:
                g_loss = g_loss + w["sc"] * dependency_pattern_loss(real_b, fake_f, mask=mask)
            if w["gs"] > 0:
                g_loss = g_loss + w["gs"] * graph_smooth_refinement_loss(fake_f, g_cur_f)
            if enc is not None and (w["glat"] > 0 or w["gcon"] > 0):
                enc.requires_grad_(False)
                with torch.no_grad():
                    rn, rg = enc(real_b, p_std_b, g_cur.detach())
                fn, fg = enc(fake, p_std_b, g_cur.detach())
                enc.requires_grad_(True)
                g_loss = g_loss + w["glat"] * latent_graph_matching_loss(rn.float(), rg.float(), fn.float(), fg.float())
                g_loss = g_loss + w["gcon"] * graph_contrastive_loss(rg.float(), fg.float(), 0.2)

        opt_g.zero_grad(set_to_none=True)
        g_loss.backward()
        torch.nn.utils.clip_grad_norm_(g_params, 5.0, foreach=True)
        opt_g.step()
        sched_g.step()

    torch.cuda.synchronize()
    train_sec = perf_counter() - t0
    peak_mib = float(torch.cuda.max_memory_allocated() / (1024 ** 2))

    ckpt_payload = {
        "dataset": dataset,
        "variant": variant,
        "seed": seed,
        "price_mean": p_mean,
        "price_std": p_std,
        "noise_scale": noise_scale,
        "gen": gen.state_dict(),
        "adp": adp.state_dict(),
        "mixer": mixer.state_dict(),
    }
    torch.save(ckpt_payload, out_dir / "last.pt")

    syn, syn_sec = sample_pcsga_windows(bundle, hist_np, prc_np, p_mean, p_std, sample_seed, noise_scale)
    np.save(out_dir / "generated.npy", syn)
    np.save(out_dir / "starts.npy", eligible)

    meta = {
        "dataset": dataset,
        "method": "PCS-GA",
        "variant": variant,
        "description": VARIANT_SPECS[variant]["desc"],
        "seed": seed,
        "sample_seed": sample_seed,
        "train_updates": g_steps,
        "batch_size": batch_size,
        "supervision_mask_support": support_count,
        "parameter_count": int(param_count),
        "train_seconds": train_sec,
        "synthesis_seconds": syn_sec,
        "peak_vram_mib": peak_mib,
        "raw_outside": 0.0,
        "checkpoint_path": str(out_dir / "last.pt"),
        "generated_path": str(out_dir / "generated.npy"),
        "starts_path": str(out_dir / "starts.npy"),
        "generated_sha256": sha256_file(out_dir / "generated.npy"),
    }
    save_json(meta_file, meta)
    print(f"[{dataset} PCS-GA {variant} s={seed}] steps={g_steps} support={support_count} train={train_sec:.1f}s syn={syn_sec:.2f}s", flush=True)
    return meta


def _materialize_a4_price_shuffled(dataset: str, seed: int, noise_scale: float, sample_seed: int) -> Dict[str, object]:
    full_meta = train_or_load_pcsga(dataset, variant="Full", seed=seed, noise_scale=noise_scale, sample_seed=sample_seed)
    out_dir = RUNTIME_ROOT / "generators" / f"{dataset}_PCSGA_A4_seed{seed}"
    meta_file = out_dir / "meta.json"
    if meta_file.is_file() and (out_dir / "generated.npy").is_file():
        return json.loads(meta_file.read_text(encoding="utf-8"))

    out_dir.mkdir(parents=True, exist_ok=True)
    ds = load_dataset_splits(dataset, include_test=False)
    tr_d, tr_p = ds["train_demand"], ds["train_price"]
    phy, func = ds["adj_phy"], ds["adj_func"]
    eligible = ds["eligible_starts"]

    ckpt = torch.load(full_meta["checkpoint_path"], map_location="cuda", weights_only=False)
    bundle = build_pcsga_bundle(int(ds["num_nodes"]), phy, func, "Full")
    bundle["gen"].load_state_dict(ckpt["gen"])
    bundle["adp"].load_state_dict(ckpt["adp"])
    bundle["mixer"].load_state_dict(ckpt["mixer"])

    perm = np.random.Generator(np.random.PCG64(seed)).permutation(len(eligible))
    shuf_starts = eligible[perm]
    idx_h = eligible[:, None] - SEQ_LEN + np.arange(SEQ_LEN)
    idx_s_shuf = shuf_starts[:, None] + np.arange(SEG_LEN)
    idx_s_orig = eligible[:, None] + np.arange(SEG_LEN)

    hist_np = np.ascontiguousarray(tr_d[idx_h].transpose(0, 2, 1))
    prc_shuf_np = np.ascontiguousarray(tr_p[idx_s_shuf].transpose(0, 2, 1))
    prc_orig_np = np.ascontiguousarray(tr_p[idx_s_orig].transpose(0, 2, 1))
    changed = int(np.any(prc_shuf_np != prc_orig_np, axis=(1, 2)).sum())

    syn, syn_sec = sample_pcsga_windows(
        bundle, hist_np, prc_shuf_np, float(ckpt["price_mean"]), float(ckpt["price_std"]),
        sample_seed=sample_seed, noise_scale=noise_scale,
    )
    np.save(out_dir / "generated.npy", syn)
    np.save(out_dir / "starts.npy", eligible)
    np.save(out_dir / "permutation.npy", perm)

    meta = {
        "dataset": dataset,
        "method": "PCS-GA",
        "variant": "A4",
        "description": VARIANT_SPECS["A4"]["desc"],
        "seed": seed,
        "sample_seed": sample_seed,
        "parent_checkpoint": full_meta["checkpoint_path"],
        "changed_price_windows": changed,
        "total_windows": int(len(eligible)),
        "train_updates": 0,
        "train_seconds": 0.0,
        "synthesis_seconds": syn_sec,
        "peak_vram_mib": 0.0,
        "parameter_count": int(full_meta["parameter_count"]),
        "raw_outside": 0.0,
        "generated_path": str(out_dir / "generated.npy"),
        "starts_path": str(out_dir / "starts.npy"),
        "permutation_path": str(out_dir / "permutation.npy"),
        "generated_sha256": sha256_file(out_dir / "generated.npy"),
    }
    save_json(meta_file, meta)
    print(f"[{dataset} PCS-GA A4 s={seed}] changed={changed}/{len(eligible)} syn={syn_sec:.2f}s", flush=True)
    return meta


def load_pcsga_for_eval(meta: Dict[str, object], ds: Dict[str, object]) -> Tuple[Dict[str, object], float, float, float]:
    variant = str(meta["variant"])
    ckpt_path = meta["parent_checkpoint"] if variant == "A4" else meta["checkpoint_path"]
    ckpt = torch.load(ckpt_path, map_location="cuda", weights_only=False)
    build_var = "Full" if variant == "A4" else variant
    bundle = build_pcsga_bundle(int(ds["num_nodes"]), ds["adj_phy"], ds["adj_func"], build_var)
    bundle["gen"].load_state_dict(ckpt["gen"])
    bundle["adp"].load_state_dict(ckpt["adp"])
    bundle["mixer"].load_state_dict(ckpt["mixer"])
    return bundle, float(ckpt["price_mean"]), float(ckpt["price_std"]), float(ckpt["noise_scale"])
