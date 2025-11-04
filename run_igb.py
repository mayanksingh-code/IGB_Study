#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
IGB MLP initialization study — updated with baseline lines at 1/C
Changes included:
1) Std of logits: per-class std across dataset, then average across classes.
2) Max of p_c: linear and log-x histograms.
3) Log-x versions for probability plots to avoid single tall bar.
4) Cleaner plots: FD binning for scalar-per-init metrics.
5) Variants only: ReLU baseline; ReLU + LayerNorm (after ReLU);
                  Linear baseline; Linear + LayerNorm (after Linear).
   (BatchNorm removed)
6) Add vertical reference line at 1/C on G0, Gmax, p_c, and max p_c plots.
"""

import os
import json
import shutil
from dataclasses import dataclass
from typing import Tuple, List, Dict, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

# -----------------------------
# Configs
# -----------------------------
def in_kaggle() -> bool:
    return os.path.exists("/kaggle/working")

CLASSES_LIST = [10, 500, 5000]
VARIANTS = [
    ("relu",   "none"),                 # baseline
    ("relu",   "layernorm_postrelu"),   # LN after ReLU
    ("linear", "none"),                 # baseline
    ("linear", "layernorm_postlinear"), # LN after Linear
]
NUM_INITS_LIST = [600, 1000]  # adjust if you like

DEFAULT_INPUT_DIM = 1000
DEFAULT_WIDTH     = 1000
DEFAULT_DEPTH     = 10
DEFAULT_DATASET_SIZE = 10000

# -----------------------------
# Helpers
# -----------------------------
def ensure_dir(d: str) -> str:
    os.makedirs(d, exist_ok=True)
    return d

def set_global_seed(seed: int = 1234):
    np.random.seed(seed)
    torch.manual_seed(seed)

def adaptive_batch_size(num_classes: int, width: int, input_dim: int) -> int:
    if num_classes >= 5000:
        return 256
    if width >= 1000 or input_dim >= 1000:
        return 512
    return 2048

@dataclass
class Config:
    input_dim: int = DEFAULT_INPUT_DIM
    width: int = DEFAULT_WIDTH
    depth: int = DEFAULT_DEPTH
    num_classes: int = 10
    activation: str = "relu"   # relu | linear
    norm: str = "none"         # none | layernorm_postrelu | layernorm_postlinear
    dataset_size: int = DEFAULT_DATASET_SIZE
    batch_size: int = 2048
    num_inits: int = 600
    device: str = "cpu"
    out_dir: str = "/kaggle/working/igb_results" if in_kaggle() else "./igb_results"
    title_prefix: Optional[str] = None
    zip_results: bool = True

# -----------------------------
# Model
# -----------------------------
class MLP(nn.Module):
    """
    Hidden wiring (per request):
      - ReLU baseline:           Linear -> ReLU
      - ReLU + LN (post-ReLU):   Linear -> ReLU -> LayerNorm
      - Linear baseline:         Linear
      - Linear + LN (post-Linear): Linear -> LayerNorm
    Output: Linear -> logits (no norm); softmax only used for plotting probs.
    """
    def __init__(self, input_dim: int, width: int, depth: int, num_classes: int,
                 activation: str = "relu", norm: str = "none"):
        super().__init__()
        assert activation in ["relu", "linear"]
        assert norm in ["none", "layernorm_postrelu", "layernorm_postlinear"]

        layers: List[nn.Module] = []
        dims = [input_dim] + [width] * depth
        self._act_name = activation

        for i in range(len(dims) - 1):
            in_d, out_d = dims[i], dims[i+1]
            layers.append(nn.Linear(in_d, out_d, bias=True))
            if activation == "relu":
                layers.append(nn.ReLU(inplace=False))
                if norm == "layernorm_postrelu":
                    layers.append(nn.LayerNorm(out_d, elementwise_affine=True))
            else:
                if norm == "layernorm_postlinear":
                    layers.append(nn.LayerNorm(out_d, elementwise_affine=True))

        layers.append(nn.Linear(dims[-1], num_classes, bias=True))
        self.net = nn.Sequential(*layers)
        self.reset_parameters()

    def reset_parameters(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                if self._act_name == "relu":
                    nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                else:
                    nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                if m.weight is not None:
                    nn.init.ones_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor):
        logits = self.net(x)
        probs  = torch.softmax(logits, dim=-1)
        return logits, probs

# -----------------------------
# Data
# -----------------------------
def synthetic_dataset(cfg: Config) -> torch.Tensor:
    return torch.randn(cfg.dataset_size, cfg.input_dim)

# -----------------------------
# Metrics (per-init)
# -----------------------------
@torch.no_grad()
def run_one_init_and_metrics(cfg: Config, model: MLP, x_data: torch.Tensor,
                             prob_hist_edges_lin: np.ndarray,
                             prob_hist_edges_log: np.ndarray,
                             maxp_hist_edges_lin: np.ndarray,
                             maxp_hist_edges_log: np.ndarray) -> Dict[str, float | np.ndarray]:
    """
    mean_logits: avg across classes per sample, then avg over dataset
    std_logits:  per-class std across dataset, then avg over classes  (NEW)
    g0, gmax:    class-0 fraction, dominant-class fraction
    prob/maxp:   pooled histograms (linear + log-x)
    """
    device = cfg.device
    model.to(device).eval()

    D = x_data.shape[0]
    C = cfg.num_classes

    mean_logits_acc = 0.0

    # per-class accumulators across dataset: E[x], E[x^2]
    sum_per_class   = torch.zeros(C, dtype=torch.float64)
    sumsq_per_class = torch.zeros(C, dtype=torch.float64)

    class_counts = torch.zeros(C, dtype=torch.long)

    prob_hist_counts_lin = np.zeros(len(prob_hist_edges_lin) - 1, dtype=np.int64)
    prob_hist_counts_log = np.zeros(len(prob_hist_edges_log) - 1, dtype=np.int64)
    maxp_hist_counts_lin = np.zeros(len(maxp_hist_edges_lin) - 1, dtype=np.int64)
    maxp_hist_counts_log = np.zeros(len(maxp_hist_edges_log) - 1, dtype=np.int64)

    for i in range(0, D, cfg.batch_size):
        xb = x_data[i:i+cfg.batch_size].to(device)
        logits, probs = model(xb)

        # mean logits (old def)
        mean_logits_acc += logits.mean(dim=-1).sum().item()

        # per-class sums across dataset
        sum_per_class   += logits.sum(dim=0).double().cpu()
        sumsq_per_class += (logits.double().pow(2).sum(dim=0)).cpu()

        # predictions
        preds = torch.argmax(logits, dim=-1)
        class_counts += torch.bincount(preds, minlength=C)

        # pooled p_c (linear bins)
        prob_vals = probs.detach().cpu().numpy().ravel()
        c_lin, _ = np.histogram(prob_vals, bins=prob_hist_edges_lin)
        prob_hist_counts_lin += c_lin
        # pooled p_c (log-x bins)
        prob_vals_clipped = np.clip(prob_vals, 1e-12, 1.0)
        c_log, _ = np.histogram(prob_vals_clipped, bins=prob_hist_edges_log)
        prob_hist_counts_log += c_log

        # max p_c per sample (linear + log-x)
        maxp = probs.max(dim=1).values.detach().cpu().numpy()
        c_mlin, _ = np.histogram(maxp, bins=maxp_hist_edges_lin)
        maxp_hist_counts_lin += c_mlin
        maxp_clip = np.clip(maxp, 1e-12, 1.0)
        c_mlog, _ = np.histogram(maxp_clip, bins=maxp_hist_edges_log)
        maxp_hist_counts_log += c_mlog

    mean_logits = mean_logits_acc / D

    # std per class across dataset, then average across classes
    mean_per_class = (sum_per_class / D).numpy()
    ex2_per_class  = (sumsq_per_class / D).numpy()
    var_per_class  = np.maximum(ex2_per_class - mean_per_class**2, 0.0)
    std_per_class  = np.sqrt(var_per_class)
    std_logits_new = float(std_per_class.mean())

    fractions = class_counts.float() / float(D)
    g0   = float(fractions[0].item())
    gmax = float(fractions.max().item())

    return {
        "mean_logits": mean_logits,
        "std_logits": std_logits_new,
        "g0": g0,
        "gmax": gmax,
        "prob_hist_counts_lin": prob_hist_counts_lin,
        "prob_hist_counts_log": prob_hist_counts_log,
        "maxp_hist_counts_lin": maxp_hist_counts_lin,
        "maxp_hist_counts_log": maxp_hist_counts_log,
    }

# -----------------------------
# Plot helpers (with vline at 1/C)
# -----------------------------
def nice_hist(values: np.ndarray,
              title: str, xlabel: str, out_path: str,
              bins_strategy="fd", vline: Optional[float] = None, xlog: bool=False):
    plt.figure()
    try:
        bins = np.histogram_bin_edges(values, bins=bins_strategy)
    except Exception:
        bins = 'auto'
    plt.hist(values, bins=bins, edgecolor='black', linewidth=0.6)
    if vline is not None and vline > 0:
        ax = plt.gca()
        ax.axvline(vline, ls='--', lw=1.5, color='red', label=f'1/C = {vline:.4g}')
        ax.legend(loc='best', frameon=False)
    if xlog:
        plt.xscale('log')
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("count")
    plt.tight_layout()
    plt.savefig(out_path, dpi=170)
    plt.close()

def bar_from_counts(edges: np.ndarray, counts: np.ndarray,
                    title: str, xlabel: str, out_path: str,
                    logx: bool = False, vline: Optional[float] = None):
    centers = 0.5*(edges[:-1] + edges[1:])
    widths  = (edges[1:] - edges[:-1])
    plt.figure()
    plt.bar(centers, counts, width=widths, edgecolor='black', linewidth=0.4)
    ax = plt.gca()
    if vline is not None and vline > 0:
        ax.axvline(vline, ls='--', lw=1.5, color='red', label=f'1/C = {vline:.4g}')
    if logx:
        ax.set_xscale('log')
    if vline is not None and vline > 0:
        ax.legend(loc='best', frameon=False)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("count")
    plt.tight_layout()
    plt.savefig(out_path, dpi=170)
    plt.close()

# -----------------------------
# Runner
# -----------------------------
def build_model(cfg: Config) -> MLP:
    return MLP(cfg.input_dim, cfg.width, cfg.depth, cfg.num_classes, cfg.activation, cfg.norm)

def run_sweep_for_N(N: int, cfg_base: Config, classes_list: List[int], variants: List[Tuple[str, str]]):
    print(f"\n=== Running sweep for N={N} ===")
    x = synthetic_dataset(cfg_base)

    # probability binning
    prob_edges_lin  = np.linspace(0.0, 1.0, 61)     # 60 linear bins
    prob_edges_log  = np.logspace(-12, 0, 60)       # 59 log-spaced bins (1e-12..1]
    maxp_edges_lin  = np.linspace(0.0, 1.0, 61)
    maxp_edges_log  = np.logspace(-12, 0, 60)

    for C in classes_list:
        invC = 1.0 / float(C)
        for (act, norm) in variants:
            bs = adaptive_batch_size(C, cfg_base.width, cfg_base.input_dim)
            cfg = Config(
                input_dim=cfg_base.input_dim,
                width=cfg_base.width,
                depth=cfg_base.depth,
                num_classes=C,
                activation=act,
                norm=norm,
                dataset_size=cfg_base.dataset_size,
                batch_size=bs,
                num_inits=N,
                device=cfg_base.device,
                out_dir=cfg_base.out_dir,
                title_prefix=cfg_base.title_prefix,
                zip_results=False
            )

            tag = f"C{C}_{act}_{norm}_N{N}_D{cfg.dataset_size}"
            subdir = ensure_dir(os.path.join(cfg.out_dir, tag))

            mean_logits_vals = np.zeros(N, dtype=np.float64)
            std_logits_vals  = np.zeros(N, dtype=np.float64)
            g0_vals          = np.zeros(N, dtype=np.float64)
            gmax_vals        = np.zeros(N, dtype=np.float64)
            prob_counts_lin_total  = np.zeros(len(prob_edges_lin) - 1, dtype=np.int64)
            prob_counts_log_total  = np.zeros(len(prob_edges_log) - 1, dtype=np.int64)
            maxp_counts_lin_total  = np.zeros(len(maxp_edges_lin) - 1, dtype=np.int64)
            maxp_counts_log_total  = np.zeros(len(maxp_edges_log) - 1, dtype=np.int64)

            # Seed per combo
            set_global_seed(1234 + C + (0 if act=="relu" else 100) + (0 if "none" in norm else 2)*1000)

            for n in range(N):
                torch.manual_seed(torch.initial_seed() + n + 1)
                model = build_model(cfg)
                m = run_one_init_and_metrics(
                    cfg, model, x,
                    prob_hist_edges_lin=prob_edges_lin,
                    prob_hist_edges_log=prob_edges_log,
                    maxp_hist_edges_lin=maxp_edges_lin,
                    maxp_hist_edges_log=maxp_edges_log,
                )
                mean_logits_vals[n] = m["mean_logits"]
                std_logits_vals[n]  = m["std_logits"]
                g0_vals[n]          = m["g0"]
                gmax_vals[n]        = m["gmax"]
                prob_counts_lin_total += m["prob_hist_counts_lin"]
                prob_counts_log_total += m["prob_hist_counts_log"]
                maxp_counts_lin_total += m["maxp_hist_counts_lin"]
                maxp_counts_log_total += m["maxp_hist_counts_log"]

                if (n+1) % max(1, N//10) == 0:
                    print(f"[{tag}] init {n+1}/{N} done. (batch_size={cfg.batch_size})")

            # Save metrics
            pd.DataFrame({
                "mean_logits": mean_logits_vals,
                "std_logits": std_logits_vals,
                "g0": g0_vals,
                "gmax": gmax_vals
            }).to_csv(os.path.join(subdir, "per_init_metrics.csv"), index=False)

            base_title = f"{cfg.title_prefix+' - ' if cfg.title_prefix else ''}{tag}"

            # Mean logits (no baseline line)
            nice_hist(mean_logits_vals,
                      title=f"{base_title} | Mean of Logits",
                      xlabel="mean(logits across classes), averaged over dataset",
                      out_path=os.path.join(subdir, "hist_mean_logits.png"))

            # Std logits (no baseline line)
            nice_hist(std_logits_vals,
                      title=f"{base_title} | Std of Logits (per-node across dataset, then avg across classes)",
                      xlabel="std per class (across dataset), then averaged across classes",
                      out_path=os.path.join(subdir, "hist_std_logits.png"))

            # G0 / Gmax with baseline vline at 1/C
            nice_hist(g0_vals,
                      title=f"{base_title} | G0 Fraction",
                      xlabel="fraction predicted as class 0",
                      out_path=os.path.join(subdir, "hist_g0.png"),
                      vline=invC)
            nice_hist(gmax_vals,
                      title=f"{base_title} | Gmax Fraction",
                      xlabel="max_c fraction predicted as class c",
                      out_path=os.path.join(subdir, "hist_gmax.png"),
                      vline=invC)

            # Pooled p_c — linear & log-x with vline at 1/C
            bar_from_counts(prob_edges_lin, prob_counts_lin_total,
                            title=f"{base_title} | Distribution of p_c (linear bins)",
                            xlabel="p_c",
                            out_path=os.path.join(subdir, "hist_probs.png"),
                            logx=False, vline=invC)
            bar_from_counts(prob_edges_log, prob_counts_log_total,
                            title=f"{base_title} | Distribution of p_c (log-x bins)",
                            xlabel="p_c (log scale)",
                            out_path=os.path.join(subdir, "hist_probs_logx.png"),
                            logx=True, vline=invC)

            # Max probability per sample — linear & log-x with vline at 1/C
            bar_from_counts(maxp_edges_lin, maxp_counts_lin_total,
                            title=f"{base_title} | Distribution of max p_c per sample (linear bins)",
                            xlabel="max_c p_c",
                            out_path=os.path.join(subdir, "hist_maxp.png"),
                            logx=False, vline=invC)
            bar_from_counts(maxp_edges_log, maxp_counts_log_total,
                            title=f"{base_title} | Distribution of max p_c per sample (log-x bins)",
                            xlabel="max_c p_c (log scale)",
                            out_path=os.path.join(subdir, "hist_maxp_logx.png"),
                            logx=True, vline=invC)

            # Summary JSON
            with open(os.path.join(subdir, "summary.json"), "w") as f:
                json.dump({
                    "config": {"classes": C, "activation": act, "norm": norm,
                               "num_inits": N, "dataset_size": cfg.dataset_size,
                               "input_dim": cfg.input_dim, "width": cfg.width, "depth": cfg.depth,
                               "batch_size": cfg.batch_size},
                    "mean_logits": {"mean": float(mean_logits_vals.mean()), "std": float(mean_logits_vals.std())},
                    "std_logits":  {"mean": float(std_logits_vals.mean()),  "std": float(std_logits_vals.std())},
                    "g0":          {"mean": float(g0_vals.mean()),          "std": float(g0_vals.std())},
                    "gmax":        {"mean": float(gmax_vals.mean()),        "std": float(gmax_vals.std())},
                    "prob_hist_total": {
                        "linear_bins": int(prob_counts_lin_total.sum()),
                        "logx_bins":   int(prob_counts_log_total.sum())
                    },
                    "maxp_hist_total": {
                        "linear_bins": int(maxp_counts_lin_total.sum()),
                        "logx_bins":   int(maxp_counts_log_total.sum())
                    }
                }, f, indent=2)

def main():
    cfg_base = Config(device="cpu", title_prefix="IGB Study (Updated + 1/C baselines)")
    ensure_dir(cfg_base.out_dir)

    for N in NUM_INITS_LIST:
        set_global_seed(2025 + N)
        run_sweep_for_N(N, cfg_base, CLASSES_LIST, VARIANTS)

    if cfg_base.zip_results:
        zip_base = os.path.abspath(cfg_base.out_dir.rstrip("/"))
        zip_path = zip_base + ".zip"
        if os.path.exists(zip_path):
            os.remove(zip_path)
        print(f"\nZipping results to: {zip_path}")
        shutil.make_archive(zip_base, "zip", cfg_base.out_dir)
        print("Zip complete.")

    print(f"\nAll done. Results saved under: {cfg_base.out_dir}")

if __name__ == "__main__":
    main()
