# IGB Initialization Study — Reproducible Plots

This repo bundles (a) **all plots** as a ZIP, (b) **two short PDFs** (ReLU vs Linear cases), and (c) a **single master script** to reproduce every figure from scratch.

> **Goal (as requested):**
> - Show that **IGB increases** in a **deep Linear** network as **C** (classes) becomes very large.
> - Show that **IGB decreases** in a **deep ReLU** network as **C** becomes very large.
> - Check effects of **LayerNorm**.
> - Inspect **ranked confidence vectors** (heuristic via `max p_c` and pooled `p_c` histograms).

---

## Contents

```
.
├── igb_result.zip                # All generated plots (ready to view/share)
├── run_igb.py                    # Master script: reproduces *all* plots
├── requirements.txt              # Optional: pip deps (torch, pandas, numpy, matplotlib)
├── IGB - ReLU Case.pdf           # 1–2 page summary (ReLU head)
├── IGB - Linear Case.pdf         # 1–2 page summary (Linear head)
└── README.md                     # This file
```

> If you only need the figures now, just open **`igb_result.zip`** (no compute needed).  
> If you want to **reproduce** everything, follow the steps below.

---

## Reproduce Everything (macOS/Linux)

```bash
# 1) Create & activate a virtual env
python3 -m venv .venv
source .venv/bin/activate

# 2) Install dependencies
pip install -r requirements.txt
# or:
# pip install torch pandas numpy matplotlib

# 3) Run the experiment sweep (may take a while on CPU)
python run_igb.py
```

**Output location:** `./igb_results/`  
Each combination is saved under a folder like:  
`C{C}_{activation}_{norm}_N{N}_D{dataset_size}/`

Inside each folder you’ll find:
- `hist_mean_logits.png` — mean of logits (pre-softmax)
- `hist_std_logits.png` — std of logits (pre-softmax, per-class across dataset → averaged)
- `hist_g0.png` — fraction predicted as class 0 (**G₀**) with a red dashed baseline at **1/C**
- `hist_gmax.png` — dominant-class fraction (**G_max**) with **1/C** baseline
- `hist_probs.png` — pooled `p_c` histogram (linear-x) with **1/C** baseline
- `hist_probs_logx.png` — pooled `p_c` histogram (log-x) with **1/C** baseline
- `hist_maxp.png` — histogram of `max_c p_c` (linear-x) with **1/C** baseline
- `hist_maxp_logx.png` — histogram of `max_c p_c` (log-x) with **1/C** baseline
- `per_init_metrics.csv` — per-initialization scalars (`mean_logits`, `std_logits`, `g0`, `gmax`)
- `summary.json` — small summary of means/stds and bin totals

> The **red dashed line** at **1/C** is added to probability and usage plots to visually compare with uniform baselines.

---

## What the Script Sweeps

- **Class counts**: `C ∈ {10, 500, 5000}`  
- **Heads / Variants**:
  - ReLU **(no norm)**
  - ReLU **+ LayerNorm (post-ReLU)**
  - Linear **(no norm)**
  - Linear **+ LayerNorm (post-Linear)**
- **Initializations per setting**: `N ∈ {600, 1000}`
- **Synthetic dataset**: default 10k samples, input dim 1000, width 1000, depth 10 (configurable in `run_igb.py`).

> Binning: scalar-per-init metrics use Freedman–Diaconis; pooled-probability plots use fixed linear/log-x bins.

---

## Expected Findings (High-Level)

- **Linear networks**: IGB **increases** as **C** becomes large  
  → `G_max` and `max p_c` shift **far above** the `1/C` baseline.
- **ReLU networks**: IGB **decreases** as **C** becomes large  
  → distributions tighten and move **closer** to `1/C` (less overconfidence).
- **LayerNorm**: noticeable stabilizer for **ReLU** (reduces overconfidence), **weak** effect for **Linear** at very large **C**.

These trends are visible in:
- **`hist_gmax.png`** vs `1/C` (dominant-class bias)
- **`hist_maxp*.png`** vs `1/C` (per-sample max confidence)
- **`hist_probs*.png`** vs `1/C` (pooled class probabilities)

---

## Run on Kaggle (Optional)

1) Start a new Kaggle Notebook (CPU is OK; GPU unnecessary).  
2) Upload `run_igb.py` and `requirements.txt` as dataset/files.  
3) In a cell:
```python
!pip install -r requirements.txt
!python run_igb.py
```
4) Plots will appear under `./igb_results/` in the Kaggle working directory.

---

## Notes & Tips

- The script auto-adjusts **batch size** for large **C** to avoid memory spikes.  
- All random seeds are set for **repeatable** runs per setting (still varies across settings by design).  
- If you only want to regenerate a subset (e.g., C=5000 + Linear), edit `CLASSES_LIST`, `VARIANTS`, and/or `NUM_INITS_LIST` at the top of `run_igb.py`.

---

## Contact

If anything doesn’t reproduce on your machine, please reach out and I’ll help quickly.

— Mayank
