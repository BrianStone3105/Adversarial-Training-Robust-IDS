# Adversarial Training for Robust Intrusion Detection (NSL-KDD)

**IA-2 · AI Applications in Cyber Security · M.Tech IT (IS), K. J. Somaiya School of Engineering**
**Topic 34 – Adversarial Training for Robust Intrusion Detection**
Author: Nazareth Remedios (16051826007)

This repository contains a complete, reproducible study of adversarial training strategies for a
deep-learning network intrusion detection system (NIDS), together with a novel method,
**ACAT (Asymmetric Curriculum Adversarial Training)** and its functionality-preserving variant **ACAT-FP**.

| Level (rubric) | What is in this repo |
|---|---|
| L1 – Theory | `paper/main.tex` – theory, maths and a literature review of 30 verified 2022–2026 papers (`paper/references.bib`) |
| L2 – Implementation | `src/atids.py` (data, model, FGSM/PGD/TRADES, training strategies), `src/art_crosscheck.py` (validation against IBM ART) |
| L3 – Evaluation | `src/run_experiments.py`, `results/` (raw CSVs, Markdown tables, logs), `results/figures/` |
| L4 – Research | ACAT method + ablation + paired t-tests / McNemar tests, IEEE-format paper in `paper/` |

---

## 1. Reference repositories (acknowledged)

| Repository | What we used it for |
|---|---|
| [Trusted-AI/adversarial-robustness-toolbox](https://github.com/Trusted-AI/adversarial-robustness-toolbox) (IBM ART) | Reference FGSM / PGD implementation. Our own attacks are cross-checked against ART (`src/art_crosscheck.py`). |
| [yaodongyu/TRADES](https://github.com/yaodongyu/TRADES) | Reference for the TRADES loss and KL inner maximisation (re-implemented for tabular data). |
| [locuslab/fast_adversarial](https://github.com/locuslab/fast_adversarial) | Reference for FGSM-AT with random initialisation and step 1.25·ε ("fast is better than free"). |
| IDSGAN (Lin et al., PAKDD 2022, [arXiv:1809.02077](https://arxiv.org/abs/1809.02077)) | Functional-feature groups per attack class on NSL-KDD, reused for the ACAT-FP constraint mask and the FP-PGD evaluation attack. |
| [defcom17/NSL_KDD](https://github.com/defcom17/NSL_KDD) | Mirror of the NSL-KDD `KDDTrain+.txt` / `KDDTest+.txt` files (downloaded automatically). |

### What we changed / added relative to the references
1. **Tabular, constraint-aware attacks** – FGSM/PGD accept a per-sample feature mask, so attacks can be restricted to mutable, non-functional features of malicious flows only (`atids.pgd(..., mask=M)`).
2. **NSL-KDD preprocessing with feature metadata** – one-hot (protocol/service/flag), `log1p` + min-max scaling, and a map from every encoded column back to its original feature so constraint masks can be built automatically (`atids.NSLKDD`).
3. **Unified training loop** for STD, FGSM-AT, PGD-AT, TRADES, ACAT, ACAT-FP and an ablation (`atids.train_model`).
4. **Evaluation harness** – clean metrics (Acc/Prec/DR/F1/FAR/AUC), budget sweeps, a strong multi-restart PGD check for gradient masking, black-box transfer from an independently trained surrogate, per-attack-category DR, McNemar tests and 3 seeds.

## 2. Method: ACAT (Asymmetric Curriculum Adversarial Training)

Standard adversarial training perturbs *every* feature of *every* flow. In an evasion attack, however, the
adversary only controls **malicious** flows. ACAT therefore

* generates adversarial examples (PGD) **only for malicious flows**; benign flows are trained on clean inputs;
* keeps the clean loss in the objective: `L = ½·CE(x) + ½·CE(x_adv)`;
* uses a linear ε curriculum over the first 50 % of epochs.

**ACAT-FP** additionally restricts perturbations to continuous, non-functional features of each attack class
(DoS: content + host features; Probe: content features; R2L/U2R: time + host features), never touching one-hot or binary fields.

> Naming in the code / CSV files: `FP-AT (no constraints)` = **ACAT**, `FP-AT` = **ACAT-FP**, `FP-AT (no curriculum)` = ACAT-FP without curriculum.

## 3. Setup and execution

### Google Colab (recommended)
Open `notebooks/IA2_Topic34_Adversarial_Training_Robust_IDS.ipynb` in Colab and run all cells. The notebook writes
the `src/` files, downloads NSL-KDD, runs the ART cross-check and the full experiment, and displays tables and figures.

### Local
```bash
pip install torch scikit-learn pandas matplotlib scipy tabulate adversarial-robustness-toolbox
cd src
python art_crosscheck.py --out ../results --epochs 10          # Level 2 validation vs IBM ART
python -u run_experiments.py --out ../results --seeds 0 1 2 \
       --epochs 15 --train_steps 5 --eps_list 0.02 0.05 0.1 0.2 \
       --strong_steps 50 --strong_restarts 2                   # Levels 3-4
```
The run used for the paper was executed on a Colab **CPU** runtime (no free GPU was available); it takes about 1 h.
On a GPU, the defaults (`--epochs 20 --train_steps 7`, six ε values, 50×5 strong PGD) are recommended.

### Main hyper-parameters
| Item | Value |
|---|---|
| Model | MLP 122→256→128→2, ReLU, dropout 0.2, Adam (lr 1e-3, wd 1e-4), batch 512 |
| Training ε (L∞, features in [0,1]) | 0.1 |
| PGD inside training | 5 steps, α = 2.5ε/5 (random start) |
| TRADES β | 6 |
| Evaluation attacks | FGSM; PGD-20; PGD-50 × 2 restarts; FP-PGD (constrained); transfer from surrogate MLP 512-256 |
| Seeds | 0, 1, 2 |

## 4. Repository layout
```
src/atids.py              core library (data, constraints, model, attacks, training, metrics)
src/run_experiments.py    full experimental pipeline -> results/
src/art_crosscheck.py     validation of our FGSM/PGD against IBM ART
notebooks/                Colab notebook with all outputs (evidence of execution)
results/                  raw_results.csv, summary_all.csv, results_tables.md, logs, ART cross-check
results/figures/          all plots used in the report
paper/                    IEEE-format LaTeX source (main.tex, single file), references.bib (30 verified papers, 2022–2026)
reports/                  AI-usage report
```

## 5. Results (KDDTest+, mean ± std over 3 seeds, ε = 0.1)

| Model | Clean acc | Clean F1 | PGD-20 acc (all flows) | FP-PGD DR (realistic evasion) | Transfer DR | U2R DR |
|---|---|---|---|---|---|---|
| Logistic Regression | 74.36 | 72.98 | – | – | 23.4 | 34.3 |
| Random Forest | 77.36 | 75.78 | – | – | 43.1 | 13.4 |
| MLP (standard) | 79.27 ± 0.58 | 79.16 | 19.94 | 63.61 ± 2.73 | 36.0 | 38.8 |
| FGSM-AT | 77.76 ± 0.55 | 77.24 | 71.44 | 65.26 ± 0.55 | 60.1 | 0.0 |
| PGD-AT | 78.07 ± 0.48 | 77.65 | **72.80** | 65.99 ± 0.71 | 63.4 | 0.0 |
| TRADES | 74.32 ± 1.19 | 72.84 | 71.29 | 59.24 ± 1.33 | 56.3 | 0.0 |
| **ACAT (ours)** | **80.51 ± 0.49** | **80.71** | 37.24 | **69.66 ± 0.37** | **78.6** | **43.3** |
| ACAT-FP (ours) | 79.17 ± 0.96 | 79.06 | 23.18 | 67.38 ± 1.91 | 41.2 | 40.8 |

Key findings
* ACAT beats PGD-AT on clean accuracy (+2.44 pp, p = 0.013), realistic-evasion DR (+3.67 pp, p = 0.008) and transfer DR (+15.3 pp, p = 0.002) (paired t-tests over seeds).
* Symmetric adversarial training (FGSM-AT / PGD-AT / TRADES) gives the best worst-case accuracy under *unconstrained* attacks but drops U2R detection to 0 % and R2L to < 2 %.
* Limitation: ACAT never trains on perturbed benign traffic, so unconstrained perturbation of benign flows triggers false alarms (FAR 100 % under PGD-20).
* Ablation: the functional-feature mask (ACAT-FP) and the curriculum give no measurable benefit; asymmetry is the active ingredient.
* PGD-50 × 2 restarts ≈ PGD-20 for all models → no gradient masking.

Full tables: `results/results_tables.md`; figures: `results/figures/`; paper: `paper/main.tex`.

## 6. Testing / validation performed
* **Implementation correctness:** FGSM accuracies from our code and IBM ART are identical to 4 decimals; PGD-20 agrees within 0.3 pp (difference due to random initialisation) – `results/art_crosscheck.csv`.
* **Gradient-masking check:** robust accuracy under PGD-50 with restarts is reported next to PGD-20; FGSM ≥ PGD ordering is verified.
* **Black-box transfer:** adversarial examples from an independently trained surrogate are evaluated on all models, including Random Forest and Logistic Regression.
* **Statistics:** mean ± std over 3 seeds; paired t-tests across seeds; McNemar tests on per-sample predictions (seed 0).

## 7. License / academic use
Code released for academic evaluation of IA-2. NSL-KDD is © University of New Brunswick (CIC).
