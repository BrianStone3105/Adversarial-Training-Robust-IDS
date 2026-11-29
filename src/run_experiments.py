"""
run_experiments.py - full experimental pipeline for IA-2 Topic 34.

Usage:  python run_experiments.py --out results --seeds 0 1 2 --epochs 20
Produces results/raw_results.csv, summary tables (CSV + Markdown), figures/*.png,
results/summary.json and results/train_history.csv.
"""
import os, sys, json, argparse, time
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from atids import (download_nslkdd, NSLKDD, train_model, METHODS, pgd, fgsm,
                   batched_attack, predict_proba, metrics, mcnemar, set_seed)

ap = argparse.ArgumentParser()
ap.add_argument('--data', default='data')
ap.add_argument('--out', default='results')
ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
ap.add_argument('--epochs', type=int, default=20)
ap.add_argument('--eps', type=float, default=0.1, help='training epsilon')
ap.add_argument('--eval_steps', type=int, default=20)
ap.add_argument('--train_steps', type=int, default=7, help='PGD steps inside adversarial training')
ap.add_argument('--eps_list', type=float, nargs='+', default=[0.01, 0.02, 0.05, 0.1, 0.15, 0.2])
ap.add_argument('--strong_steps', type=int, default=50)
ap.add_argument('--strong_restarts', type=int, default=5)
args = ap.parse_args()
torch.set_num_threads(os.cpu_count() or 2)

device = 'cuda' if torch.cuda.is_available() else 'cpu'
OUT = args.out
FIG = os.path.join(OUT, 'figures')
os.makedirs(FIG, exist_ok=True)
EPS_LIST = args.eps_list
CATS = ['DoS', 'Probe', 'R2L', 'U2R']

print('device:', device)
download_nslkdd(args.data)
ds = NSLKDD(args.data)
info = ds.summary()
print(json.dumps(info, indent=1, default=str))
Mte = ds.masks(ds.cat_test)
Xte, yte = ds.X_test, ds.y_test
rows, hist_rows, preds_store = [], [], {}


def add(seed, model, setting, eps, m, **extra):
    r = {'seed': seed, 'model': model, 'setting': setting, 'eps': eps}
    r.update(m); r.update(extra); rows.append(r)


def per_category(seed, name, setting, eps, pred):
    for c in CATS:
        idx = ds.cat_test == c
        rows.append({'seed': seed, 'model': name, 'setting': setting + '_cat', 'eps': eps,
                     'category': c, 'recall_DR': float((pred[idx] == 1).mean()),
                     'n': int(idx.sum())})


T0 = time.time()
for seed in args.seeds:
    print(f'\n===================== seed {seed} =====================')
    # ---------------- surrogate for black-box transfer attacks ----------------
    sur, _, _ = train_model('STD', ds, 1000 + seed, device, epochs=args.epochs, hidden=(512, 256))
    X_tr_u = batched_attack(sur, Xte, yte, pgd, device, eps=args.eps, steps=args.eval_steps)
    X_tr_c = batched_attack(sur, Xte, yte, pgd, device, M=Mte, eps=args.eps, steps=args.eval_steps)

    # ---------------- classical baselines (non-differentiable) ----------------
    for name, clf in [('LogReg', LogisticRegression(max_iter=2000, C=1.0)),
                      ('RandomForest', RandomForestClassifier(n_estimators=200, n_jobs=-1,
                                                              random_state=seed))]:
        t = time.time(); clf.fit(ds.X_train, ds.y_train); tt = time.time() - t
        pr = clf.predict_proba(Xte)[:, 1]
        mc_ = metrics(yte, (pr > .5).astype(int), pr)
        add(seed, name, 'clean', 0.0, mc_, train_time=tt)
        per_category(seed, name, 'clean', 0.0, (pr > .5).astype(int))
        for setting, Xa in [('transfer_unconstrained', X_tr_u), ('transfer_constrained', X_tr_c)]:
            pa = clf.predict_proba(Xa)[:, 1]
            add(seed, name, setting, args.eps, metrics(yte, (pa > .5).astype(int), pa))
        print(f'{name}: clean acc {mc_["accuracy"]:.4f}  FAR {mc_["FAR"]:.4f}  t={tt:.0f}s')

    # ---------------- MLP-based detectors with different training strategies -----------
    for method in METHODS:
        model, hist, tt = train_model(method, ds, seed, device, eps=args.eps, epochs=args.epochs, pgd_steps=args.train_steps)
        for ep, l in enumerate(hist):
            hist_rows.append({'seed': seed, 'model': method, 'epoch': ep + 1, 'loss': l})
        pr = predict_proba(model, Xte, device)
        pc = (pr > .5).astype(int)
        add(seed, method, 'clean', 0.0, metrics(yte, pc, pr), train_time=tt)
        per_category(seed, method, 'clean', 0.0, pc)
        detected = (pc == 1) & (yte == 1)
        for eps in EPS_LIST:
            # white-box, unconstrained (standard robustness benchmark, all test samples)
            Xa = batched_attack(model, Xte, yte, fgsm, device, eps=eps)
            pa = predict_proba(model, Xa, device)
            add(seed, method, 'fgsm_unconstrained', eps, metrics(yte, (pa > .5).astype(int), pa))
            Xa = batched_attack(model, Xte, yte, pgd, device, eps=eps, steps=args.eval_steps)
            pa = predict_proba(model, Xa, device)
            add(seed, method, 'pgd_unconstrained', eps, metrics(yte, (pa > .5).astype(int), pa))
            # white-box, functionality-preserving evasion (attack rows only, non-functional features)
            Xa = batched_attack(model, Xte, yte, pgd, device, M=Mte, eps=eps, steps=args.eval_steps)
            pa = predict_proba(model, Xa, device); paa = (pa > .5).astype(int)
            ev = float(((paa == 0) & detected).sum() / max(1, detected.sum()))
            add(seed, method, 'pgd_constrained', eps, metrics(yte, paa, pa), evasion_rate=ev)
            if abs(eps - args.eps) < 1e-9:
                per_category(seed, method, 'pgd_constrained', eps, paa)
                if seed == args.seeds[0]:
                    preds_store[(method, 'constrained')] = paa
        if seed == args.seeds[0]:
            preds_store[(method, 'clean')] = pc
        # strong attack sanity check (gradient-masking check): 50 steps x 5 restarts
        for setting, M in [('pgd_strong_unconstrained', None), ('pgd_strong_constrained', Mte)]:
            Xa = batched_attack(model, Xte, yte, pgd, device, M=M, eps=args.eps, steps=args.strong_steps, restarts=args.strong_restarts)
            pa = predict_proba(model, Xa, device)
            add(seed, method, setting, args.eps, metrics(yte, (pa > .5).astype(int), pa))
        # black-box transfer
        for setting, Xa in [('transfer_unconstrained', X_tr_u), ('transfer_constrained', X_tr_c)]:
            pa = predict_proba(model, Xa, device)
            add(seed, method, setting, args.eps, metrics(yte, (pa > .5).astype(int), pa))
        c = [r for r in rows if r['model'] == method and r['seed'] == seed]
        g = {r['setting']: r for r in c if r['eps'] in (0.0, args.eps) and 'accuracy' in r}
        print(f"{method:24s} clean acc {g['clean']['accuracy']:.4f} FAR {g['clean']['FAR']:.4f} | "
              f"PGD acc {g['pgd_unconstrained']['accuracy']:.4f} | FP-evasion DR "
              f"{g['pgd_constrained']['recall_DR']:.4f} | t={tt:.0f}s | elapsed {time.time()-T0:.0f}s")
        if seed == args.seeds[0]:
            torch.save(model.state_dict(), os.path.join(OUT, f"model_{method.replace(' ', '_').replace('(', '').replace(')', '')}_seed{seed}.pt"))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, 'raw_results_partial.csv'), index=False)

# ---------------------------------------------------------------------------------------
raw = pd.DataFrame(rows)
raw.to_csv(os.path.join(OUT, 'raw_results.csv'), index=False)
pd.DataFrame(hist_rows).to_csv(os.path.join(OUT, 'train_history.csv'), index=False)

ORDER = ['LogReg', 'RandomForest'] + METHODS
main = raw[raw.category.isna()] if 'category' in raw else raw
agg = (main.groupby(['model', 'setting', 'eps'])
       [['accuracy', 'precision', 'recall_DR', 'f1', 'FAR', 'roc_auc', 'evasion_rate', 'train_time']]
       .agg(['mean', 'std']))
agg.columns = [f'{a}_{b}' for a, b in agg.columns]
agg = agg.reset_index()
agg.to_csv(os.path.join(OUT, 'summary_all.csv'), index=False)


def fmt(m, s, pct=True):
    if pd.isna(m):
        return '-'
    return f'{100*m:.2f} ± {100*(0 if pd.isna(s) else s):.2f}' if pct else f'{m:.1f} ± {0 if pd.isna(s) else s:.1f}'


def table(setting, eps, cols):
    t = agg[(agg.setting == setting) & (np.isclose(agg.eps, eps))].set_index('model')
    t = t.reindex([o for o in ORDER if o in t.index])
    out = pd.DataFrame(index=t.index)
    for c in cols:
        out[c] = [fmt(t.loc[i, c + '_mean'], t.loc[i, c + '_std'], c != 'train_time') for i in t.index]
    return out


md = []
T_clean = table('clean', 0.0, ['accuracy', 'precision', 'recall_DR', 'f1', 'FAR', 'roc_auc', 'train_time'])
md += ['## Table 1 - Clean test performance (KDDTest+, mean ± std over seeds, %; time in s)', T_clean.to_markdown()]
rob = pd.DataFrame(index=[m for m in ORDER if m in METHODS])
for s, e, lab in [('clean', 0.0, 'Clean acc'), ('fgsm_unconstrained', args.eps, 'FGSM acc'),
                  ('pgd_unconstrained', args.eps, 'PGD-20 acc'), ('pgd_strong_unconstrained', args.eps, 'PGD-strong acc'),
                  ('pgd_constrained', args.eps, 'FP-PGD DR'), ('pgd_strong_constrained', args.eps, 'FP-PGD-strong DR')]:
    t = agg[(agg.setting == s) & np.isclose(agg.eps, e)].set_index('model')
    col = 'recall_DR' if 'DR' in lab else 'accuracy'
    rob[lab] = [fmt(t.loc[i, col + '_mean'], t.loc[i, col + '_std']) if i in t.index else '-' for i in rob.index]
t = agg[(agg.setting == 'pgd_constrained') & np.isclose(agg.eps, args.eps)].set_index('model')
rob['Evasion rate'] = [fmt(t.loc[i, 'evasion_rate_mean'], t.loc[i, 'evasion_rate_std']) for i in rob.index]
md += [f'## Table 2 - White-box robustness at eps={args.eps}', rob.to_markdown()]
tr = pd.DataFrame(index=[o for o in ORDER])
for s in ['transfer_unconstrained', 'transfer_constrained']:
    t = agg[(agg.setting == s)].set_index('model')
    tr[s + ' acc'] = [fmt(t.loc[i, 'accuracy_mean'], t.loc[i, 'accuracy_std']) for i in tr.index]
    tr[s + ' DR'] = [fmt(t.loc[i, 'recall_DR_mean'], t.loc[i, 'recall_DR_std']) for i in tr.index]
md += [f'## Table 3 - Black-box transfer attacks (surrogate MLP 512-256), eps={args.eps}', tr.to_markdown()]
cat = raw[raw.category.notna()].groupby(['model', 'setting', 'category']).recall_DR.mean().unstack('category')
md += ['## Table 4 - Per-category detection rate (%)', (100 * cat).round(2).to_markdown()]
mc = []
base = preds_store
for a, b in [('FP-AT', 'PGD-AT'), ('FP-AT', 'TRADES'), ('FP-AT', 'STD'), ('FP-AT', 'FGSM-AT')]:
    for s in ['clean', 'constrained']:
        if (a, s) in base and (b, s) in base:
            bb, cc, st, p = mcnemar(yte, base[(a, s)], base[(b, s)])
            mc.append({'A': a, 'B': b, 'condition': s, 'A right/B wrong': bb, 'A wrong/B right': cc,
                       'chi2': round(st, 2), 'p-value': f'{p:.2e}'})
md += [f'## Table 5 - McNemar tests (seed {args.seeds[0]})', pd.DataFrame(mc).to_markdown(index=False)]
md_text = '\n\n'.join(md)
open(os.path.join(OUT, 'results_tables.md'), 'w').write(md_text)
print('\n' + md_text)

# ------------------------------------- figures -------------------------------------------
plt.rcParams.update({'font.size': 10, 'figure.dpi': 140})
MM = [m for m in METHODS]
colors = dict(zip(MM, plt.cm.tab10.colors))


def curve(setting, col, fname, ylabel, title):
    fig, ax = plt.subplots(figsize=(6, 4))
    for m in MM:
        t = agg[(agg.model == m) & (agg.setting.isin([setting]))].sort_values('eps')
        c0 = agg[(agg.model == m) & (agg.setting == 'clean')]
        x = [0] + list(t.eps); y = [c0[col + '_mean'].iloc[0]] + list(t[col + '_mean'])
        s = [c0[col + '_std'].iloc[0]] + list(t[col + '_std'])
        y, s = np.array(y) * 100, np.nan_to_num(np.array(s)) * 100
        ls = '-' if m in ('FP-AT',) else ('--' if 'FP-AT' in m else '-')
        ax.plot(x, y, ls, marker='o', ms=3, label=m, color=colors[m], lw=2.2 if m == 'FP-AT' else 1.3)
        ax.fill_between(x, y - s, y + s, color=colors[m], alpha=.12)
    ax.set_xlabel(r'perturbation budget $\epsilon$ ($L_\infty$)'); ax.set_ylabel(ylabel); ax.set_title(title)
    ax.grid(alpha=.3); ax.legend(fontsize=7.5)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, fname)); plt.close(fig)


curve('pgd_unconstrained', 'accuracy', 'fig_pgd_unconstrained_acc.png', 'Accuracy (%)', 'White-box PGD-20 (unconstrained)')
curve('fgsm_unconstrained', 'accuracy', 'fig_fgsm_unconstrained_acc.png', 'Accuracy (%)', 'White-box FGSM (unconstrained)')
curve('pgd_constrained', 'recall_DR', 'fig_pgd_constrained_dr.png', 'Detection rate (%)', 'Functionality-preserving PGD evasion')
curve('pgd_constrained', 'f1', 'fig_pgd_constrained_f1.png', 'F1 (%)', 'Functionality-preserving PGD evasion')

# clean metrics bars
fig, ax = plt.subplots(figsize=(8, 4))
mets = ['accuracy', 'precision', 'recall_DR', 'f1', 'FAR']
t = agg[agg.setting == 'clean'].set_index('model').reindex(ORDER)
w = 0.8 / len(ORDER)
for k, m in enumerate(ORDER):
    ax.bar(np.arange(len(mets)) + k * w, [100 * t.loc[m, c + '_mean'] for c in mets], w,
           yerr=[100 * np.nan_to_num(t.loc[m, c + '_std']) for c in mets], label=m, capsize=1.5)
ax.set_xticks(np.arange(len(mets)) + 0.4 - w / 2); ax.set_xticklabels(['Accuracy', 'Precision', 'DR', 'F1', 'FAR'])
ax.set_ylabel('%'); ax.set_title('Clean performance on KDDTest+'); ax.legend(fontsize=7, ncol=3); ax.grid(axis='y', alpha=.3)
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'fig_clean_metrics.png')); plt.close(fig)

# per-category DR under constrained attack
fig, ax = plt.subplots(figsize=(7, 4))
sub = cat.xs('pgd_constrained_cat', level='setting').reindex(MM)
x = np.arange(len(CATS)); w = 0.8 / len(MM)
for k, m in enumerate(MM):
    ax.bar(x + k * w, 100 * sub.loc[m, CATS].values, w, label=m, color=colors[m])
ax.set_xticks(x + 0.4 - w / 2); ax.set_xticklabels(CATS); ax.set_ylabel('Detection rate (%)')
ax.set_title(f'Per-category DR under FP-PGD (eps={args.eps})'); ax.legend(fontsize=7); ax.grid(axis='y', alpha=.3)
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'fig_category_dr_constrained.png')); plt.close(fig)

# trade-off scatter: clean accuracy vs robust DR
fig, ax = plt.subplots(figsize=(5.5, 4))
for m in MM:
    a = agg[(agg.model == m) & (agg.setting == 'clean')].iloc[0]
    b = agg[(agg.model == m) & (agg.setting == 'pgd_constrained') & np.isclose(agg.eps, args.eps)].iloc[0]
    ax.scatter(100 * a.accuracy_mean, 100 * b.recall_DR_mean, s=60, color=colors[m], label=m)
ax.set_xlabel('Clean accuracy (%)'); ax.set_ylabel(f'DR under FP-PGD eps={args.eps} (%)')
ax.set_title('Robustness / accuracy trade-off'); ax.grid(alpha=.3); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'fig_tradeoff.png')); plt.close(fig)

# training curves
h = pd.DataFrame(hist_rows).groupby(['model', 'epoch']).loss.mean().unstack('model')
fig, ax = plt.subplots(figsize=(6, 4))
for m in MM:
    ax.plot(h.index, h[m], label=m, color=colors[m])
ax.set_xlabel('epoch'); ax.set_ylabel('training loss'); ax.set_title('Training loss'); ax.grid(alpha=.3); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'fig_training_loss.png')); plt.close(fig)

# training time
fig, ax = plt.subplots(figsize=(7, 3.5))
t = agg[agg.setting == 'clean'].set_index('model').reindex(ORDER)
ax.bar(ORDER, t.train_time_mean, yerr=np.nan_to_num(t.train_time_std), color='gray')
ax.set_ylabel('seconds'); ax.set_title('Training time'); plt.xticks(rotation=30, ha='right', fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'fig_train_time.png')); plt.close(fig)

summary = {'dataset': info, 'device': device, 'args': vars(args), 'eps_list': EPS_LIST,
           'total_runtime_s': time.time() - T0}
json.dump(summary, open(os.path.join(OUT, 'summary.json'), 'w'), indent=1, default=str)
print('\nDONE in %.0f s. Outputs in %s' % (time.time() - T0, OUT))
