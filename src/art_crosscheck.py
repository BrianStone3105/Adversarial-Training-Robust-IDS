"""
art_crosscheck.py - validates our FGSM / PGD implementation against the reference
IBM Adversarial Robustness Toolbox (github.com/Trusted-AI/adversarial-robustness-toolbox).

Trains the STD and PGD-AT detectors (seed 0) and compares robust accuracy on KDDTest+
produced by our attacks vs. ART's FastGradientMethod / ProjectedGradientDescent.
Usage: pip install adversarial-robustness-toolbox ; python art_crosscheck.py --out results
"""
import os, sys, argparse, json
import numpy as np, pandas as pd, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from atids import download_nslkdd, NSLKDD, train_model, fgsm, pgd, batched_attack, predict_proba
from art.estimators.classification import PyTorchClassifier
from art.attacks.evasion import FastGradientMethod, ProjectedGradientDescent

ap = argparse.ArgumentParser(); ap.add_argument('--data', default='data'); ap.add_argument('--out', default='results')
ap.add_argument('--epochs', type=int, default=20); args = ap.parse_args()
device = 'cuda' if torch.cuda.is_available() else 'cpu'
download_nslkdd(args.data); ds = NSLKDD(args.data)
X, y = ds.X_test, ds.y_test
rows = []
for method in ['STD', 'PGD-AT']:
    model, _, _ = train_model(method, ds, 0, device, epochs=args.epochs)
    clf = PyTorchClassifier(model=model, loss=nn.CrossEntropyLoss(), input_shape=(ds.d,), nb_classes=2,
                            clip_values=(0.0, 1.0), device_type='gpu' if device == 'cuda' else 'cpu')
    for eps in [0.05, 0.1, 0.2]:
        acc = lambda Xa: float(((predict_proba(model, Xa, device) > .5).astype(int) == y).mean())
        ours_f = acc(batched_attack(model, X, y, fgsm, device, eps=eps))
        art_f = acc(FastGradientMethod(clf, eps=eps, batch_size=4096).generate(X, y=y).astype(np.float32))
        ours_p = acc(batched_attack(model, X, y, pgd, device, eps=eps, steps=20, alpha=2.5 * eps / 20))
        art_p = acc(ProjectedGradientDescent(clf, eps=eps, eps_step=2.5 * eps / 20, max_iter=20, num_random_init=1,
                                             batch_size=4096, verbose=False).generate(X, y=y).astype(np.float32))
        rows.append({'model': method, 'eps': eps, 'FGSM ours': ours_f, 'FGSM ART': art_f,
                     'PGD-20 ours': ours_p, 'PGD-20 ART': art_p})
        print(rows[-1])
df = pd.DataFrame(rows)
os.makedirs(args.out, exist_ok=True)
df.to_csv(os.path.join(args.out, 'art_crosscheck.csv'), index=False)
print(df.round(4).to_markdown(index=False))
