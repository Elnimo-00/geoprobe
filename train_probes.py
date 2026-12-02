"""
Train linear probes on saved activations, one per (position, family, layer), and compare
them against baselines that only see the numbers written in the prompt.

What gets trained: ridge regressions (and ridge classifiers for yes/no targets). The language
model is never trained or changed. Each fit takes about a second on a CPU.

Baselines and controls (all in results.csv):
  numbers_linear  ridge on the raw numbers stated in the prompt. If the hidden-state probe
                  beats this, the model has computed something that is not a linear function
                  of what it read, e.g. a distance.
  numbers_poly2   ridge on all degree-2 products of those numbers (stronger baseline).
  shuffled        the probe refit at its best layer with training labels shuffled.
                  It should score about 0 R^2 / 0.5 AUROC; if not, the split is leaking.
  layer 0         the embedding layer, plotted as the first point of each curve.

Train/test split is by the numbers in the problem, so paraphrases of the same problem
never land on both sides.

Usage:
  python train_probes.py --data data/geometry.jsonl --acts acts/qwen3-8b_prompt --out results/qwen3-8b_prompt
"""
import argparse
import json
import os
from collections import defaultdict

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.preprocessing import PolynomialFeatures

from common import load_jsonl

ALPHAS = np.logspace(-1, 6, 15)
COMPARE_POSITIONS = ["prompt_end", "think_50", "pre_mention", "think_end"]
# reference categorical palette, fixed order; gray tones for reference lines and text
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def group_split(groups, test_frac, seed):
    uniq = sorted(set(groups))
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    n_test = max(1, int(round(test_frac * len(uniq))))
    test_groups = set(uniq[:n_test])
    test = np.array([g in test_groups for g in groups])
    return ~test, test


def build_targets(rows):
    """Matrix of targets for one family. Adds log_<name> for positive, wide-range targets,
    since models may encode magnitudes roughly logarithmically."""
    names, kinds, cols = [], [], []
    for name, kind in rows[0]["target_types"].items():
        v = np.array([float(r["targets"][name]) for r in rows])
        names.append(name)
        kinds.append(kind)
        cols.append(v)
        if kind == "reg" and v.min() > 0 and v.max() / v.min() > 20:
            names.append(f"log_{name}")
            kinds.append("reg")
            cols.append(np.log(v))
    return names, kinds, np.stack(cols, 1)


def fit_eval(Xtr, Ytr, Xte, kinds):
    """One multi-output ridge fit (separate alpha per target). Returns test predictions."""
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    Yt = Ytr.copy()
    ymu, ysd = np.zeros(Yt.shape[1]), np.ones(Yt.shape[1])
    for j, k in enumerate(kinds):
        if k == "clf":
            Yt[:, j] = 2 * Yt[:, j] - 1  # {0,1} -> {-1,+1}; sign of prediction = class
        else:
            ymu[j], ysd[j] = Yt[:, j].mean(), Yt[:, j].std() + 1e-12
            Yt[:, j] = (Yt[:, j] - ymu[j]) / ysd[j]
    model = RidgeCV(alphas=ALPHAS, alpha_per_target=True).fit(Xtr, Yt)
    P = model.predict(Xte)
    P = P.reshape(len(Xte), -1)
    for j, k in enumerate(kinds):
        if k == "reg":
            P[:, j] = P[:, j] * ysd[j] + ymu[j]
    return P


def score(y, p, kind):
    if kind == "clf":
        out = dict(accuracy=float(np.mean((p > 0) == (y > 0.5))))
        out["auroc"] = float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")
        out["main"] = out["auroc"]
    else:
        out = dict(r2=float(r2_score(y, p)), spearman=float(spearmanr(y, p).statistic))
        out["main"] = out["r2"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--acts", required=True, help="directory written by extract_activations.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--positions", nargs="*", default=None)
    ap.add_argument("--families", nargs="*", default=None)
    ap.add_argument("--test_frac", type=float, default=0.2)
    ap.add_argument("--min_items", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_plots", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    index = json.load(open(os.path.join(args.acts, "index.json")))
    by_id = {r["id"]: r for r in load_jsonl(args.data)}
    ids, fams, layers = index["ids"], index["families"], index["layers"]
    correct = index.get("correct")
    positions = args.positions or list(index["positions"])
    families = args.families or sorted(set(fams))

    results = []
    for pos in positions:
        meta = index["positions"][pos]
        A = np.load(os.path.join(args.acts, meta["file"]), mmap_mode="r")
        valid = np.array(meta["valid"])
        for fam in families:
            ii = np.array([i for i in range(len(ids)) if fams[i] == fam and valid[i]])
            if len(ii) < args.min_items:
                print(f"[skip] {pos}/{fam}: {len(ii)} items")
                continue
            rows = [by_id[ids[i]] for i in ii]
            names, kinds, Y = build_targets(rows)
            nums = np.array([r["prompt_numbers"] for r in rows], dtype=float)
            groups = [tuple(r["prompt_numbers"]) for r in rows]
            tr, te = group_split(groups, args.test_frac, args.seed)
            if any(k == "clf" and len(np.unique(Y[tr, j])) < 2 for j, k in enumerate(kinds)):
                print(f"[skip] {pos}/{fam}: a yes/no target has one class in train")
                continue
            ok = np.array(correct)[ii] if correct is not None else None
            base = dict(position=pos, family=fam, n_train=int(tr.sum()), n_test=int(te.sum()))

            # baselines that see only the stated numbers
            for bname, F in [("numbers_linear", nums),
                             ("numbers_poly2", PolynomialFeatures(2, include_bias=False).fit_transform(nums))]:
                P = fit_eval(F[tr], Y[tr], F[te], kinds)
                for j, (n, k) in enumerate(zip(names, kinds)):
                    results.append(dict(base, probe=bname, layer=-1, target=n, subset="all",
                                        **score(Y[te, j], P[:, j], k)))

            # hidden-state probes, layer by layer
            best = {}
            for li, layer in enumerate(layers):
                X = np.asarray(A[ii, li, :], dtype=np.float32)
                P = fit_eval(X[tr], Y[tr], X[te], kinds)
                for j, (n, k) in enumerate(zip(names, kinds)):
                    s = score(Y[te, j], P[:, j], k)
                    results.append(dict(base, probe="hidden", layer=layer, target=n, subset="all", **s))
                    if n not in best or s["main"] > best[n][1]:
                        best[n] = (li, s["main"])
                    if ok is not None:  # does the representation differ when the model is wrong?
                        for sub, m in [("correct", ok[te]), ("incorrect", ~ok[te])]:
                            if m.sum() >= 20 and (k == "reg" or len(np.unique(Y[te][m, j])) == 2):
                                results.append(dict(base, probe="hidden", layer=layer, target=n,
                                                    subset=sub, **score(Y[te][m, j], P[m, j], k)))

            # shuffled-label control at each target's best layer
            rng = np.random.default_rng(args.seed + 1)
            perm = rng.permutation(int(tr.sum()))
            for li in sorted({b[0] for b in best.values()}):
                X = np.asarray(A[ii, li, :], dtype=np.float32)
                P = fit_eval(X[tr], Y[tr][perm], X[te], kinds)
                for j, (n, k) in enumerate(zip(names, kinds)):
                    if best[n][0] == li:
                        results.append(dict(base, probe="shuffled", layer=layers[li], target=n,
                                            subset="all", **score(Y[te, j], P[:, j], k)))
            summary = ", ".join(f"{n}={v[1]:.2f}@L{layers[v[0]]}" for n, v in best.items())
            print(f"{pos:12s} {fam:14s} best: {summary}")

    import csv
    keys = ["position", "family", "target", "probe", "layer", "subset", "main",
            "r2", "spearman", "accuracy", "auroc", "n_train", "n_test"]
    with open(os.path.join(args.out, "results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(results)
    print(f"wrote {len(results)} rows to {args.out}/results.csv")
    if not args.no_plots:
        plot(results, args.out)


def plot(results, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                         "axes.spines.right": False})
    R = defaultdict(list)
    for r in results:
        if r["subset"] == "all":
            R[(r["position"], r["family"])].append(r)

    def panel(ax, rows, target, series):
        kind_auc = any(r.get("auroc") is not None and "r2" not in r for r in rows if r["target"] == target)
        for color, label, pts in series:
            pts = sorted(pts, key=lambda r: r["layer"])
            ax.plot([r["layer"] for r in pts], [r["main"] for r in pts], color=color, lw=2,
                    marker="o", ms=3, label=label)
        for probe, ls, lab in [("numbers_linear", "--", "baseline: stated numbers, linear"),
                               ("numbers_poly2", ":", "baseline: stated numbers, degree-2")]:
            b = [r for r in rows if r["probe"] == probe and r["target"] == target]
            if b:
                ax.axhline(b[0]["main"], color=INK2, ls=ls, lw=1, label=lab)
        sh = [r for r in rows if r["probe"] == "shuffled" and r["target"] == target]
        if sh:
            ax.plot(sh[0]["layer"], sh[0]["main"], "x", color=INK, ms=6, ls="none",
                    label="control: shuffled labels")
        ax.set_title(target, fontsize=9, color=INK, loc="left")
        ax.set_ylabel("test AUROC" if kind_auc else "test R²")
        ax.set_ylim(0.4 if kind_auc else -0.1, 1.02)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)

    for (pos, fam), rows in R.items():
        targets = list(dict.fromkeys(r["target"] for r in rows))
        ncol = min(3, len(targets))
        nrow = int(np.ceil(len(targets) / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(3.6 * ncol, 2.7 * nrow), squeeze=False)
        for ax, t in zip(axes.flat, targets):
            hid = [r for r in rows if r["probe"] == "hidden" and r["target"] == t]
            panel(ax, rows, t, [(SERIES[0], "hidden-state probe", hid)])
            ax.set_xlabel("layer")
        for ax in axes.flat[len(targets):]:
            ax.axis("off")
        fig.suptitle(f"{fam}: linear probe by layer at '{pos}'", fontsize=10, color=INK,
                     x=0.01, ha="left")
        fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="upper right", ncol=4,
                   fontsize=7, frameon=False)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        fig.savefig(os.path.join(out, f"probe_{pos}_{fam}.png"), dpi=150)
        plt.close(fig)

    # trace mode: compare a few positions in the reasoning trace, one line each
    have = sorted({p for p, _ in R})
    cmp_pos = [p for p in COMPARE_POSITIONS if p in have]
    if len(cmp_pos) >= 2:
        for fam in sorted({f for _, f in R}):
            rows_all = [r for p in cmp_pos for r in R.get((p, fam), [])]
            if not rows_all:
                continue
            targets = list(dict.fromkeys(r["target"] for r in rows_all))
            ncol = min(3, len(targets))
            nrow = int(np.ceil(len(targets) / ncol))
            fig, axes = plt.subplots(nrow, ncol, figsize=(3.6 * ncol, 2.7 * nrow), squeeze=False)
            for ax, t in zip(axes.flat, targets):
                series = [(SERIES[i], p, [r for r in R.get((p, fam), [])
                                          if r["probe"] == "hidden" and r["target"] == t])
                          for i, p in enumerate(cmp_pos)]
                panel(ax, R.get((cmp_pos[0], fam), []), t, [s for s in series if s[2]])
                ax.set_xlabel("layer")
            for ax in axes.flat[len(targets):]:
                ax.axis("off")
            fig.suptitle(f"{fam}: probe quality at different points in the reasoning trace",
                         fontsize=10, color=INK, x=0.01, ha="left")
            fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="upper right", ncol=4,
                       fontsize=7, frameon=False, bbox_to_anchor=(1, 0.97))
            fig.tight_layout(rect=(0, 0, 1, 0.90))
            fig.savefig(os.path.join(out, f"positions_{fam}.png"), dpi=150)
            plt.close(fig)


if __name__ == "__main__":
    main()
