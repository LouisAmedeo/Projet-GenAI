"""Recalcule TOUS les chiffres du rapport à partir des images générées (outputs/*/samples.pt).

    python eval.py            # tous les niveaux/variantes disponibles
    python eval.py --kid      # + KID Inception (lent sur CPU)

Sorties :
- report/results_table.md : tableau niveau 0 -> 3 (+ ligne « réel » comme borne) ;
- report/case_by_case.md  : images améliorées / dégradées d'un niveau à l'autre (même graine) ;
- outputs/<niveau>/errors.png + errors.csv : erreurs du juge à commenter (>= 5 par niveau) ;
- results.csv : une ligne par métrique.
"""
import argparse
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from config import CLASSES, OUT_DIR, REPORT_DIR, N_GEN_PER_CLASS
from src import metrics, results
from src.data import load_tensors
from src.judge import judge_batched, load_judge


def load_samples():
    found = []
    for p in sorted(OUT_DIR.glob("level*/samples.pt")):
        d = torch.load(p)
        found.append((d["level"], d["variant"], p.parent, d))
    return sorted(found, key=lambda t: (t[0], t[1] != "base", t[1]))


def evaluate(judge, x, y, f_ref, x_ref_kid, use_kid):
    logits, feats = judge_batched(judge, x)
    pred = logits.argmax(1)
    m = {
        "judge_accuracy": (pred == y).float().mean().item(),
        "coverage": metrics.coverage(pred, y),
        "pred_entropy": metrics.pred_entropy(pred),
        "diversity": metrics.intra_class_diversity(feats, y),
        "fid_judge": metrics.frechet_distance(f_ref, feats),
    }
    for c, a in enumerate(metrics.per_class_accuracy(pred, y)):
        m[f"acc_class{c}"] = a
    if use_kid:
        m["kid_inception"] = metrics.kid_inception(x_ref_kid, x)
    return m, logits


def save_errors(folder, x, y, logits, seeds, n_show=10):
    prob = logits.softmax(1)
    pred = prob.argmax(1)
    wrong = (pred != y).nonzero().flatten()
    wrong = wrong[prob[wrong, pred[wrong]].argsort(descending=True)]   # erreurs les plus « sûres » d'abord
    with open(folder / "errors.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["idx", "seed", "classe_demandee", "classe_predite", "confiance", "commentaire"])
        for i in wrong.tolist():
            w.writerow([i, seeds[i], CLASSES[y[i]], CLASSES[pred[i]], f"{prob[i, pred[i]]:.3f}", ""])
    show = wrong[:n_show].tolist()
    if show:
        fig, axes = plt.subplots(1, len(show), figsize=(1.6 * len(show), 2.1))
        for ax, i in zip(axes if len(show) > 1 else [axes], show):
            ax.imshow(x[i, 0], cmap="gray", vmin=0, vmax=1)
            ax.set_title(f"#{i}\n{CLASSES[y[i]]}\n→ {CLASSES[pred[i]]}", fontsize=7)
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(folder / "errors.png", dpi=150)
        plt.close(fig)
    return len(wrong)


def fmt(v, p=3):
    return "-" if v is None else f"{v:.{p}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kid", action="store_true", help="calcule aussi la KID Inception (lent)")
    args = ap.parse_args()

    judge = load_judge()
    run = results.new_run_id("eval")
    x_test, y_test = load_tensors(train=False)                       # référence : 10 000 vraies images de test
    _, f_ref = judge_batched(judge, x_test)
    x_ref_kid, _ = load_tensors(train=False, per_class=N_GEN_PER_CLASS)

    rows, correct = [], {}
    # Ligne « réel » : 1 000 vraies images d'entraînement, mêmes métriques -> borne à viser.
    x_real, y_real = load_tensors(train=True, per_class=N_GEN_PER_CLASS)
    m, _ = evaluate(judge, x_real, y_real, f_ref, x_ref_kid, args.kid)
    rows.append(("réel", "train-1000", m, None, None))

    for level, variant, folder, d in load_samples():
        x, y = d["images"].float() / 255, d["labels"]
        m, logits = evaluate(judge, x, y, f_ref, x_ref_kid, args.kid)
        m["n_errors"] = save_errors(folder, x, y, logits, d["seeds"])
        correct[(level, variant)] = logits.argmax(1) == y
        for k, v in m.items():
            results.log(run, level, variant, k, float(v))
        rows.append((level, variant, m, results.latest(level, d.get("ckpt", "base"), "train_time_s"),
                     results.latest(level, variant, "gen_time_per_100_s")))
        print(f"niveau {level} / {variant} : précision juge {m['judge_accuracy']:.3f}, FID juge {m['fid_judge']:.2f}")

    REPORT_DIR.mkdir(exist_ok=True)
    head = ["Niveau", "Variante", "Précision juge", "Couverture", "Entropie préd.", "Diversité",
            "FID juge"] + (["KID Inception"] if args.kid else []) + ["Entraînement (s)", "Temps / 100 img (s)"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for level, variant, m, tt, gt in rows:
        cells = [str(level), variant, fmt(m["judge_accuracy"]), fmt(m["coverage"], 1), fmt(m["pred_entropy"]),
                 fmt(m["diversity"], 2), fmt(m["fid_judge"], 2)]
        cells += [fmt(m.get("kid_inception"), 4)] if args.kid else []
        cells += [fmt(tt, 0), fmt(gt, 2)]
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("\nPrécision par classe :\n")
    lines.append("| Niveau | Variante | " + " | ".join(CLASSES) + " |")
    lines.append("|" + "---|" * (len(CLASSES) + 2))
    for level, variant, m, _, _ in rows:
        lines.append(f"| {level} | {variant} | " + " | ".join(fmt(m[f'acc_class{c}'], 2) for c in range(len(CLASSES))) + " |")
    (REPORT_DIR / "results_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Comparaison image par image (même graine) entre niveaux successifs.
    keys = list(correct)
    cbc = ["| De | Vers | Améliorées | Dégradées | Inchangées réussies | Inchangées ratées |", "|---|---|---|---|---|---|"]
    for a, b in zip(keys, keys[1:]):
        ca, cb = correct[a], correct[b]
        vals = [(~ca & cb).sum(), (ca & ~cb).sum(), (ca & cb).sum(), (~ca & ~cb).sum()]
        cbc.append(f"| {a[0]}/{a[1]} | {b[0]}/{b[1]} | " + " | ".join(str(int(v)) for v in vals) + " |")
        results.log(run, f"{a[0]}->{b[0]}", f"{a[1]}->{b[1]}", "improved", int(vals[0]))
        results.log(run, f"{a[0]}->{b[0]}", f"{a[1]}->{b[1]}", "degraded", int(vals[1]))
    (REPORT_DIR / "case_by_case.md").write_text("\n".join(cbc) + "\n", encoding="utf-8")
    print("\n".join(lines[: len(rows) + 2]))
    print(f"\n-> {REPORT_DIR / 'results_table.md'}, {REPORT_DIR / 'case_by_case.md'}")


if __name__ == "__main__":
    main()
