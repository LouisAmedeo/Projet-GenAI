"""Recalcule TOUS les chiffres du rapport à partir des images générées (outputs/*/samples.pt).

    python eval.py            # tous les niveaux/variantes disponibles
    python eval.py --kid      # + KID Inception (lent sur CPU)

Sorties (dossier report/) :
- results_table.md   : tableau niveau 0 -> 3 (+ ligne « réel » comme borne), précision par classe ;
- case_by_case.md    : images améliorées / dégradées (même graine) entre niveaux successifs et entre variantes ;
- criteria.md        : critères chiffrés de la fiche de thème, atteints ou non ;
- errors.md          : erreurs commentées par niveau (commentaires saisis dans outputs/<run>/errors.csv) ;
- steps_curve.png    : DDPM vs DDIM selon le nombre de pas (niveaux 2 et 3) ;
- conditions.png     : les 3 conditions de la fiche (Bottine, Chemise, Sac), mêmes graines à chaque niveau ;
- training_curves.png: suivi d'entraînement (précision du juge par epoch, D(x) / D(G(z)) du GAN).
Et dans outputs/<run>/ : errors.png + errors.csv (les commentaires déjà saisis sont conservés).
Chaque métrique est aussi ajoutée à results.csv.
"""
import argparse
import csv
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from config import CLASSES, N_GEN_PER_CLASS, OUT_DIR, REPORT_DIR
from src import metrics, results
from src.data import load_tensors
from src.judge import judge_batched, load_judge

FICHE_CONDITIONS = [9, 6, 8]            # Bottine (facile), Chemise (ambiguë), Sac (diversité)
LEVEL_NAMES = {0: "VAE", 1: "GAN", 2: "DDPM + CFG", 3: "Diffusion latente"}


def load_samples():
    found = []
    for p in sorted(OUT_DIR.glob("level*/samples.pt")):
        d = torch.load(p)
        found.append((d["level"], d["variant"], p.parent, d))
    return sorted(found, key=lambda t: (t[0], t[1] != "base", t[1]))


def evaluate(judge, x, y, f_ref, x_ref_kid, use_kid):
    logits, feats = judge_batched(judge, x)
    pred = logits.argmax(1)
    acc = (pred == y).float().mean().item()
    m = {
        "judge_accuracy": acc,
        "judge_accuracy_ci95": 1.96 * math.sqrt(acc * (1 - acc) / len(y)),   # demi-largeur, loi binomiale
        "coverage": metrics.coverage(pred, y),
        "pred_entropy": metrics.pred_entropy(pred),
        "diversity": metrics.intra_class_diversity(feats, y),
        "fid_judge": metrics.frechet_distance(f_ref, feats),
        "mean_intensity": (x * 255).mean().item(),                 # luminosité moyenne (0-255)
        "saturated_frac": (x * 255 >= 250).float().mean().item(),  # part de pixels saturés (blanc)
    }
    for c, a in enumerate(metrics.per_class_accuracy(pred, y)):
        m[f"acc_class{c}"] = a
    if use_kid:
        m["kid_inception"] = metrics.kid_inception(x_ref_kid, x)
    return m, logits


def save_errors(folder, x, y, logits, seeds, n_show=10):
    """errors.csv : toutes les erreurs du juge, les plus « sûres » d'abord. Les commentaires déjà écrits sont gardés."""
    path = folder / "errors.csv"
    old = {}
    if path.exists():
        with open(path, encoding="utf-8") as f:
            old = {r["idx"]: r.get("commentaire", "") for r in csv.DictReader(f)}
    prob = logits.softmax(1)
    pred = prob.argmax(1)
    wrong = (pred != y).nonzero().flatten()
    wrong = wrong[prob[wrong, pred[wrong]].argsort(descending=True)]
    rows = [[i, seeds[i], CLASSES[y[i]], CLASSES[pred[i]], f"{prob[i, pred[i]]:.3f}", old.get(str(i), "")]
            for i in wrong.tolist()]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["idx", "seed", "classe_demandee", "classe_predite", "confiance", "commentaire"])
        w.writerows(rows)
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
    return len(wrong), [r for r in rows if r[5].strip()]


def fmt(v, p=3):
    return "-" if v is None else f"{v:.{p}f}"


def opts_str(d):
    return ", ".join(f"{k}={v}" for k, v in (d.get("opts") or {}).items()) or "défaut"


def case_by_case(correct, run):
    """Comparaisons qui ne changent qu'une chose : niveau N -> N+1 (variantes « base »),
    chaque variante -> la base de son niveau, et 0 -> 3 (même décodeur VAE)."""
    bases = sorted(k for k in correct if k[1] == "base")
    pairs = list(zip(bases, bases[1:]))
    pairs += [((lv, "base"), (lv, v)) for lv, v in correct if v != "base" and (lv, "base") in correct]
    if (0, "base") in correct and (3, "base") in correct:
        pairs.append(((0, "base"), (3, "base")))
    lines = ["| De | Vers | Améliorées | Dégradées | Inchangées réussies | Inchangées ratées | Solde |",
             "|---|---|---|---|---|---|---|"]
    for a, b in pairs:
        ca, cb = correct[a], correct[b]
        imp, deg = int((~ca & cb).sum()), int((ca & ~cb).sum())
        lines.append(f"| {a[0]}/{a[1]} | {b[0]}/{b[1]} | {imp} | {deg} | {int((ca & cb).sum())} | "
                     f"{int((~ca & ~cb).sum())} | {imp - deg:+d} |")
        results.log(run, f"{a[0]}->{b[0]}", f"{a[1]}->{b[1]}", "improved", imp)
        results.log(run, f"{a[0]}->{b[0]}", f"{a[1]}->{b[1]}", "degraded", deg)
    return lines


def steps_curve(rows):
    """Précision du juge et FID selon le nombre de pas, DDPM (eta=1) vs DDIM (eta=0), à w=2."""
    pts = {}
    for level, variant, m, _, gt, d in rows:
        if level not in (2, 3):
            continue
        o = d["opts"] or {}
        if float(o.get("w", 2.0)) != 2.0:
            continue
        key = (level, o.get("sampler", "ddim"))
        pts.setdefault(key, []).append((int(o.get("steps", 50)), m["judge_accuracy"], m["fid_judge"], gt))
    if not any(len(v) > 1 for v in pts.values()):
        return False
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for (level, sampler), v in sorted(pts.items()):
        v.sort()
        s = [p[0] for p in v]
        style = dict(marker="o", ls="-" if sampler == "ddim" else "--", label=f"niveau {level} · {sampler.upper()}")
        axes[0].plot(s, [p[1] for p in v], **style)
        axes[1].plot(s, [p[2] for p in v], **style)
        axes[2].plot(s, [p[3] if p[3] is not None else float("nan") for p in v], **style)
    for ax, t in zip(axes, ["Précision du juge", "FID (espace du juge)", "Temps pour 100 images (s)"]):
        ax.set_xscale("log")
        ax.set_xlabel("nombre de pas d'échantillonnage")
        ax.set_title(t, fontsize=10)
        ax.grid(alpha=0.3)
    axes[1].set_yscale("log")
    axes[2].set_yscale("log")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "steps_curve.png", dpi=150)
    plt.close(fig)
    return True


def conditions_figure(samples, n=8):
    """Une ligne par niveau (variante base), un bloc par condition de la fiche, mêmes graines de grille."""
    base = [(lv, d) for lv, v, _, d in samples if v == "base" and "grid" in d]
    if not base:
        return False
    x_real, y_real = load_tensors(train=False)
    fig, axes = plt.subplots(len(base) + 1, len(FICHE_CONDITIONS), figsize=(3.2 * len(FICHE_CONDITIONS), 0.5 * (len(base) + 1) + 0.6))
    axes = axes.reshape(len(base) + 1, len(FICHE_CONDITIONS))
    for j, c in enumerate(FICHE_CONDITIONS):
        reals = x_real[y_real == c][:n]
        lines = [("Réel", reals)]
        for lv, d in base:
            g = d["grid"].float() / 255
            k = len(d["grid_seeds"])
            lines.append((f"N{lv} {LEVEL_NAMES.get(lv, '')}", g[c * k:c * k + n]))
        for i, (name, imgs) in enumerate(lines):
            ax = axes[i, j]
            ax.imshow(torch.cat(list(imgs[:, 0]), 1), cmap="gray", vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(name, rotation=0, ha="right", va="center", fontsize=8)
            if i == 0:
                ax.set_title(CLASSES[c], fontsize=10)
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "conditions.png", dpi=170)
    plt.close(fig)
    return True


def training_curves():
    hist = {}
    for p in sorted(OUT_DIR.glob("level*_base/train/history.csv")):
        with open(p, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if rows:
            hist[p.parent.parent.name] = rows
    if not hist:
        return False
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for name, rows in hist.items():
        if "judge_acc" in rows[0]:
            axes[0].plot([float(r["time_s"]) / 60 for r in rows], [float(r["judge_acc"]) for r in rows],
                         marker=".", label=name)
        if "d_real" in rows[0]:
            ep = [int(r["epoch"]) for r in rows]
            axes[1].plot(ep, [float(r["d_real"]) for r in rows], label="D(x)")
            axes[1].plot(ep, [float(r["d_fake"]) for r in rows], label="D(G(z))")
            axes[1].plot(ep, [float(r["pred_entropy"]) for r in rows], label="entropie des préd. (juge)")
    axes[0].set(xlabel="temps d'entraînement (min)", title="Précision du juge pendant l'entraînement (graines hors protocole)")
    axes[1].set(xlabel="epoch", title="GAN (niveau 1) : équilibre D / G et effondrement de mode")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        ax.title.set_fontsize(9)
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "training_curves.png", dpi=150)
    plt.close(fig)
    return True


def criteria(rows):
    """Critères chiffrés de la fiche de thème."""
    by = {(lv, v): (m, tt, gt) for lv, v, m, tt, gt, _ in rows}
    out = ["| Critère (fiche de thème) | Valeur mesurée | Atteint ? |", "|---|---|---|"]

    def line(name, value, ok):
        out.append(f"| {name} | {value} | {'oui' if ok else 'non'} |")

    if (2, "base") in by:
        m2 = by[(2, "base")][0]
        line("Niveau 2 : précision du juge ≥ 85 %", f"{m2['judge_accuracy']:.1%} ± {m2['judge_accuracy_ci95']:.1%}",
             m2["judge_accuracy"] >= 0.85)
        n_cov = round(m2["coverage"] * len(CLASSES))
        line("Niveau 2 : 10/10 classes couvertes", f"{n_cov}/{len(CLASSES)}", n_cov == len(CLASSES))
        if (0, "base") in by:
            r = m2["fid_judge"] / by[(0, "base")][0]["fid_judge"]
            line("Niveau 2 : FID juge ≤ ½ FID du niveau 0", f"rapport {r:.2f}", r <= 0.5)
        if (3, "base") in by:
            m3, _, g3 = by[(3, "base")]
            g2 = by[(2, "base")][2]
            if g2 and g3:
                line("Niveau 3 : génération ≥ 5× plus rapide que le niveau 2", f"{g2 / g3:.1f}×", g2 / g3 >= 5)
            d = (m3["judge_accuracy"] - m2["judge_accuracy"]) * 100
            line("Niveau 3 : précision du juge à ± 5 points du niveau 2", f"{d:+.1f} points", abs(d) <= 5)
    best = [(results.latest(lv, v, "human_detection_rate"), lv, v) for lv, v, *_ in rows if lv != "réel"]
    best = [b for b in best if b[0] is not None]
    if best:
        rate, lv, v = min(best)
        line("Test humain : détection ≤ 65 % au meilleur niveau", f"{rate:.0%} (niveau {lv}/{v})", rate <= 0.65)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kid", action="store_true", help="calcule aussi la KID Inception (lent)")
    args = ap.parse_args()

    judge = load_judge()
    run = results.new_run_id("eval")
    x_test, _ = load_tensors(train=False)                             # référence : 10 000 vraies images de test
    _, f_ref = judge_batched(judge, x_test)
    x_ref_kid, _ = load_tensors(train=False, per_class=N_GEN_PER_CLASS)

    rows, correct, commented = [], {}, {}
    # Ligne « réel » : 1 000 vraies images d'entraînement, mêmes métriques -> borne atteignable.
    x_real, y_real = load_tensors(train=True, per_class=N_GEN_PER_CLASS)
    m, _ = evaluate(judge, x_real, y_real, f_ref, x_ref_kid, args.kid)
    for k, v in m.items():
        results.log(run, "réel", "train-1000", k, float(v))
    rows.append(("réel", "train-1000", m, None, None, {"opts": {}}))

    samples = load_samples()
    for level, variant, folder, d in samples:
        x, y = d["images"].float() / 255, d["labels"]
        m, logits = evaluate(judge, x, y, f_ref, x_ref_kid, args.kid)
        m["n_errors"], commented[(level, variant)] = save_errors(folder, x, y, logits, d["seeds"])
        correct[(level, variant)] = logits.argmax(1) == y
        for k, v in m.items():
            results.log(run, level, variant, k, float(v))
        rows.append((level, variant, m, results.latest(level, d.get("ckpt", "base"), "train_time_s"),
                     results.latest(level, variant, "gen_time_per_100_s"), d))
        print(f"niveau {level} / {variant} : précision juge {m['judge_accuracy']:.3f}, FID juge {m['fid_judge']:.2f}")

    REPORT_DIR.mkdir(exist_ok=True)
    head = ["Niveau", "Variante", "Options", "Précision juge", "Couverture", "Entropie préd.", "Diversité",
            "FID juge"] + (["KID Inception"] if args.kid else []) + ["Détection humaine", "Entraînement (s)",
                                                                    "Temps / 100 img (s)"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for level, variant, m, tt, gt, d in rows:
        cells = [str(level), variant, opts_str(d) if level != "réel" else "",
                 f"{m['judge_accuracy']:.3f} ± {m['judge_accuracy_ci95']:.3f}", fmt(m["coverage"], 1),
                 fmt(m["pred_entropy"]), fmt(m["diversity"], 2), fmt(m["fid_judge"], 2)]
        cells += [fmt(m.get("kid_inception"), 4)] if args.kid else []
        hum = results.latest(level, variant, "human_detection_rate") if level != "réel" else None
        cells += [fmt(hum, 2), fmt(tt, 0), fmt(gt, 2)]
        lines.append("| " + " | ".join(cells) + " |")
    vae_t = results.latest(3, "base", "train_vae_train_time_s")
    if vae_t is not None:
        lines.append(f"\nNiveau 3 : l'entraînement indiqué n'inclut pas celui du VAE du niveau 0 ({vae_t:.0f} s), "
                     "qu'il réutilise.")
    lines.append("\n± : demi-largeur de l'intervalle de confiance à 95 % (loi binomiale, n = nombre d'images).")
    lines.append("\nPrécision par classe :\n")
    lines.append("| Niveau | Variante | " + " | ".join(CLASSES) + " |")
    lines.append("|" + "---|" * (len(CLASSES) + 2))
    for level, variant, m, *_ in rows:
        lines.append(f"| {level} | {variant} | " + " | ".join(fmt(m[f'acc_class{c}'], 2) for c in range(len(CLASSES))) + " |")
    lines.append("\nLuminosité (effet de la guidance : comparer à la ligne « réel ») :\n")
    lines.append("| Niveau | Variante | Luminosité moyenne (0-255) | Pixels saturés (≥ 250) |")
    lines.append("|---|---|---|---|")
    for level, variant, m, *_ in rows:
        lines.append(f"| {level} | {variant} | {m['mean_intensity']:.1f} | {m['saturated_frac']:.1%} |")
    (REPORT_DIR / "results_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    (REPORT_DIR / "case_by_case.md").write_text("\n".join(case_by_case(correct, run)) + "\n", encoding="utf-8")
    (REPORT_DIR / "criteria.md").write_text("\n".join(criteria(rows)) + "\n", encoding="utf-8")

    err = ["# Analyse d'erreurs (au moins 5 par niveau)", "",
           "Commentaires saisis dans la colonne `commentaire` de `outputs/<niveau>_<variante>/errors.csv`.", ""]
    for (level, variant), com in commented.items():
        err.append(f"## Niveau {level} / {variant} : {len(com)} erreur(s) commentée(s)"
                   + ("" if len(com) >= 5 or variant != "base" else " ⚠ moins de 5"))
        err += [f"- #{r[0]} (graine {r[1]}) : {r[2]} → {r[3]} (confiance {r[4]}). {r[5]}" for r in com]
        err.append("")
    (REPORT_DIR / "errors.md").write_text("\n".join(err), encoding="utf-8")

    figs = [name for name, ok in [("steps_curve.png", steps_curve(rows)),
                                  ("conditions.png", conditions_figure(samples)),
                                  ("training_curves.png", training_curves())] if ok]
    print("\n".join(lines[: len(rows) + 2]))
    print(f"\n-> report/ : results_table.md, case_by_case.md, criteria.md, errors.md, {', '.join(figs)}")


if __name__ == "__main__":
    main()
