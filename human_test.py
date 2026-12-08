"""Test humain à l'aveugle (>= 10 personnes) : « réelle ou générée ? ».

Test mélangé (recommandé) : 4 niveaux dans un seul test, 6 images générées par niveau + 24 vraies images.

    python human_test.py make-mix                    # -> outputs/human_test/mix/ : quiz.html, planche.png, key.csv
    python human_test.py score-mix codes.txt         # une ligne par participant : le code affiché en fin de quiz
    python human_test.py make-mix-inverse            # -> quiz_inverse.html : mêmes images, couleurs inversées
    python human_test.py report-mix                  # les deux versions -> report/human_test.md + results.csv

Depuis le 08/12/2026, le test principal est la version en couleurs inversées (codes_inverse.txt) : en couleurs
d'origine, 4 participants étaient à 50 % pour tous les niveaux, test non discriminant (voir protocol/PROTOCOLE.md).

quiz.html : une image à la fois, boutons « Réelle » / « Générée » (touches R / G). À la fin, un code de 48 lettres
s'affiche. Plusieurs personnes peuvent passer à la suite sur le même ordinateur : les codes s'accumulent et
« Toutes les réponses » permet de les copier. Le fichier peut aussi être envoyé : chaque participant renvoie son code.
planche.png : même test sur une seule image numérotée (version papier : noter R ou G pour chaque numéro).
La clé (key.csv) n'est jamais montrée aux participants ; quiz.html ne la contient pas.

Taux de détection d'un niveau = précision équilibrée entre ses images générées et les vraies images :
½ (part de ses images répondues G + part des vraies images répondues R). 50 % = indiscernable du réel.

Test d'un seul niveau (ancien format) :
    python human_test.py make  --tag level2_base --n 20
    python human_test.py score --tag level2_base reponses/*.csv
"""
import argparse
import base64
import csv
import io
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from PIL import Image

from config import OUT_DIR
from src import results
from src.data import load_tensors

MIX_TAGS = ["level0_base", "level1_base", "level2_base", "level3_base"]


def _planche(items, path, title, cols):
    rows = (len(items) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.5, rows * 1.7))
    for k, ax in enumerate(axes.flat):
        ax.axis("off")
        if k < len(items):
            ax.imshow(items[k][0][0], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ax.set_title(f"{k + 1}", fontsize=10)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def make(tag, n, seed):
    d = torch.load(OUT_DIR / tag / "samples.pt")
    g = torch.Generator().manual_seed(seed)
    x_gen = d["images"].float() / 255
    gen_idx = torch.randperm(len(x_gen), generator=g)[: n // 2]
    x_real, _ = load_tensors(train=False)
    real_idx = torch.randperm(len(x_real), generator=g)[: n - n // 2]
    items = [(x_gen[i], "G") for i in gen_idx] + [(x_real[i], "R") for i in real_idx]
    order = torch.randperm(len(items), generator=g).tolist()
    items = [items[i] for i in order]

    folder = OUT_DIR / "human_test" / tag
    folder.mkdir(parents=True, exist_ok=True)
    _planche(items, folder / "planche.png", "Réelle (R) ou générée (G) ?", cols=5)
    with open(folder / "key.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["id", "source"]] + [[k + 1, s] for k, (_, s) in enumerate(items)])
    with open(folder / "sheet.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["id", "reponse"]] + [[k + 1, ""] for k in range(len(items))])
    print(f"-> {folder / 'planche.png'} ; feuille vierge : sheet.csv ; clé : key.csv")


def score(tag, files):
    folder = OUT_DIR / "human_test" / tag
    with open(folder / "key.csv", encoding="utf-8") as f:
        key = {r["id"]: r["source"] for r in csv.DictReader(f)}
    accs = []
    for fn in files:
        with open(fn, encoding="utf-8") as f:
            ans = {r["id"]: r["reponse"].strip().upper() for r in csv.DictReader(f)}
        accs.append(sum(ans.get(i) == s for i, s in key.items()) / len(key))
        print(f"{fn} : {accs[-1]:.2%} de bonnes détections")
    mean = sum(accs) / len(accs)
    print(f"{len(accs)} participants, taux de détection moyen {mean:.2%} (50 % = indiscernable)")
    level, variant = tag.removeprefix("level").split("_", 1)
    run = results.new_run_id("human")
    results.log(run, level, variant, "human_detection_rate", mean, notes=f"n_participants={len(accs)}")


def _png_b64(img):
    """Image 28x28 en [0, 1] -> PNG encodé en base64 (agrandi à l'affichage sans lissage)."""
    buf = io.BytesIO()
    Image.fromarray((img[0] * 255).round().byte().numpy(), mode="L").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


QUIZ_HTML = """<!doctype html>
<html lang="fr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Réelle ou générée ?</title>
<style>
 body { font-family: system-ui, sans-serif; background: #f4f4f4; color: #222; margin: 0; display: flex;
        min-height: 100vh; align-items: center; justify-content: center; }
 .card { background: #fff; border-radius: 12px; padding: 28px; max-width: 520px; width: 92%; text-align: center;
         box-shadow: 0 2px 12px rgba(0,0,0,.08); }
 img { width: 280px; height: 280px; image-rendering: pixelated; background: #000; border-radius: 6px; }
 button { font-size: 18px; padding: 12px 26px; margin: 10px 8px; border: 0; border-radius: 8px; cursor: pointer; }
 .r { background: #2f7d4f; color: #fff; } .g { background: #8a3b8f; color: #fff; } .n { background: #333; color: #fff; }
 .muted { color: #777; font-size: 14px; } code, textarea { font-size: 15px; word-break: break-all; }
 textarea { width: 100%; height: 120px; }
</style></head><body><div class="card" id="app"></div>
<script>
const IMAGES = __IMAGES__;   // ordre fixe ; aucune information sur la source
const KEY = "human-test-mix-codes";
const app = document.getElementById("app");
let i = 0, answers = "";
function codes() { return JSON.parse(localStorage.getItem(KEY) || "[]"); }
function start() {
  const n = codes().length;
  app.innerHTML = `<h2>Réelle ou générée ?</h2>
    <p>Vous allez voir ${IMAGES.length} petites images de vêtements (28 × 28 pixels, en niveaux de gris).
    Certaines sont de vraies photos du jeu de données, d'autres ont été produites par un modèle génératif.</p>
    <p>Pour chaque image, répondez <b>Réelle</b> ou <b>Générée</b> (touches R / G). Répondez vite, à l'instinct :
    il n'y a pas de retour pendant le test.</p>
    <button class="n" onclick="next()">Commencer</button>
    <p class="muted">${n} participant(s) déjà passé(s) sur cet ordinateur ·
    <a href="#" onclick="showAll();return false">Toutes les réponses</a></p>`;
}
function next() {
  if (i >= IMAGES.length) return finish();
  app.innerHTML = `<p class="muted">Image ${i + 1} / ${IMAGES.length}</p>
    <img src="data:image/png;base64,${IMAGES[i]}" alt="">
    <div><button class="r" onclick="answer('R')">Réelle</button><button class="g" onclick="answer('G')">Générée</button></div>`;
}
function answer(a) { answers += a; i++; next(); }
function finish() {
  const all = codes(); all.push(answers); localStorage.setItem(KEY, JSON.stringify(all));
  app.innerHTML = `<h2>Merci !</h2><p>Votre code de réponse :</p><p><code>${answers}</code></p>
    <p class="muted">Si vous avez reçu ce fichier, renvoyez ce code à la personne qui vous l'a envoyé.</p>
    <button class="n" onclick="location.reload()">Participant suivant</button>`;
}
function showAll() {
  app.innerHTML = `<h2>Toutes les réponses (${codes().length})</h2>
    <p>Copier dans <code>codes.txt</code>, une ligne par participant :</p>
    <textarea readonly>${codes().join("\\n")}</textarea>
    <button class="n" onclick="start()">Retour</button>
    <p class="muted"><a href="#" onclick="if(confirm('Effacer toutes les réponses de cet ordinateur ?')){localStorage.removeItem(KEY);start();}return false">Effacer</a></p>`;
}
document.addEventListener("keydown", e => {
  if (!app.querySelector(".r")) return;
  if (e.key === "r" || e.key === "R") answer("R");
  if (e.key === "g" || e.key === "G") answer("G");
});
start();
</script></body></html>
"""


def make_mix(tags, n_per_tag, seed):
    g = torch.Generator().manual_seed(seed)
    items = []
    for tag in tags:
        x = torch.load(OUT_DIR / tag / "samples.pt")["images"].float() / 255
        for i in torch.randperm(len(x), generator=g)[:n_per_tag].tolist():
            items.append((x[i], tag, i))
    x_real, _ = load_tensors(train=False)
    for i in torch.randperm(len(x_real), generator=g)[: n_per_tag * len(tags)].tolist():
        items.append((x_real[i], "real", i))
    items = [items[k] for k in torch.randperm(len(items), generator=g).tolist()]

    folder = OUT_DIR / "human_test" / "mix"
    folder.mkdir(parents=True, exist_ok=True)
    _planche(items, folder / "planche.png", "Réelle (R) ou générée (G) ? Notez R ou G pour chaque numéro.", cols=8)
    with open(folder / "key.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "source", "index"])          # index : image dans samples.pt (ou dans le jeu de test réel)
        w.writerows([k + 1, src, idx] for k, (_, src, idx) in enumerate(items))
    html = QUIZ_HTML.replace("__IMAGES__", json.dumps([_png_b64(x) for x, _, _ in items]))
    (folder / "quiz.html").write_text(html, encoding="utf-8")
    print(f"{len(items)} images ({n_per_tag} par niveau + {n_per_tag * len(tags)} vraies) -> {folder}/quiz.html, "
          f"planche.png ; clé : key.csv (à ne pas montrer)")


def score_mix(files):
    folder = OUT_DIR / "human_test" / "mix"
    with open(folder / "key.csv", encoding="utf-8") as f:
        key = [r["source"] for r in csv.DictReader(f)]
    codes = []
    for fn in files:
        for line in open(fn, encoding="utf-8"):
            code = line.split(":")[-1].strip().upper().replace(" ", "")
            if code:
                if len(code) != len(key) or set(code) - {"R", "G"}:
                    raise SystemExit(f"Code invalide ({len(code)} lettres au lieu de {len(key)}) : {code}")
                codes.append(code)
    if not codes:
        raise SystemExit("Aucun code trouvé.")
    real = [k for k, s in enumerate(key) if s == "real"]
    tnr = sum(c[k] == "R" for c in codes for k in real) / (len(codes) * len(real))
    print(f"{len(codes)} participants · vraies images reconnues comme réelles : {tnr:.0%}")
    run = results.new_run_id("human")
    for tag in sorted({s for s in key if s != "real"}):
        gen = [k for k, s in enumerate(key) if s == tag]
        tpr = sum(c[k] == "G" for c in codes for k in gen) / (len(codes) * len(gen))
        rate = (tpr + tnr) / 2
        level, variant = tag.removeprefix("level").split("_", 1)
        print(f"  niveau {level} : {tpr:.0%} de ses images repérées comme générées -> taux de détection "
              f"{rate:.0%} (50 % = indiscernable)")
        results.log(run, int(level), variant, "human_detection_rate", rate,
                    notes=f"test mélangé, n_participants={len(codes)}, tpr={tpr:.3f}, tnr={tnr:.3f}")
        results.log(run, int(level), variant, "human_generated_spotted", tpr, notes=f"n_participants={len(codes)}")
    results.log(run, "réel", "test-mix", "human_real_recognized", tnr, notes=f"n_participants={len(codes)}")
    if len(codes) < 10:
        print(f"Attention : {len(codes)} participants, le sujet en demande au moins 10.")


INVERSE_EDITS = [   # même quiz, mêmes images et même ordre ; seul l'affichage change (pixel -> 255 - pixel)
    ("<title>Réelle ou générée ?</title>", "<title>Réelle ou générée ? (couleurs inversées)</title>"),
    ("image-rendering: pixelated; background: #000;", "image-rendering: pixelated; background: #000; filter: invert(1);"),
    ('const KEY = "human-test-mix-codes";', 'const KEY = "human-test-mix-inverse-codes";   // réponses séparées du test normal'),
    ("<h2>Réelle ou générée ?</h2>", "<h2>Réelle ou générée ? <small>(couleurs inversées)</small></h2>"),
    ("<code>codes.txt</code>", "<code>codes_inverse.txt</code>"),
]
VERSIONS = {   # version -> (fichier de codes, métrique dans results.csv)
    "inverse": ("codes_inverse.txt", "human_detection_rate"),          # test principal depuis le 08/12/2026
    "normal": ("codes.txt", "human_detection_rate_normal"),            # essai préliminaire (30/11 - 08/12/2026)
}


def make_mix_inverse():
    """quiz_inverse.html : vêtements noirs sur fond blanc. Mêmes images, même ordre, même clé que quiz.html."""
    folder = OUT_DIR / "human_test" / "mix"
    html = (folder / "quiz.html").read_text(encoding="utf-8")
    for old, new in INVERSE_EDITS:
        assert html.count(old) == 1, old
        html = html.replace(old, new)
    (folder / "quiz_inverse.html").write_text(html, encoding="utf-8")
    print(f"-> {folder}/quiz_inverse.html (codes à copier dans codes_inverse.txt)")


def _read_codes(path, n_key):
    codes = []
    for line in open(path, encoding="utf-8"):
        code = line.split(":")[-1].strip().upper().replace(" ", "")
        if code:
            if len(code) != n_key or set(code) - {"R", "G"}:
                raise SystemExit(f"{path.name} : code invalide ({len(code)} lettres au lieu de {n_key}) : {code}")
            codes.append(code)
    return codes


def report_mix():
    """Taux de détection par niveau pour les deux versions -> report/human_test.md + results.csv."""
    from config import REPORT_DIR
    folder = OUT_DIR / "human_test" / "mix"
    with open(folder / "key.csv", encoding="utf-8") as f:
        key = [r["source"] for r in csv.DictReader(f)]
    real = [k for k, s in enumerate(key) if s == "real"]
    tags = sorted({s for s in key if s != "real"})
    run = results.new_run_id("human")
    out = ["# Test humain à l'aveugle (« réelle ou générée ? »)", "",
           f"{len(key)} images mélangées : {len(key) - len(real)} générées "
           f"({(len(key) - len(real)) // len(tags)} par niveau) + {len(real)} vraies, "
           "même ordre pour tous. Taux de détection d'un niveau = ½ (part de ses images répondues « Générée » + part "
           "des vraies images répondues « Réelle ») ; 50 % = indiscernable du réel.", ""]
    for version, (fname, metric) in VERSIONS.items():
        path = folder / fname
        if not path.exists():
            continue
        codes = _read_codes(path, len(key))
        if not codes:
            continue
        tnr = sum(c[k] == "R" for c in codes for k in real) / (len(codes) * len(real))
        title = "Couleurs inversées (test principal)" if version == "inverse" else "Couleurs d'origine (essai préliminaire)"
        out += [f"## {title} : {len(codes)} participant(s)" + ("" if len(codes) >= 10 else " ⚠ moins de 10"), "",
                f"Vraies images reconnues comme réelles : {tnr:.0%}", "",
                "| Niveau | Images repérées comme générées | Taux de détection |", "|---|---|---|"]
        for tag in tags:
            gen = [k for k, s in enumerate(key) if s == tag]
            tpr = sum(c[k] == "G" for c in codes for k in gen) / (len(codes) * len(gen))
            rate = (tpr + tnr) / 2
            level, variant = tag.removeprefix("level").split("_", 1)
            out.append(f"| {level} / {variant} | {tpr:.0%} | {rate:.0%} |")
            results.log(run, int(level), variant, metric, rate,
                        notes=f"{version}, n_participants={len(codes)}, tpr={tpr:.3f}, tnr={tnr:.3f}")
        out.append("")
    REPORT_DIR.mkdir(exist_ok=True)
    (REPORT_DIR / "human_test.md").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["make", "score", "make-mix", "score-mix", "make-mix-inverse", "report-mix"])
    ap.add_argument("--tag", help="ex. level2_base (make / score)")
    ap.add_argument("--n", type=int, default=None, help="make : nombre d'images (20) ; make-mix : images par niveau (6)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("files", nargs="*")
    args = ap.parse_args()
    if args.action == "make":
        make(args.tag, args.n or 20, args.seed)
    elif args.action == "score":
        score(args.tag, args.files)
    elif args.action == "make-mix":
        make_mix(MIX_TAGS, args.n or 6, args.seed)
    elif args.action == "make-mix-inverse":
        make_mix_inverse()
    elif args.action == "report-mix":
        report_mix()
    else:
        score_mix(args.files)


if __name__ == "__main__":
    main()
