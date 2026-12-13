"""Exporte report/RAPPORT.md en PDF (A4) : Markdown -> HTML -> PDF avec Edge ou Chrome en mode headless.

    python report/make_pdf.py --figure conditions.png --figure steps_curve.png   # version rendue (4 pages)
    python report/make_pdf.py                 # texte seul (3 pages)

Dépendance : `pip install markdown`. Le nombre de pages est affiché (le sujet en demande 4).
"""
import argparse
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import markdown

HERE = Path(__file__).resolve().parent
BROWSERS = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "msedge", "google-chrome", "chromium", "chromium-browser",
]

CSS = """
@page { size: A4; margin: 14mm 15mm 14mm 15mm; }
body { font-family: "Segoe UI", "Helvetica Neue", Helvetica, Arial, sans-serif; font-size: 9.4pt; line-height: 1.4;
       color: #1f2328; }
h1 { font-size: 16pt; margin: 0 0 2px; color: #14365a; }
h1 + p { color: #57606a; margin: 0 0 8px; }
h2 { font-size: 12pt; margin: 11px 0 4px; color: #14365a; border-bottom: 1.5px solid #14365a; padding-bottom: 2px;
     break-after: avoid; }
h3 { font-size: 10.2pt; margin: 10px 0 4px; color: #14365a; break-after: avoid; }
p { margin: 4px 0 6px; }
ul, ol { margin: 4px 0 6px; padding-left: 18px; }
li { margin: 2px 0; }
blockquote { margin: 4px 0 8px; padding: 6px 10px; background: #edf3f9; border-left: 3px solid #14365a; }
blockquote p { margin: 0; }
table { border-collapse: collapse; margin: 5px 0 7px; font-size: 8.7pt; width: 100%; break-inside: avoid; }
th, td { border-bottom: 1px solid #d0d7de; padding: 2.5px 6px; text-align: left; vertical-align: top; }
th { background: #14365a; color: #fff; font-weight: 600; }
tr:nth-child(even) td { background: #f5f7f9; }
code { font-family: Menlo, Consolas, monospace; font-size: 8.2pt; background: #f0f2f4; padding: 0 3px;
       border-radius: 2px; }
img { max-width: 100%; }
figure { margin: 6px 0 8px; text-align: center; break-inside: avoid; }
figure img { width: 76%; }
figcaption { font-size: 8.2pt; color: #57606a; margin-top: 2px; }
"""


CAPTIONS = {
    "conditions.png": "Les trois conditions de la fiche (Bottine, Chemise, Sac) : vraies images puis niveaux 0 à 3, "
                      "mêmes graines à chaque niveau.",
    "steps_curve.png": "DDPM (tirets) contre DDIM (traits pleins) selon le nombre de pas, à w = 2 : précision du juge, "
                       "FID, temps pour 100 images (GPU).",
    "training_curves.png": "Suivi d'entraînement : précision du juge par epoch, équilibre D / G du GAN.",
}


def find_browser():
    for b in BROWSERS:
        p = shutil.which(b) or (b if Path(b).exists() else None)
        if p:
            return p
    raise SystemExit("Ni Edge ni Chrome trouvé : ouvrir report/RAPPORT.html et « Imprimer en PDF ».")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--figure", action="append", default=[], help="figure de report/ à insérer à son emplacement dans le rapport")
    args = ap.parse_args()

    md = (HERE / "RAPPORT.md").read_text(encoding="utf-8")
    for f in args.figure:
        fig = f'<figure><img src="{f}"><figcaption>{CAPTIONS.get(f, f)}</figcaption></figure>'
        tag = f"<!-- figure: {f} -->"     # emplacement prévu dans RAPPORT.md, sinon avant la section 4
        md = md.replace(tag, fig, 1) if tag in md else md.replace("\n## 4.", f"\n{fig}\n\n## 4.", 1)
    md = re.sub(r"<!-- figure: \S+ -->\n?", "", md)   # emplacements des figures non demandées
    body = markdown.markdown(md, extensions=["tables"])
    html = f'<!doctype html><html lang="fr"><head><meta charset="utf-8"><style>{CSS}</style></head><body>{body}</body></html>'
    html_path, pdf_path = HERE / "RAPPORT.html", HERE / "RAPPORT.pdf"
    html_path.write_text(html, encoding="utf-8")
    pdf_path.unlink(missing_ok=True)
    # Profil séparé (sinon un navigateur déjà ouvert capte la commande), gardé entre deux exports.
    profile = Path(tempfile.gettempdir()) / "genai_report_pdf_profile"
    subprocess.run([find_browser(), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--user-data-dir={profile}", f"--print-to-pdf={pdf_path}", html_path.as_uri()],
                   capture_output=True, timeout=120)
    for _ in range(120):            # le lanceur peut rendre la main avant que le PDF soit écrit
        if pdf_path.exists() and pdf_path.stat().st_size > 0:
            time.sleep(1)
            break
        time.sleep(0.5)
    if not pdf_path.exists():
        raise SystemExit("Le navigateur n'a pas produit le PDF : ouvrir report/RAPPORT.html et « Imprimer en PDF ».")
    pages = len(re.findall(rb"/Type\s*/Page[^s]", pdf_path.read_bytes()))
    print(f"-> {pdf_path} : {pages} page(s)" + ("" if pages <= 4 else "  ⚠ le sujet demande 4 pages"))


if __name__ == "__main__":
    main()
