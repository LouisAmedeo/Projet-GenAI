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
@page { size: A4; margin: 13mm 14mm 13mm 14mm; }
body { font-family: "Segoe UI", system-ui, sans-serif; font-size: 8.9pt; line-height: 1.34; color: #1c1c1c; }
h1 { font-size: 15pt; margin: 0 0 2px; }
h2 { font-size: 11pt; margin: 9px 0 3px; border-bottom: 1px solid #ccc; padding-bottom: 1px; }
h3 { font-size: 9.6pt; margin: 7px 0 2px; }
p, ul, ol { margin: 3px 0; }
ul, ol { padding-left: 17px; }
li { margin: 1px 0; }
blockquote { margin: 3px 0; padding: 2px 8px; border-left: 3px solid #bbb; color: #555; }
table { border-collapse: collapse; margin: 4px 0; font-size: 8.2pt; }
th, td { border: 1px solid #c8c8c8; padding: 1.5px 5px; text-align: left; vertical-align: top; }
th { background: #efefef; }
code { font-family: Consolas, monospace; font-size: 8pt; background: #f3f3f3; padding: 0 2px; }
img { max-width: 100%; }
figure { margin: 4px 0; text-align: center; } figcaption { font-size: 8pt; color: #555; }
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
    ap.add_argument("--figure", action="append", default=[], help="figure de report/ à insérer avant la section 4")
    args = ap.parse_args()

    md = (HERE / "RAPPORT.md").read_text(encoding="utf-8")
    if args.figure:
        figs = "\n\n".join(f'<figure><img src="{f}"><figcaption>{CAPTIONS.get(f, f)}</figcaption></figure>'
                           for f in args.figure)
        md = md.replace("\n## 4.", f"\n{figs}\n\n## 4.", 1)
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
