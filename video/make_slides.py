"""Diapositives de la vidéo (16:9) -> video/slides.pdf. Le test humain est relu dans results.csv (à jour après
`python human_test.py report-mix`) ; les autres chiffres sont ceux de report/RAPPORT.md (run principal, juge unique).

    python video/make_slides.py
"""
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "report"))
from make_pdf import find_browser   # noqa: E402
from src import results              # noqa: E402


def n_codes(name):
    p = ROOT / "outputs" / "human_test" / "mix" / name
    return sum(1 for line in open(p, encoding="utf-8") if line.strip()) if p.exists() else 0


def pct(level, metric):
    v = results.latest(level, "base", metric)
    return "–" if v is None else f"{v:.0%}"


def human_row():
    rates = [r for r in (results.latest(lv, "base", "human_detection_rate") for lv in range(4)) if r is not None]
    if not rates:
        return ""
    n = n_codes("codes_inverse.txt")
    return (f"<tr><td>Test humain ≤ 65 % (meilleur niveau, n = {n})</td><td>{min(rates):.0%}</td>"
            f"<td>{'✔' if min(rates) <= 0.65 else '✘'}</td></tr>")


CSS = """
@page { size: 1280px 720px; margin: 0; }
body { margin: 0; font-family: "Segoe UI", system-ui, sans-serif; color: #1d1d1f; }
section { width: 1280px; height: 720px; box-sizing: border-box; padding: 46px 64px; page-break-after: always;
          position: relative; overflow: hidden; }
h1 { font-size: 44px; margin: 150px 0 12px; } h2 { font-size: 32px; margin: 0 0 18px; color: #22303f; }
.sub { font-size: 22px; color: #555; } .foot { position: absolute; bottom: 22px; left: 64px; font-size: 14px; color: #888; }
ul { font-size: 22px; line-height: 1.5; padding-left: 26px; margin: 6px 0; } li { margin: 4px 0; }
table { border-collapse: collapse; font-size: 19px; margin: 8px 0; }
th, td { border: 1px solid #cfd4da; padding: 6px 12px; text-align: left; } th { background: #eef1f4; }
td.b { font-weight: 700; } .row { display: flex; gap: 34px; align-items: flex-start; }
.levels { display: flex; gap: 14px; margin-top: 18px; } .lv { flex: 1; background: #f3f5f8; border-radius: 10px;
  padding: 12px 14px; font-size: 18px; } .lv b { display: block; font-size: 20px; margin-bottom: 4px; }
img.full { width: 100%; max-height: 560px; object-fit: contain; }
.note { font-size: 18px; color: #444; margin-top: 10px; }
"""


def slides():
    ni, nn = n_codes("codes_inverse.txt"), n_codes("codes.txt")
    hum = lambda m: "".join(f"<td>{pct(lv, m)}</td>" for lv in range(4))
    return [
        """<h1>Atelier de vêtements génératif</h1>
        <div class="sub">Du VAE à la diffusion latente : quatre niveaux, un seul protocole de mesure</div>
        <p class="sub" style="margin-top:40px">Antoine Ferrer · Louis Amedeo<br>IA Générative · Data&amp;IA App ·
        Dr Issam Falih · décembre 2026</p>
        <div class="foot">Fashion-MNIST (Zalando Research, licence MIT) · 28×28, niveaux de gris, 10 classes</div>""",

        """<h2>Protocole commun, figé avant le niveau 1</h2>
        <ul><li><b>1 000 images par niveau</b>, 100 par classe, <b>une graine fixée par image</b> :
        comparaison image par image entre niveaux</li>
        <li><b>Un seul juge</b> (petit CNN, 91,6 % sur le test), entraîné une fois : précision, couverture,
        diversité, <b>FID dans l'espace du juge</b> (écrite à la main)</li>
        <li>Test humain à l'aveugle, coût (entraînement ≤ 30 min, temps pour 100 images)</li></ul>
        <div class="levels"><div class="lv"><b>0 · VAE</b>conditionnel, perte écrite à la main</div>
        <div class="lv"><b>1 · GAN</b>conditionnel, discriminateur à projection</div>
        <div class="lv"><b>2 · DDPM + CFG</b>bruit et DDIM écrits à la main</div>
        <div class="lv"><b>3 · Diffusion latente</b>dans l'espace du VAE du niveau 0</div></div>""",

        """<h2>Démo : « dessine 16 bottines », mêmes graines à chaque niveau</h2>
        <img class="full" src="demo_bottine.png">
        <div class="foot">Généré en direct sur un portable, sans GPU : <code>python video/demo.py --classe Bottine</code></div>""",

        """<h2>Résultats niveau 0 → 3</h2>
        <table><tr><th>Niveau</th><th>Précision juge</th><th>FID juge ↓</th><th>Diversité</th><th>100 images (GPU)</th></tr>
        <tr><td>Vraies images</td><td>93,5 %</td><td>5,4</td><td>24,8</td><td>–</td></tr>
        <tr><td>0 · VAE</td><td>81,7 %</td><td>81,8</td><td>20,5</td><td>0,005 s</td></tr>
        <tr><td>1 · GAN</td><td>92,2 %</td><td class="b">14,2</td><td>23,1</td><td>0,006 s</td></tr>
        <tr><td>2 · DDPM + CFG (w = 2)</td><td class="b">98,7 %</td><td>70,0</td><td>20,9</td><td>0,59 s</td></tr>
        <tr><td>3 · Diffusion latente</td><td>92,8 %</td><td>42,9</td><td>20,4</td><td>0,08 s</td></tr></table>
        <div class="row"><table><tr><th>Image par image</th><th>Améliorées</th><th>Dégradées</th></tr>
        <tr><td>0 → 1</td><td>154</td><td>49</td></tr><tr><td>1 → 2</td><td>73</td><td>8</td></tr>
        <tr><td>2 → 3</td><td>8</td><td>67</td></tr><tr><td>0 → 3 (même décodeur)</td><td>131</td><td>20</td></tr></table>
        <ul style="font-size:20px"><li>Fidélité à la classe : 82 → 92 → 99 %</li>
        <li>Meilleure FID : le GAN, pas la diffusion</li><li>Niveau 3 : FID du VAE ÷ 1,9, même décodeur</li></ul></div>""",

        """<h2>La guidance échange réalisme contre fidélité à la classe</h2>
        <div class="row"><table><tr><th>Niveau 2</th><th>Précision</th><th>FID</th><th>Diversité</th></tr>
        <tr><td>Vraies images</td><td>93,5 %</td><td>5,4</td><td>24,8</td></tr>
        <tr><td>w = 0</td><td>84,9 %</td><td class="b">21,4</td><td>24,1</td></tr>
        <tr><td>w = 2 (base)</td><td>98,7 %</td><td>70,0</td><td>20,9</td></tr>
        <tr><td>w = 4</td><td class="b">100 %</td><td>137,7</td><td>20,7</td></tr></table>
        <ul style="font-size:20px"><li>Plus w monte, plus les images s'éclaircissent et se ressemblent</li>
        <li>Couper la guidance : 142 images dégradées, 4 améliorées</li>
        <li>DDIM : même précision avec 10 pas qu'avec 1 000 (DDPM)</li></ul></div>
        <img src="../report/steps_curve.png" style="width:100%;margin-top:14px">""",

        f"""<h2>Test humain et run sur portable</h2>
        <table><tr><th>Taux de détection (50 % = indiscernable)</th><th>N0</th><th>N1</th><th>N2</th><th>N3</th></tr>
        <tr><td>Couleurs d'origine ({nn} participants)</td>{hum("human_detection_rate_normal")}</tr>
        <tr><td><b>Couleurs inversées, test principal ({ni} participants)</b></td>{hum("human_detection_rate")}</tr></table>
        <table style="margin-top:22px"><tr><th>Même protocole, CPU d'un portable, 30 min / niveau</th><th>GPU</th><th>Portable</th></tr>
        <tr><td>GAN : epochs · FID</td><td>100 · 14,2</td><td>20 · 22,0</td></tr>
        <tr><td>DDPM sans guidance : FID</td><td>21,4</td><td>45,4</td></tr>
        <tr><td>Précision du juge, niveaux 0 à 3</td><td colspan="2">identique à ± 1 point (sauf w = 0)</td></tr></table>
        <div class="note">Faisable sans GPU dans le budget ; le GPU apporte surtout plus d'epochs.</div>""",

        f"""<h2>Critères de la fiche et limites</h2>
        <div class="row"><table><tr><th>Critère</th><th>Mesuré</th><th></th></tr>
        <tr><td>N2 : précision ≥ 85 %</td><td>98,7 %</td><td>✔</td></tr>
        <tr><td>N2 : 10/10 classes</td><td>10/10</td><td>✔</td></tr>
        <tr><td>N2 : FID ≤ ½ FID du N0</td><td>× 0,86</td><td>✘</td></tr>
        <tr><td>N3 : ≥ 5× plus rapide que N2</td><td>7,5×</td><td>✔</td></tr>
        <tr><td>N3 : précision à ± 5 points</td><td>−5,9</td><td>✘</td></tr>
        {human_row()}</table>
        <ul style="font-size:20px"><li>Une seule graine d'entraînement par niveau</li>
        <li>Le juge est aussi l'instrument de mesure</li><li>Test humain peu sensible à 28×28</li>
        <li>Résultats principaux sur GPU, vérifiés sur portable</li></ul></div>""",

        """<h1 style="margin-top:200px">Merci</h1>
        <div class="sub">Tous les chiffres : <code>python eval.py</code> · run portable :
        <code>GENAI_RUN=runs/cpu_portable python eval.py</code></div>""",
    ]


def main():
    html = (f'<!doctype html><html lang="fr"><head><meta charset="utf-8"><style>{CSS}</style></head><body>'
            + "".join(f"<section>{s}</section>" for s in slides()) + "</body></html>")
    html_path, pdf_path = HERE / "slides.html", HERE / "slides.pdf"
    html_path.write_text(html, encoding="utf-8")
    pdf_path.unlink(missing_ok=True)
    profile = Path(tempfile.gettempdir()) / "genai_report_pdf_profile"
    subprocess.run([find_browser(), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--user-data-dir={profile}", f"--print-to-pdf={pdf_path}", html_path.as_uri()],
                   capture_output=True, timeout=120)
    for _ in range(120):
        if pdf_path.exists() and pdf_path.stat().st_size > 0:
            time.sleep(1)
            break
        time.sleep(0.5)
    print(f"-> {pdf_path}" if pdf_path.exists() else "PDF non produit : ouvrir video/slides.html et imprimer en PDF")


if __name__ == "__main__":
    main()
