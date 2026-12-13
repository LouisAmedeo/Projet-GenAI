"""Support de la vidéo (PowerPoint 16:9) -> video/slides.pptx, plus les images dans video/assets/.

Tous les chiffres sont relus dans results.csv (run principal) et runs/cpu_portable/results.csv (run portable) ; les
images viennent des échantillons du protocole (outputs/level*/samples.pt, mêmes graines à chaque niveau). Relancer
après `python eval.py` ou `python human_test.py report-mix` pour mettre le deck à jour :

    python video/make_slides.py
"""
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from lxml import etree
from PIL import Image, ImageDraw
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

ASSETS = HERE / "assets"
OUT = ROOT / "outputs"

# --- Thème « IA générative » : nuit profonde, violet dominant, un code couleur par niveau ---
BG, BG2, CARD, CARD2, LINE = "0A0E1A", "121833", "161D3A", "1E2750", "2A3566"
WHITE, TEXT, MUTED = "FFFFFF", "E2E8F0", "94A3B8"
VIOLET, CYAN, MAGENTA, AMBER, GREEN, CORAL = "A78BFA", "22D3EE", "F472B6", "FBBF24", "34D399", "FB7185"
LEVEL = {"réel": "E2E8F0", 0: "93A4C8", 1: CYAN, 2: VIOLET, 3: MAGENTA}
LEVEL_NAME = {0: "VAE", 1: "GAN", 2: "DDPM + CFG", 3: "Diffusion latente"}
HEAD, BODY = "Arial", "Calibri"

THEME_COLORS = {"dk1": BG, "lt1": WHITE, "dk2": BG2, "lt2": TEXT, "accent1": "8B5CF6", "accent2": CYAN,
                "accent3": MAGENTA, "accent4": AMBER, "accent5": GREEN, "accent6": CORAL,
                "hlink": CYAN, "folHlink": VIOLET}

W, H = Inches(13.333), Inches(7.5)
MX = 0.6  # marge gauche/droite (pouces)


# ======================================================================================= chiffres
def load_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


MAIN = load_csv(ROOT / "results.csv")
CPU = load_csv(ROOT / "runs" / "cpu_portable" / "results.csv")


def get(level, metric, variant="base", rows=MAIN):
    vals = [r["value"] for r in rows if r["level"] == str(level) and r["variant"] == variant and r["metric"] == metric]
    return float(vals[-1]) if vals else None


def real(metric):
    return get("réel", metric, "train-1000")


def fr(v, d=1):
    return f"{v:.{d}f}".replace(".", ",")


def pct(v, d=1):
    return "–" if v is None else f"{fr(100 * v, d)} %"


def secs(v):
    if v is None:
        return "–"
    return f"{fr(v, 3 if v < 0.01 else 2)} s" if v < 1 else f"{fr(v, 1 if v < 100 else 0)} s"


def n_codes(name):
    p = OUT / "human_test" / "mix" / name
    return sum(1 for line in open(p, encoding="utf-8") if line.strip()) if p.exists() else 0


def case(a, b, va="base", vb="base"):
    key = f"{va}->{vb}"
    return int(get(f"{a}->{b}", "improved", key)), int(get(f"{a}->{b}", "degraded", key))


# ======================================================================================= images
def samples(level, variant="base", rows=None):
    return torch.load(OUT / f"level{level}_{variant}" / "samples.pt", weights_only=False)


def tile(arr, px=112, radius=12):
    """Image 28x28 (0-255) -> tuile carrée agrandie au plus proche voisin, coins arrondis (motif du deck)."""
    img = Image.fromarray(np.asarray(arr, dtype=np.uint8)).resize((px, px), Image.NEAREST).convert("RGBA")
    mask = Image.new("L", (px, px), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, px - 1, px - 1), radius=radius, fill=255)
    img.putalpha(mask)
    return img


def strip(arrays, name, px=112, gap=10, cols=None):
    cols = cols or len(arrays)
    rows = (len(arrays) + cols - 1) // cols
    out = Image.new("RGBA", (cols * px + (cols - 1) * gap, rows * px + (rows - 1) * gap), (0, 0, 0, 0))
    for i, a in enumerate(arrays):
        out.paste(tile(a, px), ((i % cols) * (px + gap), (i // cols) * (px + gap)))
    path = ASSETS / f"{name}.png"
    out.save(path)
    return path


def to_np(t):
    t = t.squeeze()
    if t.dtype != torch.uint8:
        t = (t.clamp(0, 1) * 255).round().to(torch.uint8)
    return t.numpy()


def grid_row(level, c, k, variant="base"):
    g = samples(level, variant)["grid"]
    n = len(samples(level, variant)["grid_seeds"])
    return [to_np(g[c * n + i]) for i in range(k)]


def make_assets():
    ASSETS.mkdir(exist_ok=True)
    from src.data import load_tensors
    from src.diffusion import make_schedule, q_sample
    x_real, y_real = load_tensors(train=False)
    reals = {c: [to_np(x) for x in x_real[y_real == c][:16]] for c in range(10)}
    a = {}

    # Fond : nuit bleutée, deux halos (violet en haut à droite, cyan en bas à gauche), grain léger
    w, h = 1920, 1080
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = np.array([10, 14, 26], np.float32)
    glow_v = np.exp(-(((xx - 1650) / 900) ** 2 + ((yy - 80) / 600) ** 2))[..., None] * np.array([60, 30, 110])
    glow_c = np.exp(-(((xx - 150) / 800) ** 2 + ((yy - 1050) / 500) ** 2))[..., None] * np.array([10, 55, 75])
    grain = np.random.default_rng(0).normal(0, 2.2, (h, w, 1))
    img = np.clip(base + 0.55 * glow_v + 0.45 * glow_c + grain, 0, 255).astype(np.uint8)
    Image.fromarray(img).save(ASSETS / "bg.png")
    a["bg"] = ASSETS / "bg.png"

    # Motif du titre : le processus de diffusion, du bruit pur à une vraie bottine (q(x_t | x_0) du projet)
    ab = make_schedule(1000)
    x0 = x_real[y_real == 9][4:5] * 2 - 1
    noise = torch.randn(x0.shape, generator=torch.Generator().manual_seed(7))
    steps = [999, 600, 350, 200, 90, 0]
    frames = [to_np(((q_sample(x0, torch.tensor([t]), noise, ab) + 1) / 2).clamp(0, 1)) for t in steps]
    a["noise"] = strip(frames, "noise_to_image", px=150, gap=16)


    # Démo « 16 bottines » : vraies images + 4 niveaux, mêmes graines de grille
    a["demo_real"] = strip(reals[9][:16], "demo_real")
    for lv in range(4):
        a[f"demo{lv}"] = strip(grid_row(lv, 9, 16), f"demo_l{lv}")
    # Vignettes des niveaux (slide « 4 niveaux ») : 3 classes, même graine
    for lv in range(4):
        g = samples(lv)["grid"]
        n = len(samples(lv)["grid_seeds"])
        a[f"lvl{lv}"] = strip([to_np(g[c * n + 1]) for c in (9, 3, 8)], f"level_{lv}", px=96, gap=8)


    # Erreurs commentées : les 3 premières de chaque niveau
    a["errors"] = {}
    for lv in range(4):
        rows = load_csv(OUT / f"level{lv}_base" / "errors.csv")
        rows = [r for r in rows if r.get("commentaire")][:3]
        imgs = samples(lv)["images"]
        a[f"err{lv}"] = strip([to_np(imgs[int(r["idx"])]) for r in rows], f"errors_l{lv}", px=96, gap=8)
        a["errors"][lv] = rows
    return a


# ======================================================================================= pptx
def rgb(h):
    return RGBColor.from_string(h)


def set_theme(prs):
    """Couleurs et polices du thème (pour que les nouvelles diapos et le texte ajouté dans PowerPoint suivent)."""
    master = prs.slide_master
    theme_part = master.part.part_related_by("http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme")
    root = etree.fromstring(theme_part.blob)
    a = "http://schemas.openxmlformats.org/drawingml/2006/main"
    root.find(f".//{{{a}}}themeElements").getparent().set("name", "IA generative")
    scheme = root.find(f".//{{{a}}}clrScheme")
    scheme.set("name", "IA generative")
    for el in scheme:
        key = etree.QName(el).localname
        if key in THEME_COLORS:
            for child in list(el):
                el.remove(child)
            etree.SubElement(el, f"{{{a}}}srgbClr", val=THEME_COLORS[key])
    fonts = root.find(f".//{{{a}}}fontScheme")
    fonts.find(f"{{{a}}}majorFont/{{{a}}}latin").set("typeface", HEAD)
    fonts.find(f"{{{a}}}minorFont/{{{a}}}latin").set("typeface", BODY)
    theme_part._blob = etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)
    # Fond sombre et texte clair sur le masque
    clr = master._element.find(qn("p:clrMap"))
    for k, v in {"bg1": "dk1", "tx1": "lt1", "bg2": "dk2", "tx2": "lt2"}.items():
        clr.set(k, v)


def add_bg(slide, bg):
    pic = slide.shapes.add_picture(str(bg), 0, 0, W, H)
    pic.name = "Fond"
    return pic


def text(slide, x, y, w, h, paras, size=16, color=TEXT, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
         font=BODY, name=None, spacing=4):
    """paras : str, ou liste de paragraphes ; un paragraphe = str ou liste de runs (texte, {options})."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    if isinstance(paras, str):
        paras = [paras]
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(spacing)
        runs = [(para, {})] if isinstance(para, str) else para
        for t, o in runs:
            r = p.add_run()
            r.text = t
            f = r.font
            f.name = o.get("font", font)
            f.size = Pt(o.get("size", size))
            f.bold = o.get("bold", bold)
            f.italic = o.get("italic", False)
            f.color.rgb = rgb(o.get("color", color))
    return tb


def box(slide, x, y, w, h, fill=CARD, line=LINE, radius=0.08, name=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = radius
    if fill:
        s.fill.solid()
        s.fill.fore_color.rgb = rgb(fill)
    else:
        s.fill.background()
    if line:
        s.line.color.rgb = rgb(line)
        s.line.width = Pt(0.75)
    else:
        s.line.fill.background()
    s.shadow.inherit = False
    if name:
        s.name = name
    return s


def badge(slide, x, y, lv, d=0.5, size=13):
    """Pastille de niveau (motif du deck) : cercle à la couleur du niveau."""
    s = box(slide, x, y, d, d, fill=LEVEL[lv], line=None, shape=MSO_SHAPE.OVAL, name=f"Pastille N{lv}")
    tf = s.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = "R" if lv == "réel" else f"N{lv}"
    r.font.size, r.font.bold, r.font.name = Pt(size), True, HEAD
    r.font.color.rgb = rgb(BG)
    return s


def pic(slide, path, x, y, w=None, h=None, name=None):
    p = slide.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w) if w else None, Inches(h) if h else None)
    if name:
        p.name = name
    return p


def title(slide, kicker, ttl):
    text(slide, MX, 0.42, 12, 0.3, kicker.upper(), size=12, color=CYAN, bold=True, font=HEAD, name="Surtitre")
    ph = slide.shapes.title
    ph.left, ph.top, ph.width, ph.height = Inches(MX), Inches(0.72), Inches(12.1), Inches(0.75)
    tf = ph.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.TOP
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    r = p.add_run()
    r.text = ttl
    r.font.size, r.font.bold, r.font.name = Pt(32), True, HEAD
    r.font.color.rgb = rgb(WHITE)


def footer(slide, n, total, src=None):
    text(slide, MX, 7.02, 9, 0.25, src or "Atelier de vêtements génératif · Ferrer & Amedeo", size=10, color=MUTED)
    text(slide, 11.73, 7.02, 1.0, 0.25, f"{n} / {total}", size=10, color=MUTED, align=PP_ALIGN.RIGHT)


def table(slide, x, y, w, rows, col_w, row_h=0.42, size=14, header_fill=CARD2, colors=None, bold_cells=(),
          name=None):
    """rows[0] = en-tête. colors : {(r, c): hex} ; bold_cells : {(r, c)}."""
    shape = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w),
                                   Inches(row_h * len(rows)))
    if name:
        shape.name = name
    tbl = shape.table
    # Style « sans style, sans quadrillage » : les couleurs viennent des cellules
    shape._element.graphic.graphicData.tbl.tblPr.find(qn("a:tableStyleId")).text = \
        "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"
    for j, cw in enumerate(col_w):
        tbl.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        tbl.rows[i].height = Inches(row_h)
        for j, val in enumerate(row):
            cell = tbl.cell(i, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = rgb(header_fill if i == 0 else (CARD if i % 2 else BG2))
            cell.margin_left = cell.margin_right = Inches(0.1)
            cell.margin_top = cell.margin_bottom = Inches(0.03)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = str(val)
            r.font.name = BODY
            r.font.size = Pt(size - 1 if i == 0 else size)
            r.font.bold = i == 0 or (i, j) in bold_cells
            r.font.color.rgb = rgb((colors or {}).get((i, j), MUTED if i == 0 else TEXT))
    return shape


# ======================================================================================= diapositives
def build(a):
    prs = Presentation()
    prs.slide_width, prs.slide_height = W, H
    set_theme(prs)
    lay = prs.slide_layouts[5]   # « Titre seul »
    total = 5
    slides = []

    def new(kicker=None, ttl=None):
        s = prs.slides.add_slide(lay)
        bg = add_bg(s, a["bg"])
        s.shapes._spTree.remove(bg._element)
        s.shapes._spTree.insert(2, bg._element)   # le fond passe derrière tout
        if ttl:
            title(s, kicker, ttl)
        else:
            s.shapes._spTree.remove(s.shapes.title._element)
        slides.append(s)
        return s

    acc = {lv: get(lv, "judge_accuracy") for lv in range(4)}
    fid = {lv: get(lv, "fid_judge") for lv in range(4)}
    div = {lv: get(lv, "diversity") for lv in range(4)}
    cov = {lv: get(lv, "coverage") for lv in range(4)}
    t_gpu = {lv: get(lv, "gen_time_per_100_s") for lv in range(4)}
    t_cpu = {lv: get(lv, "gen_time_per_100_s_cpu") for lv in range(4)}
    t_train = {lv: get(lv, "train_time_s") for lv in range(4)}
    n_err = {lv: int(get(lv, "n_errors")) for lv in range(4)}
    det = {lv: get(lv, "human_detection_rate") for lv in range(4)}
    judge_test = get("judge", "test_accuracy")
    ni = n_codes("codes_inverse.txt")

    # 1 ---------------------------------------------------------------- contexte et problématique
    s = new()
    text(s, MX, 0.7, 10, 0.35, "IA GÉNÉRATIVE · PARCOURS IMAGE · CONTEXTE", size=13, color=CYAN, bold=True, font=HEAD)
    text(s, MX, 1.1, 12, 0.9, "Atelier de vêtements génératif", size=44, color=WHITE, bold=True, font=HEAD)
    text(s, MX, 2.0, 12, 0.5, [[("Du VAE à la diffusion latente : ", {}),
                                ("4 niveaux, 1 seul protocole de mesure", {"color": VIOLET, "bold": True})]],
         size=22, color=TEXT)
    ctx = [("LE BESOIN", CYAN, "Une équipe e-commerce veut des vignettes de vêtements à la demande : "
                               "« dessine 16 bottines »"),
           ("LES DONNÉES", AMBER, "Fashion-MNIST : 60 000 images 28×28, 10 classes, licence MIT"),
           ("LA QUESTION", VIOLET, "Que rapporte vraiment chaque niveau, mesuré de la même façon, et à quel coût ?")]
    for i, (h, c, d) in enumerate(ctx):
        x = MX + i * 4.1
        box(s, x, 2.85, 3.9, 1.75, fill=CARD2 if i == 2 else CARD, name=f"Contexte {i + 1}")
        text(s, x + 0.25, 3.0, 3.4, 0.3, h, size=12, color=c, bold=True, font=HEAD)
        text(s, x + 0.25, 3.38, 3.45, 1.15, d, size=16, color=WHITE if i == 2 else TEXT, bold=i == 2)
    pic(s, a["noise"], MX, 4.95, w=8.6, name="Bruit vers image")
    text(s, MX, 6.35, 8.6, 0.3, "Le niveau 2 à l'œuvre : du bruit pur à une vraie bottine", size=12, color=MUTED)
    text(s, 9.6, 5.3, 3.13, 1.2, ["Antoine Ferrer", "Louis Amedeo",
                                  [("Dr Issam Falih · déc. 2026", {"color": MUTED, "size": 13, "bold": False})]],
         size=17, color=WHITE, bold=True, align=PP_ALIGN.RIGHT, spacing=2)

    # 2 ---------------------------------------------------------------- démarche
    s = new("Démarche · protocole figé le 30/11/2026, avant le niveau 1", "Quatre niveaux, une seule règle du jeu")
    stats = [("1 000", "images par niveau"), ("1 graine", "par image : comparaison image par image"),
             ("1 juge", f"entraîné une fois puis gelé ({pct(judge_test)})"), ("≤ 30 min", "d'entraînement, sans GPU")]
    for i, (big, small) in enumerate(stats):
        x = MX + i * 3.1
        box(s, x, 1.75, 2.85, 1.45, name=f"Chiffre {i + 1}")
        text(s, x + 0.25, 1.85, 2.4, 0.6, big, size=30, color=[VIOLET, CYAN, MAGENTA, AMBER][i], bold=True, font=HEAD)
        text(s, x + 0.25, 2.5, 2.45, 0.65, small, size=14, color=TEXT)
    text(s, MX, 3.4, 12.13, 0.35, [[("Mesures : ", {"bold": True, "color": CYAN}),
                                    ("précision du juge · couverture · diversité · FID (écrite à la main) · "
                                     f"test humain ({ni} personnes) · coût", {})]], size=15)
    lv_txt = {
        0: ("VAE conditionnel", "La référence", "Écrit à la main : perte du VAE"),
        1: ("GAN conditionnel", "Change la famille de modèle", "Écrit à la main : pertes du GAN"),
        2: ("DDPM + guidance", "Change la famille de modèle", "Écrit à la main : bruit, DDIM, CFG"),
        3: ("Diffusion latente", "Ne change que l'espace", "Dans le latent du VAE du N0"),
    }
    for lv in range(4):
        x = MX + lv * 3.1
        box(s, x, 4.0, 2.85, 2.65, name=f"Carte niveau {lv}")
        badge(s, x + 0.25, 4.18, lv)
        text(s, x + 0.9, 4.18, 1.85, 0.5, lv_txt[lv][0], size=16, color=WHITE, bold=True, anchor=MSO_ANCHOR.MIDDLE)
        pic(s, a[f"lvl{lv}"], x + 0.25, 4.85, w=2.35)
        text(s, x + 0.25, 5.72, 2.4, 0.45, lv_txt[lv][1], size=14, color=TEXT)
        text(s, x + 0.25, 6.2, 2.4, 0.4, lv_txt[lv][2], size=12, color=LEVEL[lv], bold=True)
        if lv < 3:
            arr = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x + 2.88), Inches(5.3), Inches(x + 3.07),
                                         Inches(5.3))
            arr.line.color.rgb = rgb(MUTED)
            arr.line.width = Pt(1.5)
            arr.line._get_or_add_ln().append(etree.fromstring(
                '<a:tailEnd xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" type="triangle"/>'))
    footer(s, len(slides), total, "protocol/seeds.json · src/levels/ · src/diffusion.py · src/metrics.py")

    # 3 ---------------------------------------------------------------- démo
    s = new("Démonstration · même exemple, mêmes graines à chaque niveau",
            "« Dessine 16 bottines » : seule la méthode change")
    rows = [("réel", "Vraies images", None)] + [(lv, LEVEL_NAME[lv], t_cpu[lv]) for lv in range(4)]
    for i, (lv, name, t) in enumerate(rows):
        y = 1.8 + i * 0.95
        badge(s, MX, y + 0.12, lv, d=0.45, size=12)
        text(s, MX + 0.6, y + 0.05, 1.75, 0.35, name, size=14, color=WHITE, bold=True)
        text(s, MX + 0.6, y + 0.4, 1.75, 0.35, "–" if t is None else f"{secs(t)} / 100 img", size=12,
             color=LEVEL[lv] if t is not None else MUTED)
        pic(s, a["demo_real" if lv == "réel" else f"demo{lv}"], 2.95, y, w=9.78)
    text(s, MX, 6.62, 12.1, 0.3, [[("En direct, sur le CPU d'un portable : ", {"color": MUTED}),
                                   ("python video/demo.py --classe Bottine", {"font": "Courier New", "color": CYAN})]],
         size=13)
    footer(s, len(slides), total, "Temps pour 100 images mesurés sur CPU (results.csv, gen_time_per_100_s_cpu)")

    # 4 ---------------------------------------------------------------- résultats
    s = new("Résultats · 1 000 images par niveau, mêmes graines", "La diffusion gagne en fidélité, le GAN en réalisme")
    hdr = ["Niveau", "Précision juge", "Couverture", "FID juge ↓", "Diversité", "Test humain*",
           "Entraînement", "100 images GPU / CPU"]
    data = [hdr, ["Vraies images (borne)", pct(real("judge_accuracy")), "10/10", fr(real("fid_judge")),
                  fr(real("diversity")), "–", "–", "–"]]
    for lv in range(4):
        data.append([f"N{lv} · {LEVEL_NAME[lv]}", f"{pct(acc[lv])} ± {fr(100 * get(lv, 'judge_accuracy_ci95'))}",
                     f"{round(cov[lv] * 10)}/10", fr(fid[lv]), fr(div[lv]), pct(det[lv], 0),
                     f"{t_train[lv]:,.0f} s".replace(",", " "), f"{secs(t_gpu[lv])} / {secs(t_cpu[lv])}"])
    best_acc = max(range(4), key=lambda lv: acc[lv]) + 2
    best_fid = min(range(4), key=lambda lv: fid[lv]) + 2
    best_hum = min(range(4), key=lambda lv: det[lv]) + 2
    colors = {(r, 0): LEVEL[r - 2] for r in range(2, 6)}
    colors.update({(best_acc, 1): GREEN, (best_fid, 3): GREEN, (best_hum, 5): GREEN})
    table(s, MX, 1.75, 12.13, data, [2.55, 1.6, 1.2, 1.2, 1.1, 1.25, 1.33, 1.9], row_h=0.45, size=14, colors=colors,
          bold_cells={(best_acc, 1), (best_fid, 3), (best_hum, 5)}, name="Tableau des résultats")
    i12, d12 = case(1, 2)
    speed_ddim = get(2, "gen_time_per_100_s", "ddpm1000") / get(2, "gen_time_per_100_s", "ddim10")
    insights = [
        (VIOLET, "FIDÉLITÉ, CAS PAR CAS", f"+{i12} / −{d12}",
         f"images corrigées / cassées de N1 à N2 : {pct(acc[1], 0)} → {pct(acc[2], 0)}, et pas qu'en moyenne"),
        (CYAN, "RÉALISME : LE PRIX DE LA GUIDANCE", f"FID {fid[2]:.0f} → {get(2, 'fid_judge', 'w0'):.0f}",
         "en coupant la guidance (w = 2 → 0) : elle échange réalisme contre fidélité à la classe"),
        (MAGENTA, "VITESSE", f"{t_cpu[2] / t_cpu[3]:.0f}× et {speed_ddim:.0f}×",
         "N3 plus rapide que N2 sur CPU · DDIM 10 pas contre DDPM 1 000 pas, même précision"),
    ]
    for i, (c, h, big, d) in enumerate(insights):
        x = MX + i * 4.1
        box(s, x, 4.75, 3.9, 1.95, name=f"Lecture {i + 1}")
        text(s, x + 0.25, 4.88, 3.5, 0.3, h, size=11, color=c, bold=True, font=HEAD)
        text(s, x + 0.25, 5.18, 3.5, 0.6, big, size=28, color=WHITE, bold=True, font=HEAD)
        text(s, x + 0.25, 5.82, 3.45, 0.85, d, size=13, color=TEXT)
    footer(s, len(slides), total, f"± : IC à 95 % · FID dans l'espace du juge · * détection humaine, {ni} participants, "
                                  "50 % = indiscernable du réel · report/results_table.md")

    # 5 ---------------------------------------------------------------- erreurs et bilan
    s = new("Analyse d'erreurs et bilan", "4 objectifs sur 6, et chaque échec s'explique")
    diag = {0: "Flou : manteau → pull", 1: "Net, mais classe ignorée", 2: "Cas limites, le juge hésite",
            3: "Les défauts du décodeur VAE"}
    for lv in range(4):
        x = MX + lv * 3.1
        box(s, x, 1.7, 2.85, 2.25, name=f"Erreurs niveau {lv}")
        badge(s, x + 0.22, 1.85, lv, d=0.42, size=11)
        text(s, x + 0.78, 1.82, 1.95, 0.48, [[(f"{n_err[lv]}", {"size": 20, "bold": True, "color": LEVEL[lv]}),
                                             (" erreurs / 1 000", {"color": MUTED})]], size=12,
             anchor=MSO_ANCHOR.MIDDLE)
        pic(s, a[f"err{lv}"], x + 0.22, 2.42, w=2.4)
        text(s, x + 0.22, 3.3, 2.45, 0.55, diag[lv], size=14, color=TEXT, bold=True)
    hum_best = min(det.values())
    crit = [
        ("N2 : précision du juge ≥ 85 %", pct(acc[2]), acc[2] >= 0.85),
        ("N2 : 10/10 classes couvertes", f"{round(cov[2] * 10)}/10", cov[2] >= 1),
        ("N2 : FID ≤ ½ FID du N0", f"× {fr(fid[2] / fid[0], 2)} (guidance)", fid[2] / fid[0] <= 0.5),
        ("N3 : ≥ 5× plus rapide que N2", f"{fr(t_gpu[2] / t_gpu[3])}× GPU", t_gpu[2] / t_gpu[3] >= 5),
        ("N3 : précision à ± 5 pts du N2", f"{fr(100 * (acc[3] - acc[2]))} pts".replace("-", "−"), abs(acc[3] - acc[2]) <= 0.05),
        ("Test humain : détection ≤ 65 %", pct(hum_best, 0), hum_best <= 0.65),
    ]
    assert sum(c[2] for c in crit) == 4, "le titre de la diapo 5 suppose 4 objectifs atteints"
    box(s, MX, 4.2, 6.95, 2.5, name="Objectifs de la fiche")
    text(s, MX + 0.25, 4.3, 6.5, 0.3, "OBJECTIFS CHIFFRÉS DE LA FICHE", size=11, color=CYAN, bold=True, font=HEAD)
    for i, (lab, val, ok) in enumerate(crit):
        y = 4.66 + i * 0.335
        mark = box(s, MX + 0.25, y + 0.03, 0.26, 0.26, fill=GREEN if ok else CORAL, line=None, shape=MSO_SHAPE.OVAL,
                   name="Atteint" if ok else "Manqué")
        tf = mark.text_frame
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = "✓" if ok else "✗"
        r.font.size, r.font.bold, r.font.color.rgb = Pt(10), True, rgb(BG)
        text(s, MX + 0.65, y, 4.0, 0.32, lab, size=14, color=TEXT, anchor=MSO_ANCHOR.MIDDLE)
        text(s, MX + 4.6, y, 2.2, 0.32, val, size=14, color=GREEN if ok else CORAL, bold=True,
             align=PP_ALIGN.RIGHT, anchor=MSO_ANCHOR.MIDDLE)
    gap = max(abs(acc[lv] - get(lv, "judge_accuracy", rows=CPU)) for lv in range(4))
    assert all(get(lv, "train_time_s", rows=CPU) <= 1.01 * 30 * 60 for lv in range(4)), "budget 30 min dépassé"
    box(s, 7.78, 4.2, 4.95, 2.5, fill=CARD2, line=None, name="Faisabilité et reproductibilité")
    text(s, 8.03, 4.3, 4.5, 0.3, "FAISABLE ET REPRODUCTIBLE", size=11, color=GREEN, bold=True, font=HEAD)
    text(s, 8.03, 4.68, 4.5, 2.0, [
        [("Sans GPU : ", {"bold": True, "color": WHITE}),
         (f"protocole relancé sur un portable, ≤ 30 min par niveau, même précision à {fr(100 * gap)} pt près", {})],
        [("python eval.py", {"font": "Courier New", "color": CYAN, "bold": True}),
         (" recalcule chaque chiffre ; results.csv : une ligne par essai", {})],
        [("Limite : ", {"bold": True, "color": WHITE}), ("le juge est à la fois critère et instrument", {})]],
         size=14, spacing=6)
    footer(s, len(slides), total, "report/errors.md (7 erreurs commentées par niveau) · report/criteria.md · Merci !")

    assert len(slides) == total
    out = HERE / "slides.pptx"
    prs.save(out)
    print(f"-> {out}")


if __name__ == "__main__":
    build(make_assets())
