"""Lance tout le pipeline, étape par étape, avec une estimation du temps et l'heure de fin prévue.

    python run_all.py                  # tout (~2 h sur un portable, CPU)
    python run_all.py --from 7         # reprendre à l'étape 7
    python run_all.py --skip-ddpm1000  # sans la variante DDPM 1 000 pas (la plus lente, ~18 min)
    python run_all.py --list           # afficher les étapes et les estimations
    python run_all.py --resume         # sauter les étapes dont la sortie existe déjà (reprise sur Colab)

Journal : logs/run_all.log (avancement), logs/NN_<étape>.log (sortie de chaque étape), logs/timings.csv.
Les estimations viennent d'essais sur CPU (4 threads) ; les entraînements des niveaux 1 et 2 sont plafonnés à 30 min.
"""
import argparse
import csv
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta

from config import CKPT_DIR, OUT_DIR, ROOT, SEEDS_FILE
from src.judge import JUDGE_PATH

PY = sys.executable
G2 = ["generate.py", "--level", "2", "--ckpt", "base"]
G3 = ["generate.py", "--level", "3", "--ckpt", "base"]

# (nom, commande, estimation en minutes, condition pour sauter l'étape)
STEPS = [
    ("protocole",          ["make_protocol.py"],                                   0.1, lambda: SEEDS_FILE.exists()),
    ("juge",               ["train_judge.py"],                                     5,   lambda: JUDGE_PATH.exists()),
    ("train_L0_vae",       ["train.py", "--level", "0"],                           13,  None),
    ("gen_L0",             ["generate.py", "--level", "0"],                        0.2, None),
    ("train_L1_gan",       ["train.py", "--level", "1"],                           31,  None),
    ("gen_L1",             ["generate.py", "--level", "1"],                        0.2, None),
    ("train_L2_ddpm",      ["train.py", "--level", "2"],                           31,  None),
    ("gen_L2_base_ddim50", G2,                                                     1.5, None),
    ("gen_L2_ddim10",      G2 + ["--variant", "ddim10", "--opt", "steps=10"],      0.4, None),
    ("gen_L2_ddim100",     G2 + ["--variant", "ddim100", "--opt", "steps=100"],    2.5, None),
    ("gen_L2_ddpm50",      G2 + ["--variant", "ddpm50", "--opt", "sampler=ddpm", "--opt", "steps=50"], 1.5, None),
    ("gen_L2_w0",          G2 + ["--variant", "w0", "--opt", "w=0"],               0.8, None),
    ("gen_L2_w4",          G2 + ["--variant", "w4", "--opt", "w=4"],               1.5, None),
    ("train_L3_latent",    ["train.py", "--level", "3"],                           13,  None),
    ("gen_L3",             ["generate.py", "--level", "3"],                        0.2, None),
    # Niveau 3 : même grille d'échantillonneurs que le niveau 2 (rapide dans l'espace latent)
    ("gen_L3_ddim10",      G3 + ["--variant", "ddim10", "--opt", "steps=10"],      0.1, None),
    ("gen_L3_ddim100",     G3 + ["--variant", "ddim100", "--opt", "steps=100"],    0.3, None),
    ("gen_L3_ddpm50",      G3 + ["--variant", "ddpm50", "--opt", "sampler=ddpm", "--opt", "steps=50"], 0.2, None),
    ("gen_L3_ddpm1000",    G3 + ["--variant", "ddpm1000", "--opt", "sampler=ddpm", "--opt", "steps=1000"], 1, None),
    ("gen_L3_w0",          G3 + ["--variant", "w0", "--opt", "w=0"],               0.1, None),
    ("gen_L3_w4",          G3 + ["--variant", "w4", "--opt", "w=4"],               0.2, None),
    ("gen_L2_ddpm1000",    G2 + ["--variant", "ddpm1000", "--opt", "sampler=ddpm", "--opt", "steps=1000"], 18, None),
    ("eval",               ["eval.py"],                                            3,   None),
]

LOG_DIR = ROOT / "logs"


def already_done(cmd) -> bool:
    """--resume : un entraînement est fait si son checkpoint existe, une génération si son samples.pt existe."""
    opt = lambda k, d: cmd[cmd.index(k) + 1] if k in cmd else d
    if cmd[0] == "train.py":
        return (CKPT_DIR / f"level{opt('--level', '')}_{opt('--variant', 'base')}.pt").exists()
    if cmd[0] == "generate.py":
        variant = opt("--variant", opt("--ckpt", "base"))
        return (OUT_DIR / f"level{opt('--level', '')}_{variant}" / "samples.pt").exists()
    return False


def fmt_min(m: float) -> str:
    return f"{int(m // 60)} h {int(m % 60):02d}" if m >= 60 else f"{m:.0f} min" if m >= 1 else "< 1 min"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", type=int, default=1)
    ap.add_argument("--skip-ddpm1000", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--resume", action="store_true", help="sauter les étapes dont la sortie existe déjà")
    args = ap.parse_args()

    steps = [(i, *s) for i, s in enumerate(STEPS, 1)
             if i >= args.start and not (args.skip_ddpm1000 and s[0] == "gen_L2_ddpm1000")]
    total = sum(s[3] for s in steps)
    if args.list:
        for i, name, cmd, est, _ in steps:
            print(f"{i:2d}. {name:20s} ~{fmt_min(est):>8s}   python {' '.join(cmd)}")
        print(f"Total estimé : {fmt_min(total)}")
        return

    LOG_DIR.mkdir(exist_ok=True)
    run_log = open(LOG_DIR / "run_all.log", "a", encoding="utf-8")

    def say(msg):
        line = f"[{datetime.now():%H:%M:%S}] {msg}"
        print(line, flush=True)
        run_log.write(line + "\n")
        run_log.flush()

    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
    t_start = time.time()
    remaining = total
    say(f"Début : {len(steps)} étapes, durée estimée {fmt_min(total)}, "
        f"fin prévue vers {datetime.now() + timedelta(minutes=total):%H:%M}")
    timings = open(LOG_DIR / "timings.csv", "a", newline="", encoding="utf-8")
    tw = csv.writer(timings)

    for i, name, cmd, est, skip_if in steps:
        if (skip_if is not None and skip_if()) or (args.resume and already_done(cmd)):
            say(f"[{i}/{len(STEPS)}] {name} : déjà fait, étape sautée")
            remaining -= est
            continue
        say(f"[{i}/{len(STEPS)}] {name} : estimation {fmt_min(est)}, "
            f"fin prévue de l'étape {datetime.now() + timedelta(minutes=est):%H:%M}, "
            f"fin globale vers {datetime.now() + timedelta(minutes=remaining):%H:%M}")
        t0 = time.time()
        with open(LOG_DIR / f"{i:02d}_{name}.log", "w", encoding="utf-8") as f:
            code = subprocess.run([PY, *cmd], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, env=env).returncode
        dt = (time.time() - t0) / 60
        remaining -= est
        tw.writerow([datetime.now().isoformat(timespec="seconds"), i, name, est, f"{dt:.2f}", code])
        timings.flush()
        if code != 0:
            say(f"[{i}/{len(STEPS)}] {name} : ÉCHEC (code {code}) après {fmt_min(dt)}, voir logs/{i:02d}_{name}.log")
            say(f"Reprendre avec : python run_all.py --from {i}")
            sys.exit(code)
        say(f"[{i}/{len(STEPS)}] {name} : OK en {fmt_min(dt)} (estimé {fmt_min(est)})")

    say(f"Terminé en {fmt_min((time.time() - t_start) / 60)}. Résultats : report/results_table.md, "
        f"report/case_by_case.md, results.csv")


if __name__ == "__main__":
    main()
