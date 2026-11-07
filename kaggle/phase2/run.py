# PHASE 2 : jumeau numérique de la statue + habitat (zone ZONE, 247 images) sur GPU Kaggle.
# MUSt3R (méthode retenue en phase 1) dans 3 configurations + MASt3R en contrôle, mêmes images.
import subprocess, sys, time, os, shutil
W, P = "/kaggle/working", sys.executable
ZONE_YAML = """  # PHASE 2 (jumeau numérique) : la statue ET son habitat proche = toutes les images prises à
  # moins de 4 m de la statue (247 images, 14 passages). Les poses GT servent UNIQUEMENT à
  # délimiter la zone (comme un plan de plongée) ; elles ne sont jamais données au modèle.
  ZONE:
    description: "Phase 2 : statue + habitat (rayon 4 m, 247 images, 14 passages)"
    indices: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23,
              24, 25, 26, 27, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68,
              69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89,
              90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 145,
              146, 147, 148, 149, 150, 151, 311, 312, 313, 314, 315, 316, 317, 318, 319, 320, 321,
              322, 323, 324, 325, 356, 357, 358, 359, 360, 361, 362, 363, 364, 365, 366, 367, 368,
              369, 370, 371, 372, 373, 374, 375, 376, 377, 378, 379, 380, 381, 382, 383, 384, 385,
              404, 405, 406, 407, 408, 409, 410, 411, 412, 413, 414, 415, 416, 417, 418, 419, 420,
              421, 422, 423, 424, 425, 426, 427, 428, 429, 430, 431, 432, 433, 434, 435, 436, 437,
              438, 498, 499, 500, 501, 502, 503, 504, 505, 506, 507, 508, 509, 510, 606, 667, 668,
              669, 670, 671, 672, 673, 674, 675, 676, 677, 678, 679, 680, 681, 682, 768, 769, 770,
              771, 772, 773, 774, 775, 776, 777, 778, 1016, 1017, 1018, 1019, 1020, 1021, 1022,
              1023, 1024, 1025, 1026, 1027, 1028, 1029, 1106, 1107, 1195, 1196, 1197, 1198, 1199,
              1200, 1201, 1202, 1203, 1204, 1205, 1206, 1207, 1208, 1209, 1210, 1211, 1212, 1213]
"""
def sh(cmd, check=True):
    print(f"\n$ {cmd}", flush=True); t = time.time()
    r = subprocess.run(cmd, shell=True)
    print(f"  -> code {r.returncode} en {time.time()-t:.0f} s", flush=True)
    if check and r.returncode: raise SystemExit(r.returncode)
    return r.returncode

os.chdir("/kaggle/temp" if os.path.isdir("/kaggle/temp") else "/tmp")
sh("nvidia-smi --query-gpu=name,memory.total --format=csv")
sh("git clone --recursive https://github.com/darlincan/projex.git projex")
os.chdir("projex")
cfg = open("configs/benchmark.yaml").read()
if "\n  ZONE:" not in cfg:  # définition de la zone (si elle n'est pas encore dans le dépôt)
    cfg = cfg.replace("\n# Variantes de prétraitement", "\n" + ZONE_YAML + "\n# Variantes de prétraitement", 1)
    open("configs/benchmark.yaml", "w").write(cfg)
sh(f"{P} -m pip install -q -r requirements-colab.txt")
sh(f"{P} scripts/download_data.py")
sh(f"{P} scripts/prepare_benchmark.py --sequences ZONE --variants raw undist")
for m in ("must3r", "mast3r"):
    sh(f"{P} scripts/download_checkpoints.py --method {m}")

RUNS = [  # (méthode, variante, nom, options)
    ("must3r", "undist", "twin_undist_ref1", "--refinements 1"),   # config retenue (meilleure sur M50)
    ("must3r", "raw", "twin_raw_ref1", "--refinements 1"),         # meilleure sur SIRENE
    ("must3r", "undist", "twin_undist_ref0", ""),                  # le raffinement dégradait L200
    ("mast3r", "raw", "control_raw_shared", "--shared-intrinsics"),  # contrôle : meilleur MASt3R sur SIRENE
]
os.makedirs("outputs", exist_ok=True)
for meth, var, name, opt in RUNS:
    log = f"{meth}_ZONE_{name}.log"
    code = sh(f"{P} scripts/run_{meth}.py --sequence ZONE --variant {var} --name {name} {opt} > {log} 2>&1", check=False)
    if code == 0:
        sh(f"{P} scripts/evaluate.py outputs/{meth}/ZONE/{name}", check=False)
    else:
        sh(f"tail -n 25 {log}", check=False)
    shutil.copy(log, W)
    shutil.copytree("outputs", os.path.join(W, "outputs"), ignore=shutil.ignore_patterns("cache"), dirs_exist_ok=True)
print("FIN", flush=True)
