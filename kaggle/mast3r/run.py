# Benchmark mast3r sur GPU Kaggle (protocole commun du projet), lancé à distance
METHOD = "mast3r"
import subprocess, sys, time, os, shutil
W, P = "/kaggle/working", sys.executable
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
sh(f"{P} -m pip install -q -r requirements-colab.txt")
sh(f"{P} scripts/download_data.py")
sh(f"{P} scripts/prepare_benchmark.py --sequences T5 S20")
sh(f"{P} scripts/prepare_benchmark.py --sequences M50 --variants raw clahe")
sh(f"{P} scripts/prepare_benchmark.py --sequences SIRENE L200 --variants raw")
sh(f"{P} scripts/download_checkpoints.py --method {METHOD}")
sh(f"{P} scripts/check_setup.py --method {METHOD}", check=False)

EXTRA = {"mast3r": "--shared-intrinsics", "must3r": "--refinements 1"}[METHOD]
RUNS = [  # (séquence, variante, nom, options) : du plus informatif au moins prioritaire
    ("T5", "raw", "smoke_gpu", ""),
    ("S20", "raw", "base_raw", ""),
    ("M50", "raw", "base_raw", ""),
    ("SIRENE", "raw", "base_raw", ""),
    ("L200", "raw", "base_raw", ""),
    ("S20", "clahe", "base_clahe", ""),
    ("S20", "wb", "base_wb", ""),
    ("S20", "uwcc", "base_uwcc", ""),
    ("S20", "undist", "base_undist", ""),
    ("S20", "undist_uwcc", "base_undist_uwcc", ""),
    ("M50", "clahe", "base_clahe", ""),
    ("S20", "raw", "tuned_raw", EXTRA),
    ("M50", "raw", "tuned_raw", EXTRA),
]
os.makedirs("outputs", exist_ok=True)
for seq, var, name, opt in RUNS:
    log = f"{METHOD}_{seq}_{name}.log"
    code = sh(f"{P} scripts/run_{METHOD}.py --sequence {seq} --variant {var} --name {name} {opt} > {log} 2>&1", check=False)
    if code == 0:
        sh(f"{P} scripts/evaluate.py outputs/{METHOD}/{seq}/{name}", check=False)
    else:
        sh(f"tail -n 25 {log}", check=False)
    shutil.copy(log, W)
    shutil.copytree("outputs", os.path.join(W, "outputs"), ignore=shutil.ignore_patterns("cache"), dirs_exist_ok=True)
print("FIN", flush=True)
