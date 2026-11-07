# Benchmark mast3r sur GPU Kaggle (protocole commun du projet), lancé à distance
METHOD = None  # deux méthodes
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
sh(f"{P} scripts/prepare_benchmark.py --sequences T5")
sh(f"{P} scripts/prepare_benchmark.py --sequences M50 --variants raw undist undist_uwcc")
sh(f"{P} scripts/prepare_benchmark.py --sequences SIRENE L200 --variants raw")
for m in ("mast3r", "must3r"): sh(f"{P} scripts/download_checkpoints.py --method {m}")

RUNS = [  # (méthode, séquence, variante, nom, options) : vérifications avant la décision
    ("must3r", "L200", "raw", "tuned_raw", "--refinements 1"),
    ("must3r", "SIRENE", "raw", "tuned_raw", "--refinements 1"),
    ("mast3r", "M50", "undist", "tuned_undist", "--shared-intrinsics"),
    ("mast3r", "M50", "undist_uwcc", "tuned_undist_uwcc", "--shared-intrinsics"),
    ("must3r", "M50", "undist", "tuned_undist", "--refinements 1"),
    ("mast3r", "SIRENE", "raw", "tuned_raw", "--shared-intrinsics"),
    ("mast3r", "L200", "raw", "tuned_raw", "--shared-intrinsics"),
]
os.makedirs("outputs", exist_ok=True)
for meth, seq, var, name, opt in RUNS:
    log = f"{meth}_{seq}_{name}.log"
    code = sh(f"{P} scripts/run_{meth}.py --sequence {seq} --variant {var} --name {name} {opt} > {log} 2>&1", check=False)
    if code == 0:
        sh(f"{P} scripts/evaluate.py outputs/{meth}/{seq}/{name}", check=False)
    else:
        sh(f"tail -n 25 {log}", check=False)
    shutil.copy(log, W)
    shutil.copytree("outputs", os.path.join(W, "outputs"), ignore=shutil.ignore_patterns("cache"), dirs_exist_ok=True)
print("FIN", flush=True)
