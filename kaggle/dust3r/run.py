# Benchmark DUSt3R sur GPU Kaggle (lancé à distance par kaggle kernels push)
import subprocess, sys, time, os, shutil
W = "/kaggle/working"
def sh(cmd, check=True):
    print(f"\n$ {cmd}", flush=True); t = time.time()
    r = subprocess.run(cmd, shell=True)
    print(f"  -> code {r.returncode} en {time.time()-t:.0f} s", flush=True)
    if check and r.returncode: raise SystemExit(r.returncode)
    return r.returncode

os.chdir("/kaggle/temp" if os.path.isdir("/kaggle/temp") else "/tmp")
sh("nvidia-smi --query-gpu=name,memory.total --format=csv")
sh("git clone --recursive --depth 1 --shallow-submodules https://github.com/darlincan/projex.git projex || git clone --recursive https://github.com/darlincan/projex.git projex")
os.chdir("projex")
sh(f"{sys.executable} -m pip install -q -r requirements-colab.txt")
sh(f"{sys.executable} scripts/download_data.py")
sh(f"{sys.executable} scripts/prepare_benchmark.py --sequences T5 SIRENE L200 --variants raw")
sh(f"{sys.executable} scripts/download_checkpoints.py --method dust3r")

P = sys.executable
RUNS = [  # (séquence, variante, nom, options)
    ("T5", "raw", "smoke_gpu", ""),
    ("SIRENE", "raw", "retr_focalcons", "--retrieval-k 3 --focal consensus"),
    ("L200", "raw", "base_raw", ""),
    ("L200", "raw", "raw_focalcons", "--focal consensus"),
]
def save():
    out = os.path.join(W, "outputs")
    shutil.rmtree(out, ignore_errors=True)
    shutil.copytree("outputs", out, ignore=shutil.ignore_patterns("cache"), dirs_exist_ok=True)
os.makedirs("outputs", exist_ok=True)
for seq, var, name, opt in RUNS:
    code = sh(f"{P} scripts/run_dust3r.py --sequence {seq} --variant {var} --name {name} {opt} "
              f"> outputs_{seq}_{name}.log 2>&1", check=False)
    shutil.copy(f"outputs_{seq}_{name}.log", W)
    if code == 0:
        sh(f"{P} scripts/evaluate.py outputs/dust3r/{seq}/{name}", check=False)
    else:
        sh(f"tail -n 30 outputs_{seq}_{name}.log", check=False)
    save()  # sauvegarde après chaque run
print("FIN", flush=True)
