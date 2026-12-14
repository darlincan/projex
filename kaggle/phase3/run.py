# PHASE 3 : cartes de points par vue (views.npz) pour ZONE et pour les 7 sous-cartes du site (SUB1..SUB7),
# avec MUSt3R (undist, --refinements 1). Ensuite, en local :
#   scripts/refine_poses.py (ajustement de faisceaux), scripts/merge_submaps.py, scripts/fuse_views.py
import subprocess, sys, time, os, shutil
W, P = "/kaggle/working", sys.executable
OVERRIDES = {}  # rempli par le lanceur local si le dépôt GitHub n'est pas à jour (chemin -> base64)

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
import base64
for path, b64 in OVERRIDES.items():
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "wb").write(base64.b64decode(b64)); print("override", path)
SEQS = ["ZONE"] + [f"SUB{k}" for k in range(1, 8)]
sh(f"{P} -m pip install -q -r requirements-colab.txt")
sh(f"{P} scripts/download_data.py")
sh(f"{P} scripts/prepare_benchmark.py --sequences {' '.join(SEQS)} --variants undist")
sh(f"{P} scripts/download_checkpoints.py --method must3r")

os.makedirs("outputs", exist_ok=True)
for seq in SEQS:
    name = "twin_views" if seq == "ZONE" else "sub_undist_ref1"
    log = f"must3r_{seq}_{name}.log"
    code = sh(f"{P} scripts/run_must3r.py --sequence {seq} --variant undist --name {name} "
              f"--refinements 1 --save-views > {log} 2>&1", check=False)
    if code == 0:
        sh(f"{P} scripts/evaluate.py outputs/must3r/{seq}/{name}", check=False)
    else:
        sh(f"tail -n 25 {log}", check=False)
    shutil.copy(log, W)
    shutil.copytree("outputs", os.path.join(W, "outputs"), ignore=shutil.ignore_patterns("cache"), dirs_exist_ok=True)
print("FIN", flush=True)
