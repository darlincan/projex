# PHASE 6 : jumeau DENSE de ZONE6 (statue + habitat élargi, rayon 6 m, 644 images) : poses MUSt3R -> ajustement de faisceaux (COLMAP)
# -> PatchMatch stéréo + fusion (COLMAP, GPU) sur les images 1024 px.
# Entrée : le run MUSt3R outputs/must3r/ZONE6/twin_views (poses, intrinsèques, meta) : fourni par
# INPUT_RUN si le kernel est lancé sans ce run (base64), sinon recalculé avec run_must3r.py.
import subprocess, sys, time, os, shutil, base64
W, P = "/kaggle/working", sys.executable
OVERRIDES = {}   # chemin -> base64, rempli par launch.py
INPUT_RUN = {}   # fichier -> base64 (outputs/must3r/ZONE6/twin_views/...)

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
for path, b64 in OVERRIDES.items():
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "wb").write(base64.b64decode(b64)); print("override", path)
sh(f"{P} -m pip install -q -r requirements-colab.txt")
sh(f"{P} -m pip install -q pycolmap-cuda12")
sh(f"{P} -c \"import pycolmap; print('pycolmap', pycolmap.__version__, 'CUDA', pycolmap.has_cuda)\"")
sh(f"{P} scripts/download_data.py")
sh(f"{P} scripts/prepare_benchmark.py --sequences ZONE6 STATUE --variants undist undist_uwcc")

RUN = "outputs/must3r/ZONE6/twin_views"
os.makedirs(RUN, exist_ok=True)
if INPUT_RUN:
    for f, b64 in INPUT_RUN.items():
        open(os.path.join(RUN, f), "wb").write(base64.b64decode(b64))
else:
    sh(f"{P} scripts/download_checkpoints.py --method must3r")
    sh(f"{P} scripts/run_must3r.py --sequence ZONE6 --variant undist --name twin_views --refinements 1")

def save():
    shutil.copytree("outputs", os.path.join(W, "outputs"), dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("cache", "views.npz", "database.db", "mvs"))
sh(f"{P} scripts/refine_poses.py {RUN} --name twin_views_ba")
sh(f"{P} scripts/evaluate.py {RUN}_ba", check=False)
save()
sh(f"{P} scripts/dense_mvs.py {RUN}_ba")
sh(f"{P} scripts/evaluate.py {RUN}_ba_mvs", check=False)
save()
print("FIN", flush=True)
