# PHASE 7 : MVS dense de ZONE6 (644 images à < 6 m de la statue) avec les poses du SITE COMPLET
# (sous-cartes MUSt3R fusionnées + ajustement de faisceaux global, kernel projex-phase5-merge :
# 0,7 cm d'erreur médiane sur ZONE6, contre 79 cm quand MUSt3R traite les 644 images d'un bloc).
import subprocess, sys, time, os, shutil, base64, glob
W, P = "/kaggle/working", sys.executable
OVERRIDES = {}   # chemin -> base64, rempli par launch.py

def sh(cmd, check=True):
    print(f"\n$ {cmd}", flush=True); t = time.time()
    r = subprocess.run(cmd, shell=True)
    print(f"  -> code {r.returncode} en {time.time()-t:.0f} s", flush=True)
    if check and r.returncode: raise SystemExit(r.returncode)
    return r.returncode

os.chdir("/kaggle/temp" if os.path.isdir("/kaggle/temp") else "/tmp")
sh("nvidia-smi --query-gpu=name,memory.total --format=csv; free -g; df -h .")
sh("git clone --recursive https://github.com/darlincan/projex.git projex")
os.chdir("projex")
for path, b64 in OVERRIDES.items():
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    open(path, "wb").write(base64.b64decode(b64)); print("override", path)
sh(f"{P} -m pip install -q -r requirements-colab.txt")
sh(f"{P} -m pip install -q pycolmap-cuda12")
sh(f"{P} -c \"import pycolmap; print('pycolmap', pycolmap.__version__, 'CUDA', pycolmap.has_cuda)\"")
sh(f"{P} scripts/download_data.py")
sh(f"{P} scripts/prepare_benchmark.py --sequences FULL ZONE6 --variants undist undist_uwcc")

# run FULL/merged_ba de la phase 5 (sans views.npz : inutile pour le MVS)
src = sorted(glob.glob("/kaggle/input/**/must3r/FULL/merged_ba", recursive=True))
if not src: raise SystemExit("merged_ba introuvable dans /kaggle/input")
RUN = "outputs/must3r/FULL/merged_ba"
shutil.copytree(src[0], RUN, ignore=shutil.ignore_patterns("views.npz", "*.ply"), symlinks=True)
if os.path.islink(f"{RUN}/views.npz"): os.remove(f"{RUN}/views.npz")
print("run <-", src[0])

def save():
    shutil.copytree("outputs", os.path.join(W, "outputs"), dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("cache", "colmap", "mvs", "views.npz"))
sh(f"{P} scripts/evaluate.py {RUN}", check=False)
sh(f"{P} scripts/dense_mvs.py {RUN} --only-sequence ZONE6")
sh(f"{P} scripts/evaluate.py {RUN}_mvs", check=False)
save()
print("FIN", flush=True)
