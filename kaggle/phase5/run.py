# PHASE 5 : recalage + fusion des 7 sous-cartes MUSt3R (SUB1..SUB7) en un run sur le site complet (FULL),
# puis ajustement de faisceaux global (COLMAP) et refusion des cartes de points avec les poses affinées.
# Entrée : la sortie du kernel projex-phase3-views (kernel_sources), montée dans /kaggle/input.
import subprocess, sys, time, os, shutil, base64, glob
W, P = "/kaggle/working", sys.executable
OVERRIDES = {}   # chemin -> base64 (fichiers du dépôt local plus récents que GitHub), rempli par launch.py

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
SEQS = ["FULL"] + [f"SUB{k}" for k in range(1, 8)]
sh(f"{P} scripts/prepare_benchmark.py --sequences {' '.join(SEQS)} --variants undist undist_uwcc")

# sous-cartes de phase 3 : petits fichiers copiés, views.npz lié (lecture seule dans /kaggle/input)
runs = []
for k in range(1, 8):
    src = sorted(glob.glob(f"/kaggle/input/**/must3r/SUB{k}/sub_undist_ref1", recursive=True))
    if not src: raise SystemExit(f"SUB{k} introuvable dans /kaggle/input")
    dst = f"outputs/must3r/SUB{k}/sub_undist_ref1"; os.makedirs(dst, exist_ok=True)
    for f in ("meta.json", "poses_c2w.npy", "intrinsics.npy", "metrics.json"):
        if os.path.exists(f"{src[0]}/{f}"): shutil.copy(f"{src[0]}/{f}", dst)
    os.symlink(f"{src[0]}/views.npz", f"{dst}/views.npz"); runs.append(dst)
    print(f"SUB{k} <- {src[0]}")

def save():
    shutil.copytree("outputs", os.path.join(W, "outputs"), dirs_exist_ok=True, symlinks=False,
                    ignore=shutil.ignore_patterns("cache", "SUB*", "database.db", "mvs"))

FULL = "outputs/must3r/FULL/merged"
sh(f"{P} scripts/merge_submaps.py --runs {' '.join(runs)} --name merged")
sh(f"{P} scripts/evaluate.py {FULL}", check=False)
save()
sh(f"{P} scripts/refine_poses.py {FULL} --device auto")
sh(f"{P} scripts/evaluate.py {FULL}_ba", check=False)
save()
sh(f"{P} scripts/fuse_views.py {FULL} --poses {FULL}_ba/poses_c2w.npy --name merged_ba_fused")
sh(f"{P} scripts/evaluate.py outputs/must3r/FULL/merged_ba_fused", check=False)
save()
print("FIN", flush=True)
