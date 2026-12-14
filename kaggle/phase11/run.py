# PHASE 11 (piste C, suite) : pi^3 seul avec des blocs plus longs (96 images, recouvrement 48).
# PHASE 10 était : VGGT et pi^3 à la place de MUSt3R. Même protocole que les phases 1 à 5 :
# SIRENE, M50, ZONE, ZONE6 (évaluation ATE), sous-cartes SUB1..7 -> fusion FULL, puis ajustement de
# faisceaux sur ZONE et ZONE6. Voir scripts/run_vggt.py, scripts/run_pi3.py, src/uw_recon/chunked.py.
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
sh(f"{P} -m pip install -q -r requirements-colab.txt pycolmap-cuda12")
sh("git clone --depth 1 https://github.com/yyfz/Pi3 third_party/pi3", check=False)
sh(f"{P} -m pip install -q plyfile safetensors huggingface_hub einops", check=False)
sh(f"{P} scripts/download_data.py")
SUBS = [f"SUB{k}" for k in range(1, 8)]
sh(f"{P} scripts/prepare_benchmark.py --sequences SIRENE M50 ZONE ZONE6 FULL {' '.join(SUBS)} --variants undist undist_uwcc")

def save():
    shutil.copytree("outputs", os.path.join(W, "outputs"), dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("cache", "views.npz", "database.db", "mvs", "*.bin"))

EX = "--chunk 96 --overlap 48 --name c96"
m = "pi3"
for seq in ["ZONE6"] + SUBS:
    sv = "--save-views" if seq.startswith("SUB") else ""
    if sh(f"{P} scripts/run_pi3.py --sequence {seq} --variant undist {EX} {sv}", check=False) == 0:
        sh(f"{P} scripts/evaluate.py outputs/pi3/{seq}/c96", check=False)
save()
runs = " ".join(f"outputs/pi3/{s}/c96" for s in SUBS if os.path.isdir(f"outputs/pi3/{s}/c96"))
if sh(f"{P} scripts/merge_submaps.py --runs {runs} --name merged96", check=False) == 0:
    sh(f"{P} scripts/evaluate.py outputs/pi3/FULL/merged96", check=False)
save()
for run in ["outputs/pi3/ZONE6/c96", "outputs/pi3/FULL/merged96"]:
    if os.path.isdir(run) and sh(f"{P} scripts/refine_poses.py {run} --device auto", check=False) == 0:
        sh(f"{P} scripts/evaluate.py {run}_ba", check=False)
    save()
print("FIN", flush=True)
