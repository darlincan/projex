# PHASE 10 (piste C) : VGGT et pi^3 à la place de MUSt3R. Même protocole que les phases 1 à 5 :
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
sh(f"{P} -m pip install -q git+https://github.com/facebookresearch/vggt", check=False)
sh("git clone --depth 1 https://github.com/yyfz/Pi3 third_party/pi3", check=False)
sh(f"{P} -m pip install -q plyfile safetensors huggingface_hub einops", check=False)
# vérifie que les deux réseaux se chargent et tournent sur 4 images avant tout le reste
sh(f"""{P} -c "
import sys, torch, numpy as np; sys.path.insert(0,'src'); sys.path.insert(0,'scripts'); sys.path.insert(0,'third_party/pi3')
x=torch.rand(4,3,378,504)
try:
    import run_vggt as v; from vggt.models.vggt import VGGT
    m=VGGT.from_pretrained('facebook/VGGT-1B').cuda().eval(); c,X,C,F=v.make_infer(m,'cuda')(x); print('vggt OK',X.shape,F); del m
except Exception as e: print('vggt ECHEC',repr(e))
torch.cuda.empty_cache()
try:
    import run_pi3 as p; from pi3.models.pi3 import Pi3
    m=Pi3.from_pretrained('yyfz233/Pi3').cuda().eval(); c,X,C,F=p.make_infer(m,'cuda')(x); print('pi3 OK',X.shape,F); del m
except Exception as e: print('pi3 ECHEC',repr(e))
" """, check=False)
sh(f"{P} scripts/download_data.py")
SUBS = [f"SUB{k}" for k in range(1, 8)]
sh(f"{P} scripts/prepare_benchmark.py --sequences SIRENE M50 ZONE ZONE6 FULL {' '.join(SUBS)} --variants undist undist_uwcc")

def save():
    shutil.copytree("outputs", os.path.join(W, "outputs"), dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("cache", "views.npz", "database.db", "mvs", "*.bin"))

METHODS = ["vggt", "pi3"]
for m in METHODS:
    for seq in ["SIRENE", "M50", "ZONE", "ZONE6"] + SUBS:
        sv = "--save-views" if seq.startswith("SUB") else ""
        code = sh(f"{P} scripts/run_{m}.py --sequence {seq} --variant undist --name c_undist {sv}", check=False)
        if code == 0:
            sh(f"{P} scripts/evaluate.py outputs/{m}/{seq}/c_undist", check=False)
    runs = " ".join(f"outputs/{m}/{s}/c_undist" for s in SUBS if os.path.isdir(f"outputs/{m}/{s}/c_undist"))
    if runs and sh(f"{P} scripts/merge_submaps.py --runs {runs} --name merged", check=False) == 0:
        sh(f"{P} scripts/evaluate.py outputs/{m}/FULL/merged", check=False)
    save()

# ajustement de faisceaux (COLMAP) à partir des poses de chaque modèle
for seq in ["ZONE", "ZONE6"]:
    for m in METHODS:
        run = f"outputs/{m}/{seq}/c_undist"
        if os.path.isdir(run) and sh(f"{P} scripts/refine_poses.py {run} --device auto", check=False) == 0:
            sh(f"{P} scripts/evaluate.py {run}_ba", check=False)
        save()
sh(f"{P} scripts/compare.py", check=False)
save()
print("FIN", flush=True)
