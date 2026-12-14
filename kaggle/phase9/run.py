# PHASE 9 (piste B) : profondeur apprise haute résolution (MoGe-2, Depth Anything V2) recalée sur le MVS
# de la phase 7, puis fusion TSDF avec les couleurs naturelles. Voir scripts/depth_fusion.py.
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
sh(f"{P} -m pip install -q git+https://github.com/microsoft/MoGe.git", check=False)
# vérifie que les deux réseaux se chargent et tournent avant de télécharger les données
sh(f"""{P} -c "import sys; sys.path.insert(0,'scripts'); import numpy as np, depth_fusion as d
K=np.array([[561.,0,512],[0,561,384],[0,0,1]]); x=np.random.randint(0,255,(768,1024,3),np.uint8)
for n in ['moge','dav2']:
    try: m=d.MODELS[n]('cuda'); p=m(x,K); print(n,'OK',p.shape,float(np.median(p)))
    except Exception as e: print(n,'ECHEC',repr(e))" """, check=False)
sh(f"{P} scripts/download_data.py")
sh(f"{P} scripts/prepare_benchmark.py --sequences ZONE6 --variants undist")

def find(pattern):
    r = sorted(glob.glob(pattern, recursive=True))
    if not r: raise SystemExit(f"introuvable : {pattern}")
    return r[0]
mvs = find("/kaggle/input/**/projex-phase7-mvs-full/**/FULL/merged_ba_mvs")
print("mvs <-", mvs)

OUT = "outputs/depthfusion/ZONE6"
code = sh(f"{P} scripts/depth_fusion.py {mvs} --sequence ZONE6 --models moge dav2 --out {OUT}", check=False)
os.makedirs(f"{W}/outputs", exist_ok=True)
shutil.copytree("outputs/depthfusion", f"{W}/outputs/depthfusion", dirs_exist_ok=True)
print("FIN", code, flush=True)
