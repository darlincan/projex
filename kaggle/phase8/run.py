# PHASE 8 (piste A) : 3D Gaussian Splatting avec modèle de l'eau sur ZONE6 (644 images), initialisé par
# les poses du site complet (phase 5) et le nuage MVS (phase 7). Voir scripts/train_splat.py.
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
sh("nvidia-smi --query-gpu=name,memory.total --format=csv; free -g; df -h .; nvcc --version | tail -1")
sh("git clone --recursive https://github.com/darlincan/projex.git projex")
os.chdir("projex")
for path, b64 in OVERRIDES.items():
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    open(path, "wb").write(base64.b64decode(b64)); print("override", path)
sh(f"{P} -m pip install -q -r requirements-colab.txt pycolmap pytorch-msssim lpips")
os.environ["TORCH_CUDA_ARCH_LIST"] = "7.5"
sh(f"{P} -m pip install -q ninja gsplat")
# compile les noyaux CUDA de gsplat une fois (JIT) et vérifie qu'un rendu passe
sh(f"""{P} -c "import torch,gsplat; from gsplat import rasterization; print('gsplat', gsplat.__version__, 'torch', torch.__version__)
m=torch.randn(100,3,device='cuda'); q=torch.nn.functional.normalize(torch.randn(100,4,device='cuda'),dim=-1)
vm=torch.eye(4,device='cuda'); vm[2,3]=5; K=torch.tensor([[100.,0,32],[0,100.,32],[0,0,1]],device='cuda')
o,a,_=rasterization(m,q,torch.full((100,3),0.1,device='cuda'),torch.full((100,),0.5,device='cuda'),torch.rand(100,3,device='cuda'),vm[None],K[None],64,64,render_mode='RGB+ED'); print('rendu OK', o.shape)" """)
sh(f"{P} scripts/download_data.py")
sh(f"{P} scripts/prepare_benchmark.py --sequences ZONE6 --variants undist")

def find(pattern):
    r = sorted(glob.glob(pattern, recursive=True))
    if not r: raise SystemExit(f"introuvable : {pattern}")
    return r[0]
colmap = find("/kaggle/input/**/projex-phase5-merge/**/FULL/merged_ba/colmap")
mvs = find("/kaggle/input/**/projex-phase7-mvs-full/**/FULL/merged_ba_mvs")
print("colmap <-", colmap, "\nmvs <-", mvs)

OUT = "outputs/splat/ZONE6_water"
code = sh(f"{P} scripts/train_splat.py --colmap {colmap} --init-run {mvs} --sequence ZONE6 --out {OUT}", check=False)
os.makedirs(f"{W}/outputs", exist_ok=True)
shutil.copytree("outputs/splat", f"{W}/outputs/splat", dirs_exist_ok=True)
print("FIN", code, flush=True)
