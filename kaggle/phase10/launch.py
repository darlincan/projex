"""Remplit OVERRIDES de run.py avec les fichiers locaux différents de GitHub, puis pousse le kernel.
    python kaggle/phase10/launch.py <chemin/vers/kaggle>"""
import base64, subprocess, sys, pathlib, re, tempfile, shutil
ROOT = pathlib.Path(__file__).resolve().parents[2]; HERE = pathlib.Path(__file__).parent
git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
files = set(git("diff", "--name-only", "origin/main")) | set(git("ls-files", "--others", "--exclude-standard"))
files = sorted(f for f in files if re.match(r"(scripts|src)/.*\.py$|configs/.*\.yaml$|requirements.*\.txt$", f)
               and (ROOT / f).exists())
ov = {f: base64.b64encode((ROOT / f).read_bytes()).decode() for f in files}
print("overrides :", files)
tmp = pathlib.Path(tempfile.mkdtemp())
shutil.copy(HERE / "kernel-metadata.json", tmp)
(tmp / "run.py").write_text((HERE / "run.py").read_text().replace("OVERRIDES = {}", f"OVERRIDES = {ov!r}", 1))
subprocess.run([sys.argv[1], "kernels", "push", "-p", str(tmp)], check=True)
