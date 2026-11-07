# Kernels Kaggle (lancement à distance, sans navigateur)

Chaque dossier est un kernel Kaggle : `run.py` (clone le dépôt, installe, télécharge, lance les runs,
sauvegarde `outputs/` après chaque run) et `kernel-metadata.json` (GPU T4, Internet activé, privé).

```bash
pip install kaggle                      # puis clé API dans ~/.kaggle/access_token (jamais dans le dépôt)
# remplacer "darlinngankam" par son nom d'utilisateur Kaggle dans kernel-metadata.json
kaggle kernels push -p kaggle/must3r    # lance le kernel
kaggle kernels status <user>/projex-must3r-benchmark
kaggle kernels output <user>/projex-must3r-benchmark -p resultats/   # à la fin : outputs/ + logs
```

Limites Kaggle : 2 kernels GPU à la fois, 12 h par session, ~30 h de GPU par semaine.
Les logs ne sont visibles qu'à la fin du kernel.
