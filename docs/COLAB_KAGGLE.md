# Lancer le benchmark sur Google Colab ou Kaggle (GPU de 16 Go)

Un notebook prêt à l'emploi fait tout : [`notebooks/colab_kaggle.ipynb`](../notebooks/colab_kaggle.ipynb).
Il suffit de choisir sa méthode (`METHOD = "mast3r"`) et l'adresse du dépôt, puis d'exécuter toutes les cellules.

## Pourquoi ?

| Machine | GPU | Alignement DUSt3R | S20 DUSt3R (mesuré / estimé) |
|---|---|---|---|
| PC du groupe (Quadro M1200) | 4 Go | ne tient pas sur le GPU, passe sur le CPU | ~17 min (mesuré) |
| CPU seul | — | CPU | ~1 h (estimé) |
| Colab / Kaggle (T4) | 16 Go | sur le GPU pour S20 et M50 | quelques minutes (estimé) |

**Un TPU ne convient pas** : les trois modèles sont écrits pour CUDA (noyaux GPU, `torch.cuda`, autocast CUDA).
Il faudrait les porter vers PyTorch/XLA. Choisissez donc toujours un GPU.

## Colab, pas à pas

1. Ouvrir <https://colab.research.google.com> → *Fichier* → *Importer un notebook* → onglet **GitHub** → coller l'URL du dépôt
   → choisir `notebooks/colab_kaggle.ipynb`. On peut aussi importer le fichier `.ipynb` depuis son PC.
2. *Exécution* → *Modifier le type d'exécution* → **GPU T4**.
3. Dans la première cellule : `METHOD = "dust3r" | "mast3r" | "must3r"` et `REPO_URL = ...`.
4. *Exécution* → *Tout exécuter*. Autoriser l'accès à Google Drive quand c'est demandé :
   les résultats sont écrits **directement dans Drive** (`MyDrive/projex_outputs/`) et survivent aux déconnexions.
5. En cas de coupure : reconnecter, puis tout réexécuter. Les runs déjà terminés sont sautés.

## Kaggle, pas à pas

1. <https://www.kaggle.com> → *Create* → *New Notebook* → *File* → *Import Notebook* → téléverser `colab_kaggle.ipynb`.
2. Panneau de droite : *Session options* → **Accelerator : GPU T4 x2** (ou P100), **Internet : On**.
   Internet demande un compte Kaggle vérifié par téléphone.
3. Remplir `METHOD` et `REPO_URL`, puis *Run All*.
4. Les fichiers sont dans `/kaggle/working`. À la fin, télécharger `resultats_<méthode>.zip` (onglet *Output*),
   ou cliquer sur *Save Version* pour les conserver.

## Limites à connaître

| | Colab gratuit | Kaggle |
|---|---|---|
| GPU | T4 16 Go (selon disponibilité) | T4 x2 ou P100 16 Go |
| Durée d'une session | jusqu'à ~12 h, coupures possibles si inactif | 12 h |
| Quota | variable, non garanti | ~30 h de GPU par semaine |
| Disque | ~80 Go | ~20 Go dans `/kaggle/working` (suffisant : données 3,7 Go, poids 2 à 3 Go, benchmark 0,7 Go) |
| Persistance | rien hors Google Drive | rien hors *Save Version* ou téléchargement |

Ces valeurs changent souvent : vérifiez-les sur les pages officielles de Colab et de Kaggle.

Conseils :
- lancer **une séquence à la fois** sur Colab (par exemple `--sequences M50`), pour limiter la perte en cas de coupure ;
- L200 (208 images) est la séquence la plus longue : à lancer sur Kaggle (12 h garanties) ;
- **le temps de calcul n'est comparable qu'entre runs faits sur le même GPU**. Le GPU utilisé est noté dans le compte rendu.
  Les métriques de précision, elles, ne dépendent pas du matériel.

## Dépôt privé

Si le dépôt GitHub du groupe est privé, `git clone` demande une authentification :
1. GitHub → *Settings* → *Developer settings* → *Personal access tokens* → **Fine-grained token**,
   en lecture seule (*Contents : Read*) sur le dépôt du groupe ;
2. sur Colab, le stocker dans les **Secrets** (icône 🔑) sous le nom `GH_TOKEN` ; sur Kaggle, dans *Add-ons* → *Secrets* ;
3. remplacer la ligne de clonage du notebook par :
   ```python
   from google.colab import userdata                  # Kaggle : from kaggle_secrets import UserSecretsClient
   token = userdata.get("GH_TOKEN")                   # Kaggle : UserSecretsClient().get_secret("GH_TOKEN")
   !git clone --recursive https://{token}@github.com/<compte>/<depot>.git projex
   ```
   Ne **jamais** écrire le jeton en clair dans le notebook : il serait visible par toute personne qui le reçoit.

## Ce que fait le notebook (équivalent en ligne de commande)

```bash
git clone --recursive <REPO_URL> projex && cd projex
pip install -r requirements-colab.txt            # torch est déjà installé sur Colab et Kaggle
python scripts/download_data.py                  # 3,7 Go depuis SEANOE -> data/raw/
python scripts/prepare_benchmark.py              # -> benchmark/
python scripts/download_checkpoints.py --method mast3r
python scripts/check_setup.py --method mast3r
python scripts/run_benchmark.py --method mast3r --sequences T5 --variants raw --name smoke   # test, ~1 min
python scripts/run_benchmark.py --method mast3r  # plan complet
python scripts/compare.py
```
