# Installation et utilisation (pour les 3 membres du groupe)

Les **trois algorithmes sont intégrés dans le même projet** : DUSt3R, MASt3R et MUSt3R.
Chaque membre clone le dépôt, télécharge les données et les poids de **sa** méthode, puis lance une seule commande.
Personne n'a de code à écrire pour démarrer.

> Pas de GPU, ou un GPU trop petit ? Voir [`COLAB_KAGGLE.md`](COLAB_KAGGLE.md) : le même projet tourne sur Colab ou Kaggle (GPU de 16 Go).

## 1. Arborescence du projet

```
projex/
├── configs/benchmark.yaml          protocole figé : séquences, prétraitements, métriques, calibration
├── src/uw_recon/                   bibliothèque commune (indépendante du modèle)
│   ├── runner.py                     squelette commun des scripts run_<méthode>.py
│   ├── io.py  metrics.py             format standard des sorties, métriques
│   ├── preprocess.py  cloud.py       prétraitements, nettoyage du nuage
│   └── uwsim.py                      simulateur sous-marin (fine-tuning)
├── scripts/
│   ├── download_data.py            télécharge le jeu de données (SEANOE) -> data/raw/
│   ├── download_checkpoints.py     télécharge les poids d'une méthode -> checkpoints/
│   ├── prepare_benchmark.py        génère benchmark/
│   ├── check_setup.py              vérifie que tout est en place
│   ├── run_dust3r.py               ┐
│   ├── run_mast3r.py               ├ une reconstruction (une séquence, une variante)
│   ├── run_must3r.py               ┘
│   ├── run_benchmark.py            LANCE TOUT le plan d'expériences pour une méthode
│   ├── evaluate.py  compare.py     métriques et tableau comparatif
│   ├── visualize.py                vue 3D
│   └── run_method_template.py      modèle pour ajouter une 4e méthode
├── third_party/                    code officiel des modèles (sous-modules git)
│   ├── dust3r/                       naver/dust3r
│   ├── mast3r/                       naver/mast3r (+ sa propre copie de dust3r)
│   └── must3r/                       naver/must3r (+ sa propre copie de dust3r)
├── notebooks/colab_kaggle.ipynb    exécution sur Colab ou Kaggle
├── docs/                           PROTOCOLE.md, INSTALLATION.md, COLAB_KAGGLE.md
├── tests/test_common.py
│
│   ---- non versionné (créé localement, ignoré par git) ----
├── data/raw/                       107177.xml + SR202204_LDM-S_D01/*.JPG (1244 images)
├── checkpoints/                    *.pth (2 à 3 Go par méthode)
├── benchmark/                      séquences prétraitées (~650 Mo)
├── outputs/<méthode>/<SEQ>/<run>/  résultats : poses, nuage, metrics.json, trajectory.png
│   ├── cache/                        prédictions du réseau en cache (volumineux, à ne pas partager)
│   └── logs/
└── results/                        comparison.csv / .md, graphiques
```

## 2. Installation (une fois)

```bash
git clone --recursive <url du dépôt du groupe> projex && cd projex
# si le dépôt a été cloné sans --recursive :  git submodule update --init --recursive

poetry install                                          # Python 3.11 (voir .python-version)
poetry run python scripts/download_data.py              # 3,7 Go : images + vérité terrain
poetry run python scripts/prepare_benchmark.py          # séquences du benchmark
poetry run python scripts/download_checkpoints.py --method mast3r     # VOTRE méthode : dust3r | mast3r | must3r
poetry run python scripts/check_setup.py --method mast3r              # tout doit être [OK]
```

## 3. Utilisation

```bash
# test d'installation : 5 images, environ 1 min sur GPU et quelques minutes sur CPU
poetry run python scripts/run_benchmark.py --method mast3r --sequences T5 --variants raw --name smoke

# tout le plan d'expériences commun (S20 -> M50 -> SIRENE -> L200), avec évaluation et comparaison
poetry run python scripts/run_benchmark.py --method mast3r

# un sous-ensemble, ou des options propres à la méthode
poetry run python scripts/run_benchmark.py --method mast3r --sequences M50 --variants raw clahe
poetry run python scripts/run_benchmark.py --method mast3r --sequences SIRENE --variants clahe \
    --name shared --extra "--shared-intrinsics"

# un seul run, à la main
poetry run python scripts/run_must3r.py --sequence S20 --variant clahe --name essai
poetry run python scripts/evaluate.py outputs/must3r/S20/essai
poetry run python scripts/visualize.py outputs/must3r/S20/essai --gt
```

Un run déjà évalué est sauté : après une coupure, il suffit de relancer la même commande.
Les options de chaque méthode s'affichent avec `poetry run python scripts/run_<méthode>.py --help`.

### Options propres à chaque méthode

| Méthode | Options (`--extra "..."`) | Remarques |
|---|---|---|
| DUSt3R | `--scene-graph swin-3-noncyclic`, `--retrieval-k 3`, `--focal free/prior/consensus`, `--clean` | alignement global sur les paires ; échelle **non** métrique |
| MASt3R | `--scene-graph`, `--shared-intrinsics`, `--matching-conf-thr`, `--niter1/--niter2`, `--clean` | alignement épars sur appariements ; échelle **métrique** |
| MUSt3R | `--num-mem 50`, `--refinements`, `--amp fp16`, `--clean` | mémoire multi-vues, sans paires : adapté aux longues séquences |

## 4. Partager ses résultats

Les dossiers `outputs/`, `data/`, `checkpoints/` et `benchmark/` **ne sont pas versionnés**, car trop volumineux.
Pour la comparaison finale, chaque membre envoie son dossier `outputs/<méthode>/`, **sans** `outputs/cache/`
(zip, Drive, etc.). Une fois les trois dossiers réunis dans `outputs/` :

```bash
poetry run python scripts/compare.py         # -> results/comparison.md
```

## 5. Temps de calcul et GPU

Mesures sur le PC du groupe (Quadro M1200, 4 Go) :

| | DUSt3R | MASt3R | MUSt3R |
|---|---|---|---|
| T5 sur CPU seul | — | ~9 min | ~45 s |
| S20 avec le GPU de 4 Go | ~17 min (alignement sur CPU) | à mesurer | à mesurer |
| Inférence d'une paire, CPU / GPU | ~12 s / ~3,3 s | — | — |

Sans GPU : se limiter à T5, S20 et éventuellement M50 ; pour le reste, utiliser [Colab ou Kaggle](COLAB_KAGGLE.md).
Le temps n'est comparable qu'à **matériel égal** : noter le GPU dans le compte rendu.

## 6. Notes techniques

- **Trois copies de dust3r** : MASt3R et MUSt3R embarquent chacun leur version de dust3r.
  Chaque script `run_<méthode>.py` place la bonne copie en tête du chemin d'import ; les trois cohabitent sans conflit.
- **Seuils de confiance** : chaque modèle a sa propre échelle de confiance (DUSt3R ≥ 1, MASt3R entre 0 et 1, MUSt3R entre 1 et ~3,3).
  Les seuils par défaut sont réglés en conséquence (`--min-conf` pour les changer). Ils n'influent que sur le nuage, pas sur les poses.
- **MUSt3R, recherche d'images** : le mode `retrieval` de MUSt3R demande les paquets `faiss` et `asmk`, qui ne sont pas installés.
  Le mode séquentiel utilisé par défaut n'en a pas besoin.
- **Licences** : les modèles et leurs poids sont réservés à un usage **non commercial** (CC BY-NC-SA 4.0).
  Les poids MUSt3R exigent en plus le respect des licences de leurs données d'entraînement (`third_party/must3r/NOTICE`).
  Le jeu de données est sous CC BY-NC-ND 4.0 : il faut citer Avanthey & Beaudoin (2023).
