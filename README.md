# Reconstruction 3D sous-marine par pointmaps : DUSt3R · MASt3R · MUSt3R

Benchmark commun des trois modèles sur le [Mermaid Underwater Dataset](https://www.seanoe.org/data/00868/97987/)
(statue de la sirène, Saint-Raphaël, 1244 images, vérité terrain métrique), pour choisir l'algorithme du jumeau numérique final.

| Document | Contenu |
|---|---|
| [`docs/INSTALLATION.md`](docs/INSTALLATION.md) | installation, arborescence, lancement, options de chaque méthode |
| [`docs/COLAB_KAGGLE.md`](docs/COLAB_KAGGLE.md) + [`notebooks/colab_kaggle.ipynb`](notebooks/colab_kaggle.ipynb) | exécution sur un GPU de 16 Go (Colab, Kaggle) |
| [`docs/PROTOCOLE.md`](docs/PROTOCOLE.md) | protocole expérimental commun : séquences, prétraitements, métriques, critère de décision |

## Démarrage rapide

```bash
git clone --recursive <url du dépôt> projex && cd projex
poetry install
poetry run python scripts/download_data.py
poetry run python scripts/prepare_benchmark.py
poetry run python scripts/download_checkpoints.py --method must3r        # dust3r | mast3r | must3r
poetry run python scripts/check_setup.py --method must3r
poetry run python scripts/run_benchmark.py --method must3r --sequences T5 --variants raw --name smoke   # test
poetry run python scripts/run_benchmark.py --method must3r                                              # tout
```

## Organisation

```
configs/benchmark.yaml     protocole figé
src/uw_recon/              outils communs (indépendants du modèle)
scripts/run_<méthode>.py   un script par algorithme, même interface
scripts/run_benchmark.py   lance tout le plan pour une méthode
third_party/               dust3r, mast3r, must3r (sous-modules git officiels)
notebooks/                 Colab / Kaggle
```

Licences : code et poids des modèles NAVER réservés à un usage non commercial ;
jeu de données sous CC BY-NC-ND 4.0 (Avanthey & Beaudoin, 2023, SEANOE).
