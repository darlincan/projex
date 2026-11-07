# Protocole commun : reconstruction 3D sous-marine par pointmaps

> Document partagé par les 3 membres du groupe (DUSt3R, MASt3R, MUSt3R).
> Objectif : comparer les 3 méthodes **dans exactement les mêmes conditions**, puis retenir la meilleure.

## 1. Question à laquelle on répond

> *Comment adapter les modèles pointmaps (entraînés sur des images terrestres) pour obtenir des
> reconstructions sous-marines **précises**, **à l'échelle métrique** et **robustes sur de longues séquences** ?*

On la découpe en 4 sous-questions mesurables :

| # | Sous-question | Comment on la mesure |
|---|---|---|
| Q1 | Le modèle brut fonctionne-t-il sous l'eau ? | Baseline `raw` sur S20 / M50 |
| Q2 | La dégradation des couleurs gêne-t-elle le modèle ? | Ablation des prétraitements `raw / wb / clahe / uwcc` |
| Q3 | Le modèle tient-il sur une longue séquence (dérive) ? | ATE sur S20 → M50 → L200, effet des fermetures de boucle |
| Q3b | Peut-on reconstruire l'objet d'intérêt (la statue) vu lors de passages non consécutifs ? | séquence SIRENE |
| Q4 | L'échelle est-elle métrique ? | Facteur d'échelle Sim(3) (`sim3_scale`), qui devrait valoir 1 pour une méthode métrique |

## 2. Données : *Mermaid Underwater Dataset* (SEAL / EPITA)

Source : <https://www.seanoe.org/data/00868/97987/> (DOI 10.17882/97987, licence CC BY-NC-ND 4.0).
Citation : *Avanthey L., Beaudoin L. (2023). Mermaid Underwater Dataset. SEANOE.*

**Ce qu'on reconstruit** : une zone d'environ 150 m² du site « La Sirène » (Lion de Mer, Saint-Raphaël), qui contient
1. une **statue de sirène** immergée (tête, buste, queue relevée couverte d'algues) : l'**objet d'intérêt**, analogue à un vestige archéologique ;
2. une plaine de sable avec des pierres et une zone rocheuse colonisée par les algues : l'**habitat**, pour le suivi de la biodiversité.

Le livrable final est le **jumeau numérique** : un nuage de points (ou un maillage) **métrique** du site et de la statue.

- Profondeur moyenne de 18,7 m, acquisition par plongeurs.
- 1244 images GoPro Hero3 (3840×2880, grand-angle), prises principalement à la verticale (nadir), en lumière naturelle.
- **Vérité terrain** : poses caméra issues d'un *bundle adjustment* multi-vues, **en mètres**
  (le site est équipé de cibles codées qui fixent l'échelle). Fichier : `data/raw/107177.xml`.
- **Calibration officielle** (page SEANOE, convention Metashape) : f = 2334,29 px, k1 = -0,22 (forte distorsion
  du grand-angle). Elle est stockée dans `configs/benchmark.yaml` et utilisée par la variante `undist`.

### Séquences figées (`configs/benchmark.yaml`)

| Séquence | Images | Pas moyen | Trajet GT | Rôle |
|---|---|---|---|---|
| **S20** | 20 (0→38, pas de 2) | ~0,3 m | 6,4 m | mise au point rapide |
| **M50** | 50 (0→245, pas de 5) | ~1,1 m | 53 m | **comparaison principale** |
| **L200** | ~208 (0→1243, pas de 6) | ~1,3 m | 275 m | longue séquence, boucles, dérive |
| **SIRENE** | 49 (1 sur 3 des 145 vues de la statue) | 13 passages | 53 m | **objet d'intérêt** : fermetures de boucle obligatoires |

### Variantes de prétraitement (indépendantes du modèle)

| Variante | Contenu |
|---|---|
| `raw` | simple redimensionnement |
| `wb` | balance des blancs *gray-world* |
| `clahe` | contraste local (CLAHE) sur la luminance seulement |
| `uwcc` | compensation rouge/bleu (Ancuti 2018), puis *gray-world*, puis CLAHE |
| `undist` | correction de la distorsion grand-angle (calibration officielle) : l'image devient sténopé |
| `undist_uwcc` | `undist` puis `uwcc` |

## 3. Mise en place et lancement (chaque membre)

**Arborescence complète, installation pas à pas et exécution sans GPU : voir [`INSTALLATION.md`](INSTALLATION.md).**

```bash
poetry run python scripts/prepare_benchmark.py                 # génère benchmark/ (déterministe)
poetry run python scripts/check_setup.py --method <methode>    # tout doit être [OK]
poetry run python scripts/run_benchmark.py --method <methode>  # reconstruit, évalue et compare tout
```

## 4. Contrat de sortie : le seul point à implémenter par méthode

Chaque méthode écrit `outputs/<methode>/<SEQ>/<run>/` :

| Fichier | Contenu |
|---|---|
| `poses_c2w.npy` | (N,4,4) caméra→monde, convention OpenCV, **ordre de `images.txt`** |
| `intrinsics.npy` | (N,3,3) en pixels de l'image réseau (`intrinsics_image_size`) |
| `cloud.ply` | nuage coloré |
| `meta.json` | méthode, variante, temps, mémoire GPU, hyperparamètres, `metric` |

Les trois méthodes sont déjà implémentées (`scripts/run_dust3r.py`, `run_mast3r.py`, `run_must3r.py`) et écrivent ce format
via `uw_recon.io.save_prediction`, qui vérifie les dimensions. Pour ajouter une 4e méthode : `scripts/run_method_template.py`.

### Règles

1. Images de `benchmark/<SEQ>/<variante>/` uniquement, à **512 px** sur le côté long.
2. Les poses GT ne sont **jamais** données au modèle.
3. Toujours commencer par une **baseline `raw` sans adaptation**, puis ajouter **une adaptation à la fois**.
4. Noter le matériel utilisé (GPU, VRAM) : le temps de calcul n'est comparable qu'à matériel égal.

## 5. Évaluation commune

```bash
poetry run python scripts/evaluate.py outputs/<methode>/<SEQ>/<run>   # -> metrics.json + trajectory.png
poetry run python scripts/compare.py                                 # -> results/comparison.{csv,md}
```

| Métrique | Signification | Meilleur |
|---|---|---|
| `ate_rmse_m` | erreur de position des caméras après alignement Sim(3), **en mètres** | ↓ |
| `ate_rmse_pct_path` | ATE rapportée à la longueur du trajet : la **dérive** | ↓ |
| `cams_within_10cm` | part des caméras placées à moins de 10 cm | ↑ |
| `RRA@5`, `RTA@5` | part des paires dont l'erreur de rotation / direction de translation relative est < 5° | ↑ |
| `mAA@30` | métrique officielle de DUSt3R, MASt3R et MUSt3R (aire sous la courbe 1→30°) | ↑ |
| `rpe_rot_deg`, `rpe_trans_m` | erreur entre images consécutives (précision locale) | ↓ |
| `sim3_scale` | facteur unités du modèle → mètres (vaut 1 si la méthode est vraiment métrique) | → 1 |
| `focal_median_px_fullres` | focale estimée (a priori : ~2360 px sous l'eau) | — |
| `runtime_total_s`, `peak_gpu_mem_mb` | coût de calcul | ↓ |
| `chamfer_m`, `fscore@0.05` | si un nuage de référence est disponible (`--ref-cloud`) | ↓ / ↑ |

**Critère de décision final** (à fixer avant de voir les résultats) :
1. `ate_rmse_m` sur **M50** avec la meilleure configuration de chaque méthode (critère principal) ;
2. tenue sur **L200** : `ate_rmse_pct_path` ;
3. à précision égale (écart < 10 %) : la méthode la plus rapide et la plus économe en mémoire GPU ;
4. bonus : la méthode qui donne l'échelle métrique sans référence externe.

## 6. Leviers d'adaptation à explorer (chaque méthode a son équivalent)

| Niveau | Levier | DUSt3R (`run_dust3r.py`) | MASt3R | MUSt3R |
|---|---|---|---|---|
| L1 Photométrie | correction couleur | `--variant uwcc` | idem | idem |
| L2 Graphe de paires / mémoire | voisins locaux et fermetures de boucle | `--scene-graph swin-K`, `--retrieval-k` | `--scene-graph swin-K` ou `complete` | `--num-mem`, `--refinements` |
| L3 Géométrie caméra | distorsion, caméra unique, focale connue | `--variant undist*`, `--focal consensus/prior` | `--variant undist*`, `--shared-intrinsics` | `--variant undist*` |
| L4 Échelle | référence métrique externe | Sim(3) avec cibles codées / 2 distances connues | sortie métrique native ? | ? |
| L5 Domaine | fine-tuning sur données sous-marines simulées | `uw_recon.uwsim` | idem | idem |

### Fine-tuning (L5) : principe commun

Il manque de données sous-marines annotées en 3D. La dégradation sous-marine est cependant surtout
**photométrique** : on peut la simuler sur des jeux de données terrestres qui ont déjà une vérité 3D,
sans modifier la géométrie. Les annotations restent donc valides.
`src/uw_recon/uwsim.py` implémente le modèle d'Akkaynak & Treibitz (2018) :
atténuation par canal, rétrodiffusion, flou de diffusion, spot artificiel, caustiques, neige marine et bruit.
La réfraction du hublot plan est simulée par un zoom ×1,33 (`simulate_flat_port`).
Recette : fine-tuner **seulement le décodeur et les têtes** (encodeur gelé), avec un faible *learning rate*
et un mélange de données terrestres d'origine pour éviter l'oubli. Cela demande un GPU d'au moins 24 Go (cluster ou Colab).
L'évaluation se fait toujours sur le benchmark réel ci-dessus, **jamais** sur des données simulées.

## 7. Résultats

Les résultats et leur analyse sont dans le rapport final (document partagé du groupe) ; le tableau brut est produit par `scripts/compare.py`.
