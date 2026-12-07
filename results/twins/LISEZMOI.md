# Jumeaux numériques de la sirène (copies des maillages principaux)

Ouvrir les `.glb` dans Blender, MeshLab ou un visualiseur glTF en ligne. Coordonnées en mètres, repère de la navigation.
`*_vues.png` : vues de dessus et de côté du nuage. `*_photoNN.png` : rendu depuis le point de vue de la photo NN.

| Fichier | Contenu | Source (dossier complet : nuage, rapport) |
|---|---|---|
| 1_mvs_phase7_couleurs_naturelles | **Meilleur jumeau** : MVS (644 images, poses du site complet), couleurs des photos | outputs/kaggle_phase7/outputs/must3r/FULL/merged_ba_mvs/twin_natural |
| 2_mvs_phase7_gris | Même géométrie, couleurs des images corrigées (grises) | outputs/kaggle_phase7/.../merged_ba_mvs/twin |
| 3_mvs_phase4_zone4m | MVS sur la zone de 4 m (247 images), plus de trous | outputs/kaggle_phase4/outputs/must3r/ZONE/twin_views_ba_mvs/twin |
| 4_mvs_phase6_zone6m_nappe_parasite | MVS 6 m avec poses MUSt3R d'un bloc : nappe parasite (à titre de comparaison) | outputs/kaggle_phase6/outputs/must3r/ZONE6/twin_views_ba_mvs/twin |
| 5_mvs_plus_must3r_combine | MVS phase 4 + trous bouchés par MUSt3R (fond plus bruité) | outputs/must3r/ZONE/statue_mvs_fill/twin |
| 6_must3r_apres_ajustement | MUSt3R seul, poses affinées par ajustement de faisceaux | outputs/must3r/ZONE/statue_ba/twin |
| 7_must3r_seul | MUSt3R seul, sans ajustement (point de départ) | outputs/must3r/ZONE/statue_must3r/twin |

Comparaisons : ../mvs_p4_p6_p7_orbit.png, ../mvs_p4_p7_view70.png, ../comparison.csv
