"""uw_recon : outils communs (indépendants du modèle) pour le benchmark de
reconstruction 3D sous-marine par pointmaps (DUSt3R / MASt3R / MUSt3R).

Modules :
    config      lecture du protocole commun (configs/benchmark.yaml)
    dataset     vérité terrain (poses XML) et séquences figées
    preprocess  corrections couleur sous-marines
    io          format standard des prédictions (à respecter par chaque méthode)
    metrics     métriques de poses et de nuages de points
    cloud       nettoyage du nuage final (jumeau numérique)
    uwsim       simulateur physique de dégradation sous-marine (fine-tuning)
"""
