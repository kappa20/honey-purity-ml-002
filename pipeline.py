#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pipeline ML - Détection de l'adultération du miel
Utilise PyCaret pour la sélection automatique du meilleur algorithme
via comparaison par validation croisée et optimisation des hyperparamètres.
"""

import os
import warnings
import numpy as np
import pandas as pd
import joblib

warnings.filterwarnings('ignore')

# ── Configuration ─────────────────────────────────────────────────────────────
CHEMIN_CSV      = 'honey/honey_purity_dataset.csv'
DOSSIER_MODELES = 'models'
SEUIL_PURETE    = 0.8   # seuil binaire : Pur (≥ 0.8) vs Adultéré (< 0.8)
GRAINE_ALEA     = 42    # pour la reproductibilité

os.makedirs(DOSSIER_MODELES, exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
# 1. CHARGEMENT ET ANALYSE EXPLORATOIRE DES DONNÉES
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "═" * 65)
print("  1. CHARGEMENT ET ANALYSE EXPLORATOIRE DES DONNÉES")
print("═" * 65)

df = pd.read_csv(CHEMIN_CSV)
print(f"Dimensions        : {df.shape[0]:,} lignes × {df.shape[1]} colonnes")
print(f"\nValeurs manquantes :\n{df.isnull().sum()}")
print(f"\nStatistiques descriptives :\n{df.describe().to_string()}")

# Distribution de la variable cible
print(f"\nDistribution de la pureté :")
bins = pd.cut(df['Purity'], bins=[0, 0.7, 0.8, 0.9, 1.0], include_lowest=True)
print(bins.value_counts().sort_index().to_string())

# Proportion d'adultérés
n_adultes = (df['Purity'] < SEUIL_PURETE).sum()
print(f"\nAdultérés (purity < {SEUIL_PURETE}) : {n_adultes:,} / {len(df):,} "
      f"({n_adultes / len(df):.1%})")
print(f"\nClasses de pollen ({df['Pollen_analysis'].nunique()} types) :")
print(df['Pollen_analysis'].unique())


# ══════════════════════════════════════════════════════════════════════════════
# 2. PRÉPARATION DES DONNÉES
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "═" * 65)
print("  2. PRÉPARATION DES DONNÉES")
print("═" * 65)

# Suppression du prix – hors périmètre du sujet (fraude, pas valorisation)
df_ml = df.drop(columns=['Price'])
print(f"Colonne 'Price' supprimée → {df_ml.shape[1] - 1} features + 1 cible")

# Calcul des statistiques par feature pour les sliders Streamlit
cols_num = [c for c in df_ml.columns if c not in ('Pollen_analysis', 'Purity')]
ranges_features = {
    col: {
        'min':  float(df_ml[col].min()),
        'max':  float(df_ml[col].max()),
        'mean': float(df_ml[col].mean()),
        'std':  float(df_ml[col].std()),
    }
    for col in cols_num
}
classes_pollen = sorted(df['Pollen_analysis'].unique().tolist())
print(f"Features numériques : {cols_num}")
print(f"Classes de pollen   : {len(classes_pollen)}")


# ══════════════════════════════════════════════════════════════════════════════
# 3. CONFIGURATION PYCARET
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "═" * 65)
print("  3. CONFIGURATION PYCARET (régression sur Purity)")
print("═" * 65)

from pycaret.regression import (
    setup, compare_models, tune_model, finalize_model,
    predict_model, pull, save_model, get_config,
)

s = setup(
    data=df_ml,
    target='Purity',
    session_id=GRAINE_ALEA,
    n_jobs=-1,
    categorical_features=['Pollen_analysis'],
    normalize=True,
    normalize_method='zscore',
    train_size=0.8,
    fold=3,          # 3-fold pour limiter le temps de calcul sur 247 k lignes
    verbose=False,
)
print("Setup PyCaret OK.")

# Récupération des noms de features après transformation
try:
    noms_features = list(get_config('X_train_transformed').columns)
except Exception:
    noms_features = [c for c in df_ml.columns if c != 'Purity']
print(f"Features après prétraitement : {noms_features}")


# ══════════════════════════════════════════════════════════════════════════════
# 4. COMPARAISON DES MODÈLES (Cross-Validation)
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "═" * 65)
print("  4. COMPARAISON DES MODÈLES (3-fold CV)")
print("═" * 65)

# On sélectionne les algorithmes les plus efficaces sur données tabulaires
meilleur_modele = compare_models(
    include=['lightgbm', 'rf', 'et', 'gbr', 'ridge'],
    sort='R2',
    n_select=1,
    verbose=True,
)

df_comparaison = pull()
print("\nTableau de comparaison :")
print(df_comparaison.to_string())

nom_modele = type(meilleur_modele).__name__
print(f"\n→ Meilleur modèle sélectionné : {nom_modele}")


# ══════════════════════════════════════════════════════════════════════════════
# 5. OPTIMISATION DES HYPERPARAMÈTRES
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "═" * 65)
print("  5. OPTIMISATION DES HYPERPARAMÈTRES (Randomized Search, 20 itérations)")
print("═" * 65)

modele_optimise = tune_model(
    meilleur_modele,
    optimize='R2',
    n_iter=20,
    search_library='scikit-learn',
    verbose=True,
)
print("Optimisation terminée.")


# ══════════════════════════════════════════════════════════════════════════════
# 6. ÉVALUATION SUR LE JEU DE TEST
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "═" * 65)
print("  6. ÉVALUATION SUR LE JEU DE TEST (20 % retenu)")
print("═" * 65)

# predict_model sans data → utilise le jeu de test créé lors du setup
predictions = predict_model(modele_optimise)
y_true = predictions['Purity'].values
y_pred = predictions['prediction_label'].values

from sklearn.metrics import (
    r2_score, mean_absolute_error, mean_squared_error, classification_report,
)

r2   = float(r2_score(y_true, y_pred))
mae  = float(mean_absolute_error(y_true, y_pred))
rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))

print(f"R²   : {r2:.4f}")
print(f"MAE  : {mae:.4f}")
print(f"RMSE : {rmse:.4f}")

# Rapport de classification binaire pur / adultéré
y_cls_true = (y_true >= SEUIL_PURETE).astype(int)
y_cls_pred = (y_pred >= SEUIL_PURETE).astype(int)
print(f"\nRapport de classification (seuil = {SEUIL_PURETE}) :")
print(classification_report(y_cls_true, y_cls_pred, target_names=['Adultéré', 'Pur']))

# Importance des features (modèles à base d'arbres) ou coefficients (linéaires)
importances_df = None
try:
    importances = meilleur_modele.feature_importances_
    importances_df = pd.DataFrame({
        'feature':    noms_features[:len(importances)],
        'importance': importances,
    }).sort_values('importance', ascending=False)
    print("\nImportance des features :")
    print(importances_df.to_string(index=False))
except AttributeError:
    try:
        coefs = np.abs(meilleur_modele.coef_)
        importances_df = pd.DataFrame({
            'feature':    noms_features[:len(coefs)],
            'importance': coefs / coefs.sum(),   # normalisation
        }).sort_values('importance', ascending=False)
        print("\nImportance des features (coeff. normalisés) :")
        print(importances_df.to_string(index=False))
    except AttributeError:
        print("\nImportance des features non disponible pour ce modèle.")


# ══════════════════════════════════════════════════════════════════════════════
# 7. FINALISATION ET SAUVEGARDE
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "═" * 65)
print("  7. FINALISATION (entraînement sur 100 % des données) ET SAUVEGARDE")
print("═" * 65)

# finalize_model ré-entraîne sur train + test pour maximiser les données
modele_final = finalize_model(modele_optimise)

# Sauvegarde PyCaret : pipeline complet (prétraitement + estimateur)
chemin_modele = os.path.join(DOSSIER_MODELES, 'best_model')
save_model(modele_final, chemin_modele)
print(f"Modèle sauvegardé : {chemin_modele}.pkl")

# Sauvegarde des métadonnées utilisées par l'application Streamlit
metadonnees = {
    'seuil_purete':    SEUIL_PURETE,
    'classes_pollen':  classes_pollen,
    'ranges_features': ranges_features,
    'noms_features':   noms_features,
    'nom_modele':      nom_modele,
    'metriques': {
        'r2':   r2,
        'mae':  mae,
        'rmse': rmse,
    },
    'df_importance':  importances_df.to_dict('records') if importances_df is not None else None,
    'df_comparaison': df_comparaison.reset_index().to_dict('records'),
}
chemin_meta = os.path.join(DOSSIER_MODELES, 'metadata.pkl')
joblib.dump(metadonnees, chemin_meta)
print(f"Métadonnées sauvegardées : {chemin_meta}")

print("\n" + "═" * 65)
print(f"  PIPELINE TERMINÉ AVEC SUCCÈS")
print(f"  Meilleur algorithme : {nom_modele}")
print(f"  R² = {r2:.4f}  |  MAE = {mae:.4f}  |  RMSE = {rmse:.4f}")
print("═" * 65)
