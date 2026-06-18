#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Application Streamlit - Détection de l'adultération du miel
Interface de prédiction basée sur les mesures physico-chimiques
"""

import os
import warnings
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

warnings.filterwarnings('ignore')

# ── Configuration de la page ──────────────────────────────────────────────────
st.set_page_config(
    page_title="Détecteur de Pureté du Miel",
    page_icon="🍯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Chemin absolu vers le dossier models (même répertoire que ce fichier)
BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
DOSSIER_MODELES = os.path.join(BASE_DIR, 'models')


# ── Chargement du modèle et des métadonnées (mis en cache) ───────────────────
@st.cache_resource(show_spinner="Chargement du modèle ML…")
def charger_ressources():
    from pycaret.regression import load_model
    # load_model charge le pipeline complet (prétraitement + estimateur)
    modele = load_model(os.path.join(DOSSIER_MODELES, 'best_model'), verbose=False)
    meta   = joblib.load(os.path.join(DOSSIER_MODELES, 'metadata.pkl'))
    return modele, meta


try:
    modele, meta = charger_ressources()
    SEUIL          = meta['seuil_purete']
    CLASSES_POLLEN = meta['classes_pollen']
    RANGES         = meta['ranges_features']
    modele_charge  = True
except Exception as e:
    modele_charge = False
    erreur_msg    = str(e)


# ── En-tête ───────────────────────────────────────────────────────────────────
st.title("🍯 Détection de l'Adultération du Miel")
st.markdown(
    "**Pipeline Machine Learning** — Saisissez les mesures physico-chimiques "
    "d'un échantillon et obtenez une prédiction instantanée de sa pureté."
)

if not modele_charge:
    st.error(
        f"❌ Impossible de charger le modèle. Veuillez d'abord exécuter `pipeline.py`.\n\n"
        f"Détail de l'erreur : `{erreur_msg}`"
    )
    st.stop()

st.divider()


# ── Barre latérale : saisie des paramètres ───────────────────────────────────
with st.sidebar:
    st.header("📐 Paramètres de l'Échantillon")
    st.caption("Ajustez les valeurs mesurées pour votre échantillon de miel.")
    st.markdown("---")

    def creer_slider(label, cle, aide=None):
        r = RANGES[cle]
        return st.slider(
            label,
            min_value=float(r['min']),
            max_value=float(r['max']),
            value=float(r['mean']),
            format="%.3f",
            help=aide,
        )

    cs        = creer_slider("CS — Composition en sucres",            "CS")
    densite   = creer_slider("Densité (g/cm³)",                        "Density",  "Densité physique du miel")
    wc        = creer_slider("WC — Teneur en eau (%)",                "WC",       "Taux d'humidité (idéal < 20 %)")
    ph        = creer_slider("pH",                                     "pH",       "Acidité (miel pur : 3.2 – 4.5)")
    ec        = creer_slider("EC — Conductivité électrique (mS/cm)",  "EC")
    f_val     = creer_slider("F — Fructose",                          "F")
    g_val     = creer_slider("G — Glucose",                           "G")
    viscosite = creer_slider("Viscosité (cP)",                        "Viscosity","Résistance à l'écoulement")

    st.markdown("---")
    pollen = st.selectbox(
        "🌸 Analyse pollinique",
        options=CLASSES_POLLEN,
        help="Type de pollen dominant dans l'échantillon",
    )

    st.markdown("---")
    chatbot_url = os.getenv("CHATBOT_URL", "http://localhost:7860")
    st.info(
        f"💬 **[Ouvrir le Chatbot Expert IA]({chatbot_url})**  \n"
        "Posez vos questions en langage naturel et analysez vos miels via Claude."
    )


# ── Construction de la ligne d'entrée et prédiction ──────────────────────────
entree = pd.DataFrame([{
    'CS': cs, 'Density': densite, 'WC': wc, 'pH': ph,
    'EC': ec, 'F': f_val, 'G': g_val,
    'Pollen_analysis': pollen, 'Viscosity': viscosite,
}])

# Appel direct au pipeline sklearn (prétraitement inclus)
valeur_brute = modele.predict(entree)[0]
purete       = float(np.clip(valeur_brute, 0.0, 1.0))
est_pur      = purete >= SEUIL


# ── Onglets principaux ────────────────────────────────────────────────────────
onglet_pred, onglet_modele = st.tabs(["🔍 Prédiction", "📊 À propos du modèle"])


# ════════════════════════════════════════════════════════════════════════════
# ONGLET 1 — PRÉDICTION
# ════════════════════════════════════════════════════════════════════════════
with onglet_pred:
    col_jauge, col_resultat = st.columns([1, 1], gap="large")

    with col_jauge:
        # Jauge de pureté (Plotly Indicator)
        couleur = "#2ECC71" if est_pur else "#E74C3C"
        fig_jauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=round(purete * 100, 2),
            number={'suffix': " %", 'font': {'size': 52, 'color': couleur}},
            title={'text': "Score de Pureté", 'font': {'size': 20}},
            gauge={
                'axis': {'range': [0, 100], 'ticksuffix': "%"},
                'bar':  {'color': couleur, 'thickness': 0.35},
                'bgcolor': "white",
                'steps': [
                    {'range': [0,           SEUIL * 100], 'color': "#FADBD8"},
                    {'range': [SEUIL * 100, 100],         'color': "#D5F5E3"},
                ],
                'threshold': {
                    'line':      {'color': "#F39C12", 'width': 4},
                    'thickness': 0.85,
                    'value':     SEUIL * 100,
                },
            },
        ))
        fig_jauge.update_layout(
            height=320,
            margin=dict(t=60, b=10, l=30, r=30),
            paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_jauge, use_container_width=True)
        st.caption(f"Seuil de pureté : {SEUIL:.0%}  |  Orange = limite Pur / Adultéré")

    with col_resultat:
        st.markdown("### Résultat de l'Analyse")

        if est_pur:
            st.success(
                f"**✅ MIEL PUR**\n\n"
                f"Score de pureté : **{purete:.1%}**\n\n"
                f"L'échantillon dépasse le seuil de **{SEUIL:.0%}**.",
                icon="✅",
            )
        else:
            st.error(
                f"**❌ MIEL ADULTÉRÉ**\n\n"
                f"Score de pureté : **{purete:.1%}**\n\n"
                f"L'échantillon est en dessous du seuil de **{SEUIL:.0%}**.",
                icon="❌",
            )

        # Indicateur de distance au seuil
        distance = purete - SEUIL
        signe    = "+" if distance >= 0 else ""
        st.metric(
            label="Distance au seuil de classification",
            value=f"{signe}{distance:.1%}",
        )

        # Barre de progression
        st.progress(min(int(purete * 100), 100))
        st.markdown("---")

        # Résumé des paramètres saisis
        st.markdown("**Paramètres de l'échantillon**")
        df_affichage = entree.T.rename(columns={0: "Valeur saisie"})
        st.dataframe(df_affichage, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════
# ONGLET 2 — À PROPOS DU MODÈLE
# ════════════════════════════════════════════════════════════════════════════
with onglet_modele:
    col_info, col_imp = st.columns([1, 1], gap="large")

    with col_info:
        st.markdown("### 🏆 Performances sur le jeu de test")
        metriques = meta['metriques']
        c1, c2, c3 = st.columns(3)
        c1.metric("R²",   f"{metriques['r2']:.4f}")
        c2.metric("MAE",  f"{metriques['mae']:.4f}")
        c3.metric("RMSE", f"{metriques['rmse']:.4f}")

        st.markdown("---")
        st.markdown(f"""
| Paramètre              | Valeur                        |
|------------------------|-------------------------------|
| Algorithme sélectionné | `{meta['nom_modele']}`        |
| Seuil Pur / Adultéré   | {SEUIL:.0%}                   |
| Taille du dataset      | 247 903 échantillons          |
| Découpage train / test | 80 % / 20 %                   |
| Validation croisée     | 3-fold                        |
| Features               | 8 numériques + 1 catégorielle |
""")

    with col_imp:
        # Graphique d'importance des features
        if meta.get('df_importance'):
            df_imp = pd.DataFrame(meta['df_importance'])
            df_imp.columns = df_imp.columns.str.lower()  # normalise Feature/Importance → feature/importance
            fig_imp = px.bar(
                df_imp.sort_values('importance'),
                x='importance', y='feature',
                orientation='h',
                title="Importance des Variables",
                labels={'importance': 'Importance', 'feature': 'Variable'},
                color='importance',
                color_continuous_scale='Teal',
            )
            fig_imp.update_layout(
                coloraxis_showscale=False,
                height=320,
                margin=dict(t=50, b=20, l=10, r=10),
            )
            st.plotly_chart(fig_imp, use_container_width=True)
        else:
            st.info("Importance des variables non disponible pour ce type de modèle.")

    st.markdown("---")

    # Tableau de comparaison de tous les modèles testés
    if meta.get('df_comparaison'):
        st.markdown("### 📋 Comparaison des Modèles Testés")
        df_comp = pd.DataFrame(meta['df_comparaison'])
        # Colonnes utiles seulement
        cols_utiles = [c for c in df_comp.columns if c in
                       ('index', 'Model', 'R2', 'MAE', 'RMSE', 'TT (Sec)')]
        if cols_utiles:
            df_comp = df_comp[cols_utiles]
        st.dataframe(df_comp, use_container_width=True)

    st.markdown("---")

    # Description de chaque variable
    st.markdown("### 📖 Description des Variables Physico-chimiques")
    descriptions = {
        "CS":              "Composition en sucres — ratio des sucres présents (sirops ajoutés modifient ce ratio)",
        "Density":         "Densité physique (g/cm³) — indicateur de concentration en matières dissoutes",
        "WC":              "Teneur en eau (Water Content) en % — idéal < 20 %, au-delà risque de fermentation",
        "pH":              "Acidité — les miels purs ont un pH entre 3.2 et 4.5",
        "EC":              "Conductivité électrique (mS/cm) — liée à la teneur en minéraux et au nectar source",
        "F":               "Fructose — principal sucre du miel naturel (rapport F/G révèle les fraudes au sirop)",
        "G":               "Glucose — deuxième sucre majeur, cristallise le miel à basse température",
        "Pollen_analysis": "Analyse pollinique — identifie l'origine florale, difficile à falsifier",
        "Viscosity":       "Viscosité (cP) — résistance à l'écoulement, fortement corrélée à la teneur en eau",
    }
    for var, desc in descriptions.items():
        st.markdown(f"- **`{var}`** — {desc}")

    st.markdown("---")
    st.caption(
        "🎓 Projet Machine Learning — Master S2  |  "
        "Anass Dabibe & Hassan El Hadi  |  "
        "Dataset : [Honey Purity Dataset (Kaggle)](https://www.kaggle.com/datasets/stealthtechnologies/predict-purity-and-price-of-honey)"
    )
