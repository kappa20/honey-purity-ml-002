# Détection de l'Adultération du Miel par Machine Learning

**Projet Master S2 — Machine Learning**
**Auteurs : Anass Dabibe & Hassan El Hadi**

---

## Table des matières

1. [Présentation du projet](#1-présentation-du-projet)
2. [Prérequis système](#2-prérequis-système)
3. [Installation de l'environnement Python](#3-installation-de-lenvironnement-python)
4. [Structure du projet](#4-structure-du-projet)
5. [Description du dataset](#5-description-du-dataset)
6. [Étape 1 — Entraîner le modèle (`pipeline.py`)](#6-étape-1--entraîner-le-modèle-pipelinepy)
7. [Étape 2 — Lancer l'application Streamlit (`app.py`)](#7-étape-2--lancer-lapplication-streamlit-apppy)
8. [Étape 3 — Lancer le chatbot IA (`chatbot.py`)](#8-étape-3--lancer-le-chatbot-ia-chatbotpy)
9. [Étape 4 (optionnel) — Déployer sur HuggingFace Spaces](#9-étape-4-optionnel--déployer-sur-huggingface-spaces)
10. [Résultats attendus](#10-résultats-attendus)
11. [Variables physico-chimiques](#11-variables-physico-chimiques)
12. [Dépannage](#12-dépannage)

---

## 1. Présentation du projet

### Problématique

La fraude au miel — notamment l'ajout de sirops de sucre bon marché (sirop de maïs, sirop de riz) — est l'une des adultérations alimentaires les plus répandues dans le monde. Les méthodes de détection classiques (chromatographie, RMN) sont coûteuses et lentes. Ce projet explore si des **mesures physico-chimiques rapides** (densité, pH, conductivité…) permettent de détecter automatiquement un miel adultéré.

### Objectifs

| Tâche | Description |
|-------|-------------|
| **Régression** | Prédire le score de pureté continu entre 0 et 1 |
| **Classification binaire** | Classer un échantillon en *Pur* (pureté ≥ 0.80) ou *Adultéré* (< 0.80) |

### Approche technique

- **Framework ML** : PyCaret (comparaison automatique de 5 algorithmes par validation croisée)
- **Meilleur modèle** : RandomForestRegressor (R² = 0.9807 en CV, R² = 0.9659 sur test)
- **Application web** : Streamlit (interface de prédiction interactive)
- **Chatbot expert** : Gradio + Claude API (questions en langage naturel + prédiction via outil)

---

## 2. Prérequis système

### Logiciels requis

- **Python 3.11** (version recommandée, testée avec 3.11.x)
- **conda** (Miniconda ou Anaconda) — gestionnaire d'environnement recommandé
- **git** — pour cloner et versionner le projet

### Vérification des prérequis

```bash
python --version      # doit afficher Python 3.11.x
conda --version       # doit afficher conda xx.x.x
git --version         # doit afficher git version x.x.x
```

### Installation de conda (si absent)

Téléchargez Miniconda depuis [https://docs.conda.io/en/latest/miniconda.html](https://docs.conda.io/en/latest/miniconda.html) et suivez les instructions pour votre système d'exploitation.

---

## 3. Installation de l'environnement Python

### 3.1 Cloner le dépôt

```bash
git clone <URL_DU_DEPOT>
cd honey-purity-ml
```

### 3.2 Créer l'environnement conda

```bash
conda create -n honey_ml python=3.11 -y
conda activate honey_ml
```

> **Pourquoi conda ?** PyCaret a des dépendances complexes (LightGBM, scikit-learn, etc.) qui
> s'installent plus facilement dans un environnement conda isolé qu'avec pip seul.

### 3.3 Installer les dépendances

```bash
pip install -r requirements.txt
```

Cette commande installe :

| Paquet | Version min | Rôle |
|--------|-------------|------|
| `pycaret` | 3.3.0 | Framework AutoML (entraînement + comparaison de modèles) |
| `streamlit` | 1.30.0 | Application web de prédiction interactive |
| `plotly` | 5.0.0 | Graphiques interactifs (jauge, histogrammes) |
| `pandas` | 2.0.0 | Manipulation des données tabulaires |
| `numpy` | 1.24.0 | Calcul numérique |
| `scikit-learn` | 1.4.0 | Métriques d'évaluation et pipelines |
| `lightgbm` | 4.0.0 | Algorithme de gradient boosting (comparé dans PyCaret) |
| `joblib` | 1.3.0 | Sérialisation des fichiers `.pkl` |
| `gradio` | 4.40.0 | Interface web du chatbot |
| `anthropic` | 0.30.0 | SDK Claude API (pour le chatbot) |
| `huggingface_hub` | 0.23.0 | Téléchargement/upload de modèles sur HF Hub |
| `python-dotenv` | 1.0.0 | Chargement des variables d'environnement depuis `.env` |

> **Durée d'installation** : environ 5–15 minutes selon votre connexion (PyCaret est volumineux).

### 3.4 Configurer les variables d'environnement

```bash
cp .env.example .env
```

Éditez ensuite le fichier `.env` avec un éditeur de texte :

```bash
# Clé API Anthropic — obligatoire pour le chatbot (étape 3)
ANTHROPIC_API_KEY=sk-ant-...votre-clé...

# HuggingFace — optionnel, uniquement pour le déploiement (étape 4)
HF_TOKEN=hf_...votre-token...
HF_MODEL_REPO=

# Port Gradio (optionnel, défaut : 7860)
GRADIO_PORT=7860
```

> **Obtenir une clé Anthropic** : créez un compte sur [https://console.anthropic.com](https://console.anthropic.com),
> puis allez dans *API Keys* → *Create Key*. La clé commence par `sk-ant-`.

---

## 4. Structure du projet

```
honey-purity-ml/
│
├── README.md                  ← Ce guide
├── requirements.txt           ← Dépendances Python
├── .env.example               ← Template des variables d'environnement
├── .env                       ← Vos clés API (NON commité, dans .gitignore)
├── .gitignore                 ← Fichiers exclus de git
│
├── pipeline.py                ← Script d'entraînement ML (à exécuter en premier)
├── app.py                     ← Application Streamlit de prédiction
├── chatbot.py                 ← Chatbot Gradio + Claude API
├── upload_model.py            ← Upload du modèle vers HuggingFace Hub
│
├── honey/
│   └── honey_purity_dataset.csv   ← Dataset brut (247 903 lignes, ~16 MB)
│
└── models/                    ← Généré automatiquement par pipeline.py
    ├── best_model.pkl         ← Pipeline PyCaret sérialisé (~950 MB, git-ignoré)
    └── metadata.pkl           ← Métadonnées (plages de features, métriques, etc.)
```

### Rôle de chaque fichier principal

**`pipeline.py`** — Le cœur du projet. Ce script :
1. Charge et analyse le dataset (`honey/honey_purity_dataset.csv`)
2. Configure PyCaret (normalisation z-score, 3-fold CV, train/test 80/20)
3. Compare 5 algorithmes : LightGBM, Random Forest, Extra Trees, GBR, Ridge
4. Optimise les hyperparamètres du meilleur (Randomized Search, 20 itérations)
5. Évalue sur le jeu de test (20 % retenu)
6. Sauvegarde `models/best_model.pkl` et `models/metadata.pkl`

**`app.py`** — Interface web Streamlit. Charge `best_model.pkl`, affiche 9 sliders pour saisir les mesures physico-chimiques, et retourne la pureté prédite avec une jauge Plotly.

**`chatbot.py`** — Chatbot Gradio. Utilise la Claude API avec le *tool use* : Claude peut appeler la fonction `predire_purete` qui invoque `best_model.pkl` pour analyser un échantillon décrit en langage naturel.

**`upload_model.py`** — Upload one-shot de `best_model.pkl` et `metadata.pkl` vers un dépôt HuggingFace Hub (requis pour déployer `chatbot.py` sur HF Spaces).

---

## 5. Description du dataset

- **Source** : [Honey Purity Dataset — Kaggle](https://www.kaggle.com/datasets/stealthtechnologies/predict-purity-and-price-of-honey)
- **Taille** : 247 903 lignes × 11 colonnes
- **Valeurs manquantes** : aucune
- **Fichier** : `honey/honey_purity_dataset.csv`

### Colonnes

| Colonne | Type | Description |
|---------|------|-------------|
| `CS` | Numérique | Composition en sucres — ratio des sucres présents (les sirops ajoutés modifient ce ratio) |
| `Density` | Numérique | Densité physique (g/cm³) — indicateur de concentration en matières dissoutes |
| `WC` | Numérique | Teneur en eau (*Water Content*, %) — un miel pur doit être < 20 %, au-delà risque de fermentation |
| `pH` | Numérique | Acidité — les miels purs ont un pH entre 3.2 et 4.5 |
| `EC` | Numérique | Conductivité électrique (mS/cm) — liée à la teneur en minéraux et à l'origine florale |
| `F` | Numérique | Fructose — principal sucre du miel naturel ; le rapport F/G révèle les fraudes au sirop |
| `G` | Numérique | Glucose — deuxième sucre majeur, cristallise le miel à basse température |
| `Viscosity` | Numérique | Viscosité (cP) — résistance à l'écoulement, fortement corrélée à la teneur en eau |
| `Pollen_analysis` | Catégoriel | Analyse pollinique — identifie l'origine florale (19 catégories) |
| `Purity` | Numérique | **Variable cible** — score de pureté entre 0 et 1 |
| `Price` | Numérique | Prix — **supprimé** (hors périmètre : fraude, pas valorisation) |

### Distribution de la cible

```
Pureté < 0.70 : ~10 % des échantillons
Pureté 0.70–0.80 : ~15 %
Pureté 0.80–0.90 : ~35 %  ← seuil de classification à 0.80
Pureté 0.90–1.00 : ~40 %
```

---

## 6. Étape 1 — Entraîner le modèle (`pipeline.py`)

> **Durée estimée** : 30–90 minutes selon votre CPU (247 k lignes × 3-fold CV × 5 modèles)

### Commande

```bash
conda activate honey_ml
python pipeline.py
```

### Ce que le script fait (étape par étape)

#### Étape 1 — Analyse exploratoire
- Affiche les dimensions, statistiques descriptives, distribution de la pureté
- Compte les échantillons adultérés (pureté < 0.80)
- Affiche les 19 catégories de pollen

#### Étape 2 — Préparation
- Supprime la colonne `Price` (non pertinente pour la détection de fraude)
- Calcule les plages (min/max/mean/std) de chaque feature numérique pour les sliders Streamlit
- Extrait les 19 classes de pollen pour le selectbox Streamlit

#### Étape 3 — Configuration PyCaret
```python
setup(
    data=df_ml,
    target='Purity',
    session_id=42,                          # reproductibilité
    categorical_features=['Pollen_analysis'],
    normalize=True,
    normalize_method='zscore',
    train_size=0.8,
    fold=3,
)
```

#### Étape 4 — Comparaison des modèles (3-fold CV)
Cinq algorithmes sont évalués et classés par R² décroissant :
- `lightgbm` — LightGBM Regressor
- `rf` — Random Forest Regressor
- `et` — Extra Trees Regressor
- `gbr` — Gradient Boosting Regressor
- `ridge` — Ridge Regression

#### Étape 5 — Optimisation des hyperparamètres
Randomized Search (20 itérations) sur le meilleur algorithme, en maximisant R².

#### Étape 6 — Évaluation sur le jeu de test (20 %)
Affiche R², MAE, RMSE, et le rapport de classification binaire (seuil = 0.80).

#### Étape 7 — Finalisation et sauvegarde
- `finalize_model` : ré-entraîne sur 100 % des données
- Sauvegarde `models/best_model.pkl` (pipeline complet PyCaret)
- Sauvegarde `models/metadata.pkl` (plages, classes, métriques, importances)

### Sortie console attendue (résumé)

```
═══════════════════════════════════════════════════════════════
  PIPELINE TERMINÉ AVEC SUCCÈS
  Meilleur algorithme : RandomForestRegressor
  R² = 0.9659  |  MAE = 0.0161  |  RMSE = 0.0257
═══════════════════════════════════════════════════════════════
```

---

## 7. Étape 2 — Lancer l'application Streamlit (`app.py`)

> **Prérequis** : avoir exécuté `pipeline.py` (les fichiers `models/` doivent exister)

### Commande

```bash
conda activate honey_ml
streamlit run app.py
```

L'application s'ouvre automatiquement dans votre navigateur à l'adresse `http://localhost:8501`.

### Utilisation

1. **Barre latérale** — Ajustez les 9 sliders correspondant aux mesures physico-chimiques de votre échantillon de miel, et sélectionnez l'origine pollinique dans le menu déroulant.

2. **Onglet "Prédiction"** — Affiche :
   - Une jauge Plotly avec le score de pureté en pourcentage
   - Le verdict **MIEL PUR** (vert) ou **MIEL ADULTÉRÉ** (rouge)
   - La distance au seuil de 80 %
   - Un tableau récapitulatif des paramètres saisis

3. **Onglet "À propos du modèle"** — Affiche :
   - Les métriques du modèle (R², MAE, RMSE)
   - Le graphique d'importance des variables
   - Le tableau de comparaison de tous les modèles testés
   - La description détaillée des 9 variables physico-chimiques

### Interprétation de la jauge

```
0 %         50 %        80 %           100 %
|___________|___________|_______________|
  ROUGE (adultéré)    ^    VERT (pur)
                   Seuil
```

La ligne orange verticale matérialise le seuil de classification à 80 %.

---

## 8. Étape 3 — Lancer le chatbot IA (`chatbot.py`)

> **Prérequis** :
> - `ANTHROPIC_API_KEY` renseignée dans `.env`
> - `models/best_model.pkl` et `models/metadata.pkl` présents

### Commande

```bash
conda activate honey_ml
python chatbot.py
```

Le chatbot démarre sur `http://localhost:7860`.

### Fonctionnement interne

Le chatbot utilise le **tool use** de Claude. Quand l'utilisateur décrit un échantillon en langage naturel, Claude appelle automatiquement la fonction `predire_purete` qui :
1. Construit un DataFrame pandas avec les valeurs extraites
2. Appelle `best_model.predict()` pour obtenir le score de pureté
3. Retourne le verdict formaté à Claude

Claude interprète ensuite le résultat et répond en langage naturel.

### Exemples de questions

```
"Mon miel a une densité de 1.42, un pH de 3.8 et une teneur en eau de 17 %. Est-il pur ?"

"Que signifie un CS élevé dans l'analyse d'un miel ?"

"Analysez ce miel : CS=5.2, Density=1.45, WC=18, pH=3.9, EC=0.8, F=38, G=30, Viscosity=4500, Pollen=Acacia"
```

### Variables d'environnement du chatbot

| Variable | Obligatoire | Description |
|----------|-------------|-------------|
| `ANTHROPIC_API_KEY` | **Oui** | Clé API Claude |
| `HF_MODEL_REPO` | Non | Dépôt HF si le modèle n'est pas local |
| `GRADIO_PORT` | Non | Port d'écoute (défaut : 7860) |

---

## 9. Étape 4 (optionnel) — Déployer sur HuggingFace Spaces

Cette étape permet de rendre le chatbot accessible publiquement sur HuggingFace Spaces.

### 9.1 Créer un compte HuggingFace

Allez sur [https://huggingface.co](https://huggingface.co) et créez un compte gratuit.

### 9.2 Obtenir un token HuggingFace

Dans *Settings → Access Tokens → New token* (rôle : **write**). Copiez-le dans votre `.env` :

```
HF_TOKEN=hf_...votre-token...
```

### 9.3 Uploader le modèle

```bash
conda activate honey_ml
python upload_model.py
```

Ce script crée automatiquement un dépôt `votre_username/honey-purity-model` sur HuggingFace Hub et y uploade `best_model.pkl` (~950 MB) et `metadata.pkl`. À la fin, copiez la valeur `HF_MODEL_REPO` affichée dans votre `.env`.

### 9.4 Créer un HuggingFace Space

1. Sur HuggingFace, cliquez *New Space* → type **Gradio**
2. Déposez-y `chatbot.py` et `requirements.txt`
3. Dans *Settings → Repository secrets*, ajoutez :
   - `ANTHROPIC_API_KEY` (votre clé Anthropic)
   - `HF_MODEL_REPO` (ex : `votre_username/honey-purity-model`)

---

## 10. Résultats attendus

### Métriques de régression (jeu de test, 20 % = ~49 581 échantillons)

| Métrique | Valeur |
|----------|--------|
| **R²** | **0.9659** |
| **MAE** | **0.0161** |
| **RMSE** | **0.0257** |

> **Interprétation** : le modèle explique 96.6 % de la variance de la pureté ; en moyenne, l'erreur de prédiction est seulement de ±0.016 point de pureté.

### Métriques de classification (seuil = 0.80)

| Classe | Précision | Rappel | F1 |
|--------|-----------|--------|----|
| Adultéré (< 0.80) | ~0.98 | ~0.96 | ~0.97 |
| Pur (≥ 0.80) | ~0.98 | ~0.99 | ~0.98 |
| **Exactitude globale** | | | **~98 %** |

### Matrice de confusion (jeu de test)

```
                  Prédit Adultéré   Prédit Pur
Réel Adultéré         17 361            425    ← Faux positifs (critiques)
Réel Pur                 684         31 111
```

> **Note** : dans un contexte de fraude, les **faux positifs** (miel adultéré classé comme pur) sont l'erreur la plus grave. Avec 425 FP sur ~49 k échantillons, le taux reste < 1 %.

### Comparaison des 5 modèles (CV 3-fold, trié par R²)

| Modèle | R² (CV) | MAE (CV) | RMSE (CV) |
|--------|---------|----------|-----------|
| **Random Forest** | **0.9807** | **0.0133** | **0.0197** |
| Extra Trees | ~0.978 | ~0.014 | ~0.021 |
| LightGBM | ~0.975 | ~0.015 | ~0.022 |
| GBR | ~0.970 | ~0.017 | ~0.024 |
| Ridge | ~0.850 | ~0.035 | ~0.055 |

### Importance des variables (Random Forest)

| Variable | Importance |
|----------|-----------|
| **CS** (composition en sucres) | ~47 % |
| **pH** | ~20 % |
| **Density** | ~18 % |
| **WC** (teneur en eau) | ~12 % |
| Autres (EC, F, G, Viscosity, Pollen) | < 3 % |

> `CS`, `pH`, `Density` et `WC` expliquent à eux seuls ~97 % de l'importance prédictive.

### Hyperparamètres optimisés du Random Forest

```python
n_estimators = 200
max_depth = 25
min_samples_split = 2
max_features = 'sqrt'
```

---

## 11. Variables physico-chimiques

Tableau de référence complet des valeurs typiques pour un miel pur :

| Variable | Plage typique (pur) | Impact sur la fraude |
|----------|---------------------|----------------------|
| `CS` | 1–10 | Les sirops de sucre modifient fortement ce ratio |
| `Density` | 1.38–1.45 g/cm³ | Les sirops diluent le miel et diminuent la densité |
| `WC` | 15–20 % | L'eau ajoutée augmente la teneur en eau |
| `pH` | 3.2–4.5 | Les sirops industriels élèvent le pH |
| `EC` | 0.1–0.8 mS/cm | Faible pour les miels légers (acacia), élevée pour les miels sombres (châtaignier) |
| `F` | 38–45 g/100g | Le sirop de maïs haute fructose augmente F artificiellement |
| `G` | 25–35 g/100g | Rapport F/G anormal révèle l'ajout de sirop |
| `Viscosity` | 2 000–10 000 cP | L'excès d'eau réduit fortement la viscosité |
| `Pollen_analysis` | 19 origines | Difficile à falsifier ; origine vérifiable |

---

## 12. Dépannage

### `ModuleNotFoundError: No module named 'pycaret'`

Vérifiez que l'environnement conda est activé :
```bash
conda activate honey_ml
pip install -r requirements.txt
```

### `FileNotFoundError: models/best_model.pkl`

Le modèle n'a pas encore été entraîné. Exécutez d'abord :
```bash
python pipeline.py
```

### `AuthenticationError: ANTHROPIC_API_KEY`

Vérifiez que votre clé est correctement renseignée dans `.env` et qu'elle commence par `sk-ant-`. Testez avec :
```bash
python -c "import os; from dotenv import load_dotenv; load_dotenv(); print(os.getenv('ANTHROPIC_API_KEY', 'Non définie')[:20])"
```

### Le pipeline est très lent

PyCaret entraîne 5 modèles en 3-fold CV sur 247 k lignes. Pour accélérer :
- Réduisez `fold=2` dans `pipeline.py` (ligne ~99)
- Réduisez `n_iter=10` dans `tune_model` (ligne ~147)
- Ou testez avec un sous-ensemble : `df_ml = df_ml.sample(50_000, random_state=42)`

### Erreur de version de scikit-learn lors du chargement du modèle

Le fichier `best_model.pkl` est sérialisé avec la version de scikit-learn utilisée lors de l'entraînement. Si vous changez d'environnement, régénérez le modèle avec :
```bash
python pipeline.py
```

### Port déjà utilisé pour Streamlit ou Gradio

```bash
# Streamlit sur un autre port
streamlit run app.py --server.port 8502

# Gradio : modifiez GRADIO_PORT dans .env
GRADIO_PORT=7861
```

---

*Projet académique — Master S2 Machine Learning | Anass Dabibe & Hassan El Hadi*
