#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Chatbot expert miel — Gradio + Claude API + modèle RandomForest ML
Auteurs : Anass Dabibe & Hassan El Hadi — Master S2 Machine Learning
"""

import json
import os
import warnings

import gradio as gr
import joblib
import numpy as np
import pandas as pd
from anthropic import Anthropic

warnings.filterwarnings("ignore")

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# ── Configuration ──────────────────────────────────────────────────────────────
BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
DOSSIER_MODELES = os.path.join(BASE_DIR, "models")
MODEL_CLAUDE    = "claude-haiku-4-5"
SEUIL_DEFAUT    = 0.80

# ── Chargement du modèle ML ───────────────────────────────────────────────────
def _telecharger_depuis_hf() -> None:
    hf_repo = os.getenv("HF_MODEL_REPO", "")
    if not hf_repo:
        return
    from huggingface_hub import hf_hub_download
    os.makedirs(DOSSIER_MODELES, exist_ok=True)
    for fname in ("best_model.pkl", "metadata.pkl"):
        hf_hub_download(repo_id=hf_repo, filename=fname, local_dir=DOSSIER_MODELES)


def _charger_ressources():
    if not os.path.exists(os.path.join(DOSSIER_MODELES, "best_model.pkl")):
        _telecharger_depuis_hf()
    from pycaret.regression import load_model
    modele = load_model(os.path.join(DOSSIER_MODELES, "best_model"), verbose=False)
    meta   = joblib.load(os.path.join(DOSSIER_MODELES, "metadata.pkl"))
    return modele, meta


# Valeurs de repli quand le modèle n'est pas disponible
_RANGES_DEFAUT = {
    "CS":        {"min": 1.0,    "max": 10.0,    "mean": 5.5},
    "Density":   {"min": 1.21,   "max": 1.86,    "mean": 1.536},
    "WC":        {"min": 12.0,   "max": 25.0,    "mean": 18.5},
    "pH":        {"min": 2.5,    "max": 7.5,     "mean": 5.0},
    "EC":        {"min": 0.7,    "max": 0.9,     "mean": 0.8},
    "F":         {"min": 20.0,   "max": 50.0,    "mean": 35.0},
    "G":         {"min": 20.0,   "max": 45.0,    "mean": 32.5},
    "Viscosity": {"min": 1500.0, "max": 10000.0, "mean": 5753.0},
}
_POLLEN_DEFAUT = [
    "Acacia", "Alfalfa", "Avocado", "Blueberry", "Borage",
    "Buckwheat", "Chestnut", "Clover", "Eucalyptus", "Heather",
    "Lavender", "Manuka", "Orange Blossom", "Rosemary", "Sage",
    "Sunflower", "Thyme", "Tupelo", "Wildflower",
]

try:
    _modele, _meta    = _charger_ressources()
    SEUIL             = _meta["seuil_purete"]
    CLASSES_POLLEN    = _meta["classes_pollen"]
    RANGES            = _meta["ranges_features"]
    MODELE_DISPONIBLE = True
except Exception as _err:
    print(f"[chatbot] Modèle ML non disponible : {_err}")
    _modele           = None
    SEUIL             = SEUIL_DEFAUT
    CLASSES_POLLEN    = _POLLEN_DEFAUT
    RANGES            = _RANGES_DEFAUT
    MODELE_DISPONIBLE = False

# ── Outil ML appelé par Claude ─────────────────────────────────────────────────
def _analyser_miel(inputs: dict) -> dict:
    """Prédit la pureté d'un échantillon de miel via le modèle RandomForest."""
    if not MODELE_DISPONIBLE:
        return {"erreur": "Modèle ML indisponible. Exécutez pipeline.py d'abord."}

    entree = pd.DataFrame([{
        "CS":              float(inputs["CS"]),
        "Density":         float(inputs["Density"]),
        "WC":              float(inputs["WC"]),
        "pH":              float(inputs["pH"]),
        "EC":              float(inputs["EC"]),
        "F":               float(inputs["F"]),
        "G":               float(inputs["G"]),
        "Viscosity":       float(inputs["Viscosity"]),
        "Pollen_analysis": inputs["Pollen_analysis"],
    }])

    valeur_brute = _modele.predict(entree)[0]
    purete       = float(np.clip(valeur_brute, 0.0, 1.0))
    est_pur      = purete >= SEUIL

    alertes = []
    if float(inputs["CS"]) > 8.0:
        alertes.append("CS > 8 — indicateur probable d'ajout de sirop")
    if not (3.2 <= float(inputs["pH"]) <= 4.5):
        alertes.append(f"pH hors plage normale (3.2–4.5) : valeur = {inputs['pH']}")
    if float(inputs["WC"]) > 20.0:
        alertes.append(f"Teneur en eau trop élevée ({inputs['WC']}%) — risque de fermentation")
    if float(inputs["Density"]) < 1.35:
        alertes.append(f"Densité faible ({inputs['Density']} g/cm³) — possible dilution")

    return {
        "purete_score":         round(purete, 4),
        "purete_pourcentage":   f"{purete:.1%}",
        "verdict":              "PUR ✅" if est_pur else "ADULTÉRÉ ❌",
        "distance_au_seuil":    round(purete - SEUIL, 4),
        "alertes":              alertes,
        "seuil_classification": SEUIL,
        "modele_info":          "RandomForestRegressor · R²=0.9659 · MAE=0.0161 · 98% précision",
    }


# ── Définition de l'outil pour Claude ─────────────────────────────────────────
OUTILS_CLAUDE = [
    {
        "name": "analyser_miel",
        "description": (
            "Prédit la pureté d'un échantillon de miel à partir de ses mesures "
            "physico-chimiques via un RandomForestRegressor entraîné sur 247 903 échantillons "
            "(R²=0.9659, précision de classification 98%). "
            "Utiliser cet outil dès que l'utilisateur fournit des valeurs de mesures de miel, "
            "même de façon informelle ou partielle."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "CS":       {"type": "number", "description": "Composition en sucres (plage typique : 1.0–10.0)"},
                "Density":  {"type": "number", "description": "Densité g/cm³ (1.21–1.86)"},
                "WC":       {"type": "number", "description": "Teneur en eau % (12–25, idéal < 20)"},
                "pH":       {"type": "number", "description": "pH (2.5–7.5 ; miel pur : 3.2–4.5)"},
                "EC":       {"type": "number", "description": "Conductivité électrique mS/cm (0.7–0.9)"},
                "F":        {"type": "number", "description": "Fructose % (20–50)"},
                "G":        {"type": "number", "description": "Glucose % (20–45)"},
                "Viscosity":{"type": "number", "description": "Viscosité en cP (1500–10000)"},
                "Pollen_analysis": {
                    "type": "string",
                    "description": "Origine florale dominante identifiée par analyse pollinique.",
                    "enum": CLASSES_POLLEN,
                },
            },
            "required": ["CS", "Density", "WC", "pH", "EC", "F", "G", "Viscosity", "Pollen_analysis"],
        },
    }
]

# ── Prompt système ─────────────────────────────────────────────────────────────
PROMPT_SYSTEME = f"""Tu es un expert en analyse physico-chimique du miel et en détection de fraude alimentaire. \
Tu travailles avec un modèle de Machine Learning (RandomForestRegressor) entraîné sur 247 903 échantillons du \
dataset Honey Purity (Kaggle) :
- R² = 0.9659, MAE = 0.0161 (précision ±1.61% de pureté)
- Précision de classification (seuil {SEUIL:.0%}) : 98%
- Faux positifs (adultéré classifié pur) : 425 sur 49 581 tests — erreur critique à minimiser

Importances des variables prédictives :
1. CS (composition en sucres) : 47 % — variable la plus discriminante
2. pH : 20 %
3. Densité : 18 %
4. Teneur en eau WC : 12 %
Ces 4 variables concentrent ~97 % du pouvoir prédictif.

RÈGLE PRINCIPALE : Quand l'utilisateur fournit des mesures physico-chimiques (même partielles ou \
formulées informellement), utilise TOUJOURS l'outil analyser_miel pour obtenir la prédiction \
du modèle ML. Ensuite, interprète scientifiquement le résultat :
1. Verdict clair (pur ou adultéré) avec le score de pureté
2. Analyse des variables anormales par rapport aux plages typiques
3. Adulterants potentiels (sirop de maïs, de riz, sucre inverti, sirop de glucose-fructose…)
4. Recommandations d'analyses complémentaires si utile

Pour les questions générales sur le miel, la fraude alimentaire ou les méthodes d'analyse, \
réponds directement sans outil.

Réponds toujours en français. Sois scientifiquement rigoureux et accessible."""

# ── Client Anthropic ───────────────────────────────────────────────────────────
_client = Anthropic()


# ── Générateur de réponse streaming avec tool use ─────────────────────────────
def chat_stream(message: str, history: list):
    """Générateur de réponse pour le chatbot.

    Args:
        message:  Message courant de l'utilisateur.
        history:  Historique au format [{"role": ..., "content": ...}].

    Yields:
        Texte accumulé de la réponse (partielle puis finale).
    """
    api_key = os.getenv("ANTHROPIC_API_KEY", "")
    if not api_key:
        yield "❌ **Clé API Anthropic manquante.**\n\nDéfinissez `ANTHROPIC_API_KEY` dans votre environnement ou dans un fichier `.env`."
        return

    messages = [{"role": m["role"], "content": m["content"]}
                for m in history if m.get("content")] + [{"role": "user", "content": message}]
    texte_accumulee = ""

    for _iteration in range(5):
        try:
            with _client.messages.stream(
                model=MODEL_CLAUDE,
                max_tokens=2048,
                system=PROMPT_SYSTEME,
                tools=OUTILS_CLAUDE,
                messages=messages,
            ) as stream:
                for chunk in stream.text_stream:
                    texte_accumulee += chunk
                    yield texte_accumulee

                message_final = stream.get_final_message()

        except Exception as err:
            yield texte_accumulee + f"\n\n❌ Erreur API : {err}"
            return

        if message_final.stop_reason != "tool_use":
            break

        # Sérialisation du message assistant + exécution des outils
        contenu_assistant = []
        resultats_outils  = []

        for bloc in message_final.content:
            if bloc.type == "text":
                contenu_assistant.append({"type": "text", "text": bloc.text})
            elif bloc.type == "tool_use":
                contenu_assistant.append({
                    "type": "tool_use",
                    "id":   bloc.id,
                    "name": bloc.name,
                    "input": dict(bloc.input),
                })
                resultat = _analyser_miel(bloc.input)
                resultats_outils.append({
                    "type":        "tool_result",
                    "tool_use_id": bloc.id,
                    "content":     json.dumps(resultat, ensure_ascii=False),
                })

        messages.append({"role": "assistant", "content": contenu_assistant})
        messages.append({"role": "user",      "content": resultats_outils})

        # Indicateur visuel pendant le traitement ML
        indicateur = "\n\n*🔬 Analyse du modèle ML en cours...*\n\n"
        texte_accumulee = texte_accumulee + indicateur if texte_accumulee else indicateur
        yield texte_accumulee


# ── Helpers interface ──────────────────────────────────────────────────────────
def _creer_slider(label: str, cle: str, step: float = 0.01) -> gr.Slider:
    r = RANGES[cle]
    return gr.Slider(
        minimum=float(r["min"]),
        maximum=float(r["max"]),
        value=float(r["mean"]),
        label=label,
        step=step,
        interactive=True,
    )


def _formater_injection(cs, density, wc, ph, ec, f, g, visc, pollen) -> str:
    return (
        f"Analysez cet échantillon de miel : "
        f"CS={cs:.3f}, Densité={density:.3f} g/cm³, WC={wc:.1f}%, pH={ph:.3f}, "
        f"EC={ec:.3f} mS/cm, F={f:.1f}, G={g:.1f}, Viscosité={visc:.0f} cP, "
        f"Pollen={pollen}"
    )


# ── Construction de l'interface Gradio ────────────────────────────────────────
EXEMPLES = [
    "Qu'est-ce que la composition en sucres (CS) révèle sur la qualité du miel ?",
    "Quels sont les adulterants les plus courants dans le miel industriel ?",
    "Mon miel a CS=8.5, pH=3.9, Densité=1.45, WC=19, EC=0.8, F=42, G=35, Viscosité=6000, Pollen=Lavender",
    "Pourquoi le pH est-il un indicateur important pour détecter la fraude au miel ?",
]

CSS = """
.gradio-container { max-width: 1400px !important; margin: 0 auto; }
.chat-col { min-height: 600px; }
footer { display: none !important; }
#chatbot { border-radius: 12px; }
"""


def construire_demo() -> gr.Blocks:
    with gr.Blocks(
        title="🍯 Expert Miel IA",
        theme=gr.themes.Soft(primary_hue="amber", secondary_hue="orange"),
        css=CSS,
    ) as demo:

        # En-tête
        gr.HTML("""
        <div style="text-align:center; padding:18px 0 10px 0; border-bottom:1px solid #e5e5e5; margin-bottom:12px;">
            <h1 style="font-size:2.1em; margin:0; color:#B8860B; font-weight:700;">
                🍯 Expert Miel IA
            </h1>
            <p style="color:#666; margin:6px 0 0 0; font-size:1.05em;">
                Chatbot expert en détection de fraude alimentaire ·
                <strong>RandomForest R²=0.9659</strong> · 247 903 échantillons
            </p>
        </div>
        """)

        with gr.Row(equal_height=False):

            # ── Colonne principale : Chat ──────────────────────────────────
            with gr.Column(scale=3, elem_classes=["chat-col"]):

                chatbot_ui = gr.Chatbot(
                    label="Conversation",
                    height=470,
                    render_markdown=True,
                    elem_id="chatbot",
                    show_label=False,
                )

                with gr.Row():
                    msg_input = gr.Textbox(
                        placeholder="Posez une question ou décrivez votre échantillon de miel...",
                        show_label=False,
                        scale=6,
                        container=False,
                        autofocus=True,
                    )
                    send_btn  = gr.Button("Envoyer →", variant="primary", scale=1, min_width=110)
                    clear_btn = gr.Button("🗑️ Vider",  variant="secondary", scale=1, min_width=90)

                gr.Examples(
                    examples=EXEMPLES,
                    inputs=msg_input,
                    label="Questions / exemples",
                )

            # ── Colonne latérale : Saisie rapide ──────────────────────────
            with gr.Column(scale=1, min_width=290):
                gr.Markdown("### 📐 Saisie rapide des mesures")

                cs_s   = _creer_slider("CS — Composition sucres",     "CS",        step=0.01)
                dens_s = _creer_slider("Densité (g/cm³)",              "Density",   step=0.001)
                wc_s   = _creer_slider("WC — Teneur en eau (%)",       "WC",        step=0.1)
                ph_s   = _creer_slider("pH",                           "pH",        step=0.01)
                ec_s   = _creer_slider("EC — Conductivité (mS/cm)",    "EC",        step=0.001)
                f_s    = _creer_slider("F — Fructose",                 "F",         step=0.1)
                g_s    = _creer_slider("G — Glucose",                  "G",         step=0.1)
                visc_s = _creer_slider("Viscosité (cP)",               "Viscosity", step=10.0)

                pollen_s = gr.Dropdown(
                    choices=CLASSES_POLLEN,
                    value=CLASSES_POLLEN[0],
                    label="🌸 Analyse pollinique",
                    interactive=True,
                )

                inject_btn = gr.Button(
                    "💬 Analyser via le chatbot",
                    variant="secondary",
                    size="lg",
                )

                gr.Markdown(f"""---
**Importances prédictives :**
| Variable | Importance |
|---|---|
| CS (sucres) | **47 %** |
| pH | 20 % |
| Densité | 18 % |
| WC (eau) | 12 % |

*Seuil pureté : ≥ {SEUIL:.0%}*
*Modèle : RandomForest · 98% précision*
""")

        # ── Logique des événements ─────────────────────────────────────────
        def _etape_utilisateur(message: str, history: list):
            """Ajoute le message utilisateur à l'historique et vide l'input."""
            return "", history + [{"role": "user", "content": message}]

        def _etape_bot(history: list):
            """Génère et stream la réponse du bot."""
            if not history or history[-1].get("role") != "user":
                yield history
                return

            dernier_msg    = history[-1]["content"]
            historique_ant = history[:-1]  # déjà au format Anthropic

            history = history + [{"role": "assistant", "content": ""}]

            for chunk in chat_stream(dernier_msg, historique_ant):
                history[-1]["content"] = chunk
                yield history

        def _injecter_mesures(cs, density, wc, ph, ec, f, g, visc, pollen) -> str:
            return _formater_injection(cs, density, wc, ph, ec, f, g, visc, pollen)

        # Soumission via Entrée ou bouton Envoyer
        submit_seq = (
            msg_input.submit(_etape_utilisateur, [msg_input, chatbot_ui], [msg_input, chatbot_ui])
            .then(_etape_bot, chatbot_ui, chatbot_ui)
        )
        send_btn.click(_etape_utilisateur, [msg_input, chatbot_ui], [msg_input, chatbot_ui]).then(
            _etape_bot, chatbot_ui, chatbot_ui
        )

        # Vider la conversation
        clear_btn.click(lambda: [], None, chatbot_ui)

        # Injection des mesures depuis les sliders
        inject_btn.click(
            fn=_injecter_mesures,
            inputs=[cs_s, dens_s, wc_s, ph_s, ec_s, f_s, g_s, visc_s, pollen_s],
            outputs=msg_input,
        )

    return demo


# ── Point d'entrée ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app = construire_demo()
    app.launch(
        server_name="0.0.0.0",
        server_port=int(os.getenv("GRADIO_PORT", "7860")),
        share=False,
    )
