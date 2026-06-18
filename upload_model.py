#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script one-shot : upload du modèle ML vers HuggingFace Hub.
À exécuter une seule fois avant le déploiement sur HF Spaces.

Usage :
    conda run -n python_3_11_13 python upload_model.py
"""
import os
import sys

BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
DOSSIER_MODELES = os.path.join(BASE_DIR, "models")


def main():
    try:
        from huggingface_hub import HfApi, login
    except ImportError:
        print("Installez huggingface_hub : pip install huggingface-hub")
        sys.exit(1)

    # Authentification (nécessite HF_TOKEN ou huggingface-cli login)
    hf_token = os.getenv("HF_TOKEN", "")
    if hf_token:
        login(token=hf_token)

    api      = HfApi()
    username = api.whoami()["name"]
    repo_id  = f"{username}/honey-purity-model"

    print(f"→ Création du dépôt : {repo_id}")
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=False)

    for fname in ("best_model.pkl", "metadata.pkl"):
        filepath = os.path.join(DOSSIER_MODELES, fname)
        if not os.path.exists(filepath):
            print(f"  AVERTISSEMENT : {fname} introuvable dans {DOSSIER_MODELES}")
            continue
        taille_mb = os.path.getsize(filepath) / 1_048_576
        print(f"  Upload {fname} ({taille_mb:.0f} MB)...")
        api.upload_file(
            path_or_fileobj=filepath,
            path_in_repo=fname,
            repo_id=repo_id,
            repo_type="model",
        )
        print(f"    ✓ {fname} uploadé")

    print(f"\n✅ Modèle disponible : https://huggingface.co/{repo_id}")
    print(f"   Définissez HF_MODEL_REPO={repo_id} dans votre .env ou vos secrets HF Spaces")


if __name__ == "__main__":
    main()
