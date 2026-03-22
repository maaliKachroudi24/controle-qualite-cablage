
import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np

# ── Configuration de la page ──
st.set_page_config(
    page_title="Contrôle Qualité Câblage",
    page_icon="🔍",
    layout="centered"
)

st.title("Système de contrôle qualité — Câblage industriel")
st.markdown("Chargez une image de câble pour détecter automatiquement les défauts.")
st.divider()

# ── Charger le modèle ──
CLASSES = ["OK", "fissure", "mauvais_positionnement", "non_conforme"]
COULEURS = {"OK": "green", "fissure": "red",
            "mauvais_positionnement": "orange", "non_conforme": "red"}

@st.cache_resource
def charger_modele():
    model = models.efficientnet_b0(pretrained=False)
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3, inplace=True),
        nn.Linear(model.classifier[1].in_features, len(CLASSES))
    )
    model.load_state_dict(
        torch.load("meilleur_modele.pt", map_location="cpu")
    )
    model.eval()
    return model

model = charger_modele()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# ── Interface ──
fichier = st.file_uploader(
    "Charger une image (JPG ou PNG)",
    type=["jpg", "jpeg", "png"]
)

if fichier is not None:
    image = Image.open(fichier).convert("RGB")

    col1, col2 = st.columns(2)

    with col1:
        st.image(image, caption="Image chargée", use_container_width=True)
    with col2:
        # Prédiction
        tensor = transform(image).unsqueeze(0)
        with torch.no_grad():
            output = model(tensor)
            probas = torch.softmax(output, dim=1)[0]
            pred_idx = torch.argmax(probas).item()
            pred_label = CLASSES[pred_idx]
            confiance = probas[pred_idx].item() * 100

        st.markdown("### Résultat")

        if pred_label == "OK":
            st.success(f"CONFORME — {confiance:.1f}%")
        else:
            st.error(f"DÉFAUT DÉTECTÉ — {confiance:.1f}%")
            st.markdown(f"**Type de défaut : `{pred_label}`**")

        st.markdown("### Confiance par classe")
        for i, classe in enumerate(CLASSES):
            st.progress(
                int(probas[i].item() * 100),
                text=f"{classe} : {probas[i].item()*100:.1f}%"
            )

    st.divider()
    st.caption("Projet PFE — Détection de défauts par CNN (EfficientNet-B0)")
