# LeafGuard web app.   Run with:  streamlit run app.py
# Needs models/leafguard_svm.joblib from 02_train_evaluate.py

import numpy as np
import streamlit as st
from PIL import Image

from leafguard.features import IMG_SIZE
from leafguard.predict import NOT_SURE_THRESHOLD, diagnose, explain, load_model, load_treatments, pretty_name

st.set_page_config(page_title="LeafGuard", page_icon="🌿")


@st.cache_resource
def get_model():
    return load_model(), load_treatments()


st.title("LeafGuard")
st.write("Upload a photo of one leaf. LeafGuard gives the most likely disease, two other possibilities, "
         "and first-aid tips. It is a study project: always check with a local agricultural expert.")

photo = st.file_uploader("Leaf photo", type=["jpg", "jpeg", "png"])
if photo is not None:
    bundle, treatments = get_model()
    result = diagnose(photo, bundle, treatments)
    col1, col2 = st.columns(2)

    with col1:
        st.image(result["image"], caption="Your photo (resized)", use_container_width=True)

    with col2:
        best = result["top3"][0]
        crop, disease = pretty_name(best["class"])
        if result["not_sure"]:
            st.warning(f"Not sure (confidence {best['confidence']:.0%}, below {NOT_SURE_THRESHOLD:.0%}). "
                       "Please ask a plant expert.")
        elif result["healthy"]:
            st.success(f"{crop}: looks healthy ({best['confidence']:.0%})")
        else:
            st.error(f"{crop}: {disease} ({best['confidence']:.0%})")
        st.write("**Top 3 answers**")
        for i, r in enumerate(result["top3"], 1):
            c, d = pretty_name(r["class"])
            st.write(f"{i}. {c}: {d}")
            st.progress(min(1.0, r["confidence"]))

    st.subheader("Which part of the leaf decided it")
    with st.spinner("Checking each part of the leaf..."):
        heat = explain(result["image"], bundle, result["label_index"])
    heat_big = np.kron(heat, np.ones((IMG_SIZE // heat.shape[0], IMG_SIZE // heat.shape[1])))
    overlay = result["image"].copy()
    overlay[..., 0] = np.clip(overlay[..., 0] * 0.6 + heat_big * 0.8, 0, 1)
    overlay[..., 1] *= 1 - 0.5 * heat_big
    overlay[..., 2] *= 1 - 0.5 * heat_big
    st.image(Image.fromarray((overlay * 255).astype(np.uint8)), caption="Red = parts that changed the answer most",
             width=320)

    if result["advice"] and not result["not_sure"]:
        a = result["advice"]
        st.subheader(f"What to do: {a['name']}")
        st.caption(f"Cause: {a['cause']}")
        for tip in a["tips"]:
            st.write(f"- {tip}")
        st.info("Before using any pesticide, check with your local agricultural extension service.")
