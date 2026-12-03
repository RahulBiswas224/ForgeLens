"""ForgeLens dashboard (Streamlit).

Run from the repository root:
    streamlit run app.py

Upload an image, pick a mode and read the verdict, the heatmap and the
forensic maps. If models/best.pt does not exist yet the app still works,
using the classical modules only.
"""
import time

import numpy as np
import pandas as pd
import streamlit as st

from forgelens import config
from forgelens.evaluation import DEGRADATIONS
from forgelens.fusion import fuse, threshold_for
from forgelens.metadata import read_metadata
from forgelens.pipeline import ForgeLensPipeline
from forgelens.report import build_report
from forgelens.utils import open_image

st.set_page_config(page_title="ForgeLens", layout="wide")


@st.cache_resource
def load_pipeline(model_path, model_mtime, fusion_mtime):
    # The mtime arguments are only there so the cache refreshes after retraining.
    return ForgeLensPipeline(model_path=model_path)


def mtime(path):
    return path.stat().st_mtime if path.exists() else 0.0


pipe = load_pipeline(str(config.DEFAULT_MODEL_PATH), mtime(config.DEFAULT_MODEL_PATH),
                     mtime(config.FUSION_PATH))

# ---------------------------------------------------------------- sidebar
st.sidebar.title("ForgeLens")
st.sidebar.caption("Image forgery detection, Phase 1 prototype")

upload = st.sidebar.file_uploader("Upload an image", type=list(config.ALLOWED_EXTENSIONS))

modes = ["fusion", "cnn", "classical"] if pipe.has_cnn else ["classical"]
mode = st.sidebar.radio("Detection mode", modes,
                        help="Fusion combines the classical modules with the CNN.")
if not pipe.has_cnn:
    st.sidebar.warning("No trained CNN found in models/best.pt, so only the classical modules run.")

tuned = threshold_for(pipe.settings, mode)
use_tuned = st.sidebar.checkbox(f"Use tuned threshold ({tuned:.2f})", value=True,
                                help="The value chosen on the validation set by tune_fusion.py.")
threshold = tuned if use_tuned else st.sidebar.slider("Sensitivity threshold", 0.0, 1.0, float(tuned), 0.01)

run = st.sidebar.button("Analyze image", type="primary", width="stretch")

# ---------------------------------------------------------------- analysis
if upload is not None and upload.size > config.MAX_UPLOAD_MB * 1024 * 1024:
    st.error(f"That file is larger than {config.MAX_UPLOAD_MB} MB. Please upload a smaller one.")
    upload = None

if run and upload is not None:
    data = upload.getvalue()
    try:
        img = open_image(data)
    except ValueError as exc:
        st.error(str(exc))
    else:
        with st.spinner("Analysing..."):
            result = pipe.analyze(img, mode=mode, threshold=threshold)
        st.session_state["run"] = {"result": result, "name": upload.name, "data": data,
                                   "image": img, "mode": mode}
elif run:
    st.sidebar.info("Upload an image first.")

st.title("ForgeLens")
saved = st.session_state.get("run")
if saved is None:
    st.info("Upload an image in the sidebar and click **Analyze image**. "
            "Results are probabilities from a prototype, not proof.")
    st.stop()

result = saved["result"]

# ---------------------------------------------------------------- verdict
left, right = st.columns([2, 1])
with left:
    if result.verdict == "Forged":
        st.error(f"### FORGED   (score {result.score:.2f})")
    else:
        st.success(f"### REAL   (score {result.score:.2f})")
    st.caption(f"{saved['name']}  |  mode: {result.mode}  |  threshold: {result.threshold:.2f}")
    for note in result.notes:
        st.warning(note)
with right:
    st.metric("Forgery score", f"{result.score:.2f}")
    st.progress(float(min(max(result.score, 0.0), 1.0)))

# ---------------------------------------------------------------- localisation
st.subheader("Where was it edited?")
c1, c2, c3 = st.columns(3)
c1.image(result.original, caption="Analysed image", width="stretch")
if result.heatmap is not None:
    c2.image(result.heatmap, caption="Grad-CAM heatmap (red = most suspicious)", width="stretch")
else:
    c2.info("The heatmap needs the CNN. The mask on the right comes from the classical modules.")
c3.image(result.mask, caption="Tamper mask (white = suspicious)", width="stretch")
st.caption("A heatmap shows what influenced the model. It is a pointer for a human reviewer, "
           "not a guaranteed outline of the edit.")

# ---------------------------------------------------------------- tabs
tab_scores, tab_maps, tab_meta, tab_robust, tab_time = st.tabs(
    ["Scores", "Forensic maps", "Metadata", "Robustness", "Timing"])

with tab_scores:
    rows = []
    for name, value in result.scores.items():
        if value is None:
            continue
        t = threshold_for(pipe.settings, name)
        rows.append({"Module": name, "Score": round(value, 3), "Threshold": round(t, 3),
                     "Flag": "Suspicious" if value >= t else "Clear"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("Classical scores are rough heuristics. Their thresholds come from the validation set.")

with tab_maps:
    m1, m2, m3 = st.columns(3)
    m1.image(result.ela_image, caption="ELA map (bright = different error level)", width="stretch")
    m2.image(result.noise_image, caption="Noise residual", width="stretch")
    m3.image(result.copy_move_image, caption="Copy-move matches", width="stretch")

with tab_meta:
    try:
        info = read_metadata(saved["data"], saved["name"])
        st.table(pd.Series(info, name="Value"))
        st.caption("Missing camera data or an editing program in 'Software' can be a hint, "
                   "but many genuine images have no EXIF at all.")
    except Exception as exc:
        st.warning(f"Could not read metadata: {exc}")

with tab_robust:
    st.write("Re-analyse this image after common degradations to see how stable the score is.")
    if st.button("Run robustness test"):
        w = pipe.settings.get("w_classical", config.DEFAULT_CLASSICAL_WEIGHT)
        rows = []
        bar = st.progress(0.0)
        for i, (cond, fn) in enumerate(DEGRADATIONS.items(), start=1):
            scores, _ = pipe.score_image(fn(saved["image"]))
            row = {"condition": cond, "classical": scores["classical"]}
            if scores["cnn"] is not None:
                row["cnn"] = scores["cnn"]
                row["fusion"] = fuse(scores["classical"], scores["cnn"], "fusion", w)
            rows.append(row)
            bar.progress(i / len(DEGRADATIONS))
        st.session_state["robust"] = pd.DataFrame(rows).set_index("condition")
    if "robust" in st.session_state:
        table = st.session_state["robust"]
        st.line_chart(table)
        st.dataframe(table.round(3), width="stretch")

with tab_time:
    t_df = pd.DataFrame({"Stage": list(result.timings_ms), "Time (ms)": [round(v, 1) for v in result.timings_ms.values()]})
    st.dataframe(t_df, hide_index=True, width="stretch")
    st.write(f"Total: **{sum(result.timings_ms.values()):.0f} ms**")

# ---------------------------------------------------------------- report
st.divider()
st.download_button("Download PDF report", data=build_report(result, saved["name"]),
                   file_name=f"forgelens_report_{int(time.time())}.pdf", mime="application/pdf")
