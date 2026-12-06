"""SentinelAI - Mask & Social-Distancing Monitor (OpenCV + CNN + KNN).   Run: streamlit run app.py"""
import tempfile

import altair as alt
import cv2
import numpy as np
import pandas as pd
import streamlit as st

import config
from sentinel import storage
from sentinel.pipeline import AnalysisConfig, SentinelPipeline

st.set_page_config(page_title="SentinelAI", page_icon="🛡️", layout="wide")


@st.cache_resource(show_spinner="Loading models...")
def get_pipeline(cfg: AnalysisConfig):
    return SentinelPipeline(cfg)


def available_models():
    opts = []
    if config.KNN_PATH.exists():
        opts.append("knn")
    if config.CNN_PATH.exists():
        opts.append("cnn")
    if len(opts) == 2:
        opts.append("ensemble")
    return opts


# ---------------------------------------------------------------- sidebar / settings
page = st.sidebar.radio("SentinelAI", ["Dashboard", "Input Feed", "Data Logs", "Settings"])
models = available_models()
S = st.session_state
S.setdefault("model", models[0] if models else "knn")
S.setdefault("detector", "auto")
S.setdefault("hfov", config.DEFAULT_HFOV_DEG)
S.setdefault("face_w", config.KNOWN_FACE_WIDTH_M)
S.setdefault("safe_m", config.SAFE_DISTANCE_M)
S.setdefault("crit_m", config.CRITICAL_DISTANCE_M)
S.setdefault("strict", False)


def current_cfg():
    return AnalysisConfig(model=S.model, detector=S.detector, hfov_deg=S.hfov, face_width_m=S.face_w,
                          safe_m=S.safe_m, critical_m=S.crit_m, strict=S.strict)


def show_result(res, location):
    c1, c2 = st.columns([3, 2])
    c1.image(cv2.cvtColor(res.annotated, cv2.COLOR_BGR2RGB), width="stretch")
    with c2:
        st.metric("Status", res.complianceStatus)
        a, b = st.columns(2)
        a.metric("People", res.personCount)
        b.metric("With mask", res.maskCompliantCount)
        st.metric("Closest pair", "-" if res.minDistanceMeters is None else f"{res.minDistanceMeters:.2f} m")
        st.caption(res.analysisSummary)
        if st.button("💾 Save to log", key=f"save-{id(res)}"):
            storage.add_event(res, location, S.model, res.annotated)
            st.success("Saved.")


# ---------------------------------------------------------------- Dashboard
if page == "Dashboard":
    df = storage.load_events()
    if df.empty:
        st.info("No events yet. Analyze a frame in **Input Feed**, or load placeholder data to preview the dashboard.")
        if st.button("Load demo data"):
            storage.seed_demo()
            st.rerun()
        st.stop()

    viol = int((df.complianceStatus != "Compliant").sum())
    k = st.columns(4)
    k[0].metric("Avg distance", f"{df.avgDistanceMeters.mean():.2f} m" if df.avgDistanceMeters.notna().any() else "-")
    k[1].metric("Total violations", viol)
    k[2].metric("People counted", int(df.personCount.sum()))
    k[3].metric("Compliance rate", f"{100 * (len(df) - viol) / len(df):.1f}%")

    left, right = st.columns(2)
    order = ["Compliant", "Non-Compliant", "Critical"]
    counts = pd.DataFrame({"status": order, "count": [int((df.complianceStatus == s).sum()) for s in order]})
    left.subheader("Compliance distribution")
    left.altair_chart(alt.Chart(counts).mark_arc(innerRadius=50).encode(
        theta="count:Q",
        color=alt.Color("status:N", scale=alt.Scale(domain=order, range=["#10b981", "#f59e0b", "#ef4444"])),
        tooltip=["status", "count"]), width="stretch")
    recent = df.tail(30).set_index("timestamp")
    right.subheader("People per event")
    right.bar_chart(recent["personCount"])
    st.subheader("Closest-pair distance over time (m)")
    st.line_chart(recent["minDistanceMeters"])

# ---------------------------------------------------------------- Input Feed
elif page == "Input Feed":
    if not models:
        st.error("No trained mask model found. Run `python train_knn.py` and/or `python train_cnn.py` first.")
        st.stop()
    location = st.text_input("Location label", "Manual Input Feed")
    try:
        pipe = get_pipeline(current_cfg())
    except Exception as e:
        st.error(str(e))
        st.stop()
    st.caption(f"Face detector: **{pipe.detector.backend}** · Mask model: **{S.model}**")

    tab_up, tab_cam, tab_vid = st.tabs(["Upload image", "Webcam snapshot", "Video file"])
    with tab_up:
        f = st.file_uploader("CCTV frame", type=["jpg", "jpeg", "png", "bmp", "webp"])
        if f:
            show_result(pipe.analyze(cv2.imdecode(np.frombuffer(f.read(), np.uint8), cv2.IMREAD_COLOR)), location)
    with tab_cam:
        snap = st.camera_input("Take a picture")
        if snap:
            show_result(pipe.analyze(cv2.imdecode(np.frombuffer(snap.getvalue(), np.uint8), cv2.IMREAD_COLOR)), location)
    with tab_vid:
        vf = st.file_uploader("Video", type=["mp4", "avi", "mov", "mkv"])
        step = st.slider("Analyze every Nth frame", 5, 120, 30)
        max_n = st.slider("Max frames to analyze", 1, 100, 20)
        if vf and st.button("Process video"):
            with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
                tmp.write(vf.read())
            cap, i, done, rows, bar = cv2.VideoCapture(tmp.name), 0, 0, [], st.progress(0.0)
            while cap.isOpened() and done < max_n:
                ok, frame = cap.read()
                if not ok:
                    break
                if i % step == 0:
                    r = pipe.analyze(frame)
                    storage.add_event(r, location, S.model, r.annotated)
                    rows.append((i, r.personCount, r.maskCompliantCount, r.minDistanceMeters, r.complianceStatus))
                    done += 1
                    bar.progress(done / max_n)
                i += 1
            cap.release()
            st.success(f"Logged {done} frames.")
            st.dataframe(pd.DataFrame(rows, columns=["frame", "people", "masked", "closest_m", "status"]))

# ---------------------------------------------------------------- Data Logs
elif page == "Data Logs":
    df = storage.load_events()
    if df.empty:
        st.info("Log is empty.")
        st.stop()
    status = st.multiselect("Status", ["Compliant", "Non-Compliant", "Critical"],
                            default=["Compliant", "Non-Compliant", "Critical"])
    view = df[df.complianceStatus.isin(status)].iloc[::-1]
    st.dataframe(view.drop(columns=["imagePath"]), width="stretch", hide_index=True)
    c1, c2 = st.columns(2)
    c1.download_button("⬇️ Download CSV", view.to_csv(index=False), "sentinel_logs.csv", "text/csv")
    if c2.button("🗑️ Clear all logs"):
        storage.clear_events()
        st.rerun()
    imgs = [p for p in view.imagePath.dropna().head(6) if isinstance(p, str) and p]
    if imgs:
        st.subheader("Latest annotated frames")
        for col, p in zip(st.columns(len(imgs)), imgs):
            col.image(p, width="stretch")

# ---------------------------------------------------------------- Settings
else:
    st.subheader("System configuration")
    st.write("Trained models found:", ", ".join(models) or "none - run the training scripts")
    if models:
        S.model = st.selectbox("Mask classifier", models, index=models.index(S.model) if S.model in models else 0)
    S.detector = st.selectbox("Face detector", ["auto", "dnn", "haar"],
                              index=["auto", "dnn", "haar"].index(S.detector),
                              help="'auto' uses the DNN if models/ has the weights, else Haar cascade.")
    c1, c2 = st.columns(2)
    S.hfov = c1.number_input("Camera horizontal FOV (°)", 30.0, 140.0, float(S.hfov))
    S.face_w = c2.number_input("Real face width (m)", 0.10, 0.25, float(S.face_w), 0.005)
    S.safe_m = c1.number_input("Safe distance (m)", 0.5, 5.0, float(S.safe_m), 0.1)
    S.crit_m = c2.number_input("Critical distance (m)", 0.2, 3.0, float(S.crit_m), 0.1)
    S.strict = st.checkbox("Strict mode: flag any unmasked person, even when far from others", S.strict)
    st.caption("Distances are estimated from face size (pinhole camera model) - set FOV for your camera "
               "for best accuracy.")
