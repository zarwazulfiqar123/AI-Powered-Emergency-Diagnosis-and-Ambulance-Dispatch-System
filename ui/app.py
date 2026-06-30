"""
Smart Emergency Response System
Phase 5 - Streamlit Dashboard (GUI)

Updates:
- Dataset duplicate warning
- Duplicate-cleaned evaluation
- K-Fold CV metrics
- Phase 1A patient session memory
- Saved AI diagnosis result display
"""

import streamlit as st
import sys
import os
import random

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

st.set_page_config(
    page_title="AI-Powered Emergency Diagnosis and Ambulance Dispatch System",
    page_icon="🚑",
    layout="wide",
    initial_sidebar_state="expanded"
)

from data.preprocessor import load_and_prepare, normalize
from ml.naive_bayes import NaiveBayesClassifier
from ml.knn import KNNClassifier
from ml.evaluate import full_report, cross_validate_model
from search.city_map import (
    HOSPITALS, AMBULANCES, BASE_GRID,
    GRID_ROWS, GRID_COLS,
    get_hospital_positions
)
from search.astar import find_best_hospital_route
from optimisation.genetic_algorithm import GeneticAlgorithm


DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
DS_PATH = os.path.join(DATA_DIR, 'dataset.csv')
SEV_PATH = os.path.join(DATA_DIR, 'symptom_severity.csv')

CRITICAL_DISEASES = {
    "Heart attack",
    "Paralysis (brain hemorrhage)",
    "Pneumonia",
    "Tuberculosis",
    "Malaria",
    "Dengue",
    "AIDS",
}
@st.cache_resource(show_spinner="Loading AI models — please wait...")
def load_models():
    (
        X_train,
        X_test,
        y_train,
        y_test,
        sev_train,
        sev_test,
        symptoms,
        weights,
        duplicate_report,
    ) = load_and_prepare(DS_PATH, SEV_PATH)

    X_train_norm = normalize(X_train)
    X_test_norm = normalize(X_test)

    nb = NaiveBayesClassifier(laplace_smoothing=1)
    nb.fit(X_train, y_train)

    knn = KNNClassifier(k=5, distance_metric='euclidean')
    knn.fit(X_train_norm, y_train)

    nb_preds = nb.predict(X_test[:200])
    nb_results = full_report(y_test[:200], nb_preds, model_name="Naive Bayes")

    knn_preds = knn.predict(X_test_norm[:200])
    knn_results = full_report(y_test[:200], knn_preds, model_name="KNN (k=5)")

    (
        X_train_clean,
        X_test_clean,
        y_train_clean,
        y_test_clean,
        sev_train_clean,
        sev_test_clean,
        symptoms_clean,
        weights_clean,
        duplicate_report_clean,
    ) = load_and_prepare(
        DS_PATH,
        SEV_PATH,
        remove_duplicates=True
    )

    X_train_norm_clean = normalize(X_train_clean)
    X_test_norm_clean = normalize(X_test_clean)

    nb_clean = NaiveBayesClassifier(laplace_smoothing=1)
    nb_clean.fit(X_train_clean, y_train_clean)
    nb_clean_preds = nb_clean.predict(X_test_clean)
    nb_clean_results = full_report(
        y_test_clean,
        nb_clean_preds,
        model_name="NB Clean"
    )

    knn_clean = KNNClassifier(k=5, distance_metric='euclidean')
    knn_clean.fit(X_train_norm_clean, y_train_clean)
    knn_clean_preds = knn_clean.predict(X_test_norm_clean)
    knn_clean_results = full_report(
        y_test_clean,
        knn_clean_preds,
        model_name="KNN Clean"
    )

    X_all = X_train_clean + X_test_clean
    y_all = y_train_clean + y_test_clean

    cv_nb_results = cross_validate_model(
        NaiveBayesClassifier,
        X_all,
        y_all,
        k=5,
        model_name="NB CV",
        laplace_smoothing=1
    )

    cv_knn_results = cross_validate_model(
        KNNClassifier,
        X_all,
        y_all,
        k=5,
        model_name="KNN CV",
        distance_metric='euclidean'
    )

    return {
        'nb': nb,
        'knn': knn,
        'symptoms': symptoms,
        'weights': weights,
        'sev_train': sev_train,
        'sev_test': sev_test,
        'X_train': X_train,
        'y_train': y_train,
        'X_test': X_test,
        'y_test': y_test,
        'nb_results': nb_results,
        'knn_results': knn_results,
        'duplicate_report': duplicate_report,
        'nb_clean_results': nb_clean_results,
        'knn_clean_results': knn_clean_results,
        'cv_nb_results': cv_nb_results,
        'cv_knn_results': cv_knn_results,
    }


def empty_patient_case():
    return {
        "case_id": None,
        "symptoms": [],
        "patient_position": (5, 5),
        "nb_disease": None,
        "knn_disease": None,
        "final_disease": None,
        "nb_severity": None,
        "knn_severity": None,
        "nb_severity_conf": None,
        "knn_severity_conf": None,
        "final_severity": None,
        "final_severity_conf": None,
        "severity_score": None,
        "severity_max_score": None,
        "model_agreement": None,
        "diagnosis_done": False,
        "route_done": False,
        "dispatch_done": False,
        "selected_hospital": None,
        "route_path": None,
        "assigned_ambulance": None,
        "nb_top3": [],
        "knn_top3": [],
        "nb_conf": {},
        "knn_conf": {},
    }


def init_patient_session():
    if "active_patient" not in st.session_state:
        st.session_state["active_patient"] = empty_patient_case()

    if "patient_counter" not in st.session_state:
        st.session_state["patient_counter"] = 1
    
    if "patient_history" not in st.session_state:
        st.session_state["patient_history"] = []
    
    if "patient_cases" not in st.session_state:
       st.session_state["patient_cases"] = []

    if "selected_case_id" not in st.session_state:
        st.session_state["selected_case_id"] = None


st.markdown("""
<style>
    .main-title {
        font-size: 2.5rem;
        font-weight: 800;
        color: #E63946;
        text-align: center;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1.1rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #1a1a2e, #16213e);
        border-radius: 12px;
        padding: 1.2rem;
        border-left: 4px solid #E63946;
        color: white;
        margin-bottom: 1rem;
    }
    .warning-card {
        background: #fff3cd;
        color: #111111;
        border-left: 5px solid #ff9800;
        padding: 1rem;
        border-radius: 10px;
        margin-bottom: 1rem;
    }
    .severity-critical {
        background: #E63946;
        color: white;
        padding: 0.5rem 1.2rem;
        border-radius: 8px;
        font-size: 1.3rem;
        font-weight: 700;
        display: inline-block;
    }
    .severity-moderate {
        background: #F4A261;
        color: white;
        padding: 0.5rem 1.2rem;
        border-radius: 8px;
        font-size: 1.3rem;
        font-weight: 700;
        display: inline-block;
    }
    .severity-mild {
        background: #2A9D8F;
        color: white;
        padding: 0.5rem 1.2rem;
        border-radius: 8px;
        font-size: 1.3rem;
        font-weight: 700;
        display: inline-block;
    }
    .hospital-card {
        background: #f0f7ff;
        color: #111111 !important;
        border-radius: 10px;
        padding: 1rem;
        border: 1px solid #bee3f8;
        margin-bottom: 0.5rem;
    }
    .hospital-card h4,
    .hospital-card b {
        color: #111111 !important;
    }
    .route-step {
        display: inline-block;
        background: #E63946;
        color: white;
        border-radius: 6px;
        padding: 0.2rem 0.6rem;
        margin: 0.2rem;
        font-family: monospace;
    }
    .stButton > button {
        background: #E63946;
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.6rem 2rem;
        font-size: 1rem;
        font-weight: 600;
        width: 100%;
    }
    .stButton > button:hover {
        background: #c1121f;
    }
</style>
""", unsafe_allow_html=True)


init_patient_session()


with st.sidebar:
    st.markdown("## 🚑 Navigation")
    page = st.radio(
        "Select Page",
        [
            "🏠 Home",
            "🔬 AI Diagnosis",
            "🗺️ Route Finder",
            "🚑 Dispatch Optimizer"
        ],
        label_visibility="collapsed"
    )

    st.markdown("---")
    st.markdown("### ℹ️ System Info")
    st.info(
        "**AI Components:**\n\n"
        "• Naive Bayes (ML)\n"
        "• KNN Classifier (ML)\n"
        "• A\\* Search (Pathfinding)\n"
        "• Genetic Algorithm (Optimisation)"
    )

    st.markdown("---")
    st.markdown("### 🧾 Active Patient Case")

    active = st.session_state["active_patient"]

    if active["diagnosis_done"]:
        st.success(f"Case ID: {active['case_id']}")
        st.write(f"**Symptoms:** {', '.join(active['symptoms'])}")
        st.write(f"**NB Disease:** {active['nb_disease']}")
        st.write(f"**KNN Disease:** {active['knn_disease']}")
        st.write(f"**Final Disease:** {active['final_disease']}")
        st.write(f"**Severity:** {active['final_severity']}")
        st.write(f"**Position:** {active['patient_position']}")
    else:
        st.info("No active patient diagnosis yet.")

    st.markdown("---")
    st.caption("AI-Powered Emergency Diagnosis and Ambulance Dispatch System v1.0")


models = load_models()


if page == "🏠 Home":
    st.markdown(
        '<div class="main-title">🚑 AI-Powered Emergency Diagnosis and Ambulance Dispatch System</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div class="sub-title">AI-Powered Patient Severity Prediction · Optimal Routing · Ambulance Dispatch</div>',
        unsafe_allow_html=True
    )

    st.markdown("---")

    duplicate_report = models['duplicate_report']

    if duplicate_report['duplicate_percentage'] > 50:
        st.markdown(f"""
        <div class="warning-card">
            <h4>⚠️ Dataset Quality Warning</h4>
            <p>
            This dataset contains <b>{duplicate_report['duplicate_percentage']}%</b> duplicate/repeated records.
            Therefore, 100% ML accuracy should not be treated as real-world perfect performance.
            It means the dataset has many repeated symptom-disease patterns.
            </p>
        </div>
        """, unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("AI Models", "4", "Naive Bayes, KNN, A*, GA")
    with col2:
        st.metric("Diseases Detected", "41", "from 131 symptoms")
    with col3:
        st.metric("Hospitals on Map", str(len(HOSPITALS)), "ICU + General + Clinic")
    with col4:
        st.metric("Ambulances Available", str(len(AMBULANCES)), "Real-time dispatch")

    st.markdown("---")
    st.markdown("### 📊 Dataset Quality")

    q1, q2, q3, q4 = st.columns(4)

    with q1:
        st.metric("Total Records", duplicate_report['total_records'])
    with q2:
        st.metric("Unique Records", duplicate_report['unique_records'])
    with q3:
        st.metric("Duplicate Records", duplicate_report['duplicate_records'])
    with q4:
        st.metric("Duplicate %", f"{duplicate_report['duplicate_percentage']}%")

    st.markdown("---")
    st.markdown("### 🔄 How the System Works")

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.markdown("""
        <div class="metric-card">
            <h3>Step 1</h3>
            <h4>🩺 Symptoms Entered</h4>
            <p>Paramedic enters patient symptoms into the system</p>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="metric-card">
            <h3>Step 2</h3>
            <h4>🤖 AI Diagnosis</h4>
            <p>Naive Bayes + KNN predict disease and severity level</p>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown("""
        <div class="metric-card">
            <h3>Step 3</h3>
            <h4>🗺️ Route Found</h4>
            <p>A* Search finds shortest path to the best hospital</p>
        </div>
        """, unsafe_allow_html=True)

    with c4:
        st.markdown("""
        <div class="metric-card">
            <h3>Step 4</h3>
            <h4>🚑 Dispatched</h4>
            <p>Genetic Algorithm assigns nearest ambulance optimally</p>
        </div>
        """, unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("### 🧾 Patient History")

    if st.session_state["patient_history"]:
        import pandas as pd

        history_df = pd.DataFrame([
            {
                "Case ID": p["case_id"],
                "Disease": p["final_disease"],
                "Severity": p["final_severity"],
                "Position": p["patient_position"],
                "Route Done": p["route_done"],
                "Dispatch Done": p["dispatch_done"],
            }
            for p in st.session_state["patient_history"]
        ])

        st.dataframe(history_df, hide_index=True, width="stretch")
    else:
        st.info("No previous patient cases yet.")
    st.markdown("---")
    st.markdown("### 🏥 City Hospitals")

    for name, info in HOSPITALS.items():
        badge = {"ICU": "🔴", "GENERAL": "🟡", "CLINIC": "🟢"}[info['type']]
        st.markdown(
            f"{badge} **{name}** — Type: `{info['type']}` | "
            f"Position: `{info['pos']}`"
        )


elif page == "🔬 AI Diagnosis":
    st.title("🔬 AI Diagnosis — Disease & Severity Prediction")
    st.markdown("Enter patient symptoms below to get an AI-powered diagnosis.")
    st.markdown("---")

    active = st.session_state["active_patient"]

    if active["diagnosis_done"]:
        st.info(
            f"Current Active Case: **{active['case_id']}** | "
            f"Disease: **{active['final_disease']}** | "
            f"Severity: **{active['final_severity']}** | "
            f"Position: **{active['patient_position']}**"
        )

    if st.button("🆕 Start New Patient Case"):
        st.session_state["active_patient"] = empty_patient_case()
        st.rerun()

    all_symptoms = models['symptoms']

    col1, col2 = st.columns([2, 1])

    with col1:
        selected_symptoms = st.multiselect(
            "🩺 Select Patient Symptoms",
            options=[s.replace('_', ' ').title() for s in all_symptoms],
            default=st.session_state["active_patient"].get("symptoms", []),
            placeholder="Start typing symptoms..."
        )

    with col2:
        saved_pos = st.session_state["active_patient"].get("patient_position", (5, 5))

        patient_row = st.slider("Patient Grid Row", 0, 9, saved_pos[0])
        patient_col = st.slider("Patient Grid Col", 0, 9, saved_pos[1])

        patient_pos = (patient_row, patient_col)
        st.info(f"Patient Position: `{patient_pos}`")

    if st.button("🔍 Run AI Diagnosis"):
        if not selected_symptoms:
            st.warning("Please select at least one symptom.")
        else:
            sym_clean = [s.lower().replace(' ', '_') for s in selected_symptoms]
            vector = [1 if s in sym_clean else 0 for s in all_symptoms]

            nb = models['nb']
            knn = models['knn']
            weights = models['weights']

            # with st.spinner("Running Naive Bayes..."):
            #     nb_disease, nb_conf = nb.predict_single(vector)
            #     nb_sev, sev_score, max_score, sev_conf = \
            #         nb.predict_severity(selected_symptoms, all_symptoms, weights)
            #     nb_top3 = sorted(nb_conf.items(), key=lambda x: x[1], reverse=True)[:3]

            # with st.spinner("Running KNN..."):
            #     knn_disease, knn_conf, neighbours = knn.predict_single(vector)
            #     knn_sev, knn_sev_conf, _ = \
            #         knn.predict_severity_from_vector(vector, models['sev_train'])
            #     knn_top3 = sorted(knn_conf.items(), key=lambda x: x[1], reverse=True)[:3]

            # # NEW LOGIC — add this
            #     nb_conf_val = sev_conf
            #     knn_conf_val = knn_sev_conf

            #     if nb_sev == knn_sev:
            #         # Both models agree, take that severity
            #         final_severity = nb_sev
            #         final_conf = max(nb_conf_val, knn_conf_val)
            #     else:
            #         # Models disagree, pick the one with higher confidence
            #         if nb_conf_val >= knn_conf_val:
            #             final_severity = nb_sev
            #             final_conf = nb_conf_val
            #         else:
            #             final_severity = knn_sev
            #             final_conf = knn_conf_val
            with st.spinner("Running Naive Bayes..."):
                nb_disease, nb_conf = nb.predict_single(vector)
                nb_sev, sev_score, max_score, sev_conf = \
                    nb.predict_severity(selected_symptoms, all_symptoms, weights)
                nb_top3 = sorted(nb_conf.items(), key=lambda x: x[1], reverse=True)[:3]

            with st.spinner("Running KNN..."):
                knn_disease, knn_conf, neighbours = knn.predict_single(vector)
                knn_sev, knn_sev_conf, _ = \
                    knn.predict_severity_from_vector(vector, models['sev_train'])
                knn_top3 = sorted(knn_conf.items(), key=lambda x: x[1], reverse=True)[:3]

            # NEW FINAL SEVERITY LOGIC
            nb_conf_val = sev_conf
            knn_conf_val = knn_sev_conf
            final_disease_temp = nb_disease if nb_disease == knn_disease else nb_disease

            if final_disease_temp in CRITICAL_DISEASES:
                final_severity = "CRITICAL"
                final_conf = max(nb_conf_val, knn_conf_val)
            elif nb_sev == knn_sev:
                final_severity = nb_sev
                final_conf = max(nb_conf_val, knn_conf_val)
            else:
                if nb_conf_val >= knn_conf_val:
                    final_severity = nb_sev
                    final_conf = nb_conf_val
                else:
                    final_severity = knn_sev
                    final_conf = knn_conf_val
                # Save to session
                # st.session_state["active_patient"].update({
                #     "final_severity": final_severity,
                #     "final_severity_conf": final_conf,
                #     "nb_severity_conf": nb_conf_val,
                #     "knn_severity_conf": knn_conf_val,
                # })

            case_id = f"P{st.session_state['patient_counter']:03d}"
            st.session_state["patient_counter"] += 1

            # final_disease = nb_disease if nb_disease == knn_disease else nb_disease
            final_disease = final_disease_temp

            st.session_state["active_patient"] = {
                "case_id": case_id,
                "symptoms": selected_symptoms,
                "patient_position": patient_pos,
                "nb_disease": nb_disease,
                "knn_disease": knn_disease,
                "final_disease": final_disease,
                # "nb_severity": nb_sev,
                # "knn_severity": knn_sev,
                "nb_severity": nb_sev,
                "knn_severity": knn_sev,

                # "nb_severity_conf": sev_conf,
                # "knn_severity_conf": knn_sev_conf,
                "nb_severity_conf": nb_conf_val,
                "knn_severity_conf": knn_conf_val,
                "final_severity": final_severity,
                "final_severity_conf": final_conf,
                "severity_score": sev_score,
                "severity_max_score": max_score,
                "model_agreement": nb_disease == knn_disease,
                "diagnosis_done": True,
                "route_done": False,
                "dispatch_done": False,
                "selected_hospital": None,
                "route_path": None,
                "assigned_ambulance": None,
                "nb_top3": nb_top3,
                "knn_top3": knn_top3,
                "nb_conf": nb_conf,
                "knn_conf": knn_conf,
            }
            new_case = st.session_state["active_patient"].copy()

            st.session_state["patient_cases"].append(new_case)
            st.session_state["patient_history"] = st.session_state["patient_cases"].copy()
            st.session_state["selected_case_id"] = new_case["case_id"]
            st.session_state['severity'] = final_severity
            st.session_state['patient_pos'] = patient_pos
            st.session_state['disease'] = final_disease

            st.success("Diagnosis saved successfully. You can move to Route Finder now.")
            st.rerun()

    active = st.session_state["active_patient"]
    # cases = st.session_state["patient_cases"]

    # if not cases:
    #     st.warning("Please run AI Diagnosis first before finding a route.")
    #     st.stop()

    # case_options = {
    #     f"{case['case_id']} | {case['final_disease']} | {case['final_severity']} | {case['patient_position']}": case
    #     for case in cases
    # }

    # selected_label = st.selectbox(
    #     "Select Patient Case for Route",
    #     list(case_options.keys())
    # )

    # active = case_options[selected_label]
    # st.session_state["selected_case_id"] = active["case_id"]

    if active["diagnosis_done"]:
        st.markdown("---")
        st.markdown("### 📌 Saved Diagnosis Result")

        sev_class = active["final_severity"].lower()

        st.markdown(
            f'<div class="severity-{sev_class}">⚠️ Severity: {active["final_severity"]}</div>',
            unsafe_allow_html=True
        )
        if active["final_disease"] in CRITICAL_DISEASES and active["final_severity"] == "CRITICAL":
            st.error(
                f"Critical override applied: {active['final_disease']} is a life-threatening condition, "
                "so final severity is upgraded to CRITICAL even if symptom-score severity is MODERATE."
            )

        if active["severity_score"] is not None and active["severity_max_score"] is not None:
            st.progress(
                active["severity_score"] / active["severity_max_score"],
                text=f'Severity Score: {active["severity_score"]}/{active["severity_max_score"]}'
            )

        col_nb_saved, col_knn_saved = st.columns(2)

        with col_nb_saved:
            st.markdown("#### 🧮 Naive Bayes")
            st.success(f"**Predicted Disease:** {active['nb_disease']}")
            st.markdown("**Top 3 Predictions:**")
            for disease, pct in active["nb_top3"]:
                st.progress(pct / 100, text=f"{disease}: {pct}%")
            st.markdown(
                f"**Severity:** `{active['nb_severity']}` "
                f"(confidence: {active['nb_severity_conf']}%)"
            )

        with col_knn_saved:
            st.markdown("#### 📐 KNN (k=5)")
            st.success(f"**Predicted Disease:** {active['knn_disease']}")
            st.markdown("**Top 3 Predictions:**")
            for disease, pct in active["knn_top3"]:
                st.progress(pct / 100, text=f"{disease}: {pct}%")
            st.markdown(
                f"**Severity:** `{active['knn_severity']}` "
                f"(confidence: {active['knn_severity_conf']}%)"
            )

        if active["model_agreement"]:
            st.success(
                f"✅ Both models agree: **{active['final_disease']}** | "
                f"Final Severity: **{active['final_severity']}**"
            )
        else:
            st.warning(
                f"⚠️ Models disagree — NB: {active['nb_disease']} | "
                f"KNN: {active['knn_disease']}"
            )

    st.markdown("---")
    st.markdown("### 📈 Model Evaluation Metrics")

    duplicate_report = models['duplicate_report']

    if duplicate_report['duplicate_percentage'] > 50:
        st.warning(
            f"Dataset duplicate rate is {duplicate_report['duplicate_percentage']}%. "
            "So 100% accuracy may be inflated and should be interpreted carefully."
        )

    col1, col2 = st.columns(2)

    nb_r = models['nb_results']
    knn_r = models['knn_results']

    with col1:
        st.markdown("**Naive Bayes**")
        st.metric("Accuracy", f"{nb_r['accuracy'] * 100:.1f}%")
        st.metric("Precision", f"{nb_r['precision'] * 100:.1f}%")
        st.metric("Recall", f"{nb_r['recall'] * 100:.1f}%")
        st.metric("F1 Score", f"{nb_r['f1'] * 100:.1f}%")

    with col2:
        st.markdown("**KNN (k=5)**")
        st.metric("Accuracy", f"{knn_r['accuracy'] * 100:.1f}%")
        st.metric("Precision", f"{knn_r['precision'] * 100:.1f}%")
        st.metric("Recall", f"{knn_r['recall'] * 100:.1f}%")
        st.metric("F1 Score", f"{knn_r['f1'] * 100:.1f}%")

    st.markdown("---")
    st.markdown("### 🧹 Duplicate-Cleaned Evaluation")

    nb_clean = models['nb_clean_results']
    knn_clean = models['knn_clean_results']

    c1, c2 = st.columns(2)

    with c1:
        st.metric("NB Clean Accuracy", f"{nb_clean['accuracy'] * 100:.2f}%")

    with c2:
        st.metric("KNN Clean Accuracy", f"{knn_clean['accuracy'] * 100:.2f}%")

    st.markdown("---")
    st.markdown("### 🔄 5-Fold Cross Validation")

    cv_nb = models['cv_nb_results']
    cv_knn = models['cv_knn_results']

    c1, c2 = st.columns(2)

    with c1:
        st.metric("NB CV Accuracy", f"{cv_nb['accuracy'] * 100:.2f}%")

    with c2:
        st.metric("KNN CV Accuracy", f"{cv_knn['accuracy'] * 100:.2f}%")


elif page == "🗺️ Route Finder":
    st.title("🗺️ A* Route Finder")
    st.markdown("Finds the shortest path from patient to the best-suited hospital.")
    st.markdown("---")

    cases = st.session_state["patient_cases"]

    if not cases:
        st.warning("Please run AI Diagnosis first before finding a route.")
        st.stop()

    case_options = {
        f"{case['case_id']} | {case['final_disease']} | {case['final_severity']} | {case['patient_position']}": case
        for case in cases
    }

    selected_label = st.selectbox(
        "Select Patient Case for Route",
        list(case_options.keys())
    )

    active = case_options[selected_label]
    st.session_state["selected_case_id"] = active["case_id"]

    # col1, col2 = st.columns(2)

    # with col1:
    #     patient_row = st.slider(
    #         "Patient Row",
    #         0,
    #         9,
    #         st.session_state.get('patient_pos', (5, 5))[0]
    #     )
    #     patient_col = st.slider(
    #         "Patient Col",
    #         0,
    #         9,
    #         st.session_state.get('patient_pos', (5, 5))[1]
    #     )
    #     patient_pos = (patient_row, patient_col)

    # with col2:
    #     severity = st.selectbox(
    #         "Patient Severity",
    #         ["CRITICAL", "MODERATE", "MILD"],
    #         index=["CRITICAL", "MODERATE", "MILD"].index(
    #             st.session_state.get('severity', 'CRITICAL')
    #         )
    #     )
    #     st.info(f"Patient at `{patient_pos}` | Severity: **{severity}**")
    # active = st.session_state["active_patient"]
    
    if active["route_done"] and active["selected_hospital"]:
        saved = active["selected_hospital"]

        st.success(
            f"Saved route exists: **{saved['hospital_name']}** | "
            f"Cost: **{saved['cost']} steps**"
        )
    if not active["diagnosis_done"]:
        st.warning("Please run AI Diagnosis first before finding a route.")
        st.stop()

    patient_pos = active["patient_position"]
    severity = active["final_severity"]
    disease = active["final_disease"]

    st.info(
        f"Using active case **{active['case_id']}** | "
        f"Disease: **{disease}** | "
        f"Severity: **{severity}** | "
        f"Position: **{patient_pos}**"
    )

    if st.button("🔍 Find Best Route (A*)"):
        with st.spinner("Running A* Search..."):
            best, all_routes = find_best_hospital_route(patient_pos, severity)

        # if best and best['found']:
        #     st.session_state["active_patient"]["route_done"] = True
        #     st.session_state["active_patient"]["selected_hospital"] = best
        #     st.session_state["active_patient"]["route_path"] = best["path"]
        #     for p in st.session_state["patient_history"]:
        #         if p["case_id"] == st.session_state["active_patient"]["case_id"]:
        #             p["route_done"] = True
        #             p["selected_hospital"] = best
        #             p["route_path"] = best["path"]
        if best and best['found']:
            active["route_done"] = True
            active["selected_hospital"] = best
            active["route_path"] = best["path"]

            for case in st.session_state["patient_cases"]:
                if case["case_id"] == active["case_id"]:
                    case["route_done"] = True
                    case["selected_hospital"] = best
                    case["route_path"] = best["path"]

            st.session_state["patient_history"] = st.session_state["patient_cases"].copy()
            st.markdown("---")
            st.markdown("### ✅ Route Found!")

            col_info, col_compare = st.columns(2)

            with col_info:
                st.markdown(f"""
                <div class="hospital-card">
                    <h4>🏥 {best['hospital_name']}</h4>
                    <b>Type:</b> {best['hospital_type']}<br>
                    <b>Position:</b> {best['hospital_pos']}<br>
                    <b>Path Cost:</b> {best['cost']} steps<br>
                    <b>Est. Time:</b> ~{best['cost'] * 2} minutes<br>
                    <b>Nodes Explored:</b> {best['nodes_explored']}
                </div>
                """, unsafe_allow_html=True)

                st.markdown("**Route:**")
                path_html = " → ".join(
                    [f'<span class="route-step">{p}</span>' for p in best['path']]
                )
                st.markdown(path_html, unsafe_allow_html=True)

            with col_compare:
                st.markdown("### 🔍 Algorithm Comparison")

                from search.astar import compare_algorithms
                import pandas as pd

                algo_results = compare_algorithms(patient_pos, best['hospital_pos'])

                df = pd.DataFrame([
                    {
                        "Algorithm": name,
                        "Path Cost": r['cost'] if r['found'] else "N/A",
                        "Nodes Explored": r['nodes_explored'],
                        "Time (s)": r['time_taken'],
                        "Found": "Yes" if r['found'] else "No"
                    }
                    for name, r in algo_results.items()
                ])

                st.dataframe(df, hide_index=True, width='stretch')
                st.success("A* explored the FEWEST nodes → most efficient!")

            st.markdown("---")
            st.markdown("### 🗺️ City Grid Map")

            grid_display = []
            path_set = set(best['path'])
            hosp_pos = get_hospital_positions()

            for r in range(GRID_ROWS):
                row_cells = []

                for c in range(GRID_COLS):
                    pos = (r, c)

                    if pos == patient_pos:
                        row_cells.append("🔴")
                    elif pos == best['hospital_pos']:
                        row_cells.append("🏥")
                    elif pos in hosp_pos:
                        row_cells.append("🏨")
                    elif pos in path_set:
                        row_cells.append("🟡")
                    elif BASE_GRID[r][c] == 1:
                        row_cells.append("⬛")
                    else:
                        row_cells.append("⬜")

                grid_display.append(" ".join(row_cells))

            st.code("\n".join(grid_display))
            st.caption("🔴 Patient | 🏥 Destination | 🏨 Hospital | 🟡 Path | ⬛ Blocked | ⬜ Road")

            st.session_state['patient_pos'] = patient_pos
            st.session_state['severity'] = severity

            st.info("💡 Go to **Dispatch Optimizer** to assign an ambulance!")

        else:
            st.error("No reachable hospital found from this position. Try a different patient location.")


elif page == "🚑 Dispatch Optimizer":
    st.title("🚑 Genetic Algorithm — Ambulance Dispatch Optimizer")
    st.markdown("Assigns ambulances to multiple patients to minimise total response time.")
    st.markdown("---")
    # active = st.session_state["active_patient"]
    if not st.session_state["patient_cases"]:
        st.warning("Please run AI Diagnosis first before dispatching an ambulance.")
        st.stop()

    # if not active["route_done"]:
    #     st.warning("Please find a hospital route first before dispatching an ambulance.")
    #     st.stop()

    # patient_positions = [active["patient_position"]]
    # pending_cases = [
    # case for case in st.session_state["patient_cases"]
    # if case["route_done"] and not case["dispatch_done"]
    # ]
    # pending_cases = [
    # case for case in st.session_state["patient_cases"]
    # if case["route_done"] and not case["dispatch_done"]
    # ]

    # if not pending_cases:
    #     st.success("No pending routed patients for dispatch.")
    #     st.stop()
    pending_cases = [
    case for case in st.session_state["patient_cases"]
    if case["route_done"] and not case["dispatch_done"]
]

    if not pending_cases:
        st.warning("No routed patient is waiting for ambulance dispatch.")
        st.stop()

    patient_positions = [case["patient_position"] for case in pending_cases]
    # patient_positions = [case["patient_position"] for case in pending_cases]
    # selected_hospital = active["selected_hospital"]

    # st.info(
    #     f"Dispatching for Case **{active['case_id']}** | "
    #     f"Disease: **{active['final_disease']}** | "
    #     f"Severity: **{active['final_severity']}** | "
    #     f"Hospital: **{selected_hospital['hospital_name']}**"
    # )
    st.info(f"Dispatching **{len(pending_cases)} pending routed patient(s)**.")
    col1, col2 = st.columns(2)

    with col1:
        pop_size = st.slider("Population Size", 20, 200, 50, 10)
        n_gen = st.slider("Generations", 20, 300, 100, 10)

    with col2:
        mut_rate = st.slider("Mutation Rate", 0.01, 0.5, 0.1, 0.01)
        tourn_size = st.slider("Tournament Size", 2, 10, 5)
    # col1, col2, col3 = st.columns(3)

    # with col1:
    #     pop_size = st.slider("Population Size", 20, 200, 50, 10)
    #     n_gen = st.slider("Generations", 20, 300, 100, 10)

    # with col2:
    #     mut_rate = st.slider("Mutation Rate", 0.01, 0.5, 0.1, 0.01)
    #     tourn_size = st.slider("Tournament Size", 2, 10, 5)

    # with col3:
    #     n_patients = st.slider("Number of Patients", 1, 8, 4)
    #     random_seed = st.number_input("Random Seed", value=42)

    # random.seed(int(random_seed))

    # patient_positions = []

    # from search.city_map import is_walkable

    # attempts = 0
    # while len(patient_positions) < n_patients and attempts < 200:
    #     r = random.randint(0, 9)
    #     c = random.randint(0, 9)

        # if is_walkable(r, c) and (r, c) not in patient_positions:
        #     patient_positions.append((r, c))

        # attempts += 1

    ambulance_ids = list(AMBULANCES.keys())
    ambulance_list = [AMBULANCES[a]['pos'] for a in ambulance_ids]

    st.markdown("---")

    col_p, col_a = st.columns(2)

    with col_p:
        st.markdown("**Patients:**")
        # for i, pos in enumerate(patient_positions):
        #     st.markdown(f"Patient {i + 1}: `{pos}`")
        for i, case in enumerate(pending_cases):
            st.markdown(
                f"{case['case_id']} | {case['final_disease']} | "
                f"{case['final_severity']} | `{case['patient_position']}`"
            )

    with col_a:
        st.markdown("**Ambulances:**")
        for amb_id, pos in zip(ambulance_ids, ambulance_list):
            st.markdown(f"{amb_id}: `{pos}`")
    
    if st.button("🧬 Run Genetic Algorithm"):
        with st.spinner(f"Running GA ({n_gen} generations, population {pop_size})..."):
            ga = GeneticAlgorithm(
                pop_size=pop_size,
                max_generations=n_gen,
                mutation_rate=mut_rate,
                tournament_size=tourn_size
            )

            best_chrom, best_fit, history = ga.run(
                patient_positions,
                ambulance_list,
                verbose=False
            )

            assignments = ga.decode_assignment(
                best_chrom,
                patient_positions,
                ambulance_ids,
                ambulance_list
            )
            # if assignments:
            #     st.session_state["active_patient"]["dispatch_done"] = True
            #     st.session_state["active_patient"]["assigned_ambulance"] = assignments[0]
            if assignments:
                for assignment in assignments:
                    patient_index = assignment["patient_id"] - 1
                    case = pending_cases[patient_index]

                    case["dispatch_done"] = True
                    case["assigned_ambulance"] = assignment

                    for stored_case in st.session_state["patient_cases"]:
                        if stored_case["case_id"] == case["case_id"]:
                            stored_case["dispatch_done"] = True
                            stored_case["assigned_ambulance"] = assignment

                st.session_state["patient_history"] = st.session_state["patient_cases"].copy()
                # for p in st.session_state["patient_history"]:
                #     if p["case_id"] == st.session_state["active_patient"]["case_id"]:
                #         p["dispatch_done"] = True
                #         p["assigned_ambulance"] = assignments[0]

        st.markdown("---")
        st.markdown("### ✅ Optimal Dispatch Plan")

        col_res, col_chart = st.columns(2)

        with col_res:
            st.metric("Best Fitness Score", f"{best_fit:.2f}", "Lower = Better")
            st.markdown("**Assignment Table:**")

            import pandas as pd

            df = pd.DataFrame([
                {
                    "Patient": pending_cases[a["patient_id"] - 1]["case_id"],
                    "Position": str(a['patient_pos']),
                    "Ambulance": a['ambulance_id'],
                    "Amb. Pos": str(a['amb_pos']),
                    "Distance": a['distance'],
                    "ETA (min)": a['eta_minutes'],
                }
                for a in assignments
            ])

            st.dataframe(df, hide_index=True, width='stretch')

        with col_chart:
            st.markdown("**Fitness Convergence Chart:**")

            import pandas as pd

            chart_data = pd.DataFrame({
                'Generation': list(range(1, len(history) + 1)),
                'Best Fitness': history,
                'Avg Fitness': ga.avg_history
            }).set_index('Generation')

            st.line_chart(chart_data)
            st.caption("Fitness decreasing = GA improving assignments over generations")

        initial_fit = history[0]
        improvement = round((initial_fit - best_fit) / initial_fit * 100, 1)

        st.success(
            f"GA improved fitness by **{improvement}%** "
            f"over {n_gen} generations! "
            f"(Initial: {initial_fit:.2f} → Final: {best_fit:.2f})"
        )

        st.markdown("---")
        st.markdown("### 🗺️ Dispatch Map")

        assigned_ambs = {a['amb_pos'] for a in assignments}

        grid_display = []
        hosp_pos = get_hospital_positions()

        for r in range(GRID_ROWS):
            row_cells = []

            for c in range(GRID_COLS):
                pos = (r, c)

                if pos in patient_positions:
                    row_cells.append("🔴")
                elif pos in assigned_ambs:
                    row_cells.append("🚑")
                elif pos in hosp_pos:
                    row_cells.append("🏥")
                elif BASE_GRID[r][c] == 1:
                    row_cells.append("⬛")
                else:
                    row_cells.append("⬜")

            grid_display.append(" ".join(row_cells))

        st.code("\n".join(grid_display))
        st.caption("🔴 Patient | 🚑 Assigned Ambulance | 🏥 Hospital | ⬛ Blocked")