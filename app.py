"""Streamlit application for Student Performance Analysis & Prediction System."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from train_model import (
    NOMINAL_FEATURES,
    NUMERIC_FEATURES,
    ORDINAL_FEATURES,
    score_to_tier,
    train_and_evaluate,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "student_performance_dataset.csv"
MODEL_PATH = BASE_DIR / "models" / "best_student_model.joblib"
METRICS_PATH = BASE_DIR / "models" / "evaluation_metrics.json"
TEST_PRED_PATH = BASE_DIR / "models" / "test_predictions.csv"

st.set_page_config(
    page_title="Student Performance Analysis & Prediction",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .main-header {
        font-size: 2.1rem;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #475569;
        margin-bottom: 1.2rem;
    }
    .metric-card {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_dataset() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


@st.cache_data
def load_metrics() -> dict:
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


@st.cache_data
def load_test_predictions() -> pd.DataFrame:
    return pd.read_csv(TEST_PRED_PATH)


@st.cache_resource
def load_model():
    try:
        return joblib.load(MODEL_PATH)
    except Exception:
        # Retrain in-place if pickle format differs across cloud Python/NumPy runtimes
        train_and_evaluate(DATA_PATH, BASE_DIR / "models")
        return joblib.load(MODEL_PATH)


def ensure_artifacts() -> None:
    if not DATA_PATH.exists():
        st.error("Dataset file `student_performance_dataset.csv` is missing.")
        st.stop()
    if not MODEL_PATH.exists() or not METRICS_PATH.exists() or not TEST_PRED_PATH.exists():
        train_and_evaluate(DATA_PATH, BASE_DIR / "models")


def build_recommendations(inputs: dict) -> list[str]:
    """Generate actionable, rule-based study recommendations from student features."""
    tips = []
    if inputs["attendance_rate"] < 75:
        tips.append("Increase class attendance above 80% — attendance strongly correlates with exam readiness.")
    if inputs["study_hours_per_week"] < 12:
        tips.append("Raise weekly focused study time toward 14-18 hours using structured study blocks.")
    if inputs["assignment_completion_rate"] < 75:
        tips.append("Prioritize completing assignments on time to reinforce coursework concepts.")
    if inputs["sleep_hours"] < 6.0:
        tips.append("Improve sleep duration to 7-8 hours per night to reduce fatigue and boost retention.")
    if inputs["stress_level"] >= 7.5:
        tips.append("High stress detected: adopt spaced revision, breaks, or counselor support.")
    if inputs["tutoring_sessions"] == 0 and inputs["previous_gpa"] < 2.8:
        tips.append("Consider 1-2 weekly tutoring sessions for targeted concept review.")
    if not tips:
        tips.append("Strong study habits overall — maintain current routine and practice timed mock exams.")
    return tips


def main() -> None:
    ensure_artifacts()

    df = load_dataset()
    model = load_model()
    metrics = load_metrics()
    test_pred_df = load_test_predictions()

    st.markdown('<div class="main-header">Student Performance Analysis & Prediction System</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Exploratory Data Analysis, Multi-Model ML Benchmarking, and Interactive Score Prediction</div>',
        unsafe_allow_html=True,
    )

    best_row = next(r for r in metrics["model_comparison"] if r["model"] == metrics["best_model"])
    pass_rate = float((df["final_exam_score"] >= 50).mean() * 100)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Students", f"{len(df):,}")
    c2.metric("Average Exam Score", f"{df['final_exam_score'].mean():.1f} / 100")
    c3.metric("Pass Rate (>= 50)", f"{pass_rate:.1f}%")
    c4.metric(f"Best Model R2 ({metrics['best_model']})", f"{best_row['test_r2']:.4f}", f"RMSE {best_row['test_rmse']:.2f}")

    tab_eda, tab_ml, tab_predict, tab_batch = st.tabs(
        [
            "Exploratory Data Analysis",
            "Model Comparison & Diagnostics",
            "Live Score Predictor",
            "Batch CSV Prediction",
        ]
    )

    with tab_eda:
        st.subheader("Target Distribution & Performance Tiers")
        col_left, col_right = st.columns(2)
        with col_left:
            fig_hist = px.histogram(
                df,
                x="final_exam_score",
                color="performance_tier",
                nbins=28,
                marginal="box",
                title="Final Exam Score Distribution by Performance Tier",
                color_discrete_sequence=px.colors.qualitative.Set2,
            )
            fig_hist.update_layout(height=420, xaxis_title="Final Exam Score", yaxis_title="Student Count")
            st.plotly_chart(fig_hist, width="stretch")

        with col_right:
            tier_counts = (
                df["performance_tier"]
                .value_counts()
                .reindex(["At Risk", "Average", "Good", "Excellent"])
                .fillna(0)
                .reset_index()
            )
            tier_counts.columns = ["Performance Tier", "Students"]
            fig_tier = px.bar(
                tier_counts,
                x="Performance Tier",
                y="Students",
                color="Performance Tier",
                text="Students",
                title="Student Breakdown by Performance Tier",
                color_discrete_sequence=["#EF4444", "#F59E0B", "#3B82F6", "#10B981"],
            )
            fig_tier.update_layout(height=420, showlegend=False)
            st.plotly_chart(fig_tier, width="stretch")

        st.subheader("Feature Relationships & Correlations")
        col_corr, col_scatter = st.columns(2)
        with col_corr:
            num_cols_with_target = NUMERIC_FEATURES + ["final_exam_score"]
            corr_matrix = df[num_cols_with_target].corr().round(2)
            fig_corr = px.imshow(
                corr_matrix,
                text_auto=True,
                color_continuous_scale="RdBu_r",
                zmin=-1,
                zmax=1,
                title="Numeric Feature Correlation Matrix",
            )
            fig_corr.update_layout(height=460)
            st.plotly_chart(fig_corr, width="stretch")

        with col_scatter:
            x_axis = st.selectbox(
                "Select Driver Feature to Inspect vs Final Exam Score",
                options=[
                    "study_hours_per_week",
                    "attendance_rate",
                    "previous_gpa",
                    "assignment_completion_rate",
                    "sleep_hours",
                    "stress_level",
                ],
                index=0,
            )
            fig_scat = px.scatter(
                df,
                x=x_axis,
                y="final_exam_score",
                color="performance_tier",
                opacity=0.7,
                title=f"{x_axis.replace('_', ' ').title()} vs Final Exam Score",
                color_discrete_sequence=px.colors.qualitative.Set2,
            )
            valid_xy = df[[x_axis, "final_exam_score"]].dropna()
            slope, intercept = np.polyfit(valid_xy[x_axis], valid_xy["final_exam_score"], 1)
            x_line = np.linspace(valid_xy[x_axis].min(), valid_xy[x_axis].max(), 50)
            fig_scat.add_trace(
                go.Scatter(
                    x=x_line,
                    y=slope * x_line + intercept,
                    mode="lines",
                    name="Linear Trend",
                    line=dict(color="#1E293B", width=2, dash="dash"),
                )
            )
            fig_scat.update_layout(height=410)
            st.plotly_chart(fig_scat, width="stretch")

        st.subheader("Demographic & Resource Impact")
        col_d1, col_d2 = st.columns(2)
        with col_d1:
            fig_edu = px.box(
                df.dropna(subset=["parental_education"]),
                x="parental_education",
                y="final_exam_score",
                color="parental_education",
                category_orders={"parental_education": ["High School", "Associate", "Bachelor", "Master", "PhD"]},
                title="Exam Scores by Parental Education Level",
            )
            fig_edu.update_layout(height=380, showlegend=False)
            st.plotly_chart(fig_edu, width="stretch")

        with col_d2:
            fig_net = px.violin(
                df,
                x="internet_access",
                y="final_exam_score",
                color="internet_access",
                box=True,
                title="Exam Scores by Home Internet Access",
            )
            fig_net.update_layout(height=380, showlegend=False)
            st.plotly_chart(fig_net, width="stretch")

        with st.expander("Dataset Preview & Missing Data Audit"):
            st.write(
                f"Dataset contains **{metrics['dataset_rows']}** students "
                f"(Train split: **{metrics['train_rows']}**, Test split: **{metrics['test_rows']}**)."
            )
            if metrics["missing_values_before_imputation"]:
                miss_df = pd.DataFrame(
                    list(metrics["missing_values_before_imputation"].items()),
                    columns=["Column", "Missing Values (Imputed in Pipeline)"],
                )
                st.dataframe(miss_df, width="stretch", hide_index=True)
            st.dataframe(df.head(20), width="stretch")

    with tab_ml:
        st.subheader("5-Fold Cross-Validation & Test Set Benchmark")
        comp_df = pd.DataFrame(metrics["model_comparison"])
        display_comp = comp_df[
            ["model", "cv_rmse_mean", "cv_r2_mean", "train_r2", "test_rmse", "test_mae", "test_r2", "rmse_ci_95"]
        ].rename(
            columns={
                "model": "Model",
                "cv_rmse_mean": "5-Fold CV RMSE",
                "cv_r2_mean": "5-Fold CV R2",
                "train_r2": "Train R2",
                "test_rmse": "Test RMSE",
                "test_mae": "Test MAE",
                "test_r2": "Test R2",
                "rmse_ci_95": "Test RMSE 95% CI",
            }
        )
        st.dataframe(display_comp, width="stretch", hide_index=True)

        col_m1, col_m2 = st.columns(2)
        with col_m1:
            fig_bench = px.bar(
                comp_df,
                x="test_rmse",
                y="model",
                orientation="h",
                color="test_r2",
                text="test_rmse",
                title="Test Set RMSE Comparison (Lower is Better)",
                color_continuous_scale="Blues",
            )
            fig_bench.update_layout(height=380, yaxis_title="", xaxis_title="Test RMSE")
            st.plotly_chart(fig_bench, width="stretch")

        with col_m2:
            imp_df = pd.DataFrame(metrics["feature_importance"]).head(10)
            fig_imp = px.bar(
                imp_df.sort_values("importance_mean"),
                x="importance_mean",
                y="feature",
                orientation="h",
                error_x="importance_std",
                title=f"Permutation Feature Importance ({metrics['best_model']})",
                color="importance_mean",
                color_continuous_scale="Viridis",
            )
            fig_imp.update_layout(height=380, yaxis_title="", xaxis_title="RMSE Increase When Shuffled")
            st.plotly_chart(fig_imp, width="stretch")

        col_diag1, col_diag2 = st.columns(2)
        with col_diag1:
            fig_avp = px.scatter(
                test_pred_df,
                x="actual_score",
                y="predicted_score",
                opacity=0.75,
                title=f"Actual vs Predicted Exam Score (Held-Out Test Set, n={len(test_pred_df)})",
            )
            fig_avp.add_trace(
                go.Scatter(
                    x=[20, 100],
                    y=[20, 100],
                    mode="lines",
                    name="Ideal Fit (y = x)",
                    line=dict(color="red", dash="dash"),
                )
            )
            fig_avp.update_layout(height=400, xaxis_title="Actual Score", yaxis_title="Predicted Score")
            st.plotly_chart(fig_avp, width="stretch")

        with col_diag2:
            fig_res = px.histogram(
                test_pred_df,
                x="residual",
                nbins=24,
                title="Test Set Residual Distribution (Actual - Predicted)",
                color_discrete_sequence=["#6366F1"],
            )
            fig_res.add_vline(x=0, line_dash="dash", line_color="red")
            fig_res.update_layout(height=400, xaxis_title="Residual (Points)", yaxis_title="Count")
            st.plotly_chart(fig_res, width="stretch")

        st.subheader("Slice-Based Error Analysis (Fairness & Reliability Check)")
        slice_choice = st.selectbox(
            "Inspect Test Set Error Across Subgroups",
            options=list(metrics["slice_error_analysis"].keys()),
        )
        slice_df = pd.DataFrame(metrics["slice_error_analysis"][slice_choice])
        st.dataframe(slice_df, width="stretch", hide_index=True)

    with tab_predict:
        st.subheader("Interactive Student Performance Predictor")
        st.write("Adjust the student's academic, behavioral, and demographic profile below to predict final exam score.")

        col_f1, col_f2, col_f3 = st.columns(3)
        with col_f1:
            study_hours = st.slider("Study Hours per Week", 1.0, 38.0, 16.0, 0.5)
            attendance_rate = st.slider("Attendance Rate (%)", 40.0, 100.0, 86.0, 0.5)
            previous_gpa = st.slider("Previous GPA (0.0 - 4.0)", 1.0, 4.0, 3.15, 0.05)
            assignment_completion = st.slider("Assignment Completion Rate (%)", 20.0, 100.0, 84.0, 1.0)
        with col_f2:
            sleep_hours = st.slider("Sleep Hours / Night", 4.0, 10.0, 7.0, 0.5)
            tutoring_sessions = st.slider("Tutoring Sessions / Month", 0, 8, 2, 1)
            extracurricular_hours = st.slider("Extracurricular Hours / Week", 0.0, 15.0, 4.0, 0.5)
            stress_level = st.slider("Stress Level (1 Low - 10 High)", 1.0, 10.0, 5.0, 0.5)
        with col_f3:
            parental_education = st.selectbox(
                "Parental Education",
                ["High School", "Associate", "Bachelor", "Master", "PhD"],
                index=2,
            )
            internet_access = st.selectbox("Home Internet Access", ["Yes", "No"], index=0)
            learning_style = st.selectbox(
                "Learning Style", ["Visual", "Auditory", "Reading/Writing", "Kinesthetic"], index=0
            )
            gender = st.selectbox("Gender", ["Female", "Male", "Non-Binary"], index=0)

        input_dict = {
            "study_hours_per_week": study_hours,
            "attendance_rate": attendance_rate,
            "previous_gpa": previous_gpa,
            "assignment_completion_rate": assignment_completion,
            "sleep_hours": sleep_hours,
            "tutoring_sessions": tutoring_sessions,
            "extracurricular_hours": extracurricular_hours,
            "stress_level": stress_level,
            "parental_education": parental_education,
            "internet_access": internet_access,
            "learning_style": learning_style,
            "gender": gender,
        }
        input_df = pd.DataFrame([input_dict])[NUMERIC_FEATURES + ORDINAL_FEATURES + NOMINAL_FEATURES]
        predicted_score = float(np.clip(model.predict(input_df)[0], 0, 100))
        predicted_tier = score_to_tier(predicted_score)

        res_c1, res_c2 = st.columns([1, 2])
        with res_c1:
            fig_gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=predicted_score,
                    title={"text": f"Predicted Score ({predicted_tier})"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": "#1D4ED8"},
                        "steps": [
                            {"range": [0, 50], "color": "#FEE2E2"},
                            {"range": [50, 65], "color": "#FEF3C7"},
                            {"range": [65, 80], "color": "#DBEAFE"},
                            {"range": [80, 100], "color": "#D1FAE5"},
                        ],
                    },
                )
            )
            fig_gauge.update_layout(height=300, margin=dict(l=20, r=20, t=50, b=20))
            st.plotly_chart(fig_gauge, width="stretch")

        with res_c2:
            st.markdown("#### Personalized Recommendations")
            for tip in build_recommendations(input_dict):
                st.info(tip)

            # What-if curve: varying study hours from 4 to 32 while holding other inputs fixed
            study_grid = np.linspace(4, 32, 15)
            sim_rows = pd.DataFrame([input_dict] * len(study_grid))
            sim_rows["study_hours_per_week"] = study_grid
            sim_preds = np.clip(model.predict(sim_rows[NUMERIC_FEATURES + ORDINAL_FEATURES + NOMINAL_FEATURES]), 0, 100)
            fig_sim = px.line(
                x=study_grid,
                y=sim_preds,
                markers=True,
                title="What-If Simulation: Predicted Score vs Weekly Study Hours",
                labels={"x": "Study Hours per Week", "y": "Predicted Exam Score"},
            )
            fig_sim.add_vline(x=study_hours, line_dash="dash", line_color="green")
            fig_sim.update_layout(height=250, margin=dict(l=20, r=20, t=40, b=20))
            st.plotly_chart(fig_sim, width="stretch")

    with tab_batch:
        st.subheader("Batch Student Prediction (CSV Upload)")
        st.write("Upload a CSV file containing student feature columns to generate predictions and risk flags.")
        sample_cols = NUMERIC_FEATURES + ORDINAL_FEATURES + NOMINAL_FEATURES
        sample_csv = df[sample_cols].head(10).to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Sample Input CSV (10 Students)",
            data=sample_csv,
            file_name="sample_students_input.csv",
            mime="text/csv",
        )
        uploaded = st.file_uploader("Upload Student CSV", type=["csv"])
        if uploaded is not None:
            batch_df = pd.read_csv(uploaded)
            missing_cols = [c for c in sample_cols if c not in batch_df.columns]
            if missing_cols:
                st.error(f"Missing required columns: {', '.join(missing_cols)}")
            else:
                preds = np.clip(model.predict(batch_df[sample_cols]), 0, 100).round(1)
                out_df = batch_df.copy()
                out_df["predicted_exam_score"] = preds
                out_df["predicted_tier"] = [score_to_tier(s) for s in preds]
                st.success(f"Generated predictions for {len(out_df)} students.")
                st.dataframe(out_df, width="stretch")
                st.download_button(
                    "Download Predictions CSV",
                    data=out_df.to_csv(index=False).encode("utf-8"),
                    file_name="student_predictions_output.csv",
                    mime="text/csv",
                )


if __name__ == "__main__":
    main()
