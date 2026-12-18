"""Generate a realistic Student Performance dataset for analysis and prediction."""

from pathlib import Path
import numpy as np
import pandas as pd


def generate_student_dataset(n_samples: int = 1200, seed: int = 42) -> pd.DataFrame:
    """Create a realistic student performance dataset with natural correlations and noise."""
    rng = np.random.default_rng(seed)

    student_ids = [f"STU-{1001 + i}" for i in range(n_samples)]
    gender = rng.choice(["Female", "Male", "Non-Binary"], size=n_samples, p=[0.49, 0.48, 0.03])
    parental_education = rng.choice(
        ["High School", "Associate", "Bachelor", "Master", "PhD"],
        size=n_samples,
        p=[0.22, 0.20, 0.34, 0.18, 0.06],
    )
    internet_access = rng.choice(["Yes", "No"], size=n_samples, p=[0.88, 0.12])
    learning_style = rng.choice(
        ["Visual", "Auditory", "Reading/Writing", "Kinesthetic"],
        size=n_samples,
        p=[0.32, 0.22, 0.26, 0.20],
    )

    study_hours = np.clip(rng.normal(15.5, 5.5, n_samples), 1.0, 38.0).round(1)
    attendance_rate = np.clip(rng.normal(84.0, 10.5, n_samples), 42.0, 100.0).round(1)
    previous_gpa = np.clip(rng.normal(3.05, 0.55, n_samples), 1.2, 4.0).round(2)
    sleep_hours = np.clip(rng.normal(6.9, 1.1, n_samples), 4.0, 10.0).round(1)
    assignment_completion = np.clip(
        0.55 * attendance_rate + 0.9 * study_hours + rng.normal(18, 8.5, n_samples),
        25.0,
        100.0,
    ).round(1)
    tutoring_sessions = np.clip(rng.poisson(1.6, n_samples), 0, 8)
    extracurricular_hours = np.clip(rng.normal(4.5, 2.8, n_samples), 0.0, 15.0).round(1)
    stress_level = np.clip(
        8.2 - 0.55 * sleep_hours + 0.06 * study_hours + rng.normal(0, 1.3, n_samples),
        1.0,
        10.0,
    ).round(1)

    edu_bonus_map = {
        "High School": 0.0,
        "Associate": 1.2,
        "Bachelor": 2.4,
        "Master": 3.4,
        "PhD": 4.2,
    }
    edu_bonus = np.array([edu_bonus_map[e] for e in parental_education])
    net_bonus = np.where(internet_access == "Yes", 2.2, -1.5)
    sleep_penalty = np.where(sleep_hours < 5.5, -3.5, np.where(sleep_hours > 9.0, -1.0, 1.0))

    raw_score = (
        69.5
        + 1.05 * (study_hours - 15.5)
        + 0.35 * (attendance_rate - 84.0)
        + 9.5 * (previous_gpa - 3.05)
        + 0.18 * (assignment_completion - 78.0)
        + 1.25 * (tutoring_sessions - 1.5)
        - 1.15 * np.maximum(stress_level - 6.0, 0)
        + 0.30 * np.minimum(extracurricular_hours, 6.0)
        + (edu_bonus - 2.0)
        + net_bonus
        + sleep_penalty
        + rng.normal(0, 4.0, n_samples)
    )
    final_exam_score = np.clip(raw_score, 15.0, 100.0).round(1)

    performance_tier = pd.cut(
        final_exam_score,
        bins=[0, 50, 65, 80, 100],
        labels=["At Risk", "Average", "Good", "Excellent"],
        include_lowest=True,
    ).astype(str)

    df = pd.DataFrame(
        {
            "student_id": student_ids,
            "gender": gender,
            "parental_education": parental_education,
            "internet_access": internet_access,
            "learning_style": learning_style,
            "study_hours_per_week": study_hours,
            "attendance_rate": attendance_rate,
            "previous_gpa": previous_gpa,
            "assignment_completion_rate": assignment_completion,
            "sleep_hours": sleep_hours,
            "tutoring_sessions": tutoring_sessions,
            "extracurricular_hours": extracurricular_hours,
            "stress_level": stress_level,
            "final_exam_score": final_exam_score,
            "performance_tier": performance_tier,
        }
    )

    # Introduce a small realistic fraction (~2%) of missing values in non-target features
    for col in ["sleep_hours", "parental_education", "assignment_completion_rate"]:
        missing_idx = rng.choice(df.index, size=int(0.02 * n_samples), replace=False)
        df.loc[missing_idx, col] = np.nan

    return df


if __name__ == "__main__":
    out_path = Path(__file__).resolve().parent / "student_performance_dataset.csv"
    dataset = generate_student_dataset()
    dataset.to_csv(out_path, index=False)
    print(f"Saved {len(dataset)} rows to {out_path}")
