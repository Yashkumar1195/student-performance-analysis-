"""Build a static, self-contained GitHub Pages website (index.html) with a live JS Ridge predictor."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ml_models import ALL_FEATURES, NOMINAL_FEATURES, NUMERIC_FEATURES, ORDINAL_ORDER

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "student_performance_dataset.csv"
METRICS_PATH = BASE_DIR / "models" / "evaluation_metrics.json"
MODEL_PATH = BASE_DIR / "models" / "best_student_model.joblib"
OUTPUT_HTML = BASE_DIR / "index.html"

GITHUB_REPO_URL = "https://github.com/Yashkumar1195/student-performance-analysis-"


def export_model_payload() -> dict:
    """Export trained preprocessor + Ridge regression weights for exact in-browser inference."""
    pipeline = joblib.load(MODEL_PATH)
    prep = pipeline.preprocessor
    est = pipeline.estimator
    return {
        "numeric_features": NUMERIC_FEATURES,
        "ordinal_order": ORDINAL_ORDER,
        "nominal_features": NOMINAL_FEATURES,
        "nominal_categories": prep.nominal_categories,
        "num_means": [float(x) for x in prep.num_means],
        "num_stds": [float(x) for x in prep.num_stds],
        "weights": [float(x) for x in est.weights_],
        "bias": float(est.bias_),
    }


def build_html() -> Path:
    df = pd.read_csv(DATA_PATH)
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    model_payload = export_model_payload()

    best_row = next(r for r in metrics["model_comparison"] if r["model"] == metrics["best_model"])
    pass_rate = float((df["final_exam_score"] >= 50).mean() * 100)
    mean_score = float(df["final_exam_score"].mean())

    tier_order = ["At Risk", "Average", "Good", "Excellent"]
    tier_counts = {
        tier: int((df["performance_tier"] == tier).sum()) for tier in tier_order
    }
    max_tier = max(tier_counts.values()) or 1

    tier_colors = {
        "At Risk": "#EF4444",
        "Average": "#F59E0B",
        "Good": "#3B82F6",
        "Excellent": "#10B981",
    }

    tier_bars_html = ""
    for tier in tier_order:
        cnt = tier_counts[tier]
        pct_width = (cnt / max_tier) * 100
        pct_share = (cnt / len(df)) * 100
        tier_bars_html += f"""
        <div class="bar-row">
          <div class="bar-label">{tier}</div>
          <div class="bar-track">
            <div class="bar-fill" style="width:{pct_width:.1f}%;background:{tier_colors[tier]};"></div>
          </div>
          <div class="bar-val">{cnt} ({pct_share:.1f}%)</div>
        </div>"""

    top_imp = metrics["feature_importance"][:8]
    max_imp = max((item["importance_mean"] for item in top_imp), default=1.0) or 1.0
    imp_bars_html = ""
    for item in top_imp:
        val = max(0.0, item["importance_mean"])
        w = (val / max_imp) * 100
        label = item["feature"].replace("_", " ").title()
        imp_bars_html += f"""
        <div class="bar-row">
          <div class="bar-label">{label}</div>
          <div class="bar-track">
            <div class="bar-fill" style="width:{w:.1f}%;background:#0D9488;"></div>
          </div>
          <div class="bar-val">+{val:.2f} RMSE</div>
        </div>"""

    comp_rows_html = ""
    for r in metrics["model_comparison"]:
        badge = '<span class="badge-best">Best</span>' if r["model"] == metrics["best_model"] else ""
        comp_rows_html += f"""
        <tr>
          <td><strong>{r['model']}</strong> {badge}</td>
          <td>{r['cv_rmse_mean']:.3f}</td>
          <td>{r['test_rmse']:.3f}</td>
          <td>{r['test_mae']:.3f}</td>
          <td>{r['test_r2']:.4f}</td>
          <td>[{r['rmse_ci_95'][0]:.2f}, {r['rmse_ci_95'][1]:.2f}]</td>
        </tr>"""

    model_json = json.dumps(model_payload)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Student Performance Analysis &amp; Prediction System</title>
  <style>
    :root {{
      --bg: #f8fafc;
      --card: #ffffff;
      --text: #0f172a;
      --muted: #475569;
      --border: #e2e8f0;
      --primary: #1e3a8a;
      --accent: #2563eb;
      --teal: #0d9488;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.55;
    }}
    .hero {{
      background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 65%, #1d4ed8 100%);
      color: #ffffff;
      padding: 3.2rem 1.5rem 2.8rem;
    }}
    .container {{
      max-width: 1120px;
      margin: 0 auto;
    }}
    .hero-tag {{
      display: inline-block;
      background: rgba(255, 255, 255, 0.14);
      border: 1px solid rgba(255, 255, 255, 0.24);
      padding: 0.25rem 0.75rem;
      border-radius: 999px;
      font-size: 0.82rem;
      letter-spacing: 0.03em;
      margin-bottom: 0.8rem;
    }}
    .hero h1 {{
      margin: 0 0 0.6rem;
      font-size: clamp(1.75rem, 3.2vw, 2.55rem);
      line-height: 1.2;
    }}
    .hero p {{
      margin: 0 0 1.4rem;
      max-width: 740px;
      color: #cbd5e1;
      font-size: 1.04rem;
    }}
    .btn-row {{
      display: flex;
      flex-wrap: wrap;
      gap: 0.75rem;
    }}
    .btn {{
      display: inline-block;
      padding: 0.62rem 1.15rem;
      border-radius: 8px;
      text-decoration: none;
      font-weight: 600;
      font-size: 0.92rem;
      transition: transform 0.12s ease, opacity 0.12s ease;
    }}
    .btn:hover {{ transform: translateY(-1px); opacity: 0.95; }}
    .btn-primary {{ background: #ffffff; color: #1e3a8a; }}
    .btn-secondary {{ background: rgba(255,255,255,0.14); color: #ffffff; border: 1px solid rgba(255,255,255,0.3); }}

    main {{ padding: 2rem 1.5rem 3.5rem; }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
      gap: 1rem;
      margin-top: -3.2rem;
      margin-bottom: 2rem;
    }}
    .kpi-card {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 1.15rem 1.25rem;
      box-shadow: 0 6px 18px rgba(15, 23, 42, 0.06);
    }}
    .kpi-label {{ font-size: 0.84rem; color: var(--muted); font-weight: 600; }}
    .kpi-value {{ font-size: 1.7rem; font-weight: 700; color: var(--primary); margin-top: 0.25rem; }}
    .kpi-sub {{ font-size: 0.8rem; color: var(--teal); font-weight: 600; margin-top: 0.15rem; }}

    section {{ margin-bottom: 2.2rem; }}
    .section-title {{
      font-size: 1.35rem;
      font-weight: 700;
      color: var(--primary);
      margin: 0 0 0.85rem;
      padding-bottom: 0.45rem;
      border-bottom: 2px solid var(--border);
    }}
    .card {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 1.35rem;
      box-shadow: 0 2px 10px rgba(15, 23, 42, 0.03);
    }}
    .two-col {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
      gap: 1.25rem;
    }}
    .predictor-grid {{
      display: grid;
      grid-template-columns: 1.35fr 1fr;
      gap: 1.5rem;
      align-items: start;
    }}
    @media (max-width: 860px) {{
      .predictor-grid {{ grid-template-columns: 1fr; }}
    }}
    .form-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
      gap: 0.9rem 1.1rem;
    }}
    .control label {{
      display: flex;
      justify-content: space-between;
      font-size: 0.85rem;
      font-weight: 600;
      color: #334155;
      margin-bottom: 0.25rem;
    }}
    .control input[type="range"] {{
      width: 100%;
      accent-color: var(--accent);
      cursor: pointer;
    }}
    .control select {{
      width: 100%;
      padding: 0.45rem 0.55rem;
      border: 1px solid #cbd5e1;
      border-radius: 7px;
      font-size: 0.9rem;
      background: #ffffff;
    }}
    .result-box {{
      background: #f8fafc;
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 1.25rem;
      text-align: center;
    }}
    .score-big {{
      font-size: 2.8rem;
      font-weight: 800;
      color: var(--primary);
      line-height: 1.1;
      margin: 0.35rem 0;
    }}
    .tier-pill {{
      display: inline-block;
      padding: 0.3rem 0.85rem;
      border-radius: 999px;
      font-weight: 700;
      font-size: 0.88rem;
      color: #ffffff;
      margin-bottom: 0.9rem;
    }}
    .gauge-track {{
      width: 100%;
      height: 12px;
      background: #e2e8f0;
      border-radius: 999px;
      overflow: hidden;
      margin-bottom: 1rem;
    }}
    .gauge-fill {{
      height: 100%;
      transition: width 0.2s ease, background 0.2s ease;
    }}
    .tips-list {{
      text-align: left;
      margin: 0.6rem 0 0;
      padding-left: 1.1rem;
      font-size: 0.88rem;
      color: #334155;
    }}
    .tips-list li {{ margin-bottom: 0.4rem; }}

    .bar-row {{
      display: grid;
      grid-template-columns: 155px 1fr 95px;
      gap: 0.65rem;
      align-items: center;
      margin-bottom: 0.65rem;
      font-size: 0.86rem;
    }}
    .bar-label {{ font-weight: 600; color: #334155; }}
    .bar-track {{ background: #e2e8f0; border-radius: 999px; height: 11px; overflow: hidden; }}
    .bar-fill {{ height: 100%; border-radius: 999px; }}
    .bar-val {{ text-align: right; color: var(--muted); font-weight: 600; font-size: 0.82rem; }}

    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 0.9rem;
    }}
    th, td {{
      padding: 0.65rem 0.75rem;
      border-bottom: 1px solid var(--border);
      text-align: left;
    }}
    th {{ background: #f1f5f9; color: #1e293b; font-weight: 700; }}
    .badge-best {{
      display: inline-block;
      background: #dcfce7;
      color: #166534;
      font-size: 0.72rem;
      font-weight: 700;
      padding: 0.12rem 0.45rem;
      border-radius: 999px;
      margin-left: 0.35rem;
    }}
    .fig-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(310px, 1fr));
      gap: 1.25rem;
    }}
    .fig-card img {{
      width: 100%;
      height: auto;
      border-radius: 8px;
      border: 1px solid var(--border);
    }}
    .fig-caption {{
      font-size: 0.85rem;
      color: var(--muted);
      margin-top: 0.5rem;
    }}
    footer {{
      text-align: center;
      color: var(--muted);
      font-size: 0.85rem;
      padding: 1.5rem 1rem 2.2rem;
      border-top: 1px solid var(--border);
    }}
  </style>
</head>
<body>
  <header class="hero">
    <div class="container">
      <div class="hero-tag">Winter Internship AI / ML Project</div>
      <h1>Student Performance Analysis &amp; Prediction System</h1>
      <p>
        End-to-end exploratory data analysis, multi-model ML benchmarking, and real-time final exam score prediction
        across 1,200 student records. Powered in-browser by the trained Ridge Regression model (Test R&sup2; = {best_row['test_r2']:.4f}).
      </p>
      <div class="btn-row">
        <a class="btn btn-primary" href="#predictor">Try Live Score Predictor</a>
        <a class="btn btn-secondary" href="Student_Performance_Project_Report.pdf" target="_blank">View Project Report (PDF)</a>
        <a class="btn btn-secondary" href="{GITHUB_REPO_URL}" target="_blank">View GitHub Repository</a>
      </div>
    </div>
  </header>

  <main class="container">
    <div class="kpi-grid">
      <div class="kpi-card">
        <div class="kpi-label">Total Students Analyzed</div>
        <div class="kpi-value">{len(df):,}</div>
        <div class="kpi-sub">960 Train / 240 Held-Out Test</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Average Final Exam Score</div>
        <div class="kpi-value">{mean_score:.1f} / 100</div>
        <div class="kpi-sub">Pass Rate (&ge; 50): {pass_rate:.1f}%</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Best ML Model</div>
        <div class="kpi-value">{metrics['best_model']}</div>
        <div class="kpi-sub">Test RMSE: {best_row['test_rmse']:.3f} pts</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Explained Variance (Test R&sup2;)</div>
        <div class="kpi-value">{best_row['test_r2']:.4f}</div>
        <div class="kpi-sub">Test MAE: {best_row['test_mae']:.3f} pts</div>
      </div>
    </div>

    <section id="predictor">
      <h2 class="section-title">Live Interactive Student Score Predictor</h2>
      <div class="card predictor-grid">
        <div class="form-grid">
          <div class="control">
            <label>Study Hours / Week <span id="val-study">16.0</span></label>
            <input type="range" id="study_hours_per_week" min="1" max="38" step="0.5" value="16" />
          </div>
          <div class="control">
            <label>Attendance Rate (%) <span id="val-att">86.0</span></label>
            <input type="range" id="attendance_rate" min="40" max="100" step="0.5" value="86" />
          </div>
          <div class="control">
            <label>Previous GPA (0&ndash;4) <span id="val-gpa">3.15</span></label>
            <input type="range" id="previous_gpa" min="1.0" max="4.0" step="0.05" value="3.15" />
          </div>
          <div class="control">
            <label>Assignment Completion (%) <span id="val-assign">84</span></label>
            <input type="range" id="assignment_completion_rate" min="20" max="100" step="1" value="84" />
          </div>
          <div class="control">
            <label>Sleep Hours / Night <span id="val-sleep">7.0</span></label>
            <input type="range" id="sleep_hours" min="4.0" max="10.0" step="0.5" value="7.0" />
          </div>
          <div class="control">
            <label>Tutoring Sessions / Mo <span id="val-tutor">2</span></label>
            <input type="range" id="tutoring_sessions" min="0" max="8" step="1" value="2" />
          </div>
          <div class="control">
            <label>Extracurricular Hrs / Wk <span id="val-extra">4.0</span></label>
            <input type="range" id="extracurricular_hours" min="0" max="15" step="0.5" value="4" />
          </div>
          <div class="control">
            <label>Stress Level (1&ndash;10) <span id="val-stress">5.0</span></label>
            <input type="range" id="stress_level" min="1" max="10" step="0.5" value="5" />
          </div>
          <div class="control">
            <label>Parental Education</label>
            <select id="parental_education">
              <option>High School</option>
              <option>Associate</option>
              <option selected>Bachelor</option>
              <option>Master</option>
              <option>PhD</option>
            </select>
          </div>
          <div class="control">
            <label>Home Internet Access</label>
            <select id="internet_access">
              <option selected>Yes</option>
              <option>No</option>
            </select>
          </div>
          <div class="control">
            <label>Learning Style</label>
            <select id="learning_style">
              <option selected>Visual</option>
              <option>Auditory</option>
              <option>Reading/Writing</option>
              <option>Kinesthetic</option>
            </select>
          </div>
          <div class="control">
            <label>Gender</label>
            <select id="gender">
              <option selected>Female</option>
              <option>Male</option>
              <option>Non-Binary</option>
            </select>
          </div>
        </div>

        <div class="result-box">
          <div style="font-size:0.88rem;font-weight:700;color:#475569;">PREDICTED FINAL EXAM SCORE</div>
          <div class="score-big" id="pred-score">--</div>
          <div><span class="tier-pill" id="pred-tier">--</span></div>
          <div class="gauge-track"><div class="gauge-fill" id="pred-bar"></div></div>
          <div style="text-align:left;font-weight:700;font-size:0.88rem;color:#1e3a8a;">Personalized Recommendations</div>
          <ul class="tips-list" id="pred-tips"></ul>
        </div>
      </div>
    </section>

    <section>
      <h2 class="section-title">Exploratory Insights &amp; Feature Importance</h2>
      <div class="two-col">
        <div class="card">
          <h3 style="margin-top:0;font-size:1.05rem;">Performance Tier Distribution (n = 1,200)</h3>
          {tier_bars_html}
        </div>
        <div class="card">
          <h3 style="margin-top:0;font-size:1.05rem;">Top Predictors (Permutation Importance)</h3>
          {imp_bars_html}
        </div>
      </div>
    </section>

    <section>
      <h2 class="section-title">5-Fold Cross-Validation &amp; Test Benchmark</h2>
      <div class="card" style="overflow-x:auto;">
        <table>
          <thead>
            <tr>
              <th>Model</th>
              <th>5-Fold CV RMSE</th>
              <th>Test RMSE</th>
              <th>Test MAE</th>
              <th>Test R&sup2;</th>
              <th>Test RMSE 95% CI</th>
            </tr>
          </thead>
          <tbody>
            {comp_rows_html}
          </tbody>
        </table>
      </div>
    </section>

    <section>
      <h2 class="section-title">Analysis &amp; Diagnostic Visualizations</h2>
      <div class="fig-grid">
        <div class="card fig-card">
          <img src="models/report_figures/fig_correlation.png" alt="Feature Correlation Matrix" />
          <div class="fig-caption">Pearson correlation matrix across numeric behavioral and academic drivers.</div>
        </div>
        <div class="card fig-card">
          <img src="models/report_figures/fig_model_comparison.png" alt="Model Comparison and Feature Importance" />
          <div class="fig-caption">Held-out test RMSE comparison and permutation feature importance.</div>
        </div>
        <div class="card fig-card">
          <img src="models/report_figures/fig_diagnostics.png" alt="Actual vs Predicted and Residuals" />
          <div class="fig-caption">Actual vs. predicted exam scores and symmetric residual error distribution.</div>
        </div>
      </div>
    </section>
  </main>

  <footer>
    Student Performance Analysis &amp; Prediction System &bull;
    <a href="{GITHUB_REPO_URL}" target="_blank">GitHub Repository</a> &bull;
    <a href="Student_Performance_Project_Report.pdf" target="_blank">Project Report PDF</a>
  </footer>

  <script>
    const MODEL = {model_json};

    function predictScore(inputs) {{
      const numRaw = MODEL.numeric_features.map(f => Number(inputs[f]));
      const missFlags = MODEL.numeric_features.map(() => 0.0);
      const ordIdx = MODEL.ordinal_order.indexOf(inputs.parental_education);
      const ordVal = ordIdx >= 0 ? ordIdx : -1.0;

      const combinedNum = [...numRaw, ...missFlags, ordVal];
      const scaledNum = combinedNum.map((v, i) => (v - MODEL.num_means[i]) / MODEL.num_stds[i]);

      const nomVec = [];
      for (const col of MODEL.nominal_features) {{
        for (const cat of MODEL.nominal_categories[col]) {{
          nomVec.push(inputs[col] === cat ? 1.0 : 0.0);
        }}
      }}

      const x = [...scaledNum, ...nomVec];
      let pred = MODEL.bias;
      for (let i = 0; i < x.length; i++) {{
        pred += x[i] * MODEL.weights[i];
      }}
      return Math.max(0, Math.min(100, pred));
    }}

    function scoreToTier(score) {{
      if (score < 50) return {{ label: "At Risk", color: "#EF4444" }};
      if (score < 65) return {{ label: "Average", color: "#F59E0B" }};
      if (score < 80) return {{ label: "Good", color: "#3B82F6" }};
      return {{ label: "Excellent", color: "#10B981" }};
    }}

    function buildRecommendations(inputs) {{
      const tips = [];
      if (inputs.attendance_rate < 75) tips.push("Increase class attendance above 80% — attendance strongly correlates with exam readiness.");
      if (inputs.study_hours_per_week < 12) tips.push("Raise weekly focused study time toward 14-18 hours using structured study blocks.");
      if (inputs.assignment_completion_rate < 75) tips.push("Prioritize completing assignments on time to reinforce coursework concepts.");
      if (inputs.sleep_hours < 6.0) tips.push("Improve sleep duration to 7-8 hours per night to reduce fatigue and boost retention.");
      if (inputs.stress_level >= 7.5) tips.push("High stress detected: adopt spaced revision, breaks, or counselor support.");
      if (inputs.tutoring_sessions === 0 && inputs.previous_gpa < 2.8) tips.push("Consider 1-2 weekly tutoring sessions for targeted concept review.");
      if (tips.length === 0) tips.push("Strong study habits overall — maintain current routine and practice timed mock exams.");
      return tips;
    }}

    function updateUI() {{
      const inputs = {{
        study_hours_per_week: parseFloat(document.getElementById("study_hours_per_week").value),
        attendance_rate: parseFloat(document.getElementById("attendance_rate").value),
        previous_gpa: parseFloat(document.getElementById("previous_gpa").value),
        assignment_completion_rate: parseFloat(document.getElementById("assignment_completion_rate").value),
        sleep_hours: parseFloat(document.getElementById("sleep_hours").value),
        tutoring_sessions: parseInt(document.getElementById("tutoring_sessions").value, 10),
        extracurricular_hours: parseFloat(document.getElementById("extracurricular_hours").value),
        stress_level: parseFloat(document.getElementById("stress_level").value),
        parental_education: document.getElementById("parental_education").value,
        internet_access: document.getElementById("internet_access").value,
        learning_style: document.getElementById("learning_style").value,
        gender: document.getElementById("gender").value,
      }};

      document.getElementById("val-study").textContent = inputs.study_hours_per_week.toFixed(1);
      document.getElementById("val-att").textContent = inputs.attendance_rate.toFixed(1);
      document.getElementById("val-gpa").textContent = inputs.previous_gpa.toFixed(2);
      document.getElementById("val-assign").textContent = inputs.assignment_completion_rate.toFixed(0);
      document.getElementById("val-sleep").textContent = inputs.sleep_hours.toFixed(1);
      document.getElementById("val-tutor").textContent = String(inputs.tutoring_sessions);
      document.getElementById("val-extra").textContent = inputs.extracurricular_hours.toFixed(1);
      document.getElementById("val-stress").textContent = inputs.stress_level.toFixed(1);

      const score = predictScore(inputs);
      const tier = scoreToTier(score);

      document.getElementById("pred-score").textContent = score.toFixed(1) + " / 100";
      const tierEl = document.getElementById("pred-tier");
      tierEl.textContent = tier.label;
      tierEl.style.background = tier.color;

      const barEl = document.getElementById("pred-bar");
      barEl.style.width = score.toFixed(1) + "%";
      barEl.style.background = tier.color;

      const tipsEl = document.getElementById("pred-tips");
      tipsEl.innerHTML = buildRecommendations(inputs).map(t => `<li>${{t}}</li>`).join("");
    }}

    document.querySelectorAll("input, select").forEach(el => {{
      el.addEventListener("input", updateUI);
      el.addEventListener("change", updateUI);
    }});
    updateUI();
  </script>
</body>
</html>
"""
    OUTPUT_HTML.write_text(html, encoding="utf-8")
    return OUTPUT_HTML


if __name__ == "__main__":
    out = build_html()
    print(f"Generated website: {out}")
