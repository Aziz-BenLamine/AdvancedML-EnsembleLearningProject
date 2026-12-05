"""Simple clinical decision-support prototype.

Run from the Project directory with: streamlit run app/app.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.config import MODEL_DIR, RANDOM_STATE, RESULT_DIR, TEST_SIZE
from src.data_loading import SPECS, DatasetSpec, load_dataset
from src.explain import patient_factors, top_factors
from src.models import build_models
from src.predict import train_and_save

st.set_page_config(
    page_title="Predictive care | Clinical support",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Calm, high-contrast styling: clinical trust on the left, research detail on the right.
st.markdown(
    """
    <style>
    :root {
        --ink: #163544;
        --muted: #617781;
        --teal: #0f7180;
        --teal-soft: #e8f4f3;
        --paper: #f7faf9;
        --line: #dce9e7;
    }
    .stApp { background: var(--paper); color: var(--ink); }
    [data-testid="stSidebar"] { background: #eef6f5; border-right: 1px solid var(--line); }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: var(--ink); }
    .brand { padding: 0.4rem 0 1.4rem 0; }
    .brand-mark { color: var(--teal); font-size: 1.7rem; font-weight: 800; letter-spacing: -0.06em; }
    .brand-name { color: var(--ink); font-size: 1.05rem; font-weight: 700; }
    .brand-sub { color: var(--muted); font-size: 0.78rem; line-height: 1.35; margin-top: 0.25rem; }
    .hero { padding: 0.5rem 0 1.8rem 0; border-bottom: 1px solid var(--line); margin-bottom: 1.5rem; }
    .eyebrow { color: var(--teal); font-size: 0.76rem; font-weight: 800; letter-spacing: 0.12em; text-transform: uppercase; }
    .hero h1 { color: var(--ink); font-size: clamp(2rem, 4vw, 3.2rem); letter-spacing: -0.055em; line-height: 1.02; margin: 0.3rem 0 0.55rem 0; }
    .hero p { color: var(--muted); font-size: 1rem; max-width: 46rem; margin: 0; }
    .section-kicker { color: var(--teal); font-size: 0.76rem; font-weight: 800; letter-spacing: 0.1em; text-transform: uppercase; margin-top: 1.25rem; }
    .section-title { color: var(--ink); font-size: 1.45rem; font-weight: 750; letter-spacing: -0.03em; margin: 0.15rem 0 0.35rem 0; }
    .section-copy { color: var(--muted); margin-bottom: 1rem; }
    .result-card { background: white; border: 1px solid var(--line); border-radius: 14px; padding: 1.2rem 1.3rem; box-shadow: 0 8px 24px rgba(22,53,68,0.06); }
    .result-label { color: var(--muted); font-size: 0.76rem; text-transform: uppercase; letter-spacing: 0.09em; font-weight: 800; }
    .result-number { color: var(--ink); font-size: 2.7rem; font-weight: 800; letter-spacing: -0.06em; line-height: 1.05; margin: 0.35rem 0; }
    .result-note { color: var(--muted); font-size: 0.85rem; }
    .risk-high { border-top: 5px solid #bd5c4d; }
    .risk-mid { border-top: 5px solid #c28a35; }
    .risk-low { border-top: 5px solid #3e8b78; }

    .method-card { min-height: 8.5rem; padding: 1rem; background: #fff; border-top: 3px solid #91aaa8; border-bottom: 1px solid var(--line); }
    .method-card h3 { font-size: 1rem; margin: 0 0 .5rem; color: var(--ink); }
    .method-card p { margin: 0; color: var(--muted); font-size: .9rem; line-height: 1.45; }
    .method-card.stack { border-top-color: var(--teal); background: var(--teal-soft); }
    .method-guide-title { margin: 1.3rem 0 .65rem; color: var(--ink); font-size: 1.05rem; font-weight: 750; }
    .plain-note { background: var(--teal-soft); padding: .9rem 1rem; border-left: 3px solid var(--teal); margin: .6rem 0 1rem; color: var(--ink); }
    .stAlert { border-radius: 8px; }
    .stForm { background: #fff; border: 1px solid var(--line); border-radius: 10px; padding: 1rem; }
    .stButton > button[kind="primary"] { background: var(--teal); border: 0; border-radius: 8px; font-weight: 700; padding: 0.65rem 1.2rem; }
    .stButton > button[kind="primary"]:hover { background: #0a5965; }
    div[data-testid="stMetric"] { background: white; border: 1px solid var(--line); border-radius: 12px; padding: 0.75rem 0.9rem; }
    h2, h3 { color: var(--ink); }
    </style>
    """,
    unsafe_allow_html=True,
)

MODEL_LABELS = {
    "logistic": "Logistic regression · baseline",
    "random_forest": "Random forest · bagging",
    "gradient_boosting": "Gradient boosting · boosting",
    "stacking": "Stacking · combined model",
}

MODEL_GUIDE = {
    "logistic": (
        "Baseline",
        "One simple model finds a straightforward pattern. It gives us a basic score to beat.",
    ),
    "random_forest": (
        "Bagging",
        "Many decision trees learn from different samples, then vote. This can make results steadier.",
    ),
    "gradient_boosting": (
        "Boosting",
        "Small trees are built one after another. Each new tree focuses on mistakes made earlier.",
    ),
    "stacking": (
        "Stacking · main candidate",
        "Random forest and boosting each make a prediction. A final logistic model learns how to combine them.",
    ),
}


def readable(name):
    return str(name).replace("_", " ").replace(".", " ").strip().title()


def show_table(data):
    """Show a table, with a text fallback if Streamlit/pyarrow is broken."""
    try:
        st.dataframe(data, hide_index=True, use_container_width=True)
    except (ImportError, OSError, RuntimeError):
        st.warning(
            "Interactive table display is unavailable; showing a text table instead."
        )
        st.code(data.to_string(index=False))


@st.cache_resource(show_spinner=False)
def get_model(dataset_id, model_name):
    path = MODEL_DIR / f"{dataset_id}_{model_name}.joblib"
    if not path.exists():
        train_and_save(dataset_id, model_name)
    return joblib.load(path)


@st.cache_data(show_spinner=False)
def get_data(dataset_id: str) -> tuple[pd.DataFrame, pd.Series, DatasetSpec]:
    return load_dataset(dataset_id)


@st.cache_resource(show_spinner=False)
def get_heldout_model(
    dataset_id: str, model_name: str
) -> tuple[Pipeline, pd.DataFrame, pd.Series]:
    """Fit once on the training split; return only the untouched test rows for analysis."""
    X, y, _ = get_data(dataset_id)
    X = pd.DataFrame(X).copy(deep=True)
    y = pd.Series(y).copy(deep=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    model = build_models(X)[model_name]
    model.fit(X_train, y_train)
    return model, pd.DataFrame(X_test), pd.Series(y_test)


@st.cache_data(show_spinner=False)
def get_global_factors(dataset_id, model_name):
    model, X_test, y_test = get_heldout_model(dataset_id, model_name)
    return top_factors(model, X_test, y_test, n=8)


@st.cache_data(show_spinner=False)
def get_pr_curve(
    dataset_id: str, model_name: str
) -> tuple[np.ndarray, np.ndarray, float, float]:
    model, X_test, y_test = get_heldout_model(dataset_id, model_name)
    probability = model.predict_proba(X_test.copy(deep=True))[:, 1]
    precision, recall, _ = precision_recall_curve(y_test, probability)
    score = float(average_precision_score(y_test, probability))
    prevalence = float(y_test.mean())
    return precision, recall, score, prevalence


def metric_chart(results):
    """Create a compact visual comparison for researchers."""
    metrics = ["test_accuracy", "test_f1", "test_auc", "test_auprc"]
    labels = ["Accuracy", "F1", "AUC", "AUPRC"]
    figure, axis = plt.subplots(figsize=(10, 4.2))
    figure.patch.set_facecolor("#f7faf9")
    axis.set_facecolor("#f7faf9")
    width = 0.18
    positions = range(len(metrics))
    colors = ["#0f7180", "#4c9a96", "#a76413", "#7b8794"]
    models = list(results["model"])
    for index, (_, row) in enumerate(results.iterrows()):
        values = [row[metric] for metric in metrics]
        shifted = [
            position + (index - (len(models) - 1) / 2) * width for position in positions
        ]
        axis.bar(
            shifted,
            values,
            width=width,
            label=MODEL_GUIDE.get(row["model"], (row["model"], ""))[0],
            color=colors[index % len(colors)],
        )
    axis.set_xticks(list(positions), labels)
    axis.set_ylim(0, 1)
    axis.set_ylabel("Held-out test score")
    axis.grid(axis="y", alpha=0.2)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, ncol=2, loc="lower right")
    figure.tight_layout()
    return figure


def factor_chart(factors, value_column, title, color="#0f7180"):
    """Plot positive/negative patient changes clearly around a zero line."""
    data = factors.copy().sort_values(value_column)
    figure, axis = plt.subplots(figsize=(8, max(3.2, 0.48 * len(data) + 1.2)))
    figure.patch.set_facecolor("#f7faf9")
    axis.set_facecolor("#f7faf9")
    values = data[value_column].astype(float)
    if value_column == "probability_change":
        colors = ["#b45b50" if value > 0 else "#397f70" for value in values]
    else:
        colors = [color] * len(values)
    axis.barh([readable(value) for value in data["feature"]], values, color=colors)
    axis.set_title(title, loc="left", fontweight="bold", color="#163544", pad=12)
    axis.axvline(0, color="#617781", linewidth=0.9)
    axis.grid(axis="x", alpha=0.2)
    axis.set_axisbelow(True)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.tick_params(axis="y", length=0, colors="#163544")
    axis.tick_params(axis="x", colors="#617781")
    if value_column == "probability_change":
        axis.xaxis.set_major_formatter(PercentFormatter(xmax=1))
        axis.set_xlabel("Change in model estimate vs. typical value")
    figure.tight_layout()
    return figure


st.sidebar.markdown(
    """
    <div class="brand">
      <div class="brand-mark">+</div>
      <div class="brand-name">Predictive care</div>
      <div class="brand-sub">A focused workspace for clinical review and model evidence.</div>
    </div>
    """,
    unsafe_allow_html=True,
)
workspace = st.sidebar.radio(
    "Workspace",
    ["Clinical assessment", "Research dashboard"],
    help="Clinical assessment is simplified for patient review. Research dashboard shows the numbers.",
)
st.sidebar.markdown("---")
st.sidebar.caption("Research prototype · fixed seed 42")

st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">Decision support · not diagnosis</div>
      <h1>Clinical estimates. Clear evidence.</h1>
      <p>Review an educational model estimate, see which inputs influenced it, or compare the methods behind the result.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="method-guide-title">Why compare these four methods?</div>',
    unsafe_allow_html=True,
)
guide_columns = st.columns(4)
for column, model_key in zip(
    guide_columns, ("logistic", "random_forest", "gradient_boosting", "stacking")
):
    title, explanation = MODEL_GUIDE[model_key]
    card_class = "method-card stack" if model_key == "stacking" else "method-card"
    column.markdown(
        f'<div class="{card_class}"><h3>{title}</h3><p>{explanation}</p></div>',
        unsafe_allow_html=True,
    )
st.markdown(
    '<div class="plain-note"><strong>Why keep the other models?</strong> They are fair comparison points. Stacking is our main candidate, but it is not guaranteed to win on every dataset or metric, and it is not a clinically approved recommendation.</div>',
    unsafe_allow_html=True,
)

if workspace == "Clinical assessment":
    st.markdown(
        '<div class="section-kicker">Clinical view</div>', unsafe_allow_html=True
    )
    st.markdown(
        '<div class="section-title">New patient assessment</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="section-copy">Enter the available information. The result is a model estimate to review alongside the patient record.</div>',
        unsafe_allow_html=True,
    )

    choices = {
        key: value
        for key, value in SPECS.items()
        if value.binary and value.status == "included"
    }
    select_left, select_right = st.columns([1.45, 1])
    dataset_id = str(
        select_left.selectbox(
            "Condition",
            list(choices),
            format_func=lambda key: choices[key].name,
        )
    )
    model_name = str(
        select_right.selectbox(
            "Prediction method",
            list(MODEL_LABELS),
            index=list(MODEL_LABELS).index("stacking"),
            format_func=lambda key: MODEL_LABELS[key],
            help=MODEL_GUIDE["stacking"][1]
            + " It is a comparison candidate, not a clinical recommendation.",
        )
    )
    st.caption(MODEL_GUIDE[model_name][1])
    X, _, spec = get_data(dataset_id)

    with st.expander("About this dataset", expanded=False):
        st.write(spec.notes)
        st.caption(f"Dataset size: {len(X):,} records | Input fields: {X.shape[1]}")

    st.markdown("### Patient information")
    st.warning(
        "Starting values are typical values from this dataset, not patient measurements. "
        "Replace them with observed values before using the estimate. This prototype does not "
        "support unknown values as a clinical input."
    )
    values = {}
    with st.form("patient_form"):
        columns = st.columns(2)
        for index, name in enumerate(X.columns):
            column = columns[index % 2]
            label = readable(name)
            series = X[name]
            if series.dtype == object:
                options = [str(value) for value in series.dropna().unique()]
                options = sorted(options)
                values[name] = column.selectbox(
                    label, options, key=f"{dataset_id}_{name}"
                )
            else:
                median = float(series.median())
                minimum = float(series.min())
                maximum = float(series.max())
                values[name] = column.number_input(
                    label,
                    min_value=minimum,
                    max_value=maximum,
                    value=median,
                    key=f"{dataset_id}_{name}",
                    help=f"Typical range in this dataset: {minimum:g} to {maximum:g}",
                )
        submitted = st.form_submit_button("Estimate risk", type="primary")

    if submitted:
        with st.spinner("Preparing the estimate..."):
            model = get_model(dataset_id, model_name)
            patient = X.iloc[[0]].copy()
            for name, value in values.items():
                patient[name] = value
            probability = float(model.predict_proba(patient)[0, 1])
            factors = patient_factors(model, X, patient, n=6)

        if probability < 0.33:
            band, risk_class = "Lower estimated probability", "risk-low"
        elif probability < 0.66:
            band, risk_class = "Intermediate estimated probability", "risk-mid"
        else:
            band, risk_class = "Higher estimated probability", "risk-high"

        st.markdown(
            '<div class="section-kicker">Result to review</div>', unsafe_allow_html=True
        )
        st.markdown(
            f"""<div class="result-card {risk_class}">
                <div class="result-label">Estimated positive-class probability</div>
                <div class="result-number">{probability:.1%}</div>
                <div class="result-note">{band} · {MODEL_LABELS[model_name]}</div>
            </div>""",
            unsafe_allow_html=True,
        )
        left, middle, right = st.columns(3)
        left.metric("Probability", f"{probability:.1%}")
        middle.metric("Risk band", band)
        right.metric("Model", MODEL_LABELS[model_name])
        st.caption(
            "This percentage is a model probability, not a calibrated clinical confidence score. "
            "The lower/intermediate/higher bands use prototype cutoffs of 33% and 66%; "
            "they are not clinically validated decision thresholds. Do not use this result alone "
            "for treatment or referral decisions."
        )

        st.markdown("### Which inputs moved the estimate?")
        st.write(
            "One input at a time is replaced with a typical dataset value, then the estimate is recalculated. "
            "Red bars mean the entered value raised the estimate versus typical; green means it lowered it. "
            "These are approximate comparisons, not causes or treatment effects."
        )
        display = factors.copy()
        display["feature"] = display["feature"].map(readable)
        display["direction"] = display["probability_change"].apply(
            lambda value: "Raises estimate" if value > 0 else "Lowers estimate"
        )
        display["change"] = display["probability_change"].map(
            lambda value: f"{value:+.1%}"
        )
        show_table(display[["feature", "direction", "change"]])
        patient_figure = factor_chart(
            factors,
            "probability_change",
            "Change compared with typical values",
            color="#0f7180",
        )
        st.pyplot(patient_figure, use_container_width=True)
        plt.close(patient_figure)
        st.info(
            "Clinical reminder: check the original observations, missing information, "
            "patient history, and current guidelines before acting on this estimate."
        )

else:
    st.markdown(
        '<div class="section-kicker">Research view</div>', unsafe_allow_html=True
    )
    st.markdown(
        '<div class="section-title">Models and evidence</div>', unsafe_allow_html=True
    )
    st.markdown(
        '<div class="section-copy">Compare the models, inspect the important signals, and review ranking performance on an untouched test set.</div>',
        unsafe_allow_html=True,
    )
    choices = {
        key: value
        for key, value in SPECS.items()
        if value.binary and value.status == "included"
    }
    dataset_id = str(
        st.selectbox(
            "Dataset",
            list(choices),
            format_func=lambda key: choices[key].name,
            key="models_dataset",
        )
    )
    model_name = str(
        st.selectbox(
            "Method to inspect",
            list(MODEL_LABELS),
            index=list(MODEL_LABELS).index("stacking"),
            format_func=lambda key: MODEL_LABELS[key],
            key="research_model",
        )
    )
    st.caption(MODEL_GUIDE[model_name][1])
    result_file = RESULT_DIR / "metrics_corrected.csv"
    if result_file.exists():
        results = pd.read_csv(result_file)
        selected = results[results["dataset"] == dataset_id].copy()
        display_columns = {
            "model": "Model",
            "test_accuracy": "Accuracy",
            "test_precision": "Precision",
            "test_recall": "Recall",
            "test_f1": "F1",
            "test_auc": "AUC",
            "test_auprc": "AUPRC",
        }
        st.markdown("### Compare the methods")
        st.caption(
            "Scores below are from the held-out test split. Higher is not automatically better for every clinical use; "
            "review the metric definitions and dataset limitations."
        )
        stacking_rows = selected.loc[selected["model"] == "stacking"].to_dict("records")
        if stacking_rows:
            row = stacking_rows[0]
            metric_left, metric_middle, metric_right = st.columns(3)
            metric_left.metric("Stacking · accuracy", f"{row['test_accuracy']:.1%}")
            metric_middle.metric("Stacking · F1", f"{row['test_f1']:.1%}")
            metric_right.metric("Stacking · AUPRC", f"{row['test_auprc']:.1%}")
        table = selected.loc[:, list(display_columns)].rename(columns=display_columns)
        for column in table.columns[1:]:
            table[column] = table[column].map(lambda value: f"{value:.1%}")
        table["Model"] = table["Model"].map(
            lambda value: MODEL_LABELS.get(value, value)
        )
        show_table(table)
        chart = metric_chart(selected)
        st.pyplot(chart, use_container_width=True)
        plt.close(chart)
        cv_columns = {
            "model": "Model",
            "cv_accuracy_mean": "Accuracy",
            "cv_f1_mean": "F1",
            "cv_auc_mean": "AUC",
            "cv_auprc_mean": "AUPRC",
        }
        cv_table = selected.loc[:, list(cv_columns)].rename(columns=cv_columns)
        for metric in cv_columns.values():
            if metric != "Model":
                std_column = f"cv_{metric.lower()}_std"
                cv_table[metric] = [
                    f"{row[f'cv_{metric.lower()}_mean']:.1%} ± {row[std_column]:.1%}"
                    for _, row in selected.iterrows()
                ]
        cv_table["Model"] = cv_table["Model"].map(
            lambda value: MODEL_LABELS.get(value, value)
        )
        with st.expander(
            "How stable were the scores across training folds?", expanded=False
        ):
            st.caption(
                "Mean ± standard deviation across five training folds. The held-out test set is not used here."
            )
            show_table(cv_table)
    else:
        st.info("Run `python -m src.train` before viewing model results.")

    st.markdown("### Global feature importance")
    st.caption(
        "The model is tested on held-out records. We shuffle one feature at a time: "
        "a larger drop in AUC means the model relied on that feature more. This is an "
        "approximation, not evidence that the feature causes disease."
    )
    try:
        factors = get_global_factors(dataset_id, model_name)
        raw_factors = factors.copy()
        factors["feature"] = factors["feature"].map(readable)
        factors["importance"] = factors["importance"].map(lambda value: f"{value:.3f}")
        show_table(factors)
        importance_figure = factor_chart(
            raw_factors,
            "importance",
            "Global feature importance",
            color="#4c9a96",
        )
        st.pyplot(importance_figure, use_container_width=True)
        plt.close(importance_figure)
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        st.info("Feature importance could not be calculated for this dataset.")
        with st.expander("Technical detail"):
            st.code(str(exc))

    st.markdown("### Precision–recall curve")
    st.caption(
        "Precision asks: of the cases flagged by the model, how many were positive? "
        "Recall asks: of all positive cases, how many did it find? The dashed line is "
        "the result expected from guessing based on how common the positive class is."
    )
    try:
        precision, recall, score, prevalence = get_pr_curve(dataset_id, model_name)
        figure, axis = plt.subplots(figsize=(7, 4))
        figure.patch.set_facecolor("#f7faf9")
        axis.set_facecolor("#f7faf9")
        axis.plot(recall, precision, color="#0f7180", linewidth=2.5, label="Model")
        axis.axhline(
            prevalence,
            color="#a76413",
            linestyle="--",
            linewidth=1.5,
            label=f"No-skill baseline ({prevalence:.1%} positive)",
        )
        axis.set_xlabel("Recall · share of positive cases found")
        axis.set_ylabel("Precision · share of flagged cases that are positive")
        axis.set_title(
            f"{MODEL_GUIDE[model_name][0]} · AUPRC = {score:.3f}", loc="left"
        )
        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1)
        axis.grid(alpha=0.2)
        axis.legend(frameon=False)
        st.pyplot(figure, use_container_width=True)
        plt.close(figure)
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        st.info("The precision–recall curve could not be calculated for this dataset.")
        with st.expander("Technical detail"):
            st.code(str(exc))

    st.info(
        "Model evidence supports discussion; it does not replace clinical examination, "
        "diagnostic testing, or professional judgement."
    )
