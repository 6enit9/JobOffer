from pathlib import Path
import pickle
import sys

import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "placement_model_v2.pkl"
MODEL_KEY = ("v2", False)  # bump if you change the model code or USE_GENDER

# Using gender to predict who gets a job is unfair, so it is left out by default.
# Set to True only if you really want the model to see it.
USE_GENDER = False
MODEL_KEY = ("v2", USE_GENDER)

NUMERIC = ["ssc_p", "hsc_p", "degree_p", "etest_p", "mba_p"]
CATEGORICAL_BASE = ["ssc_b", "hsc_b", "hsc_s", "degree_t", "workex", "specialisation"]
CATEGORICAL = CATEGORICAL_BASE + (["gender"] if USE_GENDER else [])
FEATURES = NUMERIC + CATEGORICAL

# Plain-English names shown to the user
FEATURE_LABELS = {
    "ssc_p": "Grade 10 / IGCSE score",
    "hsc_p": "Grade 12 / A-Level score",
    "degree_p": "Undergraduate degree score",
    "etest_p": "Employability test score",
    "mba_p": "MBA score",
    "workex": "Work experience",
    "specialisation": "MBA specialisation",
    "degree_t": "Undergraduate field",
    "ssc_b": "Grade 10 exam board",
    "hsc_b": "Grade 12 exam board",
    "hsc_s": "Grade 12 stream",
    "gender": "Gender",
}

VALUE_LABELS = {
    "Mkt&Fin": "Marketing & Finance",
    "Mkt&HR": "Marketing & HR",
    "Sci&Tech": "Science & Technology",
    "Comm&Mgmt": "Commerce & Management",
    "M": "Male",
    "F": "Female",
    "Yes": "Yes",
    "No": "No",
    "Others": "Other",
}

MODEL_NAMES = {
    "LogisticRegression": "Logistic Regression",
    "RandomForestClassifier": "Random Forest",
    "GradientBoostingClassifier": "Gradient Boosting",
}


def pretty(value):
    return VALUE_LABELS.get(value, str(value))


# ----------------------------------------------------------------------------
# Page + styling
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="Placement Chance Checker",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"], .stApp, button, input, select, textarea {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    .stApp {
        background: linear-gradient(160deg, #0D2B30 0%, #0A1F24 100%);
        color: #EAF3F0;
    }
    #MainMenu, footer, header[data-testid="stHeader"] { visibility: hidden; }
    .block-container { padding-top: 2rem; max-width: 1180px; }

    h1, h2, h3, h4, label, p, span, li { color: inherit; }
    h3 { font-weight: 700; letter-spacing: -0.01em; }

    /* Input cards */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: rgba(18, 54, 60, 0.7);
        border: 1px solid #24545B;
        border-radius: 14px;
    }
    div[data-baseweb="select"] > div {
        background: #163A40;
        color: #EAF3F0;
        border-color: #2C6169;
    }
    div[data-baseweb="select"] span { color: #EAF3F0; }
    div[data-testid="stExpander"] {
        background: rgba(18, 54, 60, 0.7);
        border: 1px solid #24545B;
        border-radius: 14px;
    }

    /* Header */
    .hero { margin-bottom: 1.5rem; }
    .hero h1 {
        font-size: 2.3rem; font-weight: 800; margin: 0;
        letter-spacing: -0.02em; color: #FFFFFF;
    }
    .hero p { margin: 0.4rem 0 0 0; color: #9CBDB8; font-size: 1.05rem; max-width: 60ch; }
    .trust {
        display: inline-block; margin-top: 0.9rem;
        background: #12363C; border: 1px solid #2C6169; color: #BFE3DB;
        padding: 5px 14px; border-radius: 999px; font-size: 0.85rem; font-weight: 600;
    }

    /* Result card */
    .result {
        background: #12363C; border: 1px solid var(--tone);
        border-radius: 18px; padding: 22px 24px 20px 24px; text-align: center;
    }
    .gauge { width: 100%; max-width: 330px; }
    .g-track { fill: none; stroke: #24545B; stroke-width: 14; stroke-linecap: round; }
    .g-fill  { fill: none; stroke: var(--tone); stroke-width: 14; stroke-linecap: round; }
    .g-num   { font-size: 42px; font-weight: 800; fill: #FFFFFF; }
    .verdict { font-size: 1.5rem; font-weight: 800; color: var(--tone); margin-top: 2px; }
    .result p { color: #CFE6E1; margin: 6px 0 0 0; font-size: 1rem; }

    /* Drivers */
    .drv { margin: 0 0 14px 0; }
    .drv-top { display: flex; justify-content: space-between; gap: 12px; font-size: 0.95rem; }
    .drv-top em { color: #9CBDB8; font-style: normal; margin-left: 4px; }
    .drv-top b.pos { color: #5EE0A0; white-space: nowrap; }
    .drv-top b.neg { color: #FF9C7F; white-space: nowrap; }
    .bar { height: 8px; background: #1B464D; border-radius: 99px; margin-top: 6px; overflow: hidden; }
    .bar span { display: block; height: 100%; border-radius: 99px; }
    .bar span.pos { background: #5EE0A0; }
    .bar span.neg { background: #FF9C7F; }
    .group-title { font-weight: 700; margin: 18px 0 10px 0; font-size: 1.05rem; }
    .hint { color: #9CBDB8; font-size: 0.85rem; margin: 0 0 12px 0; }

    .tip {
        background: rgba(94, 224, 160, 0.08); border: 1px solid rgba(94, 224, 160, 0.35);
        border-radius: 12px; padding: 10px 14px; margin-bottom: 8px;
        display: flex; justify-content: space-between; gap: 12px; font-size: 0.95rem;
    }
    .tip b { color: #5EE0A0; white-space: nowrap; }
    .fine { color: #7FA39E; font-size: 0.82rem; margin-top: 14px; }
</style>
""",
    unsafe_allow_html=True,
)


def html(s: str) -> str:
    """Collapse indented HTML so Markdown never treats it as a code block."""
    return "".join(line.strip() for line in s.splitlines())


# ----------------------------------------------------------------------------
# Data + model
# ----------------------------------------------------------------------------
def find_csv_file():
    required = {"status"} | set(NUMERIC) | set(CATEGORICAL)
    for folder in [BASE_DIR, Path.cwd(), Path.home() / "Downloads"]:
        if not folder.exists():
            continue
        for csv_file in folder.glob("*.csv"):
            try:
                if required <= set(pd.read_csv(csv_file, nrows=1).columns):
                    return csv_file
            except Exception:
                continue
    return None


def train_new_model(df):
    X = df[FEATURES]
    y = df["status"].map({"Placed": 1, "Not Placed": 0})

    preprocessor = ColumnTransformer(
        [
            (
                "num",
                Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]),
                NUMERIC,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="most_frequent")),
                        ("oh", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                CATEGORICAL,
            ),
        ]
    )
    base = Pipeline([("preprocessor", preprocessor), ("classifier", LogisticRegression())])

    # Try three kinds of model with several settings each, and keep whichever
    # scores best on students it was NOT trained on (5-fold cross-validation).
    param_grid = [
        {
            "classifier": [LogisticRegression(max_iter=2000)],
            "classifier__C": [0.03, 0.1, 0.3, 1, 3, 10],
        },
        {
            "classifier": [RandomForestClassifier(random_state=42)],
            "classifier__n_estimators": [300],
            "classifier__max_depth": [3, 5, None],
            "classifier__min_samples_leaf": [1, 3, 5],
        },
        {
            "classifier": [GradientBoostingClassifier(random_state=42)],
            "classifier__n_estimators": [100, 200],
            "classifier__learning_rate": [0.03, 0.1],
            "classifier__max_depth": [2, 3],
        },
    ]
    search = GridSearchCV(
        base,
        param_grid,
        scoring={"auc": "roc_auc", "acc": "accuracy"},
        refit="auc",
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        n_jobs=1,
    )
    search.fit(X, y)

    best = search.best_estimator_
    i = search.best_index_
    model_class = type(best.named_steps["classifier"]).__name__

    return {
        "key": MODEL_KEY,
        "pipeline": best,
        "accuracy": float(search.cv_results_["mean_test_acc"][i]),
        "model_name": MODEL_NAMES.get(model_class, model_class),
        "n_students": int(len(df)),
        # Typical student: used as the comparison point for the explanations
        "baseline": {
            **{c: float(X[c].median()) for c in NUMERIC},
            **{c: X[c].mode().iloc[0] for c in CATEGORICAL},
        },
        "options": {c: sorted(X[c].dropna().unique().tolist()) for c in CATEGORICAL},
    }


@st.cache_resource(show_spinner="Getting the model ready (first run only)...")
def load_model():
    csv_file = find_csv_file()
    if csv_file is None:
        return None

    if MODEL_PATH.exists() and MODEL_PATH.stat().st_mtime > csv_file.stat().st_mtime:
        try:
            with open(MODEL_PATH, "rb") as f:
                artifact = pickle.load(f)
            if artifact.get("key") == MODEL_KEY:
                return artifact
        except Exception:
            pass

    df = pd.read_csv(csv_file).dropna(subset=["status"])
    artifact = train_new_model(df)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(artifact, f)
    return artifact


artifact = load_model()
if artifact is None:
    msg = (
        "Could not find the student data. Put the placement CSV (the one with a 'status' column) "
        f"in the same folder as this script ({BASE_DIR}), then run: streamlit run {Path(__file__).name}"
    )
    st.error(msg)
    print(msg, file=sys.stderr)
    st.stop()

pipeline = artifact["pipeline"]
baseline = artifact["baseline"]
options = artifact["options"]


def default_index(col):
    return options[col].index(baseline[col])


def round_half(x):
    return round(x * 2) / 2


# ----------------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------------
st.markdown(
    html(
        f"""
<div class="hero">
    <h1>Placement Chance Checker</h1>
    <p>Enter your grades and background to see how likely students with a similar profile were to get a job offer.</p>
    <span class="trust">Right about {artifact['accuracy'] * 100:.0f}% of the time on students it had not seen before</span>
</div>
"""
    ),
    unsafe_allow_html=True,
)

left_col, right_col = st.columns([1.25, 1], gap="large")

# ----------------------------------------------------------------------------
# Inputs
# ----------------------------------------------------------------------------
with left_col:
    st.markdown("### Your profile")
    st.caption("Results update as you change anything.")

    with st.container(border=True):
        st.markdown("**Your grades**")
        c1, c2 = st.columns(2)
        with c1:
            ssc_p = st.slider(
                "Grade 10 / IGCSE score (%)", 30.0, 100.0, round_half(baseline["ssc_p"]), 0.5,
                help="Your final percentage in Grade 10 (or IGCSE).",
            )
            degree_p = st.slider(
                "Undergraduate degree score (%)", 30.0, 100.0, round_half(baseline["degree_p"]), 0.5,
                help="Your overall percentage in your first degree.",
            )
        with c2:
            hsc_p = st.slider(
                "Grade 12 / A-Level score (%)", 30.0, 100.0, round_half(baseline["hsc_p"]), 0.5,
                help="Your final percentage in Grade 12 (or A-Levels).",
            )
            mba_p = st.slider(
                "MBA score (%)", 30.0, 100.0, round_half(baseline["mba_p"]), 0.5,
                help="Your percentage in your MBA or other postgraduate course.",
            )

    with st.container(border=True):
        st.markdown("**Skills and experience**")
        c3, c4 = st.columns(2)
        with c3:
            etest_p = st.slider(
                "Employability test score (%)", 30.0, 100.0, round_half(baseline["etest_p"]), 0.5,
                help="Your score on the job-readiness test run by your school.",
            )
            workex = st.selectbox(
                "Do you have work experience?", options["workex"],
                index=default_index("workex"), format_func=pretty,
                help="Jobs or internships before or during your studies.",
            )
        with c4:
            specialisation = st.selectbox(
                "MBA specialisation", options["specialisation"],
                index=default_index("specialisation"), format_func=pretty,
            )
            degree_t = st.selectbox(
                "Undergraduate field", options["degree_t"],
                index=default_index("degree_t"), format_func=pretty,
            )

    with st.expander("More about your background (optional)"):
        c5, c6, c7 = st.columns(3)
        with c5:
            ssc_b = st.selectbox(
                "Grade 10 exam board", options["ssc_b"],
                index=default_index("ssc_b"), format_func=pretty,
            )
        with c6:
            hsc_b = st.selectbox(
                "Grade 12 exam board", options["hsc_b"],
                index=default_index("hsc_b"), format_func=pretty,
            )
        with c7:
            hsc_s = st.selectbox(
                "Grade 12 stream", options["hsc_s"],
                index=default_index("hsc_s"), format_func=pretty,
            )
        if USE_GENDER:
            gender = st.selectbox("Gender", options["gender"], index=default_index("gender"), format_func=pretty)

# ----------------------------------------------------------------------------
# Prediction + plain-language explanation
# ----------------------------------------------------------------------------
row = {
    "ssc_p": ssc_p, "hsc_p": hsc_p, "degree_p": degree_p, "etest_p": etest_p, "mba_p": mba_p,
    "ssc_b": ssc_b, "hsc_b": hsc_b, "hsc_s": hsc_s, "degree_t": degree_t,
    "workex": workex, "specialisation": specialisation,
}
if USE_GENDER:
    row["gender"] = gender


def chances(rows):
    return pipeline.predict_proba(pd.DataFrame(rows)[FEATURES])[:, 1]


p = float(chances([row])[0])

# How much does each answer move your chance compared with a typical past student?
variants = [{**row, f: baseline[f]} for f in FEATURES]
impacts = (p - chances(variants)) * 100  # in percentage points

drivers = []
for feature, impact in zip(FEATURES, impacts):
    if abs(impact) < 0.5:
        continue  # about average, nothing to say
    value = row[feature]
    shown = f"{value:.0f}%" if feature in NUMERIC else pretty(value)
    drivers.append((FEATURE_LABELS[feature], shown, float(impact)))

helping = sorted([d for d in drivers if d[2] > 0], key=lambda d: -d[2])[:3]
hurting = sorted([d for d in drivers if d[2] < 0], key=lambda d: d[2])[:3]
max_abs = max([abs(d[2]) for d in helping + hurting], default=1)


def driver_html(items):
    out = ""
    for label, shown, impact in items:
        tone = "pos" if impact > 0 else "neg"
        sign = "+" if impact > 0 else "-"
        width = max(5, abs(impact) / max_abs * 100)
        out += (
            f'<div class="drv"><div class="drv-top"><span>{label}<em>{shown}</em></span>'
            f'<b class="{tone}">{sign}{abs(impact):.0f} points</b></div>'
            f'<div class="bar"><span class="{tone}" style="width:{width:.0f}%"></span></div></div>'
        )
    return out


# "What if" ideas: things a person could actually work on
ideas = []
if "Yes" in options["workex"] and workex != "Yes":
    ideas.append(("Get some work experience, even an internship", {"workex": "Yes"}))
if etest_p < 100:
    ideas.append(("Raise your employability test score by 10 points", {"etest_p": min(100.0, etest_p + 10)}))
if degree_p < 100:
    ideas.append(("Raise your degree score by 5 points", {"degree_p": min(100.0, degree_p + 5)}))
if mba_p < 100:
    ideas.append(("Raise your MBA score by 5 points", {"mba_p": min(100.0, mba_p + 5)}))

scored_ideas = []
if ideas:
    idea_probs = chances([{**row, **change} for _, change in ideas])
    for (text, _), new_p in zip(ideas, idea_probs):
        gain = (float(new_p) - p) * 100
        if gain >= 1:
            scored_ideas.append((text, gain))
scored_ideas = sorted(scored_ideas, key=lambda t: -t[1])[:3]

# Verdict wording
if p >= 0.8:
    verdict, tone_color = "Very strong chance", "#5EE0A0"
elif p >= 0.6:
    verdict, tone_color = "Good chance", "#9BE7B8"
elif p >= 0.4:
    verdict, tone_color = "About even", "#F2B84B"
elif p >= 0.2:
    verdict, tone_color = "Lower chance", "#FFA383"
else:
    verdict, tone_color = "Low chance", "#FF8A6B"

in_ten = round(p * 10)
if in_ten >= 10:
    sentence = "Nearly every student with a profile like yours was placed."
elif in_ten <= 0:
    sentence = "Very few students with a profile like yours were placed."
else:
    sentence = f"About {in_ten} in 10 students with a profile like yours were placed."

gauge_fill = max(p, 0.012) * 100

with right_col:
    st.markdown("### Your estimated chance")
    st.markdown(
        html(
            f"""
<div class="result" style="--tone:{tone_color}">
    <svg viewBox="0 0 220 125" class="gauge" role="img" aria-label="Placement chance {p * 100:.0f} percent">
        <path d="M 20 110 A 90 90 0 0 1 200 110" class="g-track" pathLength="100"/>
        <path d="M 20 110 A 90 90 0 0 1 200 110" class="g-fill" pathLength="100"
              stroke-dasharray="100" stroke-dashoffset="{100 - gauge_fill:.1f}"/>
        <text x="110" y="104" text-anchor="middle" class="g-num">{p * 100:.0f}%</text>
    </svg>
    <div class="verdict">{verdict}</div>
    <p>{sentence}</p>
</div>
"""
        ),
        unsafe_allow_html=True,
    )

    st.markdown("### What is shaping this result")
    st.markdown(
        '<p class="hint">Compared with a typical past student. "Points" means percentage points of placement chance.</p>',
        unsafe_allow_html=True,
    )

    if helping:
        st.markdown('<div class="group-title">Working in your favour</div>' + driver_html(helping), unsafe_allow_html=True)
    if hurting:
        st.markdown('<div class="group-title">Holding you back</div>' + driver_html(hurting), unsafe_allow_html=True)
    if not helping and not hurting:
        st.markdown("Your profile is very close to a typical student, so nothing stands out either way.")

    if scored_ideas:
        tips = "".join(f'<div class="tip"><span>{t}</span><b>+{g:.0f} points</b></div>' for t, g in scored_ideas)
        st.markdown('<div class="group-title">What could improve your chances</div>' + tips, unsafe_allow_html=True)

    st.markdown(
        '<p class="fine">This is an estimate based on past students, not a promise. '
        "It shows patterns, not what any one employer will decide.</p>",
        unsafe_allow_html=True,
    )

with st.expander("How does this work?"):
    st.markdown(
        f"""
The tool learned from **{artifact['n_students']} past students** and whether each one got a job.
It tried three kinds of prediction models and kept the best one: **{artifact['model_name']}**.

On students it was not trained on, it was right about **{artifact['accuracy'] * 100:.0f}%** of the time.
With a small amount of data, treat the result as a rough guide.
"""
    )