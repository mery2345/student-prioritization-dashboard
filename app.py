import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from pathlib import Path

# -----------------------------
# Helpers
# -----------------------------
def minmax(series: pd.Series) -> pd.Series:
    s = series.astype(float)
    mn, mx = s.min(), s.max()
    if mx == mn:
        return pd.Series(np.zeros(len(s)), index=s.index)
    return (s - mn) / (mx - mn)

def yesno_to01(s: pd.Series) -> pd.Series:
    return s.astype(str).str.lower().map({"yes": 1, "no": 0}).fillna(0).astype(int)

# -----------------------------
# App config
# -----------------------------
st.set_page_config(page_title="Priorisation des élèves", layout="wide")
st.title("Dashboard – Priorisation des élèves à accompagner")

st.write(
    "Objectif: aider l’équipe pédagogique à identifier rapidement les élèves à prioriser "
    "en combinant **besoin de soutien** (notes) et **complexité d’accompagnement** (indicateurs actionnables)."
)

# -----------------------------
# Load data (robuste encodage + erreurs)
# -----------------------------
@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    # 1) vérifier existence si chemin local
    if not Path(path).exists():
        raise FileNotFoundError(
            f"Fichier introuvable: {path}. "
            "Vérifie le nom ou mets le chemin complet dans la sidebar."
        )

    # 2) essayer plusieurs encodages Windows fréquents
    for enc in ["utf-8", "utf-8-sig", "cp1252", "latin1"]:
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError:
            continue

    # 3) dernier recours : remplacer caractères invalides
    return pd.read_csv(path, encoding="latin1", errors="replace")

# Input chemin CSV
data_path = st.sidebar.text_input("Chemin du fichier CSV", value="exercice_data.csv")

try:
    df = load_data(data_path)
except Exception as e:
    st.error(f"Erreur chargement CSV : {e}")
    st.stop()

# -----------------------------
# Basic cleaning
# -----------------------------
if "FinalGrade" not in df.columns:
    st.error("La colonne 'FinalGrade' est introuvable dans le fichier CSV.")
    st.stop()

df = df.dropna(subset=["FinalGrade"]).copy()

# Convert some columns if needed
if "schoolsup" in df.columns:
    df["schoolsup01"] = yesno_to01(df["schoolsup"])
else:
    df["schoolsup01"] = 0

# -----------------------------
# Sidebar filters
# -----------------------------
st.sidebar.header("Filtres")

# Sexe
if "sex" in df.columns:
    sexes = sorted(df["sex"].dropna().unique().tolist())
    selected_sex = st.sidebar.multiselect("Sexe", options=sexes, default=sexes)
    df = df[df["sex"].isin(selected_sex)]

# Age
if "age" in df.columns:
    age_min, age_max = int(df["age"].min()), int(df["age"].max())
    age_range = st.sidebar.slider("Âge", min_value=age_min, max_value=age_max, value=(age_min, age_max))
    df = df[(df["age"] >= age_range[0]) & (df["age"] <= age_range[1])]

# Support scolaire
show_only_no_support = st.sidebar.checkbox("Afficher uniquement ceux sans soutien scolaire (schoolsup=no)")
if show_only_no_support and "schoolsup" in df.columns:
    df = df[df["schoolsup"].astype(str).str.lower() == "no"]

st.sidebar.header("Pondérations Complexité (ajustables)")
w_abs = st.sidebar.slider("Absences", 0.0, 1.0, 0.30, 0.05)
w_study = st.sidebar.slider("Manque de studytime", 0.0, 1.0, 0.25, 0.05)
w_fail = st.sidebar.slider("Failures", 0.0, 1.0, 0.25, 0.05)
w_alc = st.sidebar.slider("Alcool (Dalc/Walc)", 0.0, 1.0, 0.20, 0.05)

# Normaliser pour somme=1 (pratique)
wsum = w_abs + w_study + w_fail + w_alc
if wsum == 0:
    wsum = 1.0
w_abs, w_study, w_fail, w_alc = (w_abs/wsum, w_study/wsum, w_fail/wsum, w_alc/wsum)

# -----------------------------
# Feature engineering (simple)
# -----------------------------
# Need score (plus grand = plus besoin)
df["need_score"] = 20.0 - df["FinalGrade"].astype(float)

# Normalized components
df["abs_n"] = minmax(df["absences"]) if "absences" in df.columns else 0.0

# studytime: plus faible => plus complexe, donc on inverse après normalisation
if "studytime" in df.columns:
    study_n = minmax(df["studytime"])
    df["study_inv_n"] = 1.0 - study_n
else:
    df["study_inv_n"] = 0.0

df["fail_n"] = minmax(df["failures"]) if "failures" in df.columns else 0.0

if "Dalc" in df.columns and "Walc" in df.columns:
    alc_mean = (df["Dalc"].astype(float) + df["Walc"].astype(float)) / 2.0
    df["alc_n"] = minmax(alc_mean)
else:
    df["alc_n"] = 0.0

# Complexity score
df["complexity_score"] = (
    w_abs * df["abs_n"] +
    w_study * df["study_inv_n"] +
    w_fail * df["fail_n"] +
    w_alc * df["alc_n"]
)

# -----------------------------
# Priority zones
# -----------------------------
if len(df) == 0:
    st.warning("Aucune donnée après filtres. Ajuste les filtres dans la sidebar.")
    st.stop()

need_thr = df["need_score"].quantile(0.75)
comp_thr = df["complexity_score"].quantile(0.75)

def priority_label(row):
    if row["need_score"] >= need_thr and row["complexity_score"] >= comp_thr:
        return "PRIORITÉ MAX"
    if row["need_score"] >= need_thr and row["complexity_score"] < comp_thr:
        return "Besoin élevé / Complexité modérée"
    if row["need_score"] < need_thr and row["complexity_score"] >= comp_thr:
        return "Complexe / Besoin modéré"
    return "Priorité faible"

df["priority"] = df.apply(priority_label, axis=1)

# -----------------------------
# Main viz (scatter)
# -----------------------------
st.subheader("Carte des élèves (Besoin vs Complexité)")

hover_cols = [
    c for c in ["StudentID", "FinalGrade", "absences", "studytime", "failures", "Dalc", "Walc", "schoolsup"]
    if c in df.columns
]

fig = px.scatter(
    df,
    x="FinalGrade",
    y="complexity_score",
    color="priority",
    hover_data=hover_cols,
    title="Chaque point = un élève. Haut = plus complexe. Gauche = note faible (donc besoin élevé).",
)

fig.update_layout(
    xaxis_title="Note actuelle (FinalGrade)",
    yaxis_title="Complexité (0 à 1)"
)
st.plotly_chart(fig, use_container_width=True)

# -----------------------------
# Tables: top priority list
# -----------------------------
st.subheader("Liste des élèves à prioriser")

top_n = st.slider("Nombre d’élèves à afficher (priorité max)", 5, 100, 20, 5)

prio_df = df[df["priority"] == "PRIORITÉ MAX"].copy()
prio_df = prio_df.sort_values(by=["need_score", "complexity_score"], ascending=False)

cols_to_show = [
    c for c in ["StudentID", "FinalGrade", "need_score", "complexity_score",
                "absences", "studytime", "failures", "Dalc", "Walc", "schoolsup"]
    if c in prio_df.columns
]

if "need_score" in prio_df.columns:
    prio_df["need_score"] = prio_df["need_score"].astype(float).round(5)
if "complexity_score" in prio_df.columns:
    prio_df["complexity_score"] = prio_df["complexity_score"].astype(float).round(5)

st.dataframe(prio_df[cols_to_show].head(top_n), use_container_width=True)

# -----------------------------
# Small KPI panel
# -----------------------------
st.subheader("KPIs rapides")
c1, c2, c3 = st.columns(3)

c1.metric("Élèves (après filtres)", f"{len(df)}")
c2.metric("Priorité max", f"{len(prio_df)}")
c3.metric("Moyenne FinalGrade", f"{df['FinalGrade'].mean():.5f}")

# -----------------------------
# Required short explanation (2-3 phrases)
# -----------------------------
with st.expander("Justification (2–3 phrases) + limites"):
    st.write(
        "Les critères utilisés reposent sur des indicateurs fréquemment associés à la difficulté scolaire "
        "(absentéisme, temps d’étude, antécédents d’échec, comportements à risque) et sont combinés dans un "
        "score composite normalisé, interprétable par des non-techniciens.\n\n"
        "Limites : certaines variables proviennent de questionnaires (biais déclaratif) et le score n’implique "
        "pas de causalité ; les pondérations pourront être calibrées via retour terrain ou historique longitudinal."
    )
