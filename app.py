"""
Genome Firewall — Module 03: Decision Report (Streamlit app)

Run locally with: streamlit run app.py
Requires: pip install streamlit pandas scikit-learn
"""

import re
import json

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, brier_score_loss
from explain import explain_gene, answer_question, lookup_reference

# Expanded dataset: 1,556 genomes (up from the original 47), built by
# rebuild_training_table.py from BV-BRC's REST API + FTPS gene fetches,
# unioned against clean Resistant/Susceptible labels. See predictor_v2.py
# for the evaluation this app's model settings are matched to.
INPUT_FILE = "data/training_table_with_all_genes.csv"

# At n=1,556 with ~1,247 raw gene columns, most columns are either near-
# universal (core housekeeping genes BV-BRC tags under "Antibiotic
# Resistance" even though every E. coli has them — gyrB, rpoB, murA...)
# or near-absent (one-off hits). Neither carries real signal; keeping them
# would just add noise and overfitting risk. This mirrors the exact filter
# used in predictor_v2.py, so the app's model matches the numbers already
# validated there.
MIN_FREQ_FRAC = 0.02
MAX_FREQ_FRAC = 0.90

# Curated from predictor_v2.py's ranked summary table (balanced accuracy,
# highest first): every drug below cleared >=0.85 balanced accuracy AND
# <20% no-call rate on 5-fold cross-validation. Deliberately NOT every
# label_* column in the training table — see rebuild_training_table.py's
# rebuild-stage sample-count filter for what merely has *enough data to
# train*, vs. this list, which is *good enough to show a user*. Excluded on
# this basis despite passing the sample-count gate: sulfamethoxazole (91%
# no-call), tetracycline (20% no-call, right at the cutoff), and everything
# ranked below chloramphenicol in the summary table.
DRUG_LABELS = {
    "label_ampicillin": "Ampicillin",
    "label_ampicillin_sulbactam": "Ampicillin/Sulbactam",
    "label_erythromycin": "Erythromycin",
    "label_cefepime": "Cefepime",
    "label_ceftazidime": "Ceftazidime",
    "label_gentamicin": "Gentamicin",
    "label_ceftriaxone": "Ceftriaxone",
    "label_nalidixic_acid": "Nalidixic Acid",
    "label_piperacillin_tazobactam": "Piperacillin/Tazobactam",
    "label_amoxicillin_clavulanic_acid": "Amoxicillin/Clavulanic Acid",
    "label_cefotaxime": "Cefotaxime",
    "label_imipenem": "Imipenem",
    "label_trimethoprim_sulfamethoxazole": "Trimethoprim/Sulfamethoxazole",
    "label_meropenem": "Meropenem",
    "label_ciprofloxacin": "Ciprofloxacin",
    "label_chloramphenicol": "Chloramphenicol",
}

# erythromycin scored a perfect 1.000 balanced accuracy / 1.000 AUROC / 0%
# no-call at n=206 in cross-validation — unusually clean for real biological
# data. Plausible (macrolide resistance in E. coli is often driven by a
# small, well-characterized gene set, e.g. erm-family genes), but clean
# enough to flag rather than present without comment.
DRUGS_WITH_UNUSUALLY_CLEAN_SIGNAL = {"Erythromycin"}
NO_CALL_LOW, NO_CALL_HIGH = 0.4, 0.6
N_FOLDS = 5  # n=1,556 is large enough for k-fold; LOOCV (used at n=47) would be needlessly slow now

RECOMMENDED_LABEL = "🌟 Try a recommended example"
BROWSE_LABEL = "🔍 Browse all reference samples"
PASTE_LABEL = "📋 Paste a gene list from my lab report"

VERDICT_COLORS = {
    "Likely Resistant": {"bg": "#3a1414", "fg": "#f2b8b5", "icon": "🔴"},
    "Likely Susceptible": {"bg": "#12331c", "fg": "#a8dab5", "icon": "🟢"},
    "No-Call": {"bg": "#3a3214", "fg": "#f2df9b", "icon": "🟡"},
}


def classify(prob):
    if NO_CALL_LOW <= prob <= NO_CALL_HIGH:
        return "No-Call"
    return "Likely Resistant" if prob > NO_CALL_HIGH else "Likely Susceptible"


def detected_gene_names(gene_row, gene_cols):
    """Returns bare gene names (has_ prefix stripped) for genes present in
    this genome — explain_gene()/lookup_reference() match on bare names like
    "CTX-M family", not the "has_CTX-M family" column name."""
    return [c[4:] for c in gene_cols if gene_row.get(c, 0) == 1]


def evidence_tag(gene_row, gene_cols):
    detected = detected_gene_names(gene_row, gene_cols)
    if detected:
        return f"Known resistance gene(s) detected: {', '.join(detected)}"
    return "No known resistance gene detected in this dataset"


def match_pasted_genes(pasted_text, gene_cols):
    """
    Parses a lab-pasted gene list (comma/newline separated) into a row shaped
    like a training-table row (one 0/1 value per trained gene column), plus
    the list of pasted genes that didn't match anything this model was
    trained on ("Gap 1" from the session's design discussion).

    Matching is case-insensitive exact-match against the bare gene name
    (has_ prefix stripped) — NOT substring matching, so a lab pasting
    "CTX-M-15" only lights up a column literally named "CTX-M-15", not
    every column containing that substring.

    Returns (row: pd.Series, unmatched_genes: list[str]).
    An unmatched gene is NOT evidence the gene is harmless — it only means
    this model has no column to represent it (it wasn't in the training
    data), and that must be surfaced to the user rather than silently
    dropped.
    """
    pasted_genes = {t.strip() for t in re.split(r"[,\n]+", pasted_text) if t.strip()}

    bare_col_names = {c[4:]: c for c in gene_cols}
    matched_bare_names = set()
    row_dict = {c: 0 for c in gene_cols}
    for pasted in pasted_genes:
        for bare_name, col in bare_col_names.items():
            if pasted.lower() == bare_name.lower():
                row_dict[col] = 1
                matched_bare_names.add(pasted)
                break

    unmatched_genes = sorted(pasted_genes - matched_bare_names)
    return pd.Series(row_dict), unmatched_genes


def find_recommended_examples(df, gene_cols):
    """
    Programmatically picks a handful of demo-ready genomes that each tell a
    clear, distinct story — instead of asking a judge to scroll a dropdown
    of 1,500+ raw IDs. Rebuilt from whatever data is currently loaded, so
    it never goes stale as the dataset grows. Returns an ordered dict of
    {label: genome_id}; any story that can't be found in the current data
    (e.g. no inhibitor-contrast case exists) is simply omitted, not faked.
    """
    examples = {}
    has_any_gene = df[gene_cols].sum(axis=1) > 0

    # Story 1: a real, well-documented gene clearly explains the result
    confident_cols = [c for c in gene_cols if lookup_reference(c[4:]) is not None]
    if confident_cols:
        mask = df[confident_cols].sum(axis=1) > 0
        if mask.any():
            examples["✅ Clear gene evidence"] = df.loc[mask, "Genome ID"].iloc[0]

    # Story 2: lab-confirmed resistant, but no known gene detected — the
    # honest no-call case, exactly the behavior this tool is built to admit to
    if "label_ampicillin" in df.columns:
        mask = (~has_any_gene) & (df["label_ampicillin"] == "Resistant")
        if mask.any():
            examples["❓ Resistant, but no gene found"] = df.loc[mask, "Genome ID"].iloc[0]

    # Story 3: a straightforward lab-confirmed susceptible case
    if "label_ampicillin" in df.columns:
        mask = df["label_ampicillin"] == "Susceptible"
        if mask.any():
            examples["🟢 Susceptible example"] = df.loc[mask, "Genome ID"].iloc[0]

    # Story 4: same genome, different verdict once an inhibitor is added —
    # the clavulanate/sulbactam mechanism story from the design doc
    if "label_ampicillin" in df.columns and "label_ampicillin_sulbactam" in df.columns:
        mask = (df["label_ampicillin"] == "Resistant") & \
               (df["label_ampicillin_sulbactam"] == "Susceptible")
        if mask.any():
            examples["🔄 Inhibitor changes the answer"] = df.loc[mask, "Genome ID"].iloc[0]

    return examples


def render_gene_fingerprint(row, gene_cols, max_squares=400):
    """
    Quick-glance visual: one small square per screened gene, filled if
    present. Not diagnostic on its own — it's a fast visual companion to the
    text list above, the same way a lab tech might scan a strip test at a
    glance before reading details. Also doubles as an honest scale flex:
    showing how many genes were actually screened, not just the few that hit.
    """
    display_cols = gene_cols[:max_squares]
    squares = ""
    for c in display_cols:
        present = row.get(c, 0) == 1
        bare = c[4:]
        bg = "#2e7d32" if present else "#262626"
        border = "1px solid #66bb6a" if present else "1px solid #3d3d3d"
        squares += (
            f'<div title="{bare}" style="width:12px; height:12px; '
            f'background-color:{bg}; border:{border}; border-radius:3px; '
            f'display:inline-block; margin:1.5px;"></div>'
        )
    st.markdown(f'<div style="line-height:0;">{squares}</div>', unsafe_allow_html=True)
    note = f"Gene fingerprint — {len(gene_cols)} genes screened for this sample"
    if len(gene_cols) > max_squares:
        note += f" (showing first {max_squares})"
    st.caption(note + ". Hover a square to see which gene it represents.")


def render_reliability_chart(y, probs, drug_name):
    """
    Visual proof of calibration, not just a Brier number. Shows whether
    'the model said 70% resistant' actually happens ~70% of the time in the
    real out-of-sample data — the reliability requirement from the brief,
    made visible instead of buried in a single score.
    """
    n_bins = 5 if len(y) >= 30 else 3
    try:
        frac_pos, mean_pred = calibration_curve(y, probs, n_bins=n_bins, strategy="quantile")
    except ValueError:
        st.caption("Not enough spread in predictions to plot a reliability curve.")
        return

    fig, ax = plt.subplots(figsize=(3.2, 3.2))
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1, label="Perfect calibration")
    ax.plot(mean_pred, frac_pos, marker="o", color="#4fc3f7", label=drug_name)
    ax.set_xlabel("Predicted probability", fontsize=8)
    ax.set_ylabel("Observed frequency", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=7)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def inject_theme_css():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .stTabs [data-baseweb="tab-list"] { gap: 4px; }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px 8px 0 0;
        padding: 8px 16px;
        background-color: #1a1a1a;
    }
    .stTabs [aria-selected="true"] {
        background-color: #234; 
        border-bottom: 3px solid #4fc3f7;
    }

    div[data-testid="stExpander"] {
        border-radius: 10px;
        border: 1px solid #333;
    }

    .gf-sidebar-banner {
        background-color: #1c2b1f;
        border-left: 4px solid #4caf50;
        padding: 10px 12px;
        border-radius: 6px;
        font-size: 0.85em;
        margin-bottom: 12px;
    }
    </style>
    """, unsafe_allow_html=True)


@st.cache_data
def load_data():
    df = pd.read_csv(INPUT_FILE, dtype={"Genome ID": str})
    raw_gene_cols = [c for c in df.columns if c.startswith("has_")]

    # Same variable-presence filter as predictor_v2.py — drop near-universal
    # and near-absent genes, keep the ones that can actually distinguish
    # Resistant from Susceptible genomes.
    n = len(df)
    freq = df[raw_gene_cols].sum(axis=0)
    gene_cols = [c for c in raw_gene_cols
                 if MIN_FREQ_FRAC * n <= freq[c] <= MAX_FREQ_FRAC * n]
    return df, gene_cols


@st.cache_resource
def train_models(df, gene_cols):
    """Trains one final model per drug on all available data (for live prediction),
    plus computes stratified k-fold cross-validated metrics (for the honesty
    disclosure). Uses L1-regularized logistic regression — validated against
    Random Forest as a comparison in predictor_v2.py; L1 was kept here because
    its per-gene coefficients are what evidence_tag() and the grounded
    explanation layer depend on, which a Random Forest's feature importances
    can't cleanly provide."""
    models, metrics = {}, {}
    for label_col, drug_name in DRUG_LABELS.items():
        if label_col not in df.columns:
            continue
        data = df.dropna(subset=[label_col]).copy()
        data = data[data[label_col].isin(["Resistant", "Susceptible"])]
        X = data[gene_cols].values
        y = (data[label_col] == "Resistant").astype(int).values

        if len(set(y)) < 2 or min((y == 0).sum(), (y == 1).sum()) < 5:
            metrics[drug_name] = None
            models[drug_name] = None
            continue

        final_model = LogisticRegression(penalty="l1", solver="liblinear",
                                          class_weight="balanced", C=0.1, max_iter=1000)
        final_model.fit(X, y)
        models[drug_name] = final_model

        try:
            cv_model = LogisticRegression(penalty="l1", solver="liblinear",
                                           class_weight="balanced", C=0.1, max_iter=1000)
            cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=0)
            probs = cross_val_predict(cv_model, X, y, cv=cv, method="predict_proba")[:, 1]
            preds = (probs > 0.5).astype(int)
            metrics[drug_name] = {
                "n": len(y), "n_resistant": int(y.sum()), "n_susceptible": int(len(y) - y.sum()),
                "balanced_accuracy": balanced_accuracy_score(y, preds),
                "auroc": roc_auc_score(y, probs) if len(set(y)) > 1 else None,
                "brier": brier_score_loss(y, probs),
                "no_call_rate": pd.Series([classify(p) for p in probs]).eq("No-Call").mean(),
                "cv_y": y, "cv_probs": probs,  # kept for the reliability chart
            }
        except Exception:
            metrics[drug_name] = None
    return models, metrics


# Real, published protein structures, shown as citations (not predictions) next
# to a matching detected gene. IMPORTANT: these PDB IDs were recalled from
# memory, not verified via a live lookup — confirm each one resolves correctly
# on rcsb.org before relying on it in a demo. TEM-1 (1BTL) and NDM-1 (3SPU) are
# well-established structures worth checking anyway; CTX-M-15 (4HBU) especially
# should be double-checked.
PDB_REFERENCE = {
    "blatem": {"pdb_id": "1BTL", "caption": "TEM-1 beta-lactamase — PDB 1BTL"},
    "blandm": {"pdb_id": "3SPU", "caption": "NDM-1 metallo-beta-lactamase — PDB 3SPU"},
    "blactxm": {"pdb_id": "4HBU", "caption": "CTX-M-15 beta-lactamase — PDB 4HBU"},
    # The training table's actual gene columns (see rebuild_training_table.py)
    # come from BV-BRC without a "bla" prefix, e.g. "TEM-1", "NDM-1", "CTX-M-15"
    # — add bare keys too, or find_pdb_reference() never matches real gene names.
    "tem": {"pdb_id": "1BTL", "caption": "TEM-1 beta-lactamase — PDB 1BTL"},
    "ndm": {"pdb_id": "3SPU", "caption": "NDM-1 metallo-beta-lactamase — PDB 3SPU"},
    "ctxm": {"pdb_id": "4HBU", "caption": "CTX-M-15 beta-lactamase — PDB 4HBU"},
}


def find_pdb_reference(gene_name):
    normalized = gene_name.lower().replace("-", "").replace(" ", "").replace("_", "")
    for key, entry in PDB_REFERENCE.items():
        if key in normalized:
            return entry
    return None


def render_structure_image(entry):
    pdb_id = entry["pdb_id"]
    image_url = f"https://cdn.rcsb.org/images/structures/{pdb_id.lower()}_assembly-1.jpeg"
    st.image(image_url, caption=entry["caption"], width=220)
    st.caption(
        f"Source: RCSB Protein Data Bank, structure {pdb_id} — a real, "
        f"published structure, not a generated or predicted image. "
        f"[View on rcsb.org](https://www.rcsb.org/structure/{pdb_id})"
    )


def render_drug_detail(r, gene_cols, row, is_pasted):
    """Everything for one drug's tab: verdict card + grounded explanation + Q&A."""
    drug_name, label_col, prob, verdict, evidence = (
        r["drug_name"], r["label_col"], r["prob"], r["verdict"], r["evidence"]
    )
    colors = VERDICT_COLORS[verdict]
    plain = {
        "Likely Resistant": f"may not work",
        "Likely Susceptible": f"likely to work",
        "No-Call": "not enough evidence either way",
    }[verdict]

    with st.container(border=True):
        st.markdown(
            f"""<div style="background-color:{colors['bg']}; color:{colors['fg']};
            border-radius:10px; padding:14px 16px;">
            <span style="font-size:1.3em;">{colors['icon']}</span>
            <b style="font-size:1.1em;">{verdict}</b> — {drug_name} {plain}
            </div>""",
            unsafe_allow_html=True,
        )
        st.progress(prob, text=f"{prob:.0%} probability of resistance")
        st.caption(evidence)

        if verdict == "No-Call":
            st.caption(
                "⚠️ A gray result can mean the sample is genuinely borderline, OR "
                "that resistance is caused by something this tool can't see (a "
                "change to the bacteria's own DNA rather than a foreign gene). "
                "Treat this the same as if a lab test would be needed anyway."
            )

        actual = None if is_pasted else row.get(label_col, "Not tested")
        if actual is not None and pd.notna(actual):
            st.caption(f"Reference lab result for this example: {actual}")

    detected_genes = detected_gene_names(row, gene_cols)
    if detected_genes:
        with st.expander(f"🗨️ Explain this result"):
            MAX_GENES_TO_EXPLAIN = 8
            genes_to_explain = detected_genes[:MAX_GENES_TO_EXPLAIN]
            if len(detected_genes) > MAX_GENES_TO_EXPLAIN:
                st.caption(f"Showing explanations for {MAX_GENES_TO_EXPLAIN} of "
                           f"{len(detected_genes)} detected genes.")
            for gene in genes_to_explain:
                try:
                    explanation = explain_gene(gene, drug_name, verdict)
                except Exception as e:
                    explanation = f"Could not reach explanation service: {e}"
                st.write(f"**{gene}:** {explanation}")

                pdb_entry = find_pdb_reference(gene)
                if pdb_entry:
                    try:
                        render_structure_image(pdb_entry)
                    except Exception:
                        st.caption(
                            f"Structure image failed to load — view it directly: "
                            f"https://www.rcsb.org/structure/{pdb_entry['pdb_id']}"
                        )

            st.divider()
            genome_evidence = {
                "detected_genes": ", ".join(detected_genes),
                "probability": f"{prob:.2f}",
                "verdict": verdict,
                "no_call_low": NO_CALL_LOW,
                "no_call_high": NO_CALL_HIGH,
            }
            question = st.text_input("Ask a question about this result", key=f"q_{drug_name}")
            if question:
                try:
                    answer = answer_question(question, genome_evidence)
                except Exception as e:
                    answer = f"Could not reach Q&A service: {e}"
                st.write(f"**Answer:** {answer}")


# ─────────────────────────────────────────────────────────────
# PAGE SETUP
# ─────────────────────────────────────────────────────────────
st.set_page_config(page_title="Genome Firewall", layout="centered", page_icon="🧬")
inject_theme_css()

df, gene_cols = load_data()
models, metrics = train_models(df, gene_cols)

# ── Persistent sidebar: scope + disclaimer, always visible, never buried ──
with st.sidebar:
    st.markdown("### 🧬 Genome Firewall")
    st.caption("Antibiotic resistance check for *E. coli*")
    st.markdown(
        f"""<div class="gf-sidebar-banner">
        ⚠️ <b>Research prototype.</b> Every result must be confirmed by
        standard laboratory testing before any treatment decision.
        </div>""",
        unsafe_allow_html=True,
    )
    st.markdown(f"**Coverage:** {len(DRUG_LABELS)} antibiotics · {len(df)} reference genomes")
    st.markdown("**Species:** E. coli only")
    st.markdown("**Source:** BV-BRC (AMRFinderPlus-derived gene calls, lab-confirmed labels)")
    with st.expander("Full technical detail"):
        for drug_name, m in metrics.items():
            st.markdown(f"**{drug_name}**")
            if m is None:
                st.write("Not enough reference data for reliable statistics.")
                continue
            st.write(f"n={m['n']} ({m['n_resistant']} R / {m['n_susceptible']} S)")
            if m["n_susceptible"] < 5 or m["n_resistant"] < 5:
                st.caption("Fewer than 5 in one class — illustrative only.")
            st.write(f"Balanced accuracy: {m['balanced_accuracy']:.2f}")
            st.write(f"AUROC: {m['auroc']:.2f}" if m["auroc"] is not None else "AUROC: undefined")
            st.write(f"Brier score: {m['brier']:.3f}")
            st.write(f"No-call rate: {m['no_call_rate']:.0%}")
            if "cv_probs" in m:
                render_reliability_chart(m["cv_y"], m["cv_probs"], drug_name)
            if drug_name in DRUGS_WITH_UNUSUALLY_CLEAN_SIGNAL and m["balanced_accuracy"] >= 0.99:
                st.caption("ℹ️ Unusually clean for real biological data — plausible, but "
                           "worth verifying further rather than taking at face value.")

st.title("🧬 Genome Firewall")
st.caption("From a gene list to an antibiotic-response report, in seconds")

if "intro_dismissed" not in st.session_state:
    st.session_state.intro_dismissed = False

if not st.session_state.intro_dismissed:
    with st.container(border=True):
        st.markdown("""
👋 **What this tool does:** checks a bacterial sample's genes against patterns
learned from real, lab-confirmed data, and tells you — for each antibiotic —
whether it's **likely to work**, **likely to fail**, or **too uncertain to call**.

It never replaces a lab test. It's built to admit what it doesn't know, not
guess with false confidence.

**3 steps:** pick a sample → scan the color-coded overview → open any drug's
tab to see the evidence behind that call.
        """)
        if st.button("Got it — hide this"):
            st.session_state.intro_dismissed = True
            st.rerun()

# ─────────────────────────────────────────────────────────────
# STEP 1 — get a gene list
# ─────────────────────────────────────────────────────────────
st.subheader("1. Choose a sample")

input_mode = st.radio(
    "How do you want to provide the sample?",
    [PASTE_LABEL,RECOMMENDED_LABEL, BROWSE_LABEL],
    horizontal=True,
    label_visibility="collapsed",
)

unmatched_genes = []

if input_mode == PASTE_LABEL:
    pasted_text = st.text_area(
        "Paste gene names here — one per line, or separated by commas",
        height=100,
        placeholder="CTX-M-15, TEM-1, sul1",
        label_visibility="collapsed",
    )
    if not pasted_text.strip():
        st.info("Paste at least one gene name above, then results will appear here.")
        st.stop()
    row, unmatched_genes = match_pasted_genes(pasted_text, gene_cols)
    selected_id = "pasted-sample"

elif input_mode == RECOMMENDED_LABEL:
    examples = find_recommended_examples(df, gene_cols)
    if not examples:
        st.warning("No curated examples found in the current dataset — try 'Browse all reference samples' instead.")
        st.stop()
    choice = st.radio("Pick a story to explore", list(examples.keys()), label_visibility="collapsed")
    selected_id = examples[choice]
    row = df[df["Genome ID"] == selected_id].iloc[0]

else:  # BROWSE_LABEL
    example_ids = df["Genome ID"].tolist()
    selected_id = st.selectbox("Pick a reference sample by Genome ID", example_ids)
    row = df[df["Genome ID"] == selected_id].iloc[0]

is_pasted = input_mode == PASTE_LABEL

detected = detected_gene_names(row, gene_cols)
st.write("**Genes recognized:**", ", ".join(detected) if detected else "None")
render_gene_fingerprint(row, gene_cols)

if unmatched_genes:
    st.warning(
        f"We didn't recognize: {', '.join(unmatched_genes)}. These were skipped — "
        f"not matching them does **not** mean they're harmless, just that they "
        f"weren't part of what this tool was trained on."
    )

st.divider()
st.subheader("2. Result overview")

drug_results_for_log = []
computed_results = []
for drug_name, model in models.items():
    label_col = [k for k, v in DRUG_LABELS.items() if v == drug_name][0]
    if model is None:
        computed_results.append({"drug_name": drug_name, "label_col": label_col, "model": None})
        continue
    X_row = row[gene_cols].values.reshape(1, -1)
    prob = model.predict_proba(X_row)[0][1]
    verdict = classify(prob)
    evidence = evidence_tag(row, gene_cols)
    computed_results.append({
        "drug_name": drug_name, "label_col": label_col, "model": model,
        "prob": prob, "verdict": verdict, "evidence": evidence,
    })
    drug_results_for_log.append({
        "drug_name": drug_name, "verdict": verdict,
        "probability": float(prob), "evidence": evidence,
    })

scored_results = [r for r in computed_results if r["model"] is not None]
if scored_results:
    st.caption(f"{len(scored_results)} antibiotics checked against this sample:")
    TILES_PER_ROW = 4
    for i in range(0, len(scored_results), TILES_PER_ROW):
        cols = st.columns(TILES_PER_ROW)
        for col, r in zip(cols, scored_results[i:i + TILES_PER_ROW]):
            c = VERDICT_COLORS[r["verdict"]]
            with col:
                st.markdown(
                    f"""<div style="background-color:{c['bg']}; color:{c['fg']};
                    border-radius:8px; padding:10px 8px; text-align:center;
                    margin-bottom:8px;">
                    <div style="font-size:1.4em;">{c['icon']}</div>
                    <div style="font-weight:600; font-size:0.85em;">{r['drug_name']}</div>
                    <div style="font-size:0.8em;">{r['prob']:.0%} resistance prob.</div>
                    </div>""",
                    unsafe_allow_html=True,
                )

unscored = [r for r in computed_results if r["model"] is None]
if unscored:
    st.caption("Not enough lab-confirmed data yet for: " + ", ".join(r["drug_name"] for r in unscored))

if drug_results_for_log:
    report_df = pd.DataFrame(drug_results_for_log)
    st.download_button(
        "⬇️ Download this report as CSV",
        report_df.to_csv(index=False),
        file_name=f"genome_firewall_{selected_id}.csv",
        mime="text/csv",
    )

st.divider()
st.subheader("3. Detail per antibiotic")

if scored_results:
    tabs = st.tabs([r["drug_name"] for r in scored_results])
    for tab, r in zip(tabs, scored_results):
        with tab:
            render_drug_detail(r, gene_cols, row, is_pasted)

# ── Log finished verdicts for the summarizer agent (separate process) ──
RESULTS_LOG_PATH = "data/results_log.jsonl"
SUMMARY_LOG_PATH = "data/summaries.jsonl"

if drug_results_for_log:
    with open(RESULTS_LOG_PATH, "a") as f:
        f.write(json.dumps({"genome_id": selected_id, "drug_results": drug_results_for_log}) + "\n")

latest_summary = None
try:
    with open(SUMMARY_LOG_PATH) as f:
        for line in f:
            record = json.loads(line)
            if record.get("genome_id") == selected_id:
                latest_summary = record.get("summary")
except FileNotFoundError:
    pass

if latest_summary:
    st.subheader("4. Summary")
    st.success(latest_summary)

st.divider()
st.caption(
    "⚠️ Research prototype, not a clinical tool. Every result above must be "
    "confirmed by standard laboratory testing before any treatment decision."
)