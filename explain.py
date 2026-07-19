"""
Genome Firewall — grounded explanation layer (OpenAI API)

Rule: the LLM only ever explains a gene using the fact text stored below.
If a detected gene has no entry here, the system says so and does NOT call
the API to guess — this is the whole point of "grounded," not decorative.

Setup:
  pip install openai
  export OPENAI_API_KEY="your-key-here"
"""

import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv(".env.local")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# Streamlit Cloud has no .env.local file — secrets are injected via
# st.secrets instead (set in the app's dashboard under Settings > Secrets).
# Only fall back to it if the env var route found nothing, and only if
# streamlit is actually available (it always is when this runs as the app,
# but not necessarily for standalone/CLI use of this module).
if not OPENAI_API_KEY:
    try:
        import streamlit as st
        OPENAI_API_KEY = st.secrets.get("OPENAI_API_KEY")
    except (ImportError, FileNotFoundError):
        pass

if not OPENAI_API_KEY:
    raise RuntimeError(
        "OPENAI_API_KEY not set — check .env.local locally, or Settings > "
        "Secrets on Streamlit Cloud"
    )
client = OpenAI(api_key=OPENAI_API_KEY)

MODEL_NAME = "gpt-4o-mini"  # cheap + fast; swap if your credits give access to something else

# ─────────────────────────────────────────────────────────────
# GROUNDING TABLE — only genes we can confidently cite get an entry.
# Matched by prefix, so "blaTEM-1", "blaTEM-116" etc. all match "blaTEM".
# Sources: NCBI Reference Gene Catalog / CARD, standard textbook mechanism facts.
# ─────────────────────────────────────────────────────────────
GENE_REFERENCE = {
    "blaNDM": {
        "mechanism": (
            "Metallo-beta-lactamase. Breaks down nearly all beta-lactam antibiotics, "
            "including carbapenems (often held as last-resort drugs). Not blocked by "
            "common inhibitors such as clavulanate or sulbactam."
        ),
        "source": "NCBI Reference Gene Catalog / CARD",
    },
    "blaTEM": {
        "mechanism": (
            "Class A beta-lactamase. Breaks down penicillin-class drugs such as "
            "ampicillin. Typically blocked by inhibitors such as clavulanate or sulbactam."
        ),
        "source": "NCBI Reference Gene Catalog",
    },
    "blaSHV": {
        "mechanism": (
            "Class A beta-lactamase closely related to TEM. Breaks down ampicillin-class "
            "drugs; some variants extend to broader cephalosporins."
        ),
        "source": "NCBI Reference Gene Catalog",
    },
    "blaCTXM": {
        "mechanism": (
            "Extended-spectrum beta-lactamase. Breaks down ampicillin and many later-"
            "generation cephalosporins. Only partially blocked by clavulanate or sulbactam."
        ),
        "source": "NCBI Reference Gene Catalog",
    },
    # ── Added after expanding the training set from 47 to 1,556 genomes ──
    # (see rebuild_training_table.py / predictor_v2.py) — these are the genes
    # that now actually drive the ampicillin / ampicillin-sulbactam model's
    # predictions (see the L1 coefficient ranking), so the explanation layer
    # needs to be able to speak to them, or it refuses on its own strongest
    # evidence. Matched by prefix/substring against names as they appear in
    # BV-BRC's export, e.g. "CTX-M family", "CTX-M-15", "OXA-48 family".
    "CTX-M": {
        "mechanism": (
            "Extended-spectrum beta-lactamase (same family as blaCTX-M). Breaks down "
            "ampicillin and many later-generation cephalosporins. Only partially "
            "blocked by clavulanate or sulbactam."
        ),
        "source": "NCBI Reference Gene Catalog / CARD",
    },
    "TEM": {
        "mechanism": (
            "Class A beta-lactamase (TEM family, e.g. TEM-1). Breaks down penicillin-"
            "class drugs such as ampicillin. Typically blocked by inhibitors such as "
            "clavulanate or sulbactam."
        ),
        "source": "NCBI Reference Gene Catalog / CARD",
    },
    "OXA-48": {
        "mechanism": (
            "Class D carbapenem-hydrolyzing beta-lactamase (OXA-48 family). Breaks "
            "down penicillin-class drugs including ampicillin, and can also affect "
            "carbapenems. Poorly inhibited by classic inhibitors such as clavulanate "
            "or sulbactam."
        ),
        "source": "NCBI Reference Gene Catalog / CARD",
    },
    "CMY": {
        "mechanism": (
            "Plasmid-mediated AmpC-type beta-lactamase (CMY family, e.g. CMY-2). "
            "Breaks down penicillin-class drugs such as ampicillin and many "
            "cephalosporins. Not effectively blocked by clavulanate or sulbactam."
        ),
        "source": "NCBI Reference Gene Catalog / CARD",
    },
    "ompF": {
        "mechanism": (
            "Outer membrane porin. Its presence allows beta-lactam drugs like "
            "ampicillin to enter the cell normally; loss or reduction of this porin "
            "(not detected by presence/absence gene calls) is a separate, well-"
            "documented resistance route that this system cannot see."
        ),
        "source": "Standard microbiology textbook mechanism (porin-mediated entry)",
    },
    # Deliberately NOT included: "blaT-6", "smeA", generic "bla" — we don't have a
    # confident, specific citation for these in this context. The system must say so,
    # not guess.
    #
    # Also deliberately NOT included: "sul1", "sul2", "tetC" and other non-beta-
    # lactam genes that showed up as informative features in the expanded dataset.
    # These are real genes with well-documented mechanisms (sulfonamide and
    # tetracycline resistance respectively), but they are NOT relevant to
    # ampicillin or ampicillin/sulbactam — the two drugs this system covers. If a
    # genome shows one of these as a top contributing feature, that is a sign of co-
    # occurring resistance genes on the same plasmid, not a claim that the gene
    # itself affects ampicillin. Adding a reference entry for them here without
    # that caveat built into the prompt would risk implying drug-relevance that
    # doesn't exist — out of scope for now, add only with explicit off-target
    # framing if pursued later.
}


def lookup_reference(gene_name: str):
    """Prefix-matches a detected gene name against our verified reference table."""
    for key, entry in GENE_REFERENCE.items():
        if gene_name.lower().startswith(key.lower()) or key.lower() in gene_name.lower():
            return entry
    return None


def explain_gene(gene_name: str, drug_name: str, verdict: str) -> str:
    """
    Returns a plain-language explanation of a detected gene's role, grounded ONLY
    in our reference table. If no reference exists, returns a refusal — no API
    call is made in that case, since there is nothing safe to ground it in.
    """
    ref = lookup_reference(gene_name)
    if ref is None:
        return (
            f"⚠️ No verified reference entry for '{gene_name}' in this system. "
            f"This gene was detected, but its specific resistance mechanism is not "
            f"confidently documented here — do not infer a mechanism. Escalate to a "
            f"specialist or standard lab confirmation."
        )

    system_prompt = (
        "You explain bacterial antibiotic resistance genes to clinicians in one or two "
        "plain-language sentences. You must use ONLY the reference text provided below — "
        "do not add any biological, medical, or mechanistic claim that isn't in it. "
        "If the reference text doesn't fully answer something, say that explicitly rather "
        "than filling the gap with your own knowledge."
    )
    user_prompt = (
        f"Gene detected: {gene_name}\n"
        f"Antibiotic in question: {drug_name}\n"
        f"System verdict: {verdict}\n"
        f"Reference mechanism (source: {ref['source']}):\n{ref['mechanism']}\n\n"
        f"Write a one-to-two sentence plain-language explanation for a clinician, "
        f"grounded strictly in the reference text above."
    )

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        max_tokens=150,
        temperature=0.2,
    )
    return response.choices[0].message.content.strip()


def answer_question(question: str, genome_evidence: dict) -> str:
    """
    Grounded Q&A: answers strictly from the model's own stored evidence for THIS
    genome (probability, verdict, detected genes) — never from the LLM's general
    knowledge. Refuses if the question can't be answered from that evidence.
    """
    system_prompt = (
        "You answer questions about a single antibiotic-resistance prediction using "
        "ONLY the evidence data provided below. Do not introduce outside biological "
        "knowledge, and do not speculate. If the evidence provided doesn't answer the "
        "question, say so directly instead of guessing."
    )
    user_prompt = (
        f"Evidence for this genome:\n"
        f"- Detected genes: {genome_evidence.get('detected_genes', 'None')}\n"
        f"- Predicted probability of resistance: {genome_evidence.get('probability')}\n"
        f"- Verdict: {genome_evidence.get('verdict')}\n"
        f"- No-call band: {genome_evidence.get('no_call_low')}–{genome_evidence.get('no_call_high')}\n\n"
        f"Question: {question}"
    )

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        max_tokens=200,
        temperature=0.2,
    )
    return response.choices[0].message.content.strip()


def summarize_drug_panel(genome_id: str, drug_results: list) -> str:
    """
    Multi-drug narrative summary — the "drug panel" view.

    IMPORTANT SAFETY BOUNDARY: this function's only job is to restate, in
    readable prose, verdicts that predictor.py / app.py already computed
    deterministically (gate -> L1 logistic regression -> no-call band).
    It must NEVER be asked to decide resistance itself, rank drugs against
    each other, or recommend a "best" or "preferred" option — that would be
    a treatment recommendation, a much bigger clinical claim than this
    system is built to support (no dosing, interactions, allergies, source
    of infection, or renal function are modeled here). The system prompt
    below explicitly forbids ranking/recommending, and drug_results is
    expected to be a list of ALREADY-COMPUTED verdicts, not raw genome data
    the LLM would have to interpret itself.

    drug_results: list of dicts, one per drug, each shaped like:
        {
            "drug_name": "Ampicillin",
            "verdict": "Likely Resistant" | "Likely Susceptible" | "No-Call",
            "probability": 0.82,
            "evidence": "Known resistance gene(s) detected: CTX-M family",
        }
    """
    if not drug_results:
        return "No drug results available to summarize."

    system_prompt = (
        "You write a short clinician-facing summary of antibiotic resistance "
        "predictions for one bacterial genome, across multiple drugs. You are "
        "restating results that have ALREADY been decided by a separate, "
        "deterministic system — you are not deciding anything yourself. "
        "Rules, all mandatory:\n"
        "1. Report only the verdicts, probabilities, and evidence given below. "
        "Do not add outside biological or clinical knowledge.\n"
        "2. Never rank the drugs against each other, and never say one drug is "
        "'better', 'preferred', 'the best option', or similar. Each drug's result "
        "stands on its own.\n"
        "3. Never recommend a treatment or course of action. Your only job is to "
        "restate the evidence clearly.\n"
        "4. Explicitly distinguish drugs with real gene evidence (verdict backed by "
        "a detected gene) from No-Call drugs (no gene evidence either way) — do not "
        "present them as equally confident.\n"
        "5. End by stating that every result requires standard laboratory "
        "confirmation before any treatment decision."
    )

    lines = [f"Genome: {genome_id}", "", "Per-drug results (already computed, do not re-derive):"]
    for r in drug_results:
        lines.append(
            f"- {r['drug_name']}: verdict={r['verdict']}, "
            f"probability_resistant={r['probability']:.2f}, "
            f"evidence=\"{r['evidence']}\""
        )
    user_prompt = "\n".join(lines) + (
        "\n\nWrite a short (3-5 sentence) plain-language summary for a clinician, "
        "following all the rules above."
    )

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        max_tokens=250,
        temperature=0.2,
    )
    return response.choices[0].message.content.strip()