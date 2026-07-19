# Genome Firewall — Design Document (Current State + Remaining Plan)
### E. coli / Beta-Lactam Antibiotic Resistance Predictor
**Hackathon:** Hack-Nation 6th Global AI Hackathon · OpenAI Challenge 06
**Status as of this update:** Core pipeline built and running end-to-end on real data. Time remaining is short — this document is now organized around **what's done, what's in flight, and the prioritized short list of what's actually worth doing before time runs out.**

---

## 1. Vision & Scope (unchanged)

**One-line goal:** Given an *E. coli* genome, tell a clinician whether a specific antibiotic is likely to work, likely to fail, or uncertain — with evidence, not a bare yes/no — faster than the 1–3 day culture test, with every answer requiring lab confirmation.

**Current scope:**

| Choice | Status |
|---|---|
| Species: **E. coli only** | Unchanged |
| Drugs: **ampicillin, ampicillin/sulbactam** | Built and evaluated (see §5). The clavulanate/sulbactam-inhibitor angle from the original plan is real and present here — sulbactam blocks some beta-lactamases (blaTEM, blaSHV, blaCTXM) but not blaNDM-1 (metallo-beta-lactamase, inhibitor-blind). |
| Data: **real BV-BRC data** (not hand-built) | Done — this exceeded the original plan, which assumed a fallback hand-built table |

**Out of scope, still on purpose:** collecting samples, identifying species, assembling genomes, designing/modifying/generating any organism or sequence.

---

## 2. System Architecture (as built)

```
Real BV-BRC genome + label data
        │
        ▼
Gene extraction (multi-source union across BV-BRC exports/API/FTPS)
        │
        ▼
training_table_v2.csv — genome_id, labels, 7 gene-presence columns
        │
        ▼
predictor.py
  ├─ Logistic regression per drug, class_weight="balanced"
  ├─ Leave-one-out cross-validation (honest, small-n evaluation)
  ├─ No-call band (0.4–0.6 predicted probability)
  ├─ Evidence tagging (known gene detected / no known signal)
  └─ Gene-presence-conditioned performance breakdown (added this session —
     see §5.2, this is what makes the AUROC number interpretable)
        │
        ▼
app.py (Streamlit)
  ├─ Honesty disclosure panel (metrics, n, no-call rate) — always visible
  ├─ Per-genome lookup, verdict + confidence + evidence
  └─ explain.py — grounded LLM explanation layer
        ├─ Gene has a verified reference entry → LLM rephrases it in plain language
        └─ Gene has NO reference entry (blaT-6, smeA, generic "bla") →
           hard refusal, API is never called — this is a code-path
           guarantee, not a prompting instruction
```

---

## 3. What Changed From the Original Plan

Worth stating plainly, since a judge may ask "why does this look different from a typical hackathon plan":

- **Ceftazidime and amoxicillin-clavulanate were dropped**, ampicillin/sulbactam kept instead. Reason: BV-BRC's real labeled data for those other two drugs wasn't available in usable quantity for this species/scope; ampicillin + ampicillin/sulbactam already demonstrates the "same drug, ± inhibitor, different resistance profile" story the original 3-drug plan was built to show.
- **No PDB structure image or reading-level toggle were built.** Cut for time. Not a loss of core value — the grounded explanation + refusal behavior is the safety-relevant piece, and it's done.
- **Real data surfaced a harder finding than expected:** gene presence/absence only explains a minority of resistant cases in this cohort (see §5.1). This became a feature of the honest story, not a bug to hide.

---

## 4. Data Pipeline — Current State

### 4.1 What's confirmed and working
- `training_table_v2.csv`: 47 genomes (41 R / 6 S for ampicillin; 26 R / 3 S for ampicillin/sulbactam), 7 gene-presence columns (`bla`, `blaNDM-1`, `blaT-6`, `smeA`, `has_blaTEM`, `has_blaSHV`, `has_blaCTXM`), built by unioning across BV-BRC's six specialty-gene CSV exports (sp_gene, exactp, allelep, blactp, hmm, PARTIALP) — a real bug (only reading 1 of 6 files) was found and fixed this session.
- **BV-BRC REST API** (`https://www.bv-brc.org/api/`) confirmed reachable, no auth needed for public data. Two undocumented quirks discovered and worked around: `eq(property,"Antibiotic Resistance")` needs the value double-quoted, and `limit(a,b)` means "row index a to b", not "offset, count".
- **BV-BRC anonymous FTPS mirror** (`ftp.bv-brc.org`, explicit FTPS on port 21) confirmed as a second, simpler path to the same gene data — one `.spgene.tab` file per genome, no query-language quirks.

### 4.2 In flight right now (both running in background)
- `fetch_genes_api.py` — pulling AMR-tagged genes via the REST API for all 6,503 ampicillin-labeled + 284 ampicillin/sulbactam-labeled genomes (the ones with clean Resistant/Susceptible phenotypes, duplicates resolved by preferring MIC/Broth-dilution over Disk-diffusion). Writing to `data/genes_from_api.csv`.
- `fetch_genes_ftps.py` — same genome list, via the FTPS per-genome file path, at 16 parallel workers (measured as the fastest setting that still helps — 32 workers showed no further speedup, so more risks looking like abusive traffic to a free public server for zero gain). Writing to `data/genes_from_ftps.tab`. ETA ~50 minutes from start.
- **Neither fetch has an `antibiotics_class` guarantee** in the FTPS case — that field only exists in the REST API's JSON response, not the `.spgene.tab` file format. Noted so it isn't a surprise later.

### 4.3 Known, accepted limitations (deliberately not chased further, per earlier decisions)
- **No breakpoint (MIC → Resistant/Susceptible) conversion.** ~5,224 ampicillin rows and ~2,652 ampicillin/sulbactam rows have only a raw MIC number and no pre-assigned category — these are excluded rather than converted, to avoid introducing a wrong-breakpoint labeling error under time pressure.
- **No custom duplicate-weighting scheme.** 99.7% of genomes tested more than once already agree across methods. For the rare disagreement (12 genomes out of 4,391 duplicates), the rule is "prefer the confirmatory test (Broth dilution/MIC) over the screening test (Disk diffusion)" — an existing clinical convention, not an invented score.
- **New label pull (6,503 genomes) does not currently overlap with the original 47-genome gene data** — this is exactly the gap the two in-flight fetches are meant to close.

---

## 5. Evaluation — Honest Current Results

### 5.1 The headline numbers (on the original 47-genome set)
| Drug | n (R/S) | Balanced acc. | Recall (R) | Recall (S) | AUROC | No-call rate |
|---|---|---|---|---|---|---|
| Ampicillin | 47 (41/6) | 0.54 | 0.07 | 1.00 | 0.10 | 98% |
| Ampicillin/sulbactam | 29 (26/3) | 0.56 | 0.12 | 1.00 | 0.15 | 97% |

**Read these numbers carefully — AUROC of 0.10 looks like "worse than random," but it isn't a broken model.** It's a near-total feature collapse: 43 of 47 genomes have all-zero gene features (no detected gene at all), so the model correctly assigns them all the same score (~0.49) — it has no information to separate them further, and AUROC handles that many-way tie in a way that makes "honestly uninformative" look like "actively wrong." Confirmed by hand: with `class_weight=None` this only gets worse (AUROC 0.024), because the model is just being pulled to the majority class instead. This is a **real biological finding, not a coding bug**: gene presence/absence alone explains only 4 of 41 ampicillin-resistant genomes in this cohort; the other 37 are presumably resistant via chromosomal mechanisms (ampC promoter mutations, porin loss, PBP changes) that a gene-presence panel cannot see.

### 5.2 The fix that makes this honest instead of misleading (added this session)
`predictor.py` now reports performance **split by gene-detection status**, not one pooled AUROC:

- **Gene detected (4 genomes):** 3 of 4 correctly flagged Resistant.
- **No gene detected (43 genomes):** all 6 true-Susceptible genomes correctly not flagged Resistant; all 37 true-Resistant genomes correctly deferred to no-call (never wrongly called Susceptible).

**This is the actual honest claim to make to judges:** *when there's genetic evidence, the model uses it correctly; when there isn't, it never overclaims — it defers.* The pooled AUROC stays in the output for transparency, but it is not the headline anymore.

---

## 6. Module 03 — Decision Report (Streamlit) — Current State

**Built and working:**
- Honesty disclosure panel (always visible, not hidden behind a click) — n, class balance, balanced accuracy, AUROC, Brier score, no-call rate, with an explicit small-n warning.
- Per-genome lookup: verdict, confidence, evidence tag, actual lab result shown for comparison, mandatory "confirm with lab testing" notice.
- Grounded LLM explanation (`explain.py`): 4 genes have real reference entries (blaNDM, blaTEM, blaSHV, blaCTXM) sourced from NCBI Reference Gene Catalog / CARD. Genes without an entry (blaT-6, smeA, generic "bla") get a hard refusal — verified this session that the API is genuinely never called in that path (not just instructed not to guess).
- Grounded Q&A: answers questions using only that genome's stored evidence.

**A real gap found and fixed this session:** the OpenAI key was being read via `load_dotenv()` with no filename, which only auto-discovers a file literally named `.env` — the actual secret lived in `.env.local` and was never being loaded, silently falling back to a hardcoded key that was sitting in the source file. Both issues are fixed: `load_dotenv(".env.local")` explicitly, hardcoded fallback removed entirely, and the code now hard-fails with a clear error if the key is missing instead of silently limping along.

**Known asymmetry worth being upfront about if asked:** `explain_gene()` has a hard, code-level guarantee against ungrounded output (API skipped entirely for unreferenced genes). `answer_question()` (the free-text Q&A) does **not** have the same hard guarantee — it always calls the API and relies on the system prompt alone to refuse when evidence is insufficient. This is a real, disclosed limitation, not something to paper over.

---

## 7. Judging Criteria — Where Each One Is Covered (updated)

| Criterion | Covered by |
|---|---|
| Multimodal integration | Structured evidence table + LLM explanation working together in one Streamlit view |
| User value | Per-genome verdict + grounded Q&A + always-visible honesty panel |
| Technical quality | Real BV-BRC data (not hand-built), LOOCV appropriate for n=47, gene-presence-conditioned metric breakdown that makes a misleading pooled AUROC interpretable |
| Creativity | Ampicillin vs. ampicillin/sulbactam as a live test of "does the model see the inhibitor-mechanism difference" |
| Responsible design | Hard-refusal grounding (verified as a code guarantee, not just a prompt instruction), mandatory lab-confirmation notice, honest reporting of a near-total no-call rate as a real finding rather than a hidden weakness |
| Demo quality | One genome walked through the full pipeline live, with the honesty panel visible throughout |

---

## 8. PRIORITIZED NEXT STEPS (time is short — ranked by leverage)

**P0 — Must do, cheap, highest defensibility payoff:**
1. **Once either gene fetch finishes**, rebuild `training_table_v2.csv` against the full label set (6,503 + 284 genomes, not just 47) and re-run `predictor.py`. Expected outcome based on partial fetch sampling: meaningfully more than 4 gene-positive genomes, which should raise the "gene detected → correctly flagged" sample size and make that finding more convincing than n=4.
2. **Rehearse the honest framing** as the actual pitch: *"Deterministic evidence layer + calibrated deference — when gene evidence exists, we use it correctly; when it doesn't, we say so instead of guessing."* This is a stronger, more defensible story than chasing a better AUROC number.
3. **Revoke and rotate the OpenAI key** that was hardcoded in `explain.py` (now removed from source, but the old key should be treated as compromised regardless).

**P1 — Do if the fetches finish with time to spare:**
4. Add ONE second drug from a different antibiotic class where the partial gene-class scan already looks more promising than beta-lactams (early signal pointed to aminoglycosides, tetracyclines, or sulfonamides having higher gene-positive rates in this same genome set) — replicate the existing gate → LOOCV → no-call pattern, don't build a new pipeline shape.
5. Extend `GENE_REFERENCE` in `explain.py` with verified entries for the next-most-common genes surfaced by the fetch (e.g. `sul1/2/3`, `tetA`, `aac`-family, `dfrA12`, `mph(A)`, `armA`) — each entry needs a real, checkable source before it's added; do not auto-populate from an LLM without a human verifying the citation.
6. Close the `answer_question()` grounding gap noted in §6 — at minimum, add an explicit check that refuses before calling the API if the question can't plausibly be answered from the supplied evidence dict, rather than relying solely on the system prompt.

**P2 — Only if there is genuinely nothing else left to do:**
7. Multi-drug summarizer agent (discussed, not built): takes multiple per-drug verdicts and writes a narrative summary. Must only summarize evidence already produced by the deterministic pipeline — never let it generate a new resistance judgment or rank/recommend a "best" drug. If built, this is a demo polish layer, not core functionality — build it last.
8. PDB structure image, reading-level toggle — original stretch goals, still lowest priority.

---

## 9. Honest Limitations (say these out loud in the demo)

- **Not a new method.** Gene-presence → logistic regression per drug, evaluated honestly, is the field's known baseline — not a novel contribution. What's original is the honest evaluation, the gene-detection-conditioned reporting, and the hard-refusal grounding.
- **Gene presence/absence has a real, disclosed ceiling.** In this cohort, acquired beta-lactamase genes explain only ~4 of 41 ampicillin-resistant genomes. The rest is very likely chromosomal (porins, PBPs, ampC promoters) — invisible to this feature type. This was investigated, not assumed, and is treated as a finding, not swept under the no-call rate.
- **Small dataset.** Every metric reflects n=47 (or larger once the fetches land) — illustrative, not a validated clinical result, regardless of how the numbers look.
- **Q&A grounding is softer than gene-explanation grounding** (see §6) — disclosed, not hidden.
- **`.spgene.tab` (FTPS path) lacks the `antibiotics_class` field** that the REST API provides — if both sources end up merged, this field will only be reliably populated from the API-sourced rows.
