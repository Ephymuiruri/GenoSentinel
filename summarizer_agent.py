"""
Genome Firewall — multi-drug summarizer agent (runs as a SEPARATE process
from the Streamlit app, per the user's request for an agent that "runs
alongside the app and looks at the whole process").

WHAT THIS AGENT DOES AND DOES NOT SEE (the safety boundary):
This agent watches data/results_log.jsonl, which app.py appends to every
time someone looks up a genome. Each line contains ONLY the finished,
already-computed verdicts for that genome:
    {"genome_id": "...", "drug_results": [
        {"drug_name": "Ampicillin", "verdict": "Likely Resistant",
         "probability": 0.89, "evidence": "Known resistance gene(s)
         detected: CTX-M family"},
        ...
    ]}

This agent NEVER reads training_table_with_all_genes.csv, never sees raw
gene columns, and never touches the trained model. It cannot re-derive or
second-guess a resistance verdict — by construction, it has no access to
anything a verdict could be derived FROM. Its only input is verdicts
app.py already finished computing deterministically (gate -> L1 logistic
regression -> no-call band, all in predictor_v2.py / app.py).

All it does is call explain.summarize_drug_panel(), which itself carries
the actual safety rules (no ranking, no recommending — see explain.py's
docstring on that function). This script is just the "watch for new work
and call that function" loop around it.

Run in a separate terminal from `streamlit run app.py`:
    python3 summarizer_agent.py

It polls data/results_log.jsonl for new lines, summarizes each with
summarize_drug_panel(), and appends {"genome_id", "summary"} to
data/summaries.jsonl — which app.py reads back and displays under
"Multi-drug summary" the next time that genome is viewed.
"""

import json
import os
import time

from explain import summarize_drug_panel

RESULTS_LOG_PATH = "data/results_log.jsonl"
SUMMARY_LOG_PATH = "data/summaries.jsonl"
POLL_INTERVAL_SECONDS = 2


def already_summarized_genomes():
    """Genomes we've already written a summary for — avoid re-summarizing
    (and re-spending API calls on) the same lookup repeatedly."""
    seen = set()
    if os.path.exists(SUMMARY_LOG_PATH):
        with open(SUMMARY_LOG_PATH) as f:
            for line in f:
                try:
                    seen.add(json.loads(line)["genome_id"])
                except (json.JSONDecodeError, KeyError):
                    continue
    return seen


def main():
    print(f"Summarizer agent watching {RESULTS_LOG_PATH} ...")
    print("(run `streamlit run app.py` in another terminal to generate lookups)")

    seen_genomes = already_summarized_genomes()
    last_line_count = 0

    while True:
        if os.path.exists(RESULTS_LOG_PATH):
            with open(RESULTS_LOG_PATH) as f:
                lines = f.readlines()

            # Only process lines we haven't seen yet — the log is append-only,
            # so tracking a simple count is enough, no need for file-offset bookkeeping.
            new_lines = lines[last_line_count:]
            last_line_count = len(lines)

            for line in new_lines:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue

                genome_id = record.get("genome_id")
                drug_results = record.get("drug_results", [])
                if not genome_id or not drug_results:
                    continue
                if genome_id in seen_genomes:
                    continue  # already summarized this genome, skip re-processing

                print(f"  Summarizing {genome_id} ({len(drug_results)} drug results)...")
                try:
                    summary = summarize_drug_panel(genome_id, drug_results)
                except Exception as e:
                    summary = f"Could not generate summary: {e}"

                with open(SUMMARY_LOG_PATH, "a") as out_f:
                    out_f.write(json.dumps({"genome_id": genome_id, "summary": summary}) + "\n")

                seen_genomes.add(genome_id)
                print(f"    -> wrote summary for {genome_id}")

        time.sleep(POLL_INTERVAL_SECONDS)


if __name__ == "__main__":
    main()
