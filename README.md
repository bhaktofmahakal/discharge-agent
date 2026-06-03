# discharge-agent

Agentic AI for clinical discharge summaries -- take-home submission.

## Quick Links

- **Full README with setup, design, and results:** [discharge_agent/README.md](discharge_agent/README.md)
- **Evaluator setup (5-minute run):** [discharge_agent/README.md#8-evaluator-quick-start](discharge_agent/README.md)
- **Source code:** [`discharge_agent/`](discharge_agent/)
- **Test suite:** [`tests/`](tests/) (142 tests, runs in ~6.5s)
- **Part 2 learning experiment:** [`part2/`](part2/) and [`part2_outputs/`](part2_outputs/)

## What this is

A from-scratch ReAct agent that ingests a patient's source-note PDFs and
produces a clinician-review discharge summary draft. The system is
designed around one clinical-safety invariant: **never invent a clinical
fact.** Every required field that cannot be sourced from the documents
is explicitly marked `[MISSING]` / `[PENDING]` / `[CONFLICT]` and flagged
for clinician review.

Includes a Part 2 learning loop (contextual bandit over 5 prompt
strategies) that demonstrates measurable improvement (0.9676 -> 0.9713
on a 4-case cohort) and a hardened LLM-call wrapper that classifies
errors into fatal vs transient and retries with exponential backoff.

## TL;DR for evaluators

```bash
git clone https://github.com/bhaktofmahakal/discharge-agent.git
cd discharge-agent
pip install -r discharge_agent/requirements.txt
export ANTHROPIC_API_KEY="sk-ant-..."          # or $env: in PowerShell
# Place patient 2.pdf at:  discharge_agent/patients/patient_2/patient 2.pdf
python -B -m discharge_agent.main --patient-id patient_2
```

Then look at `discharge_agent/outputs/patient_2/patient_2_discharge_summary.md`
and the `patient_2_trace.json` for the per-step trace.

See `discharge_agent/README.md` section 8 for the full evaluator quick
start, including the test suite and Part 2 commands.

## No real patient data

All data in this repo is synthetic. The `patient 2.pdf` file is not
committed (see `.gitignore`); it is intentionally large and contains
synthetic PHI. Place it locally if you want a real end-to-end run.
Without it, the agent still completes the loop and produces a draft --
every section will be marked `[MISSING]`, which is the design, not a
bug.
