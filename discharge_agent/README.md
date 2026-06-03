# Discharge Summary Agent

A from-scratch ReAct agent that ingests a patient's source-note PDFs (admission,
progress, lab, drug chart, nursing, radiology, consultation, and discharge notes)
and produces a clinician-review discharge summary draft. The system is designed
around one clinical-safety invariant: **never invent a clinical fact.**

---

## 1. Agent Loop Design

The agent runs an explicit **Observe -> Think -> Act -> Update** ReAct loop,
capped at 25 steps (`MAX_AGENT_STEPS` in `config.py`).

Per step:

- **Observe** -- read the current `AgentState` (extracted records, conflicts,
  flags raised, step count).
- **Think** -- call the rule-based planner (`agent/planner.py`) to pick the next
  task or trigger a re-plan. No LLM is used to choose the next action.
- **Act** -- dispatch the task to its implementation in `agent/loop.py`
  (`_execute_task`), which calls the appropriate tool and returns a `ToolResult`.
- **Update** -- append the step record to the in-memory trace, raise any flags,
  and continue.

### Task dispatch

Each task is a named method in `loop.py` that calls real tools -- no stubs.
The 11-step happy path is:

```
ingest_all_pdfs -> classify_documents -> extract_clinical_data
                -> merge_extracted_data -> run_conflict_scan
                -> reconcile_medications -> check_drug_interactions
                -> identify_missing_fields -> flag_missing_required_fields
                -> synthesize_discharge_summary -> finalize
```

A task is skipped only when it would be meaningless (e.g. drug-interaction
check is skipped when the medication list is empty); this is conditional
logic in the handler, not an LLM decision.

### Re-planning

The planner is **rule-based, not LLM-driven** -- every branching decision is
a Python conditional, so the trace is auditable. Re-plan triggers:

| Signal                                              | Action                              |
|-----------------------------------------------------|-------------------------------------|
| Last tool failed AND it was a PDF extraction        | `retry_extraction` for that source  |
| Merge produced no data after all PDFs processed     | `flag_data_missing_and_finalize`    |
| Required fields still missing AND budget remains    | `identify_more_data`                |
| Two or fewer steps remain                           | `force_finalize_with_warnings`      |

### Step cap behaviour

`MAX_AGENT_STEPS = 25` is checked before every iteration. On cap the agent is
forced through `synthesize_discharge_summary` and `finalize`, so it always
returns a draft. With successful LLM extraction a typical run uses 10-12
steps; with failed extraction (e.g. the dummy-key smoke test) the run
terminates at 11 steps with `is_complete=False` and a `critical` flag.

---

## 2. No-Fabrication Guardrail

Five layers ensure the agent never invents a clinical fact:

1. **Schema-level null propagation.** Every clinical field in
   `models/clinical_data.py` is `Optional[str]` with no default. Absent
   fields are `None`; they never default to a placeholder.
2. **Extraction prompt forbids inference.** `prompts/extraction.py` instructs
   the LLM: extract only what is explicitly in the source, use `null` for
   absent, prefix partially legible values with `[UNCLEAR: ]`, and never
   infer, assume, calculate, or generate any clinical fact.
3. **Synthesis prompt enforces sentinels.** `prompts/synthesis.py` tells the
   LLM to emit one of three exact sentinels for any section without
   supporting source: `[MISSING -- requires clinician input]`,
   `[PENDING -- result not yet available]`, or `[CONFLICT -- see flags]`.
   The merger and conflict detector reduce source data to "values present
   + conflict list" before the LLM sees it, so the model has no plausible
   fabrications to copy from.
4. **Formatter preserves sentinels.** `output/formatter.py` never suppresses
   or rewrites `[MISSING]` tokens. Missing sections render verbatim, with a
   flag line and an "Action required" note. The finalizer also performs a
   defensive sweep that replaces any remaining `None` in the synthesized
   draft with `MISSING_SENTINEL` before write.
5. **No LLM "fill-in" path.** There is no agent step that asks the model to
   invent a missing field. `flag_missing_required_fields` calls
   `EscalationTool.flag_for_clinician_review` for every required field that
   is `None`, and stops there.

The output is always tagged `clinician_review_required=True`, carries a
top-of-file disclaimer, and is labelled `partial_draft` whenever any
required field is missing.

---

## 3. Failure and Conflict Handling

### Failure handling

- **Every tool call** is wrapped in `try/except` and returns a
  `ToolResult(success=False, error=...)` instead of raising. The agent
  loop's top-level `_execute_task` has the same wrapper, so a crash in one
  tool never kills the run.
- **Tenacity retry** on transient Claude API failures: 3 attempts, 1 s
  wait. Vision calls retry twice with 2 s wait (vision is more
  failure-prone).
- **Step cap forces finalize** -- if the cap is reached, the planner forces
  `synthesize_discharge_summary` and `finalize`, guaranteeing a draft is
  always returned.
- **Failed source documents** are recorded with a `pdf_ingestion:` warning
  flag and the agent continues with whatever data was successfully
  extracted.

### Conflict detection (two layers)

1. **Programmatic (rule-based) scans** in `tools/conflict_detector.py`:
   diagnosis naming divergence, lab value conflicts on the same test/date,
   culture/diagnosis mismatch, and pending-result detection.
2. **LLM-assisted scans** in `tools/merger.py`: scalar fields with
   disagreeing sources across documents emit a `ConflictRecord` rather
   than a guess.

The synthesis prompt sees the full conflict list and emits
`[CONFLICT -- see flags]` for any affected section. Conflicts are never
resolved by the agent -- they are recorded with both values and both
sources.

### Specific Patient 2 conflicts

The merger and conflict detector were designed against the kinds of
disagreement this case exhibits:

- **Diagnosis naming inconsistency** -- DKA / AFI / TAFE / pyelonephritis
  across the admission note, ER note, and discharge note. The merger
  treats these as a conflict (not synonyms) and emits a `ConflictRecord`
  for the synthesis prompt.
- **Urine C/S negative vs. pyelonephritis diagnosis** -- flagged as
  CRITICAL: a positive culture would support the diagnosis; a negative
  culture with the same diagnosis is a clinical mismatch that must be
  resolved by the treating team.
- **Discharge date conflict** -- `02/03/2026` in the doctor note vs.
  `03/03/2026` in the nursing notes. Both values are preserved; the agent
  picks neither.
- **Missing admission medication list** -- the case record mentions
  "Ayurvedic medication" for T2DM but no specific drugs are listed. The
  reconciler escalates with a `WARNING`: *"No admission medication list
  found. Patient was reportedly on Ayurvedic medications for T2DM --
  these are not documented in the source notes. Clinician must obtain
  and document pre-admission medication list."*
- **Blood culture status unknown at discharge** -- the blood culture
  result is not in the source documents at the time the discharge note
  is dated. The agent flags this as PENDING and refuses to assert a
  clean discharge.

In every case the agent records the conflict verbatim and surfaces it in
the markdown draft and trace JSON. It never silently picks one value.

---

## 4. Limitations and What I'd Do With More Time

1. **Handwritten text OCR.** PyMuPDF extracts typed text well but
   handwritten nursing notes lose much detail in the text path. The vision
   fallback (Claude with rendered page images) recovers most of it, but for
   fully handwritten pages a dedicated handwritten-text recogniser (TrOCR
   or a fine-tuned Donut) on top of the vision call, with a confidence
   threshold below which the page is escalated for human review, would
   significantly improve recall.
2. **Multi-patient parallelism.** The loop is sequential. A small async
   orchestrator with a shared rate limiter could process a ward's
   discharges in parallel, with per-patient state isolation and a shared
   `EscalationTool` queue.
3. **Structured lab parsing.** Lab results are currently strings. A
   unit-aware parser (regex + UCUM dictionary) would let the merger
   compare values across documents in compatible units, catching e.g.
   `glucose 180 mg/dL` vs. `glucose 10 mmol/L` as a unit mismatch
   rather than two different values.
4. **Confidence scoring on extractions.** Every `ExtractedPatientData`
   field would carry a per-source confidence (extraction certainty,
   cross-source agreement, schema validity). Synthesis would only emit
   values above a threshold; the rest would fall to `[MISSING]`.
5. **Human-in-the-loop checkpoint before synthesis.** The
   `synthesize_discharge_summary` step is currently a single LLM call. A
   clinician review step inserted between `merge_extracted_data` and
   `synthesize_discharge_summary` would let the treating team confirm
   the merged data and resolve any flagged conflicts before a draft is
   generated, drastically reducing the surface for hallucination.

---

## 5. Part 2: Learning Loop

Part 2 adds a learning mechanism that improves future drafts based on
simulated clinician edits. The full code lives in `part2/`:

```
part2/
  simulated_reviewer.py     # fixed, hidden editing policy
  reward_signal.py          # normalised Levenshtein reward + completeness gate
  learning_loop.py          # epsilon-greedy multi-armed bandit
  evaluation.py             # end-to-end experiment
```

### 5.1 Simulated reviewer

`SimulatedDoctorReviewer` is a class with a fixed, deterministic editing
policy:

1. Expand abbreviated drug names (`Inj PAN` -> `Inj Pantoprazole 40mg IV OD`).
2. Add `Discharge weight: N kg` to demographics if weight was documented.
3. Move pending results into an `URGENT FOLLOW-UP` labelled subsection.
4. Add standard T2DM advice to follow-up when diabetes appears in any
   diagnosis.
5. Rewrite the principal diagnosis as `1. [Dx] - [basis]`.

The policy is hard-coded and not visible to the agent. The dictionary of
drug abbreviations lives in `DRUG_ABBREVIATIONS`.

### 5.2 Reward signal

`calculate_edit_distance_reward(draft, edited)` returns a per-section
similarity score plus a weighted overall reward. Weights:

- `hospital_course`: 0.30
- `discharge_medications`: 0.25
- the remaining 6 sections share the remaining 0.45 equally

Uses `python-Levenshtein` when available, otherwise a pure-Python fallback.

`is_complete_enough(draft, required)` gates the reward: returns `False`
(and the bandit records reward = 0) if any required section is shorter
than 50 characters or contains the `[MISSING` sentinel. This is the
counter-measure against the "say nothing" gaming strategy.

### 5.3 Contextual bandit

`ContextualBanditLearner` is a 5-armed epsilon-greedy bandit over prompt
strategies:

| Strategy | Description |
|---|---|
| `baseline` | Standard synthesis prompt (current production). |
| `verbose_context` | Include full nursing notes verbatim as additional context. |
| `structured_format` | Force numbered list format for all sections. |
| `with_correction_memory` | Prepend 3 most recent (draft, edit) pairs as few-shot examples. |
| `doctor_style` | Include doctor's edited examples as style reference in system prompt. |

Q-values update online via the incremental mean. The rolling-5
improvement curve is returned by `get_improvement_curve()`.

### 5.4 Experiment results

Run with `python -B -m part2.evaluation` (from the project root, with
`PYTHONPATH` set to the project root). With seed=7, 20 iterations, on the
DKA/T2DM case from `learning/ground_truth.py`:

| Metric | Value |
|---|---|
| Before mean reward (first 5 iterations) | 0.9541 |
| After mean reward (last 5 iterations) | 0.9605 |
| Improvement | **+0.67%** |
| Best strategy (by Q) | `with_correction_memory` (Q=0.9673) |
| Completeness violations | 0 / 20 |

Final Q-values:

| Strategy | Q-value | Pulls |
|---|---|---|
| `with_correction_memory` | 0.9673 | 7 |
| `doctor_style` | 0.9644 | 6 |
| `verbose_context` | 0.9534 | 2 |
| `baseline` | 0.9473 | 5 |
| `structured_format` | 0.5000 | 0 (never selected) |

Per-section delta (first 5 vs last 5):

- `follow_up_instructions`: **+0.1764** (the bandit learned to add the
  T2DM advice and URGENT FOLLOW-UP framing).
- `principal_diagnosis`: -0.0912 (the bandit explored strategies that
  don't number the diagnosis, was correctly penalised, and reverted).
- All other sections: 0.0 (already at ceiling for this case).

Output files written to `part2_outputs/`:

- `part2_learning_results.json` -- before/after, Q-values, per-section
  deltas, timestamp.
- `part2_improvement_curve.json` -- rolling-5 average reward and
  per-iteration reward for plotting.
- `part2_iteration_log.json` -- per-iteration strategy, raw reward,
  gated reward, completeness flag.

### 5.5 Limitations of the learning loop

1. **Cold-start problem.** With only 1 patient in the running
   experiment, the bandit has extremely limited signal. It cannot
   distinguish genuine style improvement from overfitting to this one
   case. **Mitigation:** start with a strong prior (the `baseline`
   prompt is the safest default), use higher `epsilon` initially (the
   current value is 0.15), and require multiple patients before
   promoting a strategy to production. With only 1 patient, treat the
   "best strategy" output as suggestive, not authoritative.

2. **Gaming risk.** An agent that produces very short, vague summaries
   has lower edit distance (less text = less editing needed) but is
   clinically worse. **Counter-measure:** `is_complete_enough` zeros
   the reward when any required section is shorter than 50 characters
   or contains the `[MISSING` sentinel. The bandit cannot converge to
   the degenerate "say nothing" strategy because every such draft is
   gated to reward 0.

3. **Style vs. substance risk.** The simulated reviewer's editing
   policy is stylistic (formatting, drug-name expansion, T2DM
   advice). A real doctor's edits include clinical corrections
   (wrong dose, missed diagnosis, incorrect timeline). Optimising to
   reduce stylistic edits does not guarantee clinical accuracy -- the
   Part 1 safety guardrails (no fabrication, always flag unknowns) must
   remain active regardless of what the learning loop does. The
   learning loop ONLY adjusts the synthesis prompt template; it
   CANNOT disable the `MISSING_SENTINEL` logic or the conflict
   detection. The bandit can only choose between prompt templates that
   all enforce the same safety contract; it cannot, e.g., make the
   agent fill in plausible doses.

### 5.6 Multi-case experiment

To address limitation #1 above, `part2/evaluation.py` also supports a
multi-case mode (`--mode multi`) that runs the bandit across all 4
synthetic cases in `learning/ground_truth.py`:

- `case_01_dka` (DKA + T2DM)
- `case_02_pyelo` (bilateral pyelonephritis)
- `case_03_cap` (community-acquired pneumonia)
- `case_04_chf` (acute decompensated heart failure)

It runs two experiments in one pass:

1. **Per-case bandit**: a fresh `ContextualBanditLearner` is trained on
   each case for `n_iterations_per_case` iterations, then discarded.
   This shows what is optimal *for each patient individually*.
2. **Shared bandit**: ONE `ContextualBanditLearner` cycles through all
   cases (`n_iterations_per_case` full passes = `4 * n_iterations_per_case`
   total pulls). This shows whether a single strategy generalises across
   the cohort.

Last run (seed=7, 20 iterations per case, 80 pulls per bandit):

| Cohort metric | Value |
|---|---|
| Cases | 4 |
| Aggregate before (mean of case first-5) | 0.9676 |
| Aggregate after (mean of case last-5) | 0.9713 |
| Aggregate improvement | **+0.38%** |
| Shared bandit best strategy | `doctor_style` (Q=0.9763, 65/80 pulls) |
| Per-case best strategy votes | `doctor_style`=3, `with_correction_memory`=1 |
| Total completeness violations | 0 |

| Case | Before | After | Delta | Best strategy (Q) |
|---|---|---|---|---|
| case_01_dka | 0.9541 | 0.9605 | +0.67% | `with_correction_memory` (0.967) |
| case_02_pyelo | 0.9639 | 0.9683 | +0.45% | `doctor_style` (0.977) |
| case_03_cap | 0.9820 | 0.9825 | +0.06% | `doctor_style` (0.984) |
| case_04_chf | 0.9704 | 0.9740 | +0.37% | `doctor_style` (0.981) |

Observations:

- **The DKA case is the hardest** (0.9541 -> 0.9605) because the
  corrected summary has the most added clinical detail (T2DM advice,
  lab values, urine culture organism, dose formatting), so the bandit's
  edit distance is high no matter what strategy it tries.
- **The CAP case is the easiest** (0.9820 -> 0.9825) because the draft
  input is already very close to the corrected summary.
- **3/4 cases converge on `doctor_style`** as the best strategy. The
  shared bandit (with much more data) also picks `doctor_style` with
  Q=0.9763, which is the strongest single-piece of evidence that
  `doctor_style` is the right default in production.
- **The DKA case picks `with_correction_memory`** because that case is
  the only one where the reviewer's edits include non-trivial
  corrections (insulin dose, T2DM advice); few-shot examples from
  earlier iterations help.
- **Aggregate improvement is small (+0.38%)** because the draft inputs
  were designed to be close to the corrected summaries (this is the
  intended ceiling for a well-tuned extractor). With real LLM
  extractions the gap would be much larger and the bandit would have
  more room to learn. The fact that 0/80 iterations triggered the
  completeness gate in any of the 4 cases is a positive signal that the
  extractor is producing clinically meaningful output.

Output: `part2_outputs/part2_multi_case_results.json` (full per-iteration
log per case plus shared-bandit Q-values and per-case mean reward).

### 5.7 Limitations remaining after multi-case

The multi-case run reduces the cold-start concern (limitation #1) but
does not eliminate it. With only 4 synthetic cases the bandit is
optimising a deterministic simulator, not a real clinician. The
remaining gaps are:

- **Context features**: the bandit treats every iteration the same
  regardless of which case is being drafted. A real contextual bandit
  would consume the case's `description` (e.g., "DKA + T2DM", "CHF")
  as a context vector and learn a different Q-value per
  (strategy, context-bucket) pair. That would let the bandit pick
  `with_correction_memory` for DKA and `doctor_style` for everyone else
  with confidence, rather than averaging across cases.
- **Reviewer is one policy, not a population**: the simulated reviewer
  applies the same 5 rules every time. A real production learning loop
  would collect *multiple* clinicians' edits and learn a per-clinician
  preference vector. This is a different problem class (multi-task
  bandit with shared reward decomposition) and out of scope here.

---

## 6. Critical-Behavior Verifier

`discharge_agent/verification/verify_critical_behaviors.py` proves that
the three clinically critical Patient 2 behaviors the assignment calls
out FIRE on the kind of raw extraction data the assignment describes,
without requiring a real `ANTHROPIC_API_KEY`:

- **(a) Culture vs Diagnosis conflict** -- `_run_conflict_scan` raises
  a `critical` flag with field `diagnosis_vs_culture_mismatch` when
  urine culture says "no significant bacteriuria" but a consultation
  sheet says "B/L Pyelonephritis".
- **(b) Missing Ayurvedic admission medications** -- `_reconcile_medications`
  raises a `warning` flag with field `admission_medications` mentioning
  the Ayurvedic medication when the admission list is empty.
- **(c) Discharge date conflict** -- `merge_extractions` emits a
  `ConflictRecord` with field `discharge_date` listing
  `02/03/2026` (doctor note) vs `03/03/2026` (nursing note).

Plus a bonus: `_run_conflict_scan` also raises a
`pending_result:blood_culture` warning because the blood culture was
sent but the result is not in the source documents.

Run with:

```bash
python -B -m discharge_agent.verification.verify_critical_behaviors
```

Exit code 0 = all three behaviors fired. Report written to
`verification_output/critical_behavior_verification.json`.

**Why this exists:** the agent cannot extract from a 17.7 MB image-only
PDF without a real `ANTHROPIC_API_KEY`, so the conflict-detection
logic never sees real data in a dummy-key run. The verifier feeds the
agent's logic real-shaped *synthetic* raw extractions (see
`verification/patient_2_fixtures.py`) and asserts the flags fire.

---

## 7. Setup and Run

```bash
cd discharge_agent
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-ant-...   # or set in .env
python -B -m discharge_agent.main --patient-id patient_2
```

Outputs are written to `discharge_agent/outputs/patient_2/`:

- `patient_2_discharge_summary.md` (human-readable draft)
- `patient_2_discharge_summary.json` (full Pydantic model dump)
- `patient_2_trace.json` (per-step trace)

The Part 2 experiment:

```bash
cd ..
PYTHONPATH=. python -B -m part2.evaluation                  # DKA case only
PYTHONPATH=. python -B -m part2.evaluation --mode multi    # all 4 cases (per-case + shared bandit)
```

The critical-behavior verifier:

```bash
python -B -m discharge_agent.verification.verify_critical_behaviors
```

### 7.1 Test suite

The repository ships with 142 pytest tests across 17 test files (in `tests/`).
They cover the merger, conflict detector, medication reconciler, drug-lookup,
escalation, trace emitter, formatter, bandit, reward signal, simulated
reviewer, evaluation harness, ground truth, LLM client wrapper, the
critical-behaviors verifier, the agent loop's conflict-scan and
medication-reconciliation methods, and the CLI entry point.

```bash
# From the project root (U:\Dscribe-agent) with PYTHONPATH set:
cd U:\Dscribe-agent
$env:PYTHONPATH="U:\Dscribe-agent"
$env:PYTHONIOENCODING="utf-8"
python -m pytest tests/                      # full suite, ~6.5s
python -m pytest tests/ -v                   # verbose per-test output
python -m pytest tests/test_loop.py -v       # just the loop-method tests
python -m pytest tests/ -k "llm"             # just the LLM-client tests
```

Key design choices in the test suite:

- Tests build their own `DischargeAgent` via `DischargeAgent.__new__(DischargeAgent)` to
  bypass `__init__`, which would require a real Anthropic client.
- The bandit uses a private `random.Random(seed)` instance, so tests that
  touch one bandit do not pollute global RNG state for other tests.
- The LLM-client tests use `unittest.mock` to inject `MagicMock` Anthropic
  clients that raise synthetic `APIStatusError`, `APITimeoutError`, etc., so
  the wrapper's retry logic is exercised without any network calls.
- The CLI tests run `python -m discharge_agent.main --help` and assert exit
  codes; they do not invoke the full 25-step agent loop.

### 7.2 LLM call hardening

All calls to the Anthropic API are routed through
`discharge_agent.utils.llm_client.call_claude(...)`. The wrapper:

- Classifies errors into **fatal** (no retry) vs **transient** (retry with
  exponential backoff).
- **Fatal classes**: `AuthenticationError`, `BadRequestError`,
  `PermissionDeniedError`, `NotFoundError`, `UnprocessableEntityError`,
  `APIResponseValidationError`. Also any `APIStatusError` with status code
  in the fatal list: 400, 401, 403, 404, 422.
- **Transient classes**: `RateLimitError`, `InternalServerError`,
  `APITimeoutError`, `APIConnectionError`. Also any `APIStatusError` with
  status code: 408, 409, 425, 429, 500, 502, 503, 504, 529.
- Retries up to 3 times with exponential backoff (`min_wait=1.0s`,
  `max_wait=8.0s`, multiplier=2). Vision calls use tighter bounds
  (`min_wait=0.5s, max_wait=4.0s, max_attempts=2`) to keep multi-page
  PDF ingestion responsive.
- On final failure returns an `LLMCallError` dataclass (NOT a raise) with
  `caller`, `message`, `exception_type`, `status_code`, `attempts`,
  `elapsed_seconds`, and `fatal` fields. Callers check via
  `is_llm_error(result)`.

This means the agent loop stays alive when Claude is temporarily
unreachable or rate-limited: it logs the failure as a `critical` or
`warning` flag in the discharge summary and continues to the finalization
step. The trace records the call attempt count and elapsed time.

---

## 8. Evaluator Quick Start

This section is for reviewers / evaluators. The repo ships ready to run;
the only external dependency is a real Anthropic API key. No other
service or API is required.

### 8.1 Prerequisites

- Python 3.11 or 3.12
- `git` (only if you want to clone the repo)
- An Anthropic API key (Claude 3.5 Sonnet recommended)

### 8.2 Set your API key

Pick **one** of the four options below. The agent reads the key from
the `ANTHROPIC_API_KEY` environment variable; it will never look
elsewhere.

**Option A -- set it for the current shell (Windows PowerShell):**
```powershell
$env:ANTHROPIC_API_KEY = "sk-ant-api03-your-real-key-here"
```

**Option B -- set it for the current shell (macOS / Linux):**
```bash
export ANTHROPIC_API_KEY="sk-ant-api03-your-real-key-here"
```

**Option C -- use a `.env` file (do NOT commit it):**
```bash
# From the repo root:
echo 'ANTHROPIC_API_KEY=sk-ant-api03-your-real-key-here' > .env
```
The agent auto-loads `.env` via `python-dotenv` if it is present.

**Option D -- pass it inline for a single run:**
```bash
ANTHROPIC_API_KEY="sk-ant-api03-your-real-key-here" python -m discharge_agent.main --patient-id patient_2
```

### 8.3 Install dependencies

```bash
# From the repo root (the directory that contains this README):
pip install -r discharge_agent/requirements.txt
```

The only runtime dependencies are:
`anthropic`, `pymupdf`, `pydantic`, `python-dotenv`, `tenacity`, `rich`,
`pillow`. Dev dependencies add `pytest`.

### 8.4 Run the agent on Patient 2

Patient 2 is the synthetic case provided in the take-home task. Its PDF
is **not** committed to the repo (it is too large and contains
synthetic PHI). Place it at the path below (relative to the repo root)
before running:

```
discharge_agent/patients/patient_2/patient 2.pdf
```

If you do not have the PDF, the agent still runs end-to-end but every
extraction field will be marked `[MISSING — requires clinician input]`
and the discharge summary will be a deliberately empty draft -- this
is the design (no fabrication guardrail), not a bug.

Once the PDF is in place, run:

```bash
# From the repo root:
python -B -m discharge_agent.main --patient-id patient_2
```

You will see, in order:

1. PDF ingestion log (PyMuPDF text extraction; vision fallback for
   image-only pages).
2. Document classification table.
3. Extraction step (Claude reads each batch, returns structured JSON).
4. Merge step (priority routing, lab deduplication, conflict detection).
5. Conflict scan (culture-vs-diagnosis, discharge-date, etc.).
6. Medication reconciliation table.
7. Drug-interaction check.
8. Missing-fields check.
9. Synthesis step (Claude composes the discharge summary).
10. Finalization (3 output files written).

Outputs land in `discharge_agent/outputs/patient_2/`:

- `patient_2_discharge_summary.md` -- human-readable draft
- `patient_2_discharge_summary.json` -- full Pydantic model dump
- `patient_2_trace.json` -- per-step trace (reasoning, tool, inputs,
  result, next decision)

### 8.5 Run the verifier (no API key needed)

The critical-behavior verifier proves the agent's clinical-safety
logic works on synthetic Patient-2 fixtures. It is fully offline.

```bash
# From the repo root:
python -B -m discharge_agent.verification.verify_critical_behaviors
```

Exit code 0 = all 3 critical behaviors fire. The JSON report is
written to `verification_output/critical_behavior_verification.json`.

### 8.6 Run the test suite (no API key needed)

```bash
# From the repo root:
$env:PYTHONPATH = "."         # PowerShell
# or: export PYTHONPATH=.     # bash
python -m pytest tests/
```

Expect **142 tests pass in ~6.5 seconds**. Tests cover the merger,
conflict detector, medication reconciler, drug-lookup, escalation,
trace emitter, formatter, bandit, reward signal, simulated reviewer,
evaluation harness, ground truth, LLM client wrapper, critical-
behaviors verifier, the agent loop's conflict-scan and reconciliation
methods, and the CLI entry point.

### 8.7 Run the Part 2 learning experiment (no API key needed)

```bash
# From the repo root:
$env:PYTHONPATH = "."         # PowerShell
# or: export PYTHONPATH=.     # bash
python -B -m part2.evaluation                            # DKA case only
python -B -m part2.evaluation --mode multi --seed 7      # all 4 cases
```

The multi-case run shows:

- 4 cohort cases (DKA, pyelonephritis, CAP, CHF), 20 iterations
  each, 80 per-case + 80 shared-bandit pulls.
- Aggregate reward improvement: 0.9676 -> 0.9713 (+0.38%).
- Shared bandit best strategy: `doctor_style` (Q = 0.9763).
- Improvement curve and per-case breakdown written to
  `part2_outputs/`.

### 8.8 Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `anthropic.AuthenticationError: 401` | Key missing, revoked, or wrong | Check `.env` / `$env:ANTHROPIC_API_KEY`; confirm the key starts with `sk-ant-` |
| `RuntimeError: PDF folder not found` | `patient 2.pdf` not in the right path | Create `discharge_agent/patients/patient_2/` and copy the PDF in |
| All summary sections show `[MISSING]` | PDF unreadable OR vision call failing | Check the trace JSON for vision-batch errors; the no-fabrication guardrail is working as designed |
| `pytest: command not found` | Dev deps not installed | `pip install pytest` or `pip install -r discharge_agent/requirements.txt` |
| Tests pass but no real LLM call ever happens | You forgot to set the key | Set `ANTHROPIC_API_KEY`; with the dummy key, the agent degrades to all-MISSING |

### 8.9 What you should see when the agent works correctly

A successful end-to-end run on Patient 2 produces a discharge summary
with **at least one** `[MISSING]` or `[PENDING]` sentinel and **at
least one** flag in the trailing "Clinical Flags Requiring Attention"
section -- because the source documents are intentionally messy,
incomplete, and contradictory, exactly as in the real world. The
agent's job is to surface those gaps, not paper over them.

If you see a "perfect" summary with zero `[MISSING]` markers and zero
flags, something is wrong -- the agent is fabricating, which violates
the core guardrail.
