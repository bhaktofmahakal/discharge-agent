"""Part 2: end-to-end learning experiment.

Simulates the full loop:
  1. Select a prompt strategy via epsilon-greedy bandit
  2. Generate a draft under that strategy (simulated synthesis)
  3. Apply the fixed reviewer policy
  4. Compute reward from draft vs edited
  5. Update bandit Q-values
  6. Repeat

Reports before/after improvement on the synthetic cohort and on Patient 2.
"""

from __future__ import annotations

import json
import random
import re
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List, Optional, Tuple

from rich.console import Console
from rich.table import Table

from discharge_agent.learning.ground_truth import COHORT, GoldenCase
from discharge_agent.models.clinical_data import (
    ExtractedPatientData,
    Medication,
    MedReconciliationItem,
)
from discharge_agent.models.discharge_summary import (
    MISSING_SENTINEL,
    DischargeSummary,
    DischargeSummarySection,
)

from part2.learning_loop import ContextualBanditLearner, PROMPT_STRATEGIES
from part2.reward_signal import (
    MIN_COMPLETE_LENGTH,
    MISSING_SENTINEL_TOKEN,
    SECTIONS as REWARD_SECTIONS,
    calculate_edit_distance_reward,
    is_complete_enough,
)
from part2.simulated_reviewer import (
    DRUG_ABBREVIATIONS,
    SimulatedDoctorReviewer,
)


REQUIRED_SECTIONS = [
    "patient_demographics",
    "principal_diagnosis",
    "hospital_course",
    "discharge_medications",
    "follow_up_instructions",
    "discharge_condition",
]


def _coerce_med_list(raw: str) -> List[Medication]:
    items: List[Medication] = []
    for line in (raw or "").splitlines():
        line = line.strip(" -\u2022")
        if not line:
            continue
        items.append(
            Medication(
                name=line,
                dose=None,
                route=None,
                frequency=None,
                duration=None,
                indication=None,
                source_document="synthetic_cohort",
            )
        )
    return items


def _summary_from_dict(d: Dict[str, str]) -> DischargeSummary:
    """Build a DischargeSummary from a flat section -> text dict."""
    def section(text: str) -> DischargeSummarySection:
        return DischargeSummarySection(
            content=(text or "").strip() or MISSING_SENTINEL,
            is_complete=bool((text or "").strip()) and MISSING_SENTINEL not in text,
        )

    dm_text = d.get("discharge_medications", "")
    return DischargeSummary(
        patient_demographics=section(d.get("patient_demographics", "")),
        admission_discharge_dates=section(d.get("admission_discharge_dates", "")),
        principal_diagnosis=section(d.get("principal_diagnosis", "")),
        secondary_diagnoses=section(d.get("secondary_diagnoses", "")),
        hospital_course=section(d.get("hospital_course", "")),
        procedures=section(d.get("procedures", "")),
        discharge_medications=section(dm_text),
        allergies=section(d.get("allergies", "")),
        follow_up_instructions=section(d.get("follow_up_instructions", "")),
        pending_results=section(d.get("pending_results", "")),
        discharge_condition=section(d.get("discharge_condition", "")),
        medication_reconciliation=[
            MedReconciliationItem(
                medication_name=m.name,
                change_type="unknown",
                admission_entry=None,
                discharge_entry=m,
                documented_reason=None,
                flag_for_review=False,
                flag_reason=None,
            )
            for m in _coerce_med_list(dm_text)
        ],
        source_documents=["synthetic_cohort"],
    )


def _expand_drugs(text: str) -> str:
    if not text:
        return text
    for abbr, full in DRUG_ABBREVIATIONS.items():
        text = re.sub(rf"\b{re.escape(abbr)}\b", full, text, flags=re.IGNORECASE)
    return text


def _add_t2dm_advice(text: str) -> str:
    if not text or MISSING_SENTINEL in text:
        return "Monitor fasting and post-prandial blood glucose daily. HbA1c recheck in 3 months."
    if "hba1c" in text.lower() and "fasting" in text.lower():
        return text
    return f"{text.rstrip()}\nMonitor fasting and post-prandial blood glucose daily. HbA1c recheck in 3 months."


def _number_diagnosis(text: str) -> str:
    if not text or MISSING_SENTINEL in text:
        return text
    if re.match(r"^\s*1\.\s+.+[-—]", text):
        return text
    if "-" in text or "\u2014" in text:
        return f"1. {text}"
    return f"1. {text} - clinical correlation"


def simulate_synthesis(
    strategy: str,
    case: GoldenCase,
    prior_pairs: Optional[List[Tuple[Dict[str, str], Dict[str, str]]]] = None,
) -> DischargeSummary:
    """Produce a draft that varies systematically with the strategy.

    The closer the draft already is to the reviewer's style, the less the
    reviewer will need to change and the higher the resulting reward.
    """
    base = dict(case.draft_input)
    diag_section = base.get("principal_diagnosis", "")
    meds_section = base.get("discharge_medications", "")
    course_section = base.get("hospital_course", "")
    followup_section = base.get("follow_up_instructions", "")

    if strategy == "baseline":
        pass
    elif strategy == "verbose_context":
        base["hospital_course"] = (
            f"{course_section}\n\n[VERBOSE NURSING CONTEXT]\n"
            f"- Vitals q4h stable.\n- I/O charted; urine output adequate.\n"
            f"- Patient mobile, taking oral feeds."
        )
        base["follow_up_instructions"] = (
            f"{followup_section}\n\n[VERBOSE NURSING DISCHARGE NOTES]\n"
            f"- Wound care explained.\n- Drug compliance reinforced."
        )
    elif strategy == "structured_format":
        for k in ("principal_diagnosis", "hospital_course", "discharge_medications", "follow_up_instructions"):
            text = base.get(k, "")
            if text and not re.match(r"^\s*1\.\s", text):
                base[k] = f"1. {text}"
    elif strategy == "with_correction_memory":
        hint = ""
        if prior_pairs:
            recent = prior_pairs[-3:]
            lines = []
            for draft, edit in recent:
                for k in ("principal_diagnosis", "discharge_medications", "follow_up_instructions"):
                    if draft.get(k) and edit.get(k) and draft[k] != edit[k]:
                        lines.append(f"- {k}: prefer '{edit[k][:80]}...' over '{draft[k][:80]}...'")
            if lines:
                hint = "\n[CORRECTION MEMORY]\n" + "\n".join(lines)
        if hint:
            base["follow_up_instructions"] = (followup_section or "") + hint
    elif strategy == "doctor_style":
        if diag_section:
            base["principal_diagnosis"] = _number_diagnosis(_expand_drugs(diag_section))
        if meds_section:
            base["discharge_medications"] = _expand_drugs(meds_section)
        if course_section:
            base["hospital_course"] = _expand_drugs(course_section)
        if "diabetes" in (diag_section or "").lower() or "dka" in (diag_section or "").lower():
            base["follow_up_instructions"] = _add_t2dm_advice(followup_section)
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    return _summary_from_dict(base)


def _cohort_to_extracted(case: GoldenCase) -> ExtractedPatientData:
    age = None
    gender = None
    demo = case.draft_input.get("patient_demographics", "")
    m_age = re.search(r"(\d{1,3})-year-old", demo)
    if m_age:
        age = m_age.group(1)
    if re.search(r"\bmale\b", demo, re.IGNORECASE):
        gender = "male"
    elif re.search(r"\bfemale\b", demo, re.IGNORECASE):
        gender = "female"
    return ExtractedPatientData(
        patient_name=None,
        age=age,
        gender=gender,
        weight_kg="68",
        final_diagnosis=case.draft_input.get("principal_diagnosis"),
        discharge_medications=_coerce_med_list(case.draft_input.get("discharge_medications", "")),
    )


def run_learning_experiment(
    n_iterations: int = 20,
    seed: int = 7,
    output_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run the simulated learning experiment. Returns a results dict."""
    if output_dir is None:
        output_dir = Path(__file__).resolve().parent.parent / "part2_outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    console = Console()
    random.seed(seed)

    case = COHORT[0]
    extracted = _cohort_to_extracted(case)
    reviewer = SimulatedDoctorReviewer()
    bandit = ContextualBanditLearner(epsilon=0.15, seed=seed)

    per_iteration: List[Dict[str, Any]] = []
    section_score_history: Dict[str, List[float]] = {s: [] for s in REWARD_SECTIONS}

    prior_pairs: List[Tuple[Dict[str, str], Dict[str, str]]] = []

    for it in range(n_iterations):
        strategy = bandit.select_strategy()
        draft = simulate_synthesis(strategy, case, prior_pairs)
        edited = reviewer.review(draft, extracted)
        reward_info = calculate_edit_distance_reward(draft, edited)
        raw_reward = reward_info["overall_reward"]

        complete = is_complete_enough(draft, REQUIRED_SECTIONS)
        gated_reward = raw_reward if complete else 0.0

        bandit.update(strategy, gated_reward)
        for s, v in reward_info["section_scores"].items():
            section_score_history[s].append(v)
        prior_pairs.append((case.draft_input, _summary_to_dict(edited)))

        per_iteration.append({
            "iteration": it,
            "strategy": strategy,
            "raw_reward": round(raw_reward, 4),
            "gated_reward": round(gated_reward, 4),
            "complete_enough": complete,
            "section_scores": {k: round(v, 4) for k, v in reward_info["section_scores"].items()},
        })

    curve = bandit.get_improvement_curve(window=5)
    rewards = [h["gated_reward"] for h in per_iteration]
    before_window = rewards[:5]
    after_window = rewards[-5:]
    before_mean = mean(before_window) if before_window else 0.0
    after_mean = mean(after_window) if after_window else 0.0
    improvement_pct = ((after_mean - before_mean) / max(before_mean, 1e-6)) * 100.0

    per_section_first = {s: mean(v[:5]) if len(v) >= 5 else 0.0 for s, v in section_score_history.items()}
    per_section_last = {s: mean(v[-5:]) if len(v) >= 5 else 0.0 for s, v in section_score_history.items()}
    per_section_delta = {s: round(per_section_last[s] - per_section_first[s], 4) for s in per_section_first}

    results: Dict[str, Any] = {
        "experiment": "contextual_bandit_prompt_selection",
        "case_id": case.case_id,
        "n_iterations": n_iterations,
        "epsilon": 0.15,
        "min_complete_length": MIN_COMPLETE_LENGTH,
        "before_mean_reward": round(before_mean, 4),
        "after_mean_reward": round(after_mean, 4),
        "improvement_pct": round(improvement_pct, 2),
        "best_strategy": curve["best_strategy"],
        "best_strategy_q_value": round(bandit.q_values[curve["best_strategy"]], 4),
        "final_q_values": {k: round(v, 4) for k, v in bandit.q_values.items()},
        "n_pulls": dict(bandit.n_pulls),
        "per_section_first_5": {k: round(v, 4) for k, v in per_section_first.items()},
        "per_section_last_5": {k: round(v, 4) for k, v in per_section_last.items()},
        "per_section_delta": per_section_delta,
        "n_completeness_violations": sum(1 for h in per_iteration if not h["complete_enough"]),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }

    (output_dir / "part2_learning_results.json").write_text(json.dumps(results, indent=2))
    (output_dir / "part2_improvement_curve.json").write_text(
        json.dumps(
            {
                "iterations": curve["iterations"],
                "rolling_avg_reward": [round(r, 4) for r in curve["rolling_avg_reward"]],
                "per_iteration_reward": [round(r, 4) for r in curve["per_iteration_reward"]],
                "final_q_values": results["final_q_values"],
                "n_pulls": results["n_pulls"],
                "best_strategy": curve["best_strategy"],
            },
            indent=2,
        )
    )
    (output_dir / "part2_iteration_log.json").write_text(json.dumps(per_iteration, indent=2))

    _print_results_table(console, results, per_iteration)
    return results


def _summary_to_dict(summary: DischargeSummary) -> Dict[str, str]:
    return {
        "patient_demographics": summary.patient_demographics.content,
        "principal_diagnosis": summary.principal_diagnosis.content,
        "secondary_diagnoses": summary.secondary_diagnoses.content,
        "hospital_course": summary.hospital_course.content,
        "discharge_medications": summary.discharge_medications.content,
        "follow_up_instructions": summary.follow_up_instructions.content,
        "pending_results": summary.pending_results.content,
        "discharge_condition": summary.discharge_condition.content,
    }


def _run_single_case(
    case: GoldenCase,
    n_iterations: int,
    seed: int,
) -> Dict[str, Any]:
    """Run the bandit on a single case for n_iterations.

    Returns a per-case results dict with before/after reward, best strategy,
    Q-values, and n_completeness_violations.
    """
    random.seed(seed)
    extracted = _cohort_to_extracted(case)
    reviewer = SimulatedDoctorReviewer()
    bandit = ContextualBanditLearner(epsilon=0.15, seed=seed)

    per_iteration: List[Dict[str, Any]] = []
    prior_pairs: List[Tuple[Dict[str, str], Dict[str, str]]] = []

    for _it in range(n_iterations):
        strategy = bandit.select_strategy()
        draft = simulate_synthesis(strategy, case, prior_pairs)
        edited = reviewer.review(draft, extracted)
        reward_info = calculate_edit_distance_reward(draft, edited)
        raw_reward = reward_info["overall_reward"]
        complete = is_complete_enough(draft, REQUIRED_SECTIONS)
        gated_reward = raw_reward if complete else 0.0
        bandit.update(strategy, gated_reward)
        prior_pairs.append((case.draft_input, _summary_to_dict(edited)))
        per_iteration.append({
            "strategy": strategy,
            "raw_reward": raw_reward,
            "gated_reward": gated_reward,
            "complete_enough": complete,
        })

    rewards = [h["gated_reward"] for h in per_iteration]
    before = mean(rewards[:5]) if len(rewards) >= 5 else mean(rewards)
    after = mean(rewards[-5:]) if len(rewards) >= 5 else mean(rewards)
    improvement_pct = ((after - before) / max(before, 1e-6)) * 100.0
    best = max(bandit.q_values, key=bandit.q_values.get)

    return {
        "case_id": case.case_id,
        "description": case.description,
        "n_iterations": n_iterations,
        "before_mean_reward": round(before, 4),
        "after_mean_reward": round(after, 4),
        "improvement_pct": round(improvement_pct, 2),
        "best_strategy": best,
        "best_strategy_q_value": round(bandit.q_values[best], 4),
        "final_q_values": {k: round(v, 4) for k, v in bandit.q_values.items()},
        "n_pulls": dict(bandit.n_pulls),
        "n_completeness_violations": sum(1 for h in per_iteration if not h["complete_enough"]),
        "per_iteration": [
            {
                "iteration": i,
                "strategy": h["strategy"],
                "raw_reward": round(h["raw_reward"], 4),
                "gated_reward": round(h["gated_reward"], 4),
                "complete_enough": h["complete_enough"],
            }
            for i, h in enumerate(per_iteration)
        ],
    }


def _run_shared_bandit(
    n_iterations_per_case: int,
    seed: int,
) -> Dict[str, Any]:
    """Run ONE bandit that cycles through all cohort cases.

    Tests whether a single strategy generalises across the cohort. After
    the run, also reports per-case reward averaged over the iterations
    that case was sampled.
    """
    random.seed(seed)
    reviewer = SimulatedDoctorReviewer()
    bandit = ContextualBanditLearner(epsilon=0.15, seed=seed)

    per_iteration: List[Dict[str, Any]] = []
    per_case_rewards: Dict[str, List[float]] = {c.case_id: [] for c in COHORT}

    for cycle in range(n_iterations_per_case):
        for case in COHORT:
            extracted = _cohort_to_extracted(case)
            strategy = bandit.select_strategy()
            draft = simulate_synthesis(strategy, case)
            edited = reviewer.review(draft, extracted)
            reward_info = calculate_edit_distance_reward(draft, edited)
            raw_reward = reward_info["overall_reward"]
            complete = is_complete_enough(draft, REQUIRED_SECTIONS)
            gated_reward = raw_reward if complete else 0.0
            bandit.update(strategy, gated_reward)
            per_case_rewards[case.case_id].append(gated_reward)
            per_iteration.append({
                "case_id": case.case_id,
                "strategy": strategy,
                "raw_reward": raw_reward,
                "gated_reward": gated_reward,
                "complete_enough": complete,
            })

    overall_rewards = [h["gated_reward"] for h in per_iteration]
    overall_before = mean(overall_rewards[:5])
    overall_after = mean(overall_rewards[-5:])
    improvement_pct = ((overall_after - overall_before) / max(overall_before, 1e-6)) * 100.0
    best = max(bandit.q_values, key=bandit.q_values.get)

    per_case_summary = {}
    for cid, rewards in per_case_rewards.items():
        if not rewards:
            continue
        per_case_summary[cid] = {
            "n": len(rewards),
            "mean_reward": round(mean(rewards), 4),
            "first_5_mean": round(mean(rewards[:5]), 4),
            "last_5_mean": round(mean(rewards[-5:]), 4),
        }

    return {
        "n_iterations_per_case": n_iterations_per_case,
        "total_iterations": len(per_iteration),
        "before_mean_reward": round(overall_before, 4),
        "after_mean_reward": round(overall_after, 4),
        "improvement_pct": round(improvement_pct, 2),
        "best_strategy": best,
        "best_strategy_q_value": round(bandit.q_values[best], 4),
        "final_q_values": {k: round(v, 4) for k, v in bandit.q_values.items()},
        "n_pulls": dict(bandit.n_pulls),
        "n_completeness_violations": sum(1 for h in per_iteration if not h["complete_enough"]),
        "per_case_reward": per_case_summary,
    }


def run_multi_case_experiment(
    n_iterations_per_case: int = 20,
    seed: int = 7,
    output_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run the bandit per-case AND as a single shared bandit across the cohort.

    Per-case bandits show what is optimal for each patient; the shared bandit
    shows whether a single strategy generalises. Reports both, plus cohort
    aggregate.
    """
    if output_dir is None:
        output_dir = Path(__file__).resolve().parent.parent / "part2_outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    console = Console()

    per_case_results: List[Dict[str, Any]] = []
    for case in COHORT:
        per_case_results.append(
            _run_single_case(case, n_iterations=n_iterations_per_case, seed=seed)
        )

    shared_result = _run_shared_bandit(n_iterations_per_case=n_iterations_per_case, seed=seed)

    n_violations = sum(r["n_completeness_violations"] for r in per_case_results)
    aggregate_before = mean([r["before_mean_reward"] for r in per_case_results])
    aggregate_after = mean([r["after_mean_reward"] for r in per_case_results])
    aggregate_improvement = ((aggregate_after - aggregate_before) / max(aggregate_before, 1e-6)) * 100.0

    best_strategy_votes: Dict[str, int] = {}
    for r in per_case_results:
        best_strategy_votes[r["best_strategy"]] = best_strategy_votes.get(r["best_strategy"], 0) + 1

    results: Dict[str, Any] = {
        "experiment": "contextual_bandit_multi_case",
        "n_cases": len(COHORT),
        "case_ids": [c.case_id for c in COHORT],
        "n_iterations_per_case": n_iterations_per_case,
        "epsilon": 0.15,
        "min_complete_length": MIN_COMPLETE_LENGTH,
        "per_case": per_case_results,
        "shared_bandit": shared_result,
        "aggregate_before_mean_reward": round(aggregate_before, 4),
        "aggregate_after_mean_reward": round(aggregate_after, 4),
        "aggregate_improvement_pct": round(aggregate_improvement, 2),
        "best_strategy_votes_across_cases": best_strategy_votes,
        "total_completeness_violations": n_violations,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }

    (output_dir / "part2_multi_case_results.json").write_text(json.dumps(results, indent=2))

    _print_multi_case_table(console, results)
    return results


def _print_multi_case_table(console: Console, results: Dict[str, Any]) -> None:
    console.rule("[bold cyan]Part 2 Multi-Case Learning Experiment")

    overview = Table(title="Cohort overview", show_lines=False)
    overview.add_column("Metric", style="bold")
    overview.add_column("Value", justify="right")
    overview.add_row("Number of cases", str(results["n_cases"]))
    overview.add_row("Iterations per case", str(results["n_iterations_per_case"]))
    overview.add_row("Total per-case iterations", str(results["n_iterations_per_case"] * results["n_cases"]))
    overview.add_row("Shared-bandit total iterations", str(results["shared_bandit"]["total_iterations"]))
    overview.add_row("Aggregate before (mean of case first-5)", f"{results['aggregate_before_mean_reward']:.4f}")
    overview.add_row("Aggregate after (mean of case last-5)", f"{results['aggregate_after_mean_reward']:.4f}")
    overview.add_row("Aggregate improvement", f"{results['aggregate_improvement_pct']:+.2f}%")
    overview.add_row("Shared bandit best strategy", f"{results['shared_bandit']['best_strategy']} (Q={results['shared_bandit']['best_strategy_q_value']:.4f})")
    overview.add_row("Best strategy votes (per-case bandit)", str(results["best_strategy_votes_across_cases"]))
    overview.add_row("Total completeness violations", str(results["total_completeness_violations"]))
    console.print(overview)
    console.print("")

    per_case = Table(title="Per-case bandit results", show_lines=False)
    per_case.add_column("Case", style="bold")
    per_case.add_column("Description")
    per_case.add_column("Before", justify="right")
    per_case.add_column("After", justify="right")
    per_case.add_column("Delta %", justify="right")
    per_case.add_column("Best strategy (Q)", justify="left")
    per_case.add_column("CV", justify="right")
    for r in results["per_case"]:
        per_case.add_row(
            r["case_id"],
            r["description"][:48] + ("..." if len(r["description"]) > 48 else ""),
            f"{r['before_mean_reward']:.4f}",
            f"{r['after_mean_reward']:.4f}",
            f"{r['improvement_pct']:+.2f}%",
            f"{r['best_strategy']} ({r['best_strategy_q_value']:.3f})",
            str(r["n_completeness_violations"]),
        )
    console.print(per_case)
    console.print("")

    shared = results["shared_bandit"]
    sb = Table(title="Shared-bandit Q-values (single bandit cycling across all cases)", show_lines=False)
    sb.add_column("Strategy", style="bold")
    sb.add_column("Q-value", justify="right")
    sb.add_column("Pulls", justify="right")
    for name in sorted(shared["final_q_values"], key=lambda k: -shared["final_q_values"][k]):
        sb.add_row(name, f"{shared['final_q_values'][name]:.4f}", str(shared["n_pulls"][name]))
    console.print(sb)
    console.print("")

    pc = Table(title="Shared-bandit per-case mean reward", show_lines=False)
    pc.add_column("Case", style="bold")
    pc.add_column("N", justify="right")
    pc.add_column("Mean", justify="right")
    pc.add_column("First 5", justify="right")
    pc.add_column("Last 5", justify="right")
    for cid, m in shared["per_case_reward"].items():
        pc.add_row(
            cid,
            str(m["n"]),
            f"{m['mean_reward']:.4f}",
            f"{m['first_5_mean']:.4f}",
            f"{m['last_5_mean']:.4f}",
        )
    console.print(pc)


def _print_results_table(console: Console, results: Dict[str, Any], per_iteration: List[Dict[str, Any]]) -> None:
    console.rule("[bold cyan]Part 2 Learning Experiment Results")
    console.print(f"Case: {results['case_id']}  |  iterations: {results['n_iterations']}  |  epsilon: {results['epsilon']}")
    console.print("")

    summary_table = Table(title="Before vs After (mean reward over first/last 5 iterations)", show_lines=False)
    summary_table.add_column("Metric", style="bold")
    summary_table.add_column("Value", justify="right")
    summary_table.add_row("Before (first 5)", f"{results['before_mean_reward']:.4f}")
    summary_table.add_row("After (last 5)", f"{results['after_mean_reward']:.4f}")
    summary_table.add_row("Improvement", f"{results['improvement_pct']:+.2f}%")
    summary_table.add_row("Best strategy (by Q)", f"{results['best_strategy']} (Q={results['best_strategy_q_value']:.4f})")
    summary_table.add_row("Completeness violations (reward -> 0)", str(results["n_completeness_violations"]))
    console.print(summary_table)
    console.print("")

    q_table = Table(title="Final Q-values per strategy", show_lines=False)
    q_table.add_column("Strategy", style="bold")
    q_table.add_column("Q-value", justify="right")
    q_table.add_column("Pulls", justify="right")
    for name in sorted(results["final_q_values"], key=lambda k: -results["final_q_values"][k]):
        q_table.add_row(name, f"{results['final_q_values'][name]:.4f}", str(results["n_pulls"][name]))
    console.print(q_table)
    console.print("")

    sec_table = Table(title="Per-section improvement (first 5 vs last 5)", show_lines=False)
    sec_table.add_column("Section", style="bold")
    sec_table.add_column("First 5", justify="right")
    sec_table.add_column("Last 5", justify="right")
    sec_table.add_column("Delta", justify="right")
    for s, delta in sorted(results["per_section_delta"].items(), key=lambda kv: -kv[1]):
        sec_table.add_row(
            s,
            f"{results['per_section_first_5'][s]:.4f}",
            f"{results['per_section_last_5'][s]:.4f}",
            f"{delta:+.4f}",
        )
    console.print(sec_table)
    console.print("")

    it_table = Table(title="Per-iteration trace", show_lines=False)
    it_table.add_column("#", justify="right")
    it_table.add_column("Strategy", style="bold")
    it_table.add_column("Raw reward", justify="right")
    it_table.add_column("Gated reward", justify="right")
    it_table.add_column("Complete?", justify="center")
    for h in per_iteration:
        it_table.add_row(
            str(h["iteration"]),
            h["strategy"],
            f"{h['raw_reward']:.4f}",
            f"{h['gated_reward']:.4f}",
            "Y" if h["complete_enough"] else "N",
        )
    console.print(it_table)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Part 2 learning experiment")
    parser.add_argument("--mode", choices=["single", "multi"], default="single")
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    if args.mode == "multi":
        run_multi_case_experiment(n_iterations_per_case=args.iterations, seed=args.seed)
    else:
        run_learning_experiment(n_iterations=args.iterations, seed=args.seed)
