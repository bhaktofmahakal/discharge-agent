"""Entry point for the discharge summary agent.

Usage:
    python -m discharge_agent.main --patient-id patient_2
    python -m discharge_agent.main --patient-id patient_2 --pdf-folder patients/patient_2/
    python -m discharge_agent.main --patient-id patient_2 --output-dir outputs/
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import anthropic
from dotenv import load_dotenv
from rich.console import Console

from discharge_agent.agent.loop import DischargeAgent
from discharge_agent.config import ANTHROPIC_API_KEY, OUTPUT_DIR, PATIENTS_DIR
from discharge_agent.output.formatter import DischargeSummaryFormatter
from discharge_agent.output.trace import TraceEmitter


console = Console()


def main() -> int:
    parser = argparse.ArgumentParser(description="Discharge Summary Agent")
    parser.add_argument(
        "--patient-id",
        required=True,
        help="Patient identifier (used to locate the PDF folder and label outputs).",
    )
    parser.add_argument(
        "--pdf-folder",
        default=None,
        help="Path to folder containing patient PDFs. Defaults to <package>/patients/<patient-id>/.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory to write outputs to (default: <package>/outputs/patient_<id>/).",
    )
    args = parser.parse_args()

    load_dotenv()
    api_key = os.getenv("ANTHROPIC_API_KEY") or ANTHROPIC_API_KEY

    package_root = Path(__file__).resolve().parent
    default_pdf_folder = package_root / PATIENTS_DIR / args.patient_id
    default_output_dir = package_root / OUTPUT_DIR / args.patient_id

    pdf_folder = args.pdf_folder or str(default_pdf_folder)
    output_dir = args.output_dir or str(default_output_dir)

    if not Path(pdf_folder).exists():
        console.print(f"[red]Error: PDF folder not found: {pdf_folder}[/red]")
        return 1

    if not api_key:
        console.print("[red]Error: ANTHROPIC_API_KEY not set in .env or environment.[/red]")
        return 1

    client = anthropic.Anthropic(api_key=api_key)

    console.print("[bold green]Discharge Summary Agent[/bold green]")
    console.print(f"Patient: {args.patient_id}")
    console.print(f"PDF folder: {pdf_folder}")
    console.print(f"Output: {output_dir}")
    console.print("-" * 60)

    agent = DischargeAgent(
        anthropic_client=client,
        patient_id=args.patient_id,
        pdf_folder=pdf_folder,
    )

    summary = agent.run()

    console.print("\n[bold]Agent Step Trace[/bold]")
    trace_emitter = TraceEmitter(args.patient_id)
    trace_emitter.steps = list(agent.state.trace or [])
    trace_emitter.print_summary()

    formatter = DischargeSummaryFormatter()
    md_path, json_path = formatter.save(summary, args.patient_id, output_dir)
    trace_path = trace_emitter.save_trace(
        os.path.join(output_dir, f"{args.patient_id}_trace.json")
    )

    console.print(f"\n[bold green]Complete[/bold green]")
    console.print(f"  Discharge summary (markdown): {md_path}")
    console.print(f"  Discharge summary (json):     {json_path}")
    console.print(f"  Step trace:                   {trace_path}")

    flag_counts: dict[str, int] = {}
    for f in summary.flags or []:
        flag_counts[f.severity] = flag_counts.get(f.severity, 0) + 1
    console.print(f"  Flags: {flag_counts}")
    console.print(f"  Conflicts detected: {len(summary.conflicts_detected)}")

    if summary.conflicts_detected:
        console.print("\n[bold yellow]WARNING: CONFLICTS REQUIRE CLINICIAN RESOLUTION:[/bold yellow]")
        for c in summary.conflicts_detected:
            console.print(f"  - {c.field}: [{c.value_a}] vs [{c.value_b}]")

    return 0


if __name__ == "__main__":
    sys.exit(main())
