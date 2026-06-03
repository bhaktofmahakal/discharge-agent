"""Shared pytest fixtures and configuration for the test suite."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@pytest.fixture
def project_root() -> Path:
    return PROJECT_ROOT


@pytest.fixture
def discharge_agent_package() -> Path:
    return PROJECT_ROOT / "discharge_agent"


@pytest.fixture
def patient_2_pdf_path() -> Path:
    return PROJECT_ROOT / "discharge_agent" / "patients" / "patient_2" / "patient 2.pdf"


@pytest.fixture
def synthetic_dka_extraction() -> Dict[str, Any]:
    """A realistic single-document extraction for the DKA/T2DM case."""
    return {
        "source_filename": "admission_note_2026_02_26.pdf",
        "document_type": "admission_note",
        "patient_name": "John Doe",
        "age": "54",
        "gender": "male",
        "mrn": "12345",
        "admission_date": "2026-02-26",
        "chief_complaint": "vomiting and abdominal pain",
        "provisional_diagnosis": "diabetic ketoacidosis",
        "allergies": "NKDA",
        "medications": [
            {
                "name": "Metformin",
                "dose": "500 mg",
                "route": "PO",
                "frequency": "BD",
                "indication": "T2DM",
            }
        ],
        "vitals_on_admission": "BP 110/70, HR 110, T 37.8C",
    }


@pytest.fixture
def synthetic_discharge_extraction() -> Dict[str, Any]:
    """A realistic discharge document for the same DKA/T2DM case."""
    return {
        "source_filename": "discharge_summary_2026_03_03.pdf",
        "document_type": "discharge_summary",
        "patient_name": "John Doe",
        "age": "54",
        "gender": "male",
        "mrn": "12345",
        "admission_date": "2026-02-26",
        "discharge_date": "2026-03-03",
        "final_diagnosis": "Diabetic ketoacidosis, resolved",
        "follow_up_instructions": (
            "Endocrinology follow-up in 2 weeks. Review blood culture in 48 hours."
        ),
        "discharge_condition": "Stable, ambulating, tolerating oral intake.",
        "medications": [
            {
                "name": "Insulin glargine",
                "dose": "10 units",
                "route": "SC",
                "frequency": "HS",
                "indication": "T1DM component",
            }
        ],
    }


@pytest.fixture
def synthetic_pyelo_culture() -> Dict[str, Any]:
    return {
        "source_filename": "lab_report_urine_culture.pdf",
        "document_type": "lab_report",
        "lab_results": [
            {
                "test": "Urine culture",
                "value": "No significant bacteriuria",
                "unit": None,
                "date": "2026-02-27",
                "status": "final",
            }
        ],
    }


@pytest.fixture
def synthetic_pyelo_diagnosis() -> Dict[str, Any]:
    return {
        "source_filename": "consultation_urology.pdf",
        "document_type": "consultation_note",
        "final_diagnosis": "Bilateral Pyelonephritis",
    }


@pytest.fixture
def synthetic_two_discharge_dates() -> List[Dict[str, Any]]:
    return [
        {
            "source_filename": "discharge_doctor_note_02_03_2026.pdf",
            "document_type": "discharge_summary",
            "discharge_date": "02/03/2026",
        },
        {
            "source_filename": "nursing_discharge_summary_03_03_2026.pdf",
            "document_type": "discharge_summary",
            "discharge_date": "03/03/2026",
        },
    ]
