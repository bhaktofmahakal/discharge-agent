"""PDF ingestion and clinical extraction tools."""

from __future__ import annotations

import base64
import io
import json
import re
from pathlib import Path
from typing import Any, Dict, List

import anthropic
import fitz
from PIL import Image
from rich.console import Console

from discharge_agent.config import ANTHROPIC_MODEL
from discharge_agent.prompts.extraction import (
    EXTRACTION_SYSTEM_PROMPT,
    build_extraction_prompt,
)
from discharge_agent.utils.llm_client import call_claude, is_llm_error


class PDFExtractor:
    """Extract text from PDFs and request structured clinical data from Claude.

    Strategy:
    1. Try PyMuPDF text extraction per page.
    2. If most pages are low-text-density (image-only / scanned), render those
       pages to PNG and fall back to Claude vision.
    3. If extraction fails, mark the document and continue — never crash the run.
    """

    DOCUMENT_TYPE_KEYWORDS: Dict[str, List[str]] = {
        "admission_note": [
            "chief complaint",
            "history of present illness",
            "admission record",
            "c/o",
            "past history",
        ],
        "lab_report": [
            "haemoglobin",
            "wbc",
            "platelet",
            "creatinine",
            "sodium",
            "clinical pathology",
            "biochemistry report",
            "haematology",
        ],
        "drug_chart": [
            "drug chart",
            "regular prescription",
            "dose",
            "route",
            "freq",
            "d1",
            "d2",
            "d3",
        ],
        "icu_chart": [
            "icu-chart",
            "icu chart",
            "icu care plan",
            "blood glucose chart",
        ],
        "nursing_note": [
            "nursing documentation",
            "nurses notes",
            "nursing assessment",
            "handover",
            "grbs",
        ],
        "progress_note": [
            "progress note",
            "progress notes",
            "clinical progress",
            "daily progress",
            "soap",
        ],
        "discharge_summary": [
            "discharge summary",
            "condition at discharge",
            "advice on discharge",
            "follow-up instructions",
        ],
        "consultation_note": [
            "consultation sheet",
            "c/s/b",
            "csib",
            "referred by",
            "care details reviewed",
        ],
        "radiology_report": [
            "usg",
            "ct kub",
            "x-ray",
            "impression",
            "findings",
            "echo report",
            "mri",
        ],
        "procedure_chart": [
            "procedure chart",
            "iv cannulization",
            "foley",
            "catheterisation",
        ],
        "vitals_chart": [
            "vitals chart",
            "vital chart",
            "temperature",
            "pulse",
            "bp",
            "spo2",
            "respiratory rate",
        ],
    }

    LOW_TEXT_PAGE_THRESHOLD = 100
    VISION_FALLBACK_RATIO = 0.5
    VISION_MAX_DIM = 1568
    VISION_PAGES_PER_BATCH = 6

    def __init__(self, console: Console | None = None) -> None:
        self.console = console or Console()

    def extract_text_pymupdf(self, pdf_path: str) -> Dict[str, Any]:
        """Extract page text and mark pages that likely need OCR or vision fallback."""

        try:
            path = Path(pdf_path)
            pages: List[Dict[str, Any]] = []

            with fitz.open(path) as document:
                for page_index, page in enumerate(document, start=1):
                    raw_text = page.get_text("text") or ""
                    extracted_images = page.get_images(full=True)
                    has_visual_content = bool(extracted_images) or bool(page.get_drawings())
                    low_text_density = len(raw_text.strip()) < self.LOW_TEXT_PAGE_THRESHOLD and has_visual_content

                    pages.append(
                        {
                            "page_num": page_index,
                            "text": raw_text,
                            "low_text_density": low_text_density,
                        }
                    )

                return {
                    "pages": pages,
                    "total_pages": document.page_count,
                    "pdf_path": str(path),
                    "extraction_method": "pymupdf",
                }
        except Exception as exc:
            return {
                "error": str(exc),
                "pdf_path": pdf_path,
                "pages": [],
                "extraction_method": "failed",
            }

    def classify_document_type(self, text_sample: str) -> str:
        """Classify a source note with deterministic keyword matching."""

        normalized = text_sample.lower()
        for document_type, keywords in self.DOCUMENT_TYPE_KEYWORDS.items():
            if any(keyword in normalized for keyword in keywords):
                return document_type
        return "unknown"

    @staticmethod
    def _strip_markdown_fence(text: str) -> str:
        """Remove ```json ... ``` fences and stray whitespace from LLM output."""
        cleaned = text.strip()
        match = re.search(r"```(?:json)?\s*(.*?)\s*```", cleaned, re.DOTALL)
        if match:
            cleaned = match.group(1).strip()
        return cleaned

    def _safe_json_loads(self, text: str) -> Dict[str, Any]:
        """Parse JSON, attempting to recover from minor LLM formatting errors."""
        cleaned = self._strip_markdown_fence(text)
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            start = cleaned.find("{")
            end = cleaned.rfind("}")
            if start != -1 and end != -1 and end > start:
                return json.loads(cleaned[start : end + 1])
            raise

    def extract_clinical_data_with_llm(
        self,
        pdf_text: str,
        document_type: str,
        anthropic_client: anthropic.Anthropic,
        pdf_filename: str,
    ) -> Dict[str, Any]:
        """Extract structured clinical data from PDF text using Claude.

        Uses the hardened LLM client wrapper: 3 attempts, exponential
        backoff, fatal-vs-transient classification.
        """

        try:
            prompt = build_extraction_prompt(pdf_text, document_type, pdf_filename)
            response = call_claude(
                client=anthropic_client,
                system=EXTRACTION_SYSTEM_PROMPT,
                user=prompt,
                model=ANTHROPIC_MODEL,
                max_tokens=2000,
                caller="PDFExtractor.extract_clinical_data_with_llm",
            )

            if is_llm_error(response):
                return {
                    "error": response.message,
                    "exception_type": response.exception_type,
                    "status_code": response.status_code,
                    "attempts": response.attempts,
                    "elapsed_seconds": round(response.elapsed_seconds, 2),
                    "fatal": response.fatal,
                    "raw_text": pdf_text,
                    "document_type": document_type,
                }

            response_text = self._message_text(response)
            parsed = self._safe_json_loads(response_text)

            if isinstance(parsed, dict):
                return parsed

            return {
                "error": "Claude returned valid JSON, but the top-level value was not an object.",
                "raw_response": parsed,
                "document_type": document_type,
            }
        except Exception as exc:
            return {
                "error": str(exc),
                "exception_type": type(exc).__name__,
                "raw_text": pdf_text,
                "document_type": document_type,
            }

    def render_pages_as_images(
        self, pdf_path: str, page_numbers: List[int] | None = None
    ) -> List[bytes]:
        """Render selected pages of a PDF to PNG byte blobs, downscaled for vision API."""

        path = Path(pdf_path)
        blobs: List[bytes] = []
        with fitz.open(path) as document:
            target_pages = page_numbers or list(range(document.page_count))
            for page_index in target_pages:
                if page_index < 0 or page_index >= document.page_count:
                    continue
                page = document[page_index]
                mat = fitz.Matrix(1.5, 1.5)
                pix = page.get_pixmap(matrix=mat, colorspace=fitz.csRGB)
                img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                if max(img.size) > self.VISION_MAX_DIM:
                    ratio = self.VISION_MAX_DIM / max(img.size)
                    new_size = (int(img.size[0] * ratio), int(img.size[1] * ratio))
                    img = img.resize(new_size, Image.LANCZOS)
                buffer = io.BytesIO()
                img.save(buffer, format="PNG", optimize=True)
                blobs.append(buffer.getvalue())
        return blobs

    def _image_blocks(self, blobs: List[bytes]) -> List[Dict[str, Any]]:
        blocks: List[Dict[str, Any]] = []
        for blob in blobs:
            data = base64.standard_b64encode(blob).decode("ascii")
            blocks.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": data,
                    },
                }
            )
        return blocks

    def extract_clinical_data_with_vision(
        self,
        page_blobs: List[bytes],
        document_type: str,
        anthropic_client: anthropic.Anthropic,
        pdf_filename: str,
    ) -> Dict[str, Any]:
        """Extract structured clinical data from page images using Claude vision.

        Uses the hardened LLM client wrapper: 2 attempts per batch,
        exponential backoff, fatal-vs-transient classification. If a
        batch fails the wrapper returns an LLMCallError; we record the
        error in `errors` and continue with the next batch so that one
        failed batch does not lose the data from the other batches.
        """

        if not page_blobs:
            return {
                "error": "No pages available for vision extraction.",
                "document_type": document_type,
            }

        try:
            prompt = build_extraction_prompt(
                "See the attached page images from the source document. Extract from those images only.",
                document_type,
                pdf_filename,
            )

            merged: Dict[str, Any] = {}
            errors: List[str] = []

            for batch_start in range(0, len(page_blobs), self.VISION_PAGES_PER_BATCH):
                batch = page_blobs[batch_start : batch_start + self.VISION_PAGES_PER_BATCH]
                content = self._image_blocks(batch) + [
                    {"type": "text", "text": prompt + f"\n\nPages in this batch: {batch_start + 1} to {batch_start + len(batch)}."}
                ]
                response = call_claude(
                    client=anthropic_client,
                    system=EXTRACTION_SYSTEM_PROMPT,
                    user=content,
                    model=ANTHROPIC_MODEL,
                    max_tokens=4000,
                    caller=f"PDFExtractor.extract_clinical_data_with_vision[batch_{batch_start}]",
                    max_attempts=2,
                    min_wait_seconds=0.5,
                    max_wait_seconds=4.0,
                )
                if is_llm_error(response):
                    errors.append(
                        f"Batch {batch_start}: {response.exception_type} "
                        f"status={response.status_code} attempts={response.attempts} "
                        f"fatal={response.fatal}"
                    )
                    continue
                response_text = self._message_text(response)
                try:
                    parsed = self._safe_json_loads(response_text)
                except Exception as exc:
                    errors.append(f"Batch {batch_start}: {exc}")
                    continue
                if isinstance(parsed, dict):
                    merged = _deep_merge_dicts(merged, parsed)

            if not merged:
                return {
                    "error": "Vision extraction returned no usable JSON. " + "; ".join(errors),
                    "document_type": document_type,
                }

            merged.setdefault("document_type", document_type)
            return merged
        except Exception as exc:
            return {
                "error": str(exc),
                "document_type": document_type,
            }

    def process_pdf_folder(
        self, folder_path: str, anthropic_client: anthropic.Anthropic
    ) -> List[Dict[str, Any]]:
        """Process every PDF in a folder without letting one failure stop the run."""

        results: List[Dict[str, Any]] = []
        folder = Path(folder_path)

        if not folder.exists():
            self.console.print(f"[red]Patient folder not found: {folder}[/red]")
            return [
                {
                    "error": f"Patient folder not found: {folder}",
                    "source_filename": None,
                    "document_type": "unknown",
                }
            ]

        pdf_files = sorted(
            path for path in folder.iterdir() if path.is_file() and path.suffix.lower() == ".pdf"
        )

        if not pdf_files:
            self.console.print(f"[yellow]No PDF files found in: {folder}[/yellow]")
            return [
                {
                    "error": f"No PDF files found in: {folder}",
                    "source_filename": None,
                    "document_type": "unknown",
                }
            ]

        for pdf_file in pdf_files:
            self.console.print(f"[dim]Processing: {pdf_file.name}[/dim]")

            try:
                extraction = self.extract_text_pymupdf(str(pdf_file))
                if extraction.get("error"):
                    self.console.print("[red]  text extraction failed[/red]")
                    results.append(
                        {
                            **extraction,
                            "document_type": "unknown",
                            "source_filename": pdf_file.name,
                        }
                    )
                    continue

                pages = extraction.get("pages", [])
                total_pages = max(1, len(pages))
                low_text_pages = [p for p in pages if p.get("low_text_density")]
                low_ratio = len(low_text_pages) / total_pages

                pdf_text = "\n\n".join(page.get("text", "") for page in pages)
                doc_type = self.classify_document_type(pdf_text[:5000])

                if low_ratio >= self.VISION_FALLBACK_RATIO or not pdf_text.strip():
                    self.console.print(
                        f"[yellow]  low text density ({low_ratio:.0%}) — using vision fallback[/yellow]"
                    )
                    page_blobs = self.render_pages_as_images(str(pdf_file))
                    clinical_data = self.extract_clinical_data_with_vision(
                        page_blobs=page_blobs,
                        document_type=doc_type,
                        anthropic_client=anthropic_client,
                        pdf_filename=pdf_file.name,
                    )
                    clinical_data["extraction_method"] = "vision"
                else:
                    clinical_data = self.extract_clinical_data_with_llm(
                        pdf_text=pdf_text,
                        document_type=doc_type,
                        anthropic_client=anthropic_client,
                        pdf_filename=pdf_file.name,
                    )
                    clinical_data["extraction_method"] = "text"

                clinical_data["document_type"] = clinical_data.get("document_type", doc_type)
                clinical_data["source_filename"] = pdf_file.name
                clinical_data["text_extraction"] = extraction
                results.append(clinical_data)

                if clinical_data.get("error"):
                    self.console.print(f"[red]  failed: {clinical_data['error'][:120]}[/red]")
                else:
                    self.console.print(
                        f"[green]  OK[/green] (type={clinical_data['document_type']})"
                    )
            except Exception as exc:
                self.console.print(f"[red]  unhandled error: {exc}[/red]")
                results.append(
                    {
                        "error": str(exc),
                        "document_type": "unknown",
                        "source_filename": pdf_file.name,
                    }
                )

        return results

    @staticmethod
    def _message_text(response: Any) -> str:
        """Collect text blocks from an Anthropic message response."""

        chunks: List[str] = []
        for block in getattr(response, "content", []):
            text = getattr(block, "text", None)
            if text is not None:
                chunks.append(text)
            elif isinstance(block, dict) and block.get("type") == "text":
                chunks.append(str(block.get("text", "")))

        return "".join(chunks).strip()


def _deep_merge_dicts(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    """Shallow-deep merge: nested dicts merged, lists concatenated, scalars from b win on conflict."""
    out: Dict[str, Any] = dict(a)
    for key, value in b.items():
        existing = out.get(key)
        if isinstance(existing, dict) and isinstance(value, dict):
            out[key] = _deep_merge_dicts(existing, value)
        elif isinstance(existing, list) and isinstance(value, list):
            out[key] = existing + value
        else:
            out[key] = value
    return out


if __name__ == "__main__":
    import sys

    folder = sys.argv[1] if len(sys.argv) > 1 else "patients/patient_2"
    print(f"Folder: {folder}")
    print("(Provide ANTHROPIC_API_KEY env to actually run extraction.)")
