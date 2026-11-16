import csv
import os
import tempfile
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from core.schema import (
    Decision,
    VisionResult,
    validate_bin,
    validate_crop,
    validate_review_reasons,
    validate_review_status,
)

INSPECTION_FILE = Path("data/inspection_results.csv")

# Bin 3 is the review bin; a person routes the fruit onward to one of these.
REVIEWER_BINS = (1, 2, 4)

INSPECTION_FIELDS = [
    "batch_id",
    "crop",
    "defect_pct",
    "width_px",
    "length_px",
    "width_mm",
    "length_mm",
    "size_mm",
    "calibration_valid",
    "segmentation_quality",
    "blur_value",
    "brightness_value",
    "ai_suggested_bin",
    "auto_accepted",
    "human_bin",
    "final_bin",
    "review_status",
    "review_reasons",
    "reviewer_name",
    "review_timestamp",
    "retake_requested",
    "retake_reason",
    "review_outcome",
    "config_version",
]
def create_inspection_record(
    batch_id: str,
    vision_result: VisionResult,
    decision: Decision,
) -> dict:
    """Combine CV measurements and routing decision into one record."""

    batch_id = batch_id.strip()
    if not batch_id:
        raise ValueError("Batch ID cannot be empty.")

    validate_crop(vision_result.crop)

    validate_bin(decision.ai_suggested_bin)
    validate_bin(decision.human_bin)
    validate_bin(decision.final_bin)
    validate_review_status(decision.review_status)
    validate_review_reasons(decision.review_reasons)

    return {
        "batch_id": batch_id,
        "crop": vision_result.crop,
        "defect_pct": vision_result.defect_pct,
        "width_px": vision_result.width_px,
        "length_px": vision_result.length_px,
        "width_mm": vision_result.width_mm,
        "length_mm": vision_result.length_mm,
        "size_mm": vision_result.size_mm,
        "calibration_valid": vision_result.calibration_valid,
        "segmentation_quality": vision_result.segmentation_quality,
        "blur_value": vision_result.blur_value,
        "brightness_value": vision_result.brightness_value,
        "ai_suggested_bin": decision.ai_suggested_bin,
        "auto_accepted": decision.auto_accepted,
        "human_bin": decision.human_bin,
        "final_bin": decision.final_bin,
        "review_status": decision.review_status,
        "review_reasons": ";".join(decision.review_reasons),
        "reviewer_name": decision.reviewer_name,
        "review_timestamp": decision.review_timestamp,
        "retake_requested": decision.retake_requested,
        "retake_reason": decision.retake_reason,
        "review_outcome": decision.review_outcome,
        "config_version": decision.config_version,
    }

def create_decision_record(decision: Decision) -> dict:
    """Convert a Decision object into a CSV-friendly dictionary."""
    validate_bin(decision.ai_suggested_bin)
    validate_bin(decision.human_bin)
    validate_bin(decision.final_bin)
    validate_review_status(decision.review_status)
    validate_review_reasons(decision.review_reasons)

    record = asdict(decision)
    record["review_reasons"] = ";".join(decision.review_reasons)

    return record


def save_decision(record: dict, output_file: str) -> None:
    """Append one decision record to a CSV file."""
    path = Path(output_file)
    path.parent.mkdir(parents=True, exist_ok=True)

    file_exists = path.exists()

    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=record.keys())

        if not file_exists:
            writer.writeheader()

        writer.writerow(record)
def save_inspection_record(record: dict) -> None:
    """Append one inspection record to the Day 8 inspection history."""
    path = INSPECTION_FILE
    path.parent.mkdir(parents=True, exist_ok=True)

    file_exists = path.exists()

    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=INSPECTION_FIELDS,
        )

        if not file_exists:
            writer.writeheader()

        writer.writerow(
            {
                field: record.get(field, "")
                for field in INSPECTION_FIELDS
            }
        )


def load_inspection_records() -> list[dict]:
    """Load all saved Day 8 inspection records."""
    path = INSPECTION_FILE

    if not path.exists():
        return []

    with path.open("r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        return list(reader)


def save_human_review(
    record_index: int,
    reviewer_name: str,
    human_bin: int,
) -> None:
    """Persist a human bin decision for a pending inspection record.

    Bin 3 is the review bin, so a reviewer chooses Bin 1, 2 or 4.
    """
    validate_bin(human_bin)
    if human_bin not in REVIEWER_BINS:
        raise ValueError("A reviewer must choose Bin 1, 2 or 4 (Bin 3 is the review bin).")

    reviewer_name = reviewer_name.strip()
    if not reviewer_name:
        raise ValueError("Reviewer name cannot be empty.")

    path = INSPECTION_FILE
    with path.open("r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        fieldnames = list(reader.fieldnames or [])
        records = list(reader)

    if not 0 <= record_index < len(records):
        raise IndexError("Inspection record does not exist.")

    record = records[record_index]
    if record.get("review_status") != "review_pending":
        raise ValueError("Only pending inspection records can be reviewed.")

    record["human_bin"] = human_bin
    record["final_bin"] = human_bin
    record["review_status"] = "reviewed"
    record["reviewer_name"] = reviewer_name
    record["review_timestamp"] = datetime.now(timezone.utc).isoformat(
        timespec="seconds"
    )

    fieldnames = list(dict.fromkeys(fieldnames + INSPECTION_FIELDS))
    temporary_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            newline="",
            encoding="utf-8",
            dir=path.parent,
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            writer = csv.DictWriter(temporary_file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(records)

        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def load_decision_records(input_file: str) -> list[dict]:
    """Load saved decision records from a CSV file."""
    path = Path(input_file)

    if not path.exists():
        return []

    with path.open("r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        return list(reader)