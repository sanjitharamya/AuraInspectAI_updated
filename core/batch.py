from datetime import datetime
from pathlib import Path
import csv

from core.schema import validate_crop


BATCH_FILE = Path("data/batches.csv")

BATCH_FIELDS = [
    "batch_id",
    "crop",
    "created_at",
]


def create_batch(batch_id: str, crop: str) -> dict:
    """
    Create a new batch record.

    One batch can contain only one crop.
    """

    batch_id = batch_id.strip()

    if not batch_id:
        raise ValueError("Batch ID cannot be empty.")

    validate_crop(crop)

    return {
        "batch_id": batch_id,
        "crop": crop,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }


def save_batch(batch: dict) -> None:
    """
    Save a batch record to data/batches.csv.
    """

    BATCH_FILE.parent.mkdir(parents=True, exist_ok=True)

    existing_batches = load_batches()

    # Prevent duplicate batch IDs.
    if any(
        saved_batch["batch_id"] == batch["batch_id"]
        for saved_batch in existing_batches
    ):
        raise ValueError(
            f"Batch ID '{batch['batch_id']}' already exists."
        )

    file_exists = BATCH_FILE.exists()

    with BATCH_FILE.open(
        "a",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=BATCH_FIELDS,
        )

        if not file_exists:
            writer.writeheader()

        writer.writerow(
            {
                field: batch.get(field, "")
                for field in BATCH_FIELDS
            }
        )


def load_batches() -> list[dict]:
    """
    Load all saved batches.
    """

    if not BATCH_FILE.exists():
        return []

    with BATCH_FILE.open(
        "r",
        newline="",
        encoding="utf-8",
    ) as file:

        reader = csv.DictReader(file)

        return list(reader)