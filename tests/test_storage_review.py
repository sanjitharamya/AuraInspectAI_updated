from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import core.storage as storage


def _pending_record():
    return {
        "batch_id": "TOM-001",
        "crop": "tomato",
        "ai_suggested_bin": 4,
        "final_bin": "",
        "human_bin": "",
        "review_status": "review_pending",
        "review_reasons": "segmentation_uncertain",
    }


def test_save_human_review_preserves_suggestion_and_reasons(tmp_path, monkeypatch):
    monkeypatch.setattr(
        storage,
        "INSPECTION_FILE",
        tmp_path / "inspection_results.csv",
    )
    storage.save_inspection_record(_pending_record())

    storage.save_human_review(0, "Reviewer A", 2)

    record = storage.load_inspection_records()[0]
    assert record["ai_suggested_bin"] == "4"
    assert record["human_bin"] == "2"
    assert record["final_bin"] == "2"
    assert record["review_status"] == "reviewed"
    assert record["review_reasons"] == "segmentation_uncertain"
    assert record["reviewer_name"] == "Reviewer A"
    assert record["review_timestamp"]
    assert record["auto_accepted"] in ("", "False")


def test_reviewed_decision_persists_after_reload_and_leaves_other_reviews_pending(
    tmp_path,
    monkeypatch,
):
    from app_pages.review import pending_inspection_records

    monkeypatch.setattr(
        storage,
        "INSPECTION_FILE",
        tmp_path / "inspection_results.csv",
    )
    storage.save_inspection_record(_pending_record())
    second_record = _pending_record()
    second_record["batch_id"] = "TOM-002"
    storage.save_inspection_record(second_record)

    assert len(pending_inspection_records(storage.load_inspection_records())) == 2
    storage.save_human_review(0, "Reviewer A", 2)

    reloaded_records = storage.load_inspection_records()
    assert len(pending_inspection_records(reloaded_records)) == 1
    assert pending_inspection_records(reloaded_records)[0][0] == 1
    assert reloaded_records[0]["final_bin"] == "2"
    assert reloaded_records[0]["ai_suggested_bin"] == "4"


def test_review_page_displays_pending_record_and_saves_human_decision(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(
        storage,
        "INSPECTION_FILE",
        tmp_path / "inspection_results.csv",
    )
    storage.save_inspection_record(_pending_record())

    app_path = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(str(app_path))
    app.session_state["page"] = "review"
    app.run()

    assert not app.exception
    assert any("TOM-001" in element.value for element in app.subheader)

    app.text_input[0].set_value("Reviewer A")
    app.selectbox[0].set_value(2)
    next(
        button
        for button in app.button
        if "FormSubmitter:review_form_0" in button.key
    ).click().run()

    saved_record = storage.load_inspection_records()[0]
    assert saved_record["ai_suggested_bin"] == "4"
    assert saved_record["human_bin"] == "2"
    assert saved_record["final_bin"] == "2"
    assert saved_record["review_status"] == "reviewed"
    assert saved_record["reviewer_name"] == "Reviewer A"


@pytest.mark.parametrize(
    ("record_index", "reviewer_name", "human_bin", "error"),
    [
        (1, "Reviewer A", 2, IndexError),
        (0, " ", 2, ValueError),
        (0, "Reviewer A", 5, ValueError),
    ],
)
def test_save_human_review_rejects_invalid_input(
    tmp_path,
    monkeypatch,
    record_index,
    reviewer_name,
    human_bin,
    error,
):
    monkeypatch.setattr(
        storage,
        "INSPECTION_FILE",
        tmp_path / "inspection_results.csv",
    )
    storage.save_inspection_record(_pending_record())

    with pytest.raises(error):
        storage.save_human_review(record_index, reviewer_name, human_bin)


def test_save_human_review_rejects_already_reviewed_record(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(
        storage,
        "INSPECTION_FILE",
        tmp_path / "inspection_results.csv",
    )
    record = _pending_record()
    record["review_status"] = "reviewed"
    storage.save_inspection_record(record)

    with pytest.raises(ValueError, match="Only pending"):
        storage.save_human_review(0, "Reviewer A", 2)



def test_reviewer_cannot_choose_bin_3_because_it_is_the_review_bin(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "INSPECTION_FILE", tmp_path / "inspection_results.csv")
    storage.save_inspection_record(_pending_record())

    with pytest.raises(ValueError):
        storage.save_human_review(0, "Reviewer A", 3)

    assert storage.load_inspection_records()[0]["review_status"] == "review_pending"
