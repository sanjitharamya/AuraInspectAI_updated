import streamlit as st

from core.storage import load_inspection_records, save_human_review

REVIEW_LABELS = {
    "image_quality": "Image quality needs checking",
    "segmentation_failure": "Fruit could not be segmented reliably",
    "segmentation_uncertain": "Segmentation or measurements are not validated",
    "calibration_invalid": "Size calibration is missing or invalid",
    "defect_boundary": "Defect percentage is near the 5% limit",
    "size_boundary": "Size grading thresholds are not configured",
    "below_minimum_size": "Fruit is below the configured minimum size",
}


def pending_inspection_records(records):
    return [
        (index, record)
        for index, record in enumerate(records)
        if record.get("review_status") == "review_pending"
    ]


def _display_value(value):
    if value in (None, "", "None"):
        return "—"
    return str(value)


def _display_size(record):
    value = record.get("size_mm")
    if value in (None, "", "None"):
        return "—"
    return f"{value} mm (stored; unverified)"


def show_review():
    st.title("Human Review")
    st.caption("Review saved inspection measurements and assign a final bin.")

    records = load_inspection_records()
    pending_records = pending_inspection_records(records)

    if not pending_records:
        st.info("There are no inspection records awaiting review.")
        return

    st.info(
        "Saved image files and segmentation overlays are not retained; "
        "review the available measurements and reasons before assigning a bin."
    )

    for index, record in pending_records:
        with st.container(border=True):
            st.subheader(
                f"Batch {_display_value(record.get('batch_id'))} · "
                f"{_display_value(record.get('crop')).title()}"
            )
            st.write("Current location: Bin 3 (review bin)")
            st.write(
                f"AI-suggested bin: "
                f"{_display_value(record.get('ai_suggested_bin'))}"
            )
            st.write(
                f"Estimated defect: "
                f"{_display_value(record.get('defect_pct'))}%"
            )
            st.write(
                f"Estimated size: "
                f"{_display_size(record)}"
            )
            st.write(
                f"Segmentation: "
                f"{_display_value(record.get('segmentation_quality'))}"
            )
            reasons = [
                reason
                for reason in str(record.get("review_reasons") or "").split(";")
                if reason
            ]
            st.write("Review reasons:")
            if reasons:
                for reason in reasons:
                    st.write(f"- {REVIEW_LABELS.get(reason, reason)}")
            else:
                st.write("—")

            with st.expander("Measurement details"):
                st.write(
                    f"Dimensions: "
                    f"{_display_value(record.get('width_px'))} × "
                    f"{_display_value(record.get('length_px'))} px"
                )
                st.write(
                    f"Calibration valid: "
                    f"{_display_value(record.get('calibration_valid'))}"
                )
                st.write(
                    f"Blur score: {_display_value(record.get('blur_value'))}"
                )
                st.write(
                    "Average brightness: "
                    f"{_display_value(record.get('brightness_value'))}"
                )

            with st.form(f"review_form_{index}"):
                reviewer_name = st.text_input(
                    "Reviewer name",
                    key=f"reviewer_name_{index}",
                )
                human_bin = st.selectbox(
                    "Final bin",
                    options=[None, 1, 2, 4],  # Bin 3 is the review bin
                    format_func=lambda value: (
                        "Select a bin" if value is None else f"Bin {value}"
                    ),
                    key=f"human_bin_{index}",
                )
                submitted = st.form_submit_button(
                    "Save human decision",
                    type="primary",
                )

            if submitted:
                if human_bin is None:
                    st.error("Select a final bin before saving the review.")
                else:
                    try:
                        save_human_review(index, reviewer_name, human_bin)
                    except (IndexError, ValueError) as error:
                        st.error(str(error))
                    else:
                        st.success("Human decision saved.")
                        st.rerun()
