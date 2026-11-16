import streamlit as st

from core.storage import load_inspection_records


def _display_value(value):
    if value in (None, "", "None"):
        return "—"
    return str(value)


def _format_percentage(value):
    if value in (None, "", "None"):
        return "—"

    try:
        return f"{float(value):.2f}%"
    except (TypeError, ValueError):
        return "—"


def _format_size(value):
    if value in (None, "", "None"):
        return "—"

    try:
        return f"{float(value):.2f} mm (stored; unverified)"
    except (TypeError, ValueError):
        return "—"


def _format_bin(value):
    if value in (None, "", "None"):
        return "—"

    return f"Bin {value}"


def _format_review_status(value):
    if value in (None, "", "None"):
        return "—"

    return str(value).replace("_", " ").title()


def show_results():
    st.title("Inspection Results")
    st.caption("Saved inspection results from the current workspace.")

    records = load_inspection_records()

    if not records:
        st.info(
            "No inspection results have been saved yet. "
            "Inspect a fruit image to create the first result."
        )
        return

    if any(record.get("size_mm") not in (None, "", "None") for record in records):
        st.info(
            "Previously saved millimetre values are retained as historical "
            "records; their calibration cannot be verified from saved provenance."
        )

    rows = []

    for record in records:
        rows.append(
            {
                "Batch ID": _display_value(record.get("batch_id")),
                "Crop": _display_value(record.get("crop")).title(),
                "Defect %": _format_percentage(record.get("defect_pct")),
                "Size": _format_size(record.get("size_mm")),
                "AI-suggested bin": _format_bin(
                    record.get("ai_suggested_bin")
                ),
                "Review status": _format_review_status(
                    record.get("review_status")
                ),
                "Final bin": _format_bin(record.get("final_bin")),
                "Review reasons": _display_value(
                    record.get("review_reasons")
                ).replace(";", ", "),
            }
        )

    st.dataframe(
        rows,
        use_container_width=True,
        hide_index=True,
    )