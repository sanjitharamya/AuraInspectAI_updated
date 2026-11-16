import cv2
import numpy as np
import streamlit as st

from core.routing import route
from core.storage import create_inspection_record, save_inspection_record
from core.vision import inspect_image

REVIEW_LABELS = {
    "image_quality": "Image quality needs checking",
    "segmentation_failure": "Fruit could not be segmented reliably",
    "segmentation_uncertain": "Segmentation or measurements are not validated",
    "calibration_invalid": "Size calibration is missing or invalid",
    "defect_boundary": "Defect percentage is near a routing threshold",
    "size_boundary": "Size grading thresholds are not configured",
    "below_minimum_size": "Fruit is below the configured minimum size",
}


def show_inspection():
    st.title("Fruit Inspection")
    st.caption("Inspect with evidence. Route with rules.")

    batch = st.session_state.get("created_batch")

    if not batch:
        st.warning("Please create a batch before starting inspection.")
        return

    batch_id = batch["batch_id"]
    crop = batch["crop"]

    st.write(f"**Batch:** {batch_id}")
    st.write(f"**Crop:** {crop.title()}")

    uploaded_file = st.file_uploader(
        "Upload one fruit image",
        type=["jpg", "jpeg", "png"],
        key=f"inspection_upload_{batch_id}",
    )

    if uploaded_file is None:
        st.info("Upload one image to begin inspection.")
        return

    file_bytes = uploaded_file.getvalue()
    image = cv2.imdecode(
        np.frombuffer(file_bytes, dtype=np.uint8),
        cv2.IMREAD_COLOR,
    )

    if image is None:
        st.error("Could not read the uploaded image.")
        return

    vision_result = inspect_image(image=image, crop=crop)
    decision = route(vision_result)

    inspection_record = create_inspection_record(
        batch_id=batch_id,
        vision_result=vision_result,
        decision=decision,
    )

    image_key = (
        f"{batch_id}:"
        f"{uploaded_file.name}:"
        f"{len(file_bytes)}"
    )

    saved_image_key = st.session_state.get("saved_inspection_image_key")

    if saved_image_key != image_key:
        save_inspection_record(inspection_record)
        st.session_state["saved_inspection_image_key"] = image_key

    st.divider()
    st.subheader("Inspection Evidence")

    original_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    original_col, overlay_col = st.columns(2)

    with original_col:
        st.image(
            original_rgb,
            caption="Original image",
            use_container_width=True,
        )

    with overlay_col:
        if vision_result.overlay is not None:
            overlay = vision_result.overlay

            if len(overlay.shape) == 3:
                overlay = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)

            st.image(
                overlay,
                caption="Segmentation overlay",
                use_container_width=True,
            )

        elif vision_result.mask is not None:
            st.image(
                vision_result.mask,
                caption="Segmentation mask",
                use_container_width=True,
            )

        else:
            st.warning("No segmentation image is available.")

    st.subheader("Measurements")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Fruit detected",
        "Yes" if vision_result.fruit_found else "No",
    )

    if vision_result.defect_pct is not None:
        col2.metric(
            "Estimated defect area",
            f"{vision_result.defect_pct:.2f}%",
        )
    else:
        col2.metric(
            "Estimated defect area",
            "Unavailable",
        )

    col3.metric(
        "Segmentation status",
        str(vision_result.segmentation_quality or "Not reported"),
    )

    if vision_result.size_mm is not None:
        st.metric(
            "Estimated size",
            f"{vision_result.size_mm:.2f} mm",
        )
    else:
        st.metric(
            "Estimated size",
            "Not yet available",
        )

    st.caption(
        "Experimental estimate: colour and brightness irregularities are not "
        "necessarily real fruit defects. Validate against human-labelled images "
        "before relying on the percentage."
    )

    st.subheader("Image Quality")

    quality_col1, quality_col2 = st.columns(2)

    with quality_col1:
        if vision_result.blur_value is not None:
            st.metric(
                "Blur score",
                f"{vision_result.blur_value:.2f}",
            )
        else:
            st.metric(
                "Blur score",
                "Unavailable",
            )

    with quality_col2:
        if vision_result.brightness_value is not None:
            st.metric(
                "Average brightness",
                f"{vision_result.brightness_value:.2f}",
            )
        else:
            st.metric(
                "Average brightness",
                "Unavailable",
            )

    st.subheader("Routing Decision")

    if decision.ai_suggested_bin is None:
        st.write("**Suggested bin:** No automatic bin assigned")
    else:
        st.write(
            f"**AI-suggested bin:** Bin {decision.ai_suggested_bin}"
        )

    st.write(
        f"**Review status:** "
        f"{decision.review_status.replace('_', ' ').title()}"
    )

    if decision.review_status == "review_pending":
        st.warning(
            "Human review is required. Do not send this fruit to an automatic "
            "hardware bin based on this result."
        )

    if decision.review_reasons:
        st.write("**Why review is required:**")

        for reason in decision.review_reasons:
            reason_label = REVIEW_LABELS.get(
                reason,
                reason.replace("_", " ").title(),
            )
            st.write(f"- {reason_label}")

    elif decision.auto_accepted:
        st.success(
            "The current rules accepted this routing suggestion."
        )

    st.subheader("Explanation")

    if decision.review_reasons:
        st.write(
            "The current rule engine flagged this result for the "
            "following reason(s):"
        )

        for reason in decision.review_reasons:
            reason_label = REVIEW_LABELS.get(
                reason,
                reason.replace("_", " ").title(),
            )
            st.write(f"- {reason_label}")

    elif decision.auto_accepted:
        st.write(
            f"The current rules accepted the fruit for "
            f"Bin {decision.final_bin}."
        )

    else:
        st.write("No explanation is available yet.")

    if crop == "guava":
        st.info(
            "Guava inspection is not implemented yet. This image goes to Bin 3 "
            "(review bin); tomato detection rules are not being applied to guavas."
        )

    if (
        vision_result.defect_pct is not None
        and vision_result.defect_pct <= 5.0
    ):
        st.info(
            "Size grading is not yet configured. Low-defect fruit cannot "
            "receive Bin 1 or Bin 2 automatically until valid calibration "
            "and crop-specific size thresholds are available."
        )
