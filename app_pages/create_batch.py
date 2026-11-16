from html import escape

import streamlit as st

from core.batch import create_batch, load_batches, save_batch


def _recent_batches_html(limit: int = 5) -> str:
    try:
        batches = load_batches()
    except Exception:
        return ""

    if not batches:
        return ""

    rows = ""
    for item in list(batches)[-limit:][::-1]:
        batch_id = escape(str(item.get("batch_id", "-")))
        crop = escape(str(item.get("crop", "-")).title())
        rows += (
            f'<div class="recent-row">'
            f'<span class="recent-id">{batch_id}</span>'
            f'<span class="recent-crop">{crop}</span>'
            f"</div>"
        )

    return (
        '<div class="recent-card">'
        '<div class="section-label">Recent batches</div>'
        '<div class="section-help">The latest batches saved in this workspace.</div>'
        f"{rows}"
        "</div>"
    )


def show_create_batch():

    st.markdown(
        """
        <div class="page-header">
            <div class="page-kicker">Workspace / Create batch</div>
            <div class="page-title">Create an inspection batch</div>
            <div class="page-subtitle">
                Set up a controlled inspection run.
                One crop per batch keeps measurement and routing consistent.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")

    # ---------------- Success state ----------------
    if st.session_state.get("batch_created"):

        batch = st.session_state["created_batch"]

        st.markdown(
            f"""
            <div class="success-card">
                <div class="success-label">Batch created</div>
                <div class="success-title">{escape(str(batch["batch_id"]))}</div>
                <div class="success-meta">
                    {escape(str(batch["crop"]).title())} · Ready for inspection
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.write("")

        col1, col2 = st.columns(2)

        with col1:
            if st.button(
                "Continue to Inspect  →",
                type="primary",
                use_container_width=True,
            ):
                st.session_state["page"] = "inspection"
                st.session_state["batch_created"] = False
                st.rerun()

        with col2:
            if st.button(
                "Create another batch",
                use_container_width=True,
            ):
                st.session_state["batch_created"] = False
                st.session_state.pop("created_batch", None)
                st.rerun()

        return

    # ---------------- Form ----------------
    left, right = st.columns([1.6, 1])

    with left:
        with st.container(border=True):

            st.markdown(
                """
                <div class="section-label">Batch information</div>
                <div class="section-help">
                    Give this physical inspection batch a unique identifier.
                </div>
                """,
                unsafe_allow_html=True,
            )

            batch_id = st.text_input(
                "Batch ID",
                placeholder="Example: TOM-001",
                help="Use a unique ID for each physical inspection batch.",
            )

            st.markdown(
                """
                <div class="rule-box">
                    <strong>Batch rule:</strong>
                    One batch can contain only one crop.
                    Tomatoes and guavas must be processed in separate batches.
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown(
                """
                <div class="section-label">Select crop</div>
                <div class="section-help">
                    Choose the fruit type for this inspection batch.
                </div>
                """,
                unsafe_allow_html=True,
            )

            crop = st.radio(
                "Crop",
                options=["tomato", "guava"],
                format_func=lambda value:
                    "🍅  Tomato" if value == "tomato" else "Guava",
                horizontal=True,
                label_visibility="collapsed",
            )

            c1, c2 = st.columns(2)

            with c1:
                selected = " selected" if crop == "tomato" else ""
                st.markdown(
                    f"""
                    <div class="crop-card{selected}">
                        <div class="crop-icon">🍅</div>
                        <div class="crop-name">Tomato</div>
                        <div class="crop-description">
                            Primary crop for this project.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            with c2:
                selected = " selected" if crop == "guava" else ""
                st.markdown(
                    f"""
                    <div class="crop-card{selected}">
                        <div class="crop-icon">🟢</div>
                        <div class="crop-name">Guava</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.write("")

            submitted = st.button(
                "Create inspection batch  →",
                type="primary",
                use_container_width=True,
            )

    with right:
        recent = _recent_batches_html()
        if recent:
            st.markdown(recent, unsafe_allow_html=True)
        else:
            st.markdown(
                """
                <div class="recent-card">
                    <div class="section-label">Recent batches</div>
                    <div class="section-help">
                        No batches yet. Your first one will appear here.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # ---------------- Create ----------------
    if submitted:

        if not batch_id.strip():
            st.error("Enter a Batch ID.")
            return

        try:
            batch = create_batch(
                batch_id=batch_id,
                crop=crop,
            )

            save_batch(batch)

            st.session_state["created_batch"] = batch
            st.session_state["batch_created"] = True

            st.rerun()

        except ValueError as error:
            st.error(str(error))