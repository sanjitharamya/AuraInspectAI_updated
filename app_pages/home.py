import streamlit as st


def show_home():

    st.markdown(
        """
        <div class="page-header">
            <div class="page-kicker">AURAINSPECT AI</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ============================================================
    # HERO
    # ============================================================

    st.markdown(
        """
        <section class="aura-hero">

            <div>

                <div class="hero-kicker">
                    Uncertainty-aware fruit inspection
                </div>

                <h1>
                    Inspect with evidence.<br>
                    Route with rules.
                </h1>

                <p>
                    Upload fruit images, measure visible defects,
                    and send each fruit to the right bin.
                    Uncertain cases go to a person, never guessed.
                </p>

            </div>

            <div class="aura-lens">

                <div class="aura-ring"></div>

                <div class="aura-fruit">

                    <span class="fruit-spot fruit-spot-one"></span>
                    <span class="fruit-spot fruit-spot-two"></span>

                </div>

                <span class="metric-tag metric-defect">
                    Visible defect 4.2%
                </span>

                <span class="metric-tag metric-size">
                    Size 62 mm, calibrated
                </span>

                <span class="metric-tag metric-bin">
                    Bin 1 · Low defect, large
                </span>

            </div>

        </section>
        """,
        unsafe_allow_html=True,
    )

    st.write("")

    # ============================================================
    # HERO CTA
    #
    # Streamlit button is deliberately OUTSIDE the HTML.
    # This prevents the raw-markup/rendering problem we had earlier.
    # ============================================================

    col1, col2, col3 = st.columns([1.15, 1.1, 1])

    with col1:

        if st.button(
            "Create inspection batch  →",
            type="primary",
            use_container_width=True,
        ):
            st.session_state["page"] = "create_batch"
            st.rerun()

    with col2:
        st.markdown(
            """
            <div style="
                padding: 11px 0;
                color:#0F766E;
                font-weight:700;
                font-size:14px;
            ">
                Explainable computer vision · Human review when uncertain
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")

    # ============================================================
    # FOUR BINS
    # ============================================================

    st.markdown(
        """
        <div class="row">

            <div class="bin-card" style="--bin-color:var(--bin1)">
                <div class="bin-number">Bin 1</div>
                <div class="bin-title">Low defect, large</div>
                <div class="bin-description">
                    Best quality fruit with low visible defect
                    and the larger calibrated size class.
                </div>
            </div>

            <div class="bin-card" style="--bin-color:var(--bin2)">
                <div class="bin-number">Bin 2</div>
                <div class="bin-title">Low defect, medium</div>
                <div class="bin-description">
                    Best quality fruit with low visible defect
                    and the medium calibrated size class.
                </div>
            </div>

            <div class="bin-card" style="--bin-color:var(--bin3)">
                <div class="bin-number">Bin 3</div>
                <div class="bin-title">Review bin</div>
                <div class="bin-description">
                    Uncertain fruit. A person checks it and
                    chooses Bin 1, 2 or 4.
                </div>
            </div>

            <div class="bin-card" style="--bin-color:var(--bin4)">
                <div class="bin-number">Bin 4</div>
                <div class="bin-title">Reject routing</div>
                <div class="bin-description">
                    Visible defect above 5% routed to the reject bin.
                </div>
            </div>

        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")

    # ============================================================
    # WORKFLOW
    # ============================================================

    st.markdown(
        """
        <div class="workflow">

            <span class="workflow-step">Upload</span>

            <span class="workflow-arrow">›</span>

            <span class="workflow-step">Segment</span>

            <span class="workflow-arrow">›</span>

            <span class="workflow-step">Estimate defect</span>

            <span class="workflow-arrow">›</span>

            <span class="workflow-step">Route</span>

            <span class="workflow-arrow">›</span>

            <span class="workflow-step workflow-review">
                Human review when uncertain
            </span>

        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")

    st.markdown(
        """
        <div class="aura-note">
            Bin 4 reflects visible quality only. It is not a food-safety
            decision. Thresholds are provisional until validated and frozen.
        </div>
        """,
        unsafe_allow_html=True,
    )