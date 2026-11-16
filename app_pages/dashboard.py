
import streamlit as st

from core.batch import load_batches
from core.storage import load_inspection_records


def _accepted_bin_count(records, bin_id):
    """Fruit the rules routed to Bin 1, 2 or 4 without a person."""
    return sum(
        1
        for record in records
        if record.get("review_status") not in ("review_pending", "reviewed")
        and record.get("final_bin") == str(bin_id)
    )


def _review_bin_count(records):
    """Bin 3 is the review bin: every fruit that was sent to a person."""
    return sum(
        1
        for record in records
        if record.get("review_status") in ("review_pending", "reviewed")
    )


def _review_pending_count(records):
    return sum(
        1
        for record in records
        if record.get("review_status") == "review_pending"
    )


def _render_metric_cards(total, bin_1, bin_2, bin_3, bin_4, review_pending):
    cards = [
        ("◉", "Total", total, "all"),
        ("①", "Bin 1", bin_1, "bin1"),
        ("②", "Bin 2", bin_2, "bin2"),
        ("③", "Bin 3 · Review", bin_3, "bin3"),
        ("④", "Bin 4", bin_4, "bin4"),
        ("✓", "Awaiting review", review_pending, "review"),
    ]

    cards_html = []

    for icon, label, value, card_type in cards:
        cards_html.append(
            f"""
            <div class="dashboard-kpi-card dashboard-kpi-{card_type}">
                <div class="dashboard-kpi-top">
                    <div class="dashboard-kpi-icon">{icon}</div>
                    <div class="dashboard-kpi-label">{label}</div>
                </div>
                <div class="dashboard-kpi-value">{value}</div>
            </div>
            """
        )

    st.markdown(
        """
        <style>
        .dashboard-kpi-grid {
            display: grid;
            grid-template-columns: repeat(6, minmax(0, 1fr));
            gap: 14px;
            width: 100%;
            margin: 4px 0 28px 0;
        }

        .dashboard-kpi-card {
            position: relative;
            min-height: 128px;
            padding: 18px 18px 16px 18px;
            border-radius: 16px;
            border: 1px solid rgba(255, 255, 255, 0.09);
            background:
                linear-gradient(
                    145deg,
                    rgba(255, 255, 255, 0.075),
                    rgba(255, 255, 255, 0.025)
                );
            box-shadow:
                0 8px 24px rgba(0, 0, 0, 0.14),
                inset 0 1px 0 rgba(255, 255, 255, 0.035);
            backdrop-filter: blur(12px);
            -webkit-backdrop-filter: blur(12px);
            transition:
                transform 180ms ease,
                box-shadow 180ms ease,
                border-color 180ms ease,
                background 180ms ease;
            overflow: hidden;
        }

        .dashboard-kpi-card::before {
            content: "";
            position: absolute;
            left: 0;
            top: 0;
            width: 100%;
            height: 2px;
            background: rgba(255, 255, 255, 0.10);
            opacity: 0.8;
        }

        .dashboard-kpi-card:hover {
            transform: translateY(-4px);
            border-color: rgba(255, 255, 255, 0.18);
            background:
                linear-gradient(
                    145deg,
                    rgba(255, 255, 255, 0.105),
                    rgba(255, 255, 255, 0.04)
                );
            box-shadow:
                0 14px 32px rgba(0, 0, 0, 0.22),
                0 0 0 1px rgba(255, 255, 255, 0.025),
                inset 0 1px 0 rgba(255, 255, 255, 0.055);
        }

        .dashboard-kpi-top {
            display: flex;
            align-items: center;
            gap: 9px;
            margin-bottom: 17px;
        }

        .dashboard-kpi-icon {
            width: 30px;
            height: 30px;
            display: flex;
            align-items: center;
            justify-content: center;
            border-radius: 9px;
            background: rgba(255, 255, 255, 0.07);
            border: 1px solid rgba(255, 255, 255, 0.08);
            font-size: 14px;
            color: rgba(255, 255, 255, 0.88);
        }

        .dashboard-kpi-label {
            color: rgba(255, 255, 255, 0.62);
            font-size: 13px;
            font-weight: 600;
            line-height: 1.2;
            letter-spacing: 0.01em;
        }

        .dashboard-kpi-value {
            color: rgba(255, 255, 255, 0.96);
            font-size: 34px;
            font-weight: 700;
            line-height: 1;
            letter-spacing: -0.035em;
        }

        .dashboard-kpi-review {
            border-color: rgba(245, 190, 92, 0.18);
        }

        .dashboard-kpi-review::before {
            background: rgba(245, 190, 92, 0.65);
        }

        .dashboard-kpi-review .dashboard-kpi-icon {
            color: #f5c76a;
            background: rgba(245, 190, 92, 0.10);
            border-color: rgba(245, 190, 92, 0.16);
        }

        .dashboard-kpi-review:hover {
            border-color: rgba(245, 190, 92, 0.34);
            box-shadow:
                0 14px 32px rgba(0, 0, 0, 0.22),
                0 0 24px rgba(245, 190, 92, 0.055);
        }

        .dashboard-section-heading {
            display: flex;
            align-items: flex-end;
            justify-content: space-between;
            gap: 16px;
            margin: 6px 0 14px 0;
        }

        .dashboard-section-title {
            color: rgba(255, 255, 255, 0.94);
            font-size: 20px;
            font-weight: 700;
            letter-spacing: -0.015em;
        }

        .dashboard-section-subtitle {
            color: rgba(255, 255, 255, 0.45);
            font-size: 12px;
            margin-top: 3px;
        }

        .dashboard-history-shell {
            padding: 4px 0 0 0;
        }

        @media (max-width: 1100px) {
            .dashboard-kpi-grid {
                grid-template-columns: repeat(3, minmax(0, 1fr));
            }
        }

        @media (max-width: 700px) {
            .dashboard-kpi-grid {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="dashboard-kpi-grid">
            {"".join(cards_html)}
        </div>
        """,
        unsafe_allow_html=True,
    )


def show_dashboard():
    st.title("Inspection Dashboard")
    st.caption("Batch and routing overview for the current workspace.")

    records = load_inspection_records()
    batches = load_batches()

    total = len(records)
    bin_1 = _accepted_bin_count(records, 1)
    bin_2 = _accepted_bin_count(records, 2)
    bin_3 = _review_bin_count(records)
    bin_4 = _accepted_bin_count(records, 4)
    review_pending = _review_pending_count(records)

    st.markdown(
        """
        <div class="dashboard-section-heading">
            <div>
                <div class="dashboard-section-title">Inspection Counts</div>
                <div class="dashboard-section-subtitle">
                    Current routing and review status
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    _render_metric_cards(
        total,
        bin_1,
        bin_2,
        bin_3,
        bin_4,
        review_pending,
    )

    st.divider()

    st.markdown(
        """
        <div class="dashboard-section-heading">
            <div>
                <div class="dashboard-section-title">Batch History</div>
                <div class="dashboard-section-subtitle">
                    Inspection activity across created batches
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not batches:
        st.info(
            "No batches have been created yet. "
            "Create a batch to start building inspection history."
        )
        return

    inspection_counts = {}

    for record in records:
        batch_id = record.get("batch_id", "")
        inspection_counts[batch_id] = (
            inspection_counts.get(batch_id, 0) + 1
        )

    batch_rows = []

    for batch in reversed(batches):
        batch_id = str(batch.get("batch_id", ""))
        crop = str(batch.get("crop", "")).title()
        created = str(batch.get("created_at", "—"))

        batch_rows.append(
            {
                "Batch ID": batch_id,
                "Crop": crop,
                "Created": created,
                "Inspections": inspection_counts.get(batch_id, 0),
            }
        )

    st.dataframe(
        batch_rows,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Batch ID": st.column_config.TextColumn(
                "Batch ID",
                width="medium",
            ),
            "Crop": st.column_config.TextColumn(
                "Crop",
                width="small",
            ),
            "Created": st.column_config.TextColumn(
                "Created",
                width="medium",
            ),
            "Inspections": st.column_config.NumberColumn(
                "Inspections",
                width="small",
                format="%d",
            ),
        },
    )