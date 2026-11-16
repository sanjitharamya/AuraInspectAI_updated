import streamlit as st
from html import escape
from app_pages.home import show_home
from app_pages.create_batch import show_create_batch
from app_pages.inspection import show_inspection
from app_pages.review import show_review
from app_pages.results import show_results
from app_pages.dashboard import show_dashboard
from ui.theme import apply_theme


st.set_page_config(
    page_title="AuraInspect AI",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded",
)


def initialize_state():
    if "page" not in st.session_state:
        st.session_state["page"] = "home"

    if "batch_created" not in st.session_state:
        st.session_state["batch_created"] = False


def nav_button(label, page_key):
    is_current = st.session_state.get("page") == page_key
    if st.button(
        label,
        key=f"nav_{page_key}",
        type="primary" if is_current else "secondary",
        use_container_width=True,
    ):
        st.session_state["page"] = page_key
        st.rerun()


def render_sidebar():
    with st.sidebar:

        st.markdown(
            """
            <div class="sidebar-brand">
                <div class="sidebar-brand-title">AuraInspect AI</div>
                <div class="sidebar-brand-subtitle">Fruit quality inspection</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="sidebar-group">Workspace</div>', unsafe_allow_html=True)
        nav_button("⌂  Home", "home")
        nav_button("＋  Create batch", "create_batch")

        st.markdown('<div class="sidebar-group">Inspection</div>', unsafe_allow_html=True)
        nav_button("◉  Inspect", "inspection")
        nav_button("▣  Results", "results")

        st.markdown('<div class="sidebar-group">Quality</div>', unsafe_allow_html=True)
        nav_button("✓  Review", "review")
        nav_button("▤  Dashboard", "dashboard")

        batch = st.session_state.get("created_batch")

        if batch:
            st.markdown(
                f"""
                <div class="ctx">
                    <span>Active batch</span>
                    <b>{escape(str(batch["batch_id"]))}</b>
                    {escape(str(batch["crop"]).title())}
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div class="ctx">
                    <span>Active batch</span>
                    <b>None yet</b>
                    Create a batch to begin.
                </div>
                """,
                unsafe_allow_html=True,
            )



def main():
    initialize_state()
    apply_theme()
    render_sidebar()

    page = st.session_state["page"]

    if page == "home":
        show_home()

    elif page == "create_batch":
        show_create_batch()

    elif page == "inspection":
        show_inspection()

    elif page == "results":
        show_results()

    elif page == "review":
        show_review()

    elif page == "dashboard":
        show_dashboard()

    else:
        st.info(
            "This section will be enabled when its corresponding "
            "project day is implemented."
        )


if __name__ == "__main__":
    main()