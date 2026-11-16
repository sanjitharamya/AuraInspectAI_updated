import html
import streamlit as st

# ---- Makes indented HTML in st.markdown render instead of showing as code ----
if not getattr(st.markdown, "_ai_patched", False):
    _orig_markdown = st.markdown

    def _markdown(body, *args, **kwargs):
        if (
            kwargs.get("unsafe_allow_html")
            and isinstance(body, str)
            and body.lstrip().startswith("<")
            and "<style" not in body
        ):
            body = "\n".join(l.strip() for l in body.splitlines() if l.strip())
        return _orig_markdown(body, *args, **kwargs)

    _markdown._ai_patched = True
    st.markdown = _markdown


BIN_INFO = {
    1: {"label": "Bin 1", "title": "Low defect, large",
        "description": "5% or less visible defect, largest size class.", "color": "#15803D"},
    2: {"label": "Bin 2", "title": "Low defect, medium",
        "description": "5% or less visible defect, medium size class.", "color": "#0F766E"},
    3: {"label": "Bin 3", "title": "Review bin",
        "description": "Uncertain fruit. A person checks it.", "color": "#6D28D9"},
    4: {"label": "Bin 4", "title": "Reject routing",
        "description": "Over 5% visible defect.", "color": "#B91C1C"},
}

_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;700;800&display=swap');
:root{--bin1:#15803D;--bin2:#0F766E;--bin3:#6D28D9;--bin4:#B91C1C;--teal:#0F766E;--ink:#0B2B2A;--muted:#4B6866;--review:#6D28D9;
--glass:rgba(255,255,255,.52);--edge:rgba(255,255,255,.8);}
html,body,[class*="css"],.stApp,button,input,textarea{font-family:'Manrope',system-ui,sans-serif!important;}
.stApp{background:#EAF4F1;color:var(--ink);}
.stApp::before{content:"";position:fixed;inset:-10%;z-index:0;pointer-events:none;
background:radial-gradient(38% 38% at 12% 8%,rgba(45,212,191,.75),transparent 70%),
radial-gradient(32% 32% at 92% 28%,rgba(251,113,133,.45),transparent 70%),
radial-gradient(34% 34% at 48% 98%,rgba(253,224,71,.50),transparent 70%);
filter:blur(30px);animation:ai-drift 26s ease-in-out infinite alternate;}
@keyframes ai-drift{to{transform:translate(3%,3%) scale(1.08);}}
@keyframes ai-spin{to{transform:rotate(360deg);}}
@media (prefers-reduced-motion:reduce){.stApp::before,.aura-ring{animation:none!important;}}
[data-testid="stAppViewContainer"],[data-testid="stMain"]{background:transparent;position:relative;z-index:1;}
[data-testid="stHeader"]{background:transparent;}
.block-container{max-width:1300px;padding-top:2rem;padding-bottom:3rem;}

/* sidebar */
[data-testid="stSidebar"]{z-index:2;background:rgba(255,255,255,.5);backdrop-filter:blur(22px) saturate(160%);
-webkit-backdrop-filter:blur(22px) saturate(160%);border-right:1px solid var(--edge);}
.sidebar-brand{padding:.4rem .2rem 1rem;}
.sidebar-brand-title{font-size:1.25rem;font-weight:800;letter-spacing:-.02em;color:var(--ink);}
.sidebar-brand-subtitle{font-size:.76rem;color:var(--muted);margin-top:2px;}
.sidebar-group{font-size:.74rem;font-weight:700;color:var(--muted);padding:.9rem .3rem .2rem;}
[data-testid="stSidebar"] .stButton>button{background:transparent;border:1px solid transparent;box-shadow:none;
justify-content:flex-start;color:var(--muted);font-weight:600;border-radius:12px;padding:.55rem .8rem;}
[data-testid="stSidebar"] .stButton>button:hover{background:rgba(15,118,110,.12);color:var(--teal);border-color:rgba(15,118,110,.18);}
.ctx{margin-top:1.2rem;padding:.8rem;border-radius:14px;border:1px solid rgba(15,118,110,.18);
background:rgba(255,255,255,.35);font-size:.78rem;color:var(--muted);line-height:1.5;}
.ctx b{display:block;color:var(--ink);font-size:.95rem;margin:2px 0;}

/* buttons and inputs */
.stMain .stButton>button[kind="primary"]{background:var(--teal);color:#fff;border:0;border-radius:14px;font-weight:700;
padding:.7rem 1.2rem;box-shadow:0 10px 24px -10px var(--teal);}
.stMain .stButton>button[kind="primary"]:hover{background:#115E59;}
.stMain .stButton>button[kind="secondary"]{background:var(--glass);border:1px solid var(--edge);border-radius:14px;
font-weight:700;color:var(--teal);padding:.7rem 1.2rem;backdrop-filter:blur(14px);}
[data-baseweb="input"],[data-baseweb="base-input"]{background:rgba(255,255,255,.7)!important;border-radius:12px!important;}
[data-testid="stVerticalBlockBorderWrapper"]{background:var(--glass);border:1px solid var(--edge)!important;border-radius:20px;
backdrop-filter:blur(20px) saturate(160%);box-shadow:inset 0 1px 0 rgba(255,255,255,.5),0 18px 40px -24px rgba(6,60,56,.35);}

/* page header */
.page-kicker{color:var(--teal);font-size:.8rem;font-weight:700;margin-bottom:.3rem;}
.page-title{font-size:2.1rem;font-weight:800;letter-spacing:-.03em;line-height:1.1;color:var(--ink);}
.page-subtitle{color:var(--muted);margin-top:.5rem;max-width:60ch;line-height:1.55;}
h1,h2,h3{letter-spacing:-.03em;font-weight:800;}

/* home hero */
.aura-hero{display:grid;grid-template-columns:minmax(0,1.15fr) minmax(0,1fr);gap:20px;align-items:center;padding:34px;
background:var(--glass);border:1px solid var(--edge);border-radius:22px;backdrop-filter:blur(22px) saturate(160%);
-webkit-backdrop-filter:blur(22px) saturate(160%);box-shadow:inset 0 1px 0 rgba(255,255,255,.5),0 18px 40px -22px rgba(6,60,56,.35);}
.hero-kicker{color:var(--teal);font-weight:700;font-size:.85rem;margin-bottom:.6rem;}
.aura-hero h1{font-size:clamp(28px,4vw,46px)!important;line-height:1.04!important;margin:0 0 14px!important;padding:0!important;font-weight:800!important;color:var(--ink);}
.aura-hero p{color:var(--muted);line-height:1.6;max-width:46ch;font-size:1rem;margin:0;}
.aura-lens{position:relative;aspect-ratio:1/1;max-width:340px;width:100%;margin:0 auto;display:grid;place-items:center;perspective:700px;}
.aura-ring{position:absolute;inset:8%;border:2px dashed var(--teal);border-radius:50%;animation:ai-spin 40s linear infinite;opacity:.8;}
.aura-fruit{width:58%;aspect-ratio:1;border-radius:50%;position:relative;transform:rotateX(14deg) rotateY(-12deg);
background:radial-gradient(circle at 34% 30%,#FFA39A 0,#EF4444 38%,#B91C1C 78%,#7F1D1D 100%);
box-shadow:0 30px 40px -18px rgba(127,29,29,.55),inset -10px -14px 26px rgba(80,10,10,.35);}
.aura-fruit::before{content:"";position:absolute;left:50%;top:-5%;width:34%;height:14%;transform:translateX(-50%);
background:#15803D;border-radius:50% 50% 40% 40%;box-shadow:0 2px 0 #14532D;}
.fruit-spot{position:absolute;border-radius:50%;background:rgba(60,24,6,.7);}
.fruit-spot-one{width:9%;height:9%;left:56%;top:46%;}
.fruit-spot-two{width:5%;height:5%;left:42%;top:62%;}
.metric-tag{position:absolute;font-size:.76rem;font-weight:700;padding:6px 11px;border-radius:999px;white-space:nowrap;
background:var(--glass);border:1px solid var(--edge);backdrop-filter:blur(14px);-webkit-backdrop-filter:blur(14px);}
.metric-defect{left:-2%;top:12%;color:#B45309;}
.metric-size{right:-4%;top:46%;color:var(--teal);}
.metric-bin{left:6%;bottom:6%;color:var(--bin1);}

/* bins, workflow, notes */
.row{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:14px;}
.bin-card{position:relative;overflow:hidden;padding:18px 18px 18px 22px;background:var(--glass);border:1px solid var(--edge);
border-radius:20px;backdrop-filter:blur(20px);box-shadow:inset 0 1px 0 rgba(255,255,255,.5),0 18px 40px -24px rgba(6,60,56,.35);}
.bin-card::before{content:"";position:absolute;left:0;top:0;bottom:0;width:4px;background:var(--bin-color);}
.bin-number{font-size:.78rem;font-weight:800;color:var(--bin-color);}
.bin-title{font-size:1.02rem;font-weight:800;margin:.3rem 0 .25rem;letter-spacing:-.01em;color:var(--ink);}
.bin-description{font-size:.8rem;color:var(--muted);line-height:1.45;}
.workflow{display:flex;gap:10px;flex-wrap:wrap;align-items:center;padding:16px 18px;background:var(--glass);
border:1px solid var(--edge);border-radius:20px;backdrop-filter:blur(20px);}
.workflow-step{padding:8px 14px;border-radius:12px;background:rgba(255,255,255,.4);border:1px solid rgba(15,118,110,.16);
font-size:.88rem;font-weight:700;color:var(--ink);}
.workflow-arrow{color:var(--muted);}
.workflow-review{color:var(--review);}
.aura-note,.ai-note{border-left:3px solid var(--teal);background:rgba(255,255,255,.4);padding:.7rem .9rem;font-size:.84rem;color:var(--muted);}

/* create batch */
.form-card,.crop-card,.success-card{background:var(--glass);border:1px solid var(--edge);border-radius:20px;padding:1.1rem 1.3rem;
backdrop-filter:blur(20px);box-shadow:inset 0 1px 0 rgba(255,255,255,.5),0 18px 40px -24px rgba(6,60,56,.35);}
.section-label{font-weight:800;font-size:1.05rem;color:var(--ink);margin-top:.4rem;}
.section-help{color:var(--muted);font-size:.86rem;margin-bottom:.5rem;}
.rule-box{margin:.6rem 0 1rem;padding:.7rem .9rem;border-radius:12px;background:rgba(255,255,255,.4);
border:1px solid rgba(15,118,110,.16);color:var(--muted);font-size:.86rem;}
.crop-icon{font-size:1.6rem;}
.crop-name{font-weight:800;font-size:1.05rem;margin-top:.2rem;}
.crop-description{color:var(--muted);font-size:.84rem;line-height:1.45;}
.success-label{color:var(--bin1);font-weight:700;font-size:.82rem;}
.success-title{font-size:1.8rem;font-weight:800;letter-spacing:-.02em;margin:.2rem 0;}
.success-meta{color:var(--muted);}
.ai-muted{color:var(--muted);font-size:.95rem;}
.ai-footer{color:var(--muted);font-size:.72rem;text-align:center;padding-top:2rem;}

@media (max-width:900px){.aura-hero{grid-template-columns:1fr;padding:24px;}.row{grid-template-columns:repeat(2,minmax(0,1fr));}}
</style>
"""


def inject_css() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)
    from ui.dark import DARK_CSS
    st.markdown(DARK_CSS, unsafe_allow_html=True)

apply_theme = inject_css


def page_header(title: str, description: str, eyebrow: str = "") -> None:
    if eyebrow:
        st.caption(eyebrow)
    st.markdown(f"# {html.escape(title)}")
    st.markdown(f'<div class="ai-muted">{html.escape(description)}</div>', unsafe_allow_html=True)


def section_header(title: str, description: str | None = None) -> None:
    st.subheader(title)
    if description:
        st.caption(description)


def bin_badge(bin_id: int) -> None:
    info = BIN_INFO[bin_id]
    st.markdown(
        f'<span style="display:inline-block;border:1px solid {info["color"]};color:{info["color"]};'
        f'border-radius:999px;padding:.2rem .65rem;font-size:.76rem;font-weight:700;">{info["label"]}</span>',
        unsafe_allow_html=True,
    )


def status_chip(label: str, tone: str = "neutral") -> None:
    tones = {
        "success": ("#166534", "#F0FDF4", "#BBF7D0"),
        "warning": ("#92400E", "#FFFBEB", "#FDE68A"),
        "review": ("#5B21B6", "#F5F3FF", "#DDD6FE"),
        "error": ("#991B1B", "#FEF2F2", "#FECACA"),
        "neutral": ("#475569", "#F8FAFC", "#E2E8F0"),
    }
    text, bg, border = tones.get(tone, tones["neutral"])
    st.markdown(
        f'<span style="display:inline-block;color:{text};background:{bg};border:1px solid {border};'
        f'border-radius:999px;padding:.2rem .6rem;font-size:.74rem;font-weight:700;">{html.escape(label)}</span>',
        unsafe_allow_html=True,
    )


def note(message: str) -> None:
    st.markdown(f'<div class="ai-note">{message}</div>', unsafe_allow_html=True)


def footer() -> None:
    st.markdown(
        '<div class="ai-footer">AuraInspect AI · Visible-quality inspection · Human review for uncertain cases</div>',
        unsafe_allow_html=True,
    )