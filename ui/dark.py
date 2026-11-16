DARK_CSS = """
<style>
:root{
 --ink:#E6F6F3; --muted:#9BB9B5; --teal:#5EEAD4; --review:#A78BFA;
 --bin1:#4ADE80; --bin2:#2DD4BF; --bin3:#FBBF24; --bin4:#F87171;
 --glass:rgba(14,52,50,.50); --edge:rgba(255,255,255,.14);
}
.stApp{background:#06201F;color:var(--ink);}
.stApp::before{
 background:
  radial-gradient(40% 40% at 10% 6%, rgba(20,184,166,.60), transparent 70%),
  radial-gradient(34% 34% at 94% 30%, rgba(244,63,94,.35), transparent 70%),
  radial-gradient(36% 36% at 48% 100%, rgba(234,179,8,.38), transparent 70%);
}
[data-testid="stSidebar"]{background:rgba(14,52,50,.55);border-right:1px solid var(--edge);}
[data-testid="stSidebar"] .stButton>button:hover{background:rgba(94,234,212,.12);color:var(--teal);border-color:rgba(94,234,212,.25);}
.ctx{background:rgba(255,255,255,.06);border-color:rgba(94,234,212,.2);}
.stMain .stButton>button[kind="primary"]{background:#0F766E;color:#fff;box-shadow:0 10px 24px -10px #14B8A6;}
.stMain .stButton>button[kind="primary"]:hover{background:#14B8A6;}
.stMain .stButton>button[kind="secondary"]{background:var(--glass);border:1px solid var(--edge);color:var(--teal);}
[data-baseweb="input"],[data-baseweb="base-input"]{background:rgba(255,255,255,.07)!important;}
[data-baseweb="input"] input{color:var(--ink)!important;}
.aura-hero,.bin-card,.workflow,.form-card,.crop-card,.success-card,[data-testid="stVerticalBlockBorderWrapper"]{
 box-shadow:inset 0 1px 0 rgba(255,255,255,.12),0 18px 40px -24px rgba(0,0,0,.6);}
.workflow-step{background:rgba(255,255,255,.07);border-color:rgba(94,234,212,.18);}
.rule-box,.aura-note,.ai-note{background:rgba(255,255,255,.06);border-color:rgba(94,234,212,.18);}
.aura-note,.ai-note{border-left-color:var(--teal);}
.aura-ring{border-color:var(--teal);}
.page-title,.success-title,.crop-name,.section-label,.bin-title{color:var(--ink);}
.aura-fruit{box-shadow:0 30px 44px -18px rgba(0,0,0,.65),inset -10px -14px 26px rgba(80,10,10,.35);}
[data-testid="stSidebar"] .stButton>button[kind="primary"]{
 background:rgba(94,234,212,.16);color:#5EEAD4;
 border:1px solid rgba(94,234,212,.32);font-weight:800;box-shadow:none;}
.crop-card{transition:border-color .2s,box-shadow .2s;}
.crop-card.selected{border-color:rgba(94,234,212,.7);box-shadow:0 0 0 1px rgba(94,234,212,.45),0 14px 34px -16px rgba(20,184,166,.7);}
.recent-card{background:var(--glass);border:1px solid var(--edge);border-radius:20px;padding:1.1rem 1.3rem;backdrop-filter:blur(20px);}
.recent-row{display:flex;justify-content:space-between;padding:.55rem 0;border-top:1px solid rgba(255,255,255,.08);font-size:.9rem;}
.recent-row:first-of-type{margin-top:.5rem;}
.recent-id{font-weight:800;color:var(--ink);}
.recent-crop{color:var(--muted);}
 </style>
"""