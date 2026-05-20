import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from layouts.sidebar import setup_layout

st.set_page_config(
    page_title="HVAC Fault Detection",
    page_icon=":material/monitoring:", 
    layout="wide",
    initial_sidebar_state="expanded",
)

setup_layout()

pages = {
    "": [
        st.Page("home.py", title="Home", icon=":material/home:"),
        st.Page("pages/3_Configuration.py", title="Configuration", icon=":material/settings:"),
    ],
    "Dashboard": [
        st.Page("pages/4_Global_Overview.py", title="Global Overview", icon=":material/public:"),
        st.Page("pages/1_Core_Dashboard.py", title="Single Core View", icon=":material/precision_manufacturing:"),
        # st.Page("pages/2_Fleet_Comparison.py", title="Fleet Comparison", icon=":material/monitoring:"),
        st.Page("pages/5_AI_Recommendation.py", title="AI Recommendation", icon=":material/smart_toy:"),
    ],
}

pg = st.navigation(pages)
pg.run()
