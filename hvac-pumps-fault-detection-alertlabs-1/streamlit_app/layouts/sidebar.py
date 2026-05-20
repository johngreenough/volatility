import sys
from pathlib import Path

import streamlit as st

from modules.inject_css import inject_sidebar_css

LOGO_PATH = "streamlit_app/assets/anomalyze_logo2.webp"
LOGO_HEIGHT_PX = 100


def setup_layout():
    _app_root = Path(__file__).resolve().parents[1]
    if str(_app_root) not in sys.path:
        sys.path.insert(0, str(_app_root))
    from lib import ensure_artifacts_session_defaults

    ensure_artifacts_session_defaults()
    inject_sidebar_css(LOGO_PATH, height_px=LOGO_HEIGHT_PX)
    # Transparent overlay over the logo (still drawn by CSS ::before) so clicking it goes to Home
    st.sidebar.markdown(
        f'<div style="position:absolute; top:16px; left:0; width:120px; height:{LOGO_HEIGHT_PX}px; z-index:5;">'
        f'<a href="/" style="display:block; width:100%; height:100%; cursor:pointer;" title="Go to Home"></a></div>',
        unsafe_allow_html=True,
    )
