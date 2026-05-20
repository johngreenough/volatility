from pathlib import Path
import streamlit as st
import base64

def inject_css(path: str | None = None):
    if path is None:
        # Resolve relative to this file so CSS loads from any cwd
        base = Path(__file__).resolve().parent.parent
        path = str(base / "assets" / "styles.css")
    css = Path(path).read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)

def inject_sidebar_css(logo_path: str, height_px: int = 140):
    # Read image and embed as base64 so CSS can load it (original logo styling unchanged)
    img_bytes = Path(logo_path).read_bytes()
    b64 = base64.b64encode(img_bytes).decode()

    st.markdown(
        f"""
        <style>
        [data-testid="stSidebarNav"]::before {{
            content: "";
            display: block;
            margin: 16px auto 24px auto;
            height: {height_px}px;
            background-image: url("data:image/webp;base64,{b64}");
            background-size: auto 100%;
            background-repeat: no-repeat;
            background-position: center;
        }}
        /* Sidebar header container */
        [data-testid="stSidebarHeader"] {{
            padding-top: 0px;
            padding-bottom: 0px;
            margin-top: 0px;
            margin-bottom: 0px;
            height: 0px;
        }}
        /* Logo spacer (this is usually the extra dead space) */
        [data-testid="stLogoSpacer"] {{
            height: 0px;
            margin: 0px;
            padding: 0px;
        }}
        
        section[data-testid="stSidebar"] {{
            position: relative;
            width: 120px !important;
        }}
        [data-testid="stSidebarCollapseButton"] {{
            margin-top: 80px; 
            left: 12px; 
        }}
        [data-testid="stSidebarNav"]::before {{
            pointer-events: none;
        }}
        [data-testid="stSidebarCollapseButton"] {{
            position: relative;  
            z-index: 9999;        
        }}
        .al-header-title {{
            transform: translateX(0);
            transition: transform 0.25s ease;
            z-index: 1;
            font-size: 20px;
            font-weight: 700;
            letter-spacing: 0.2px;
            white-space: nowrap;
            margin-left: 2rem;
            }}

            /* Sidebar OPEN */
            section[data-testid="stSidebar"][aria-expanded="true"] ~ * .al-header-title {{
            transform: translateX(200px);
            }}
        </style>
        """,
        unsafe_allow_html=True
    )