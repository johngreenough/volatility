import sys
import base64
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

st.markdown(
    """
    <style>
    @import url("https://fonts.googleapis.com/css2?family=Material+Symbols+Outlined");
    .material-symbols-outlined { font-variation-settings: 'FILL' 0, 'wght' 400, 'GRAD' 0, 'opsz' 24; vertical-align: middle; }
    .home-icon { font-size: 22px; margin-right: 6px; }
    /* No header on homepage - minimal chrome */
    [data-testid="stDecoration"] { display: none !important; }
    [data-testid="stHeader"],
    [data-testid="stToolbar"] {
        height: 0.5 !important;
        padding: 0 !important;
        margin: 0 !important;
        overflow: hidden !important;
        background: transparent !important;
        box-shadow: none !important;
    }
    section.main > div { padding-top: 1rem !important; }
    .block-container { padding-top: 0.6rem !important; }
    div[data-testid="stVerticalBlock"] > div {
        margin-top: 0 !important;
        margin-bottom: 0 !important;
    }
    h1, h2, h3, h4 { margin-top: 0.25rem !important; margin-bottom: 0.25rem !important; }

    /* Homepage cards – same orange outline style as Configuration page */
    .hero {
        background: linear-gradient(120deg, #E56D00 0%, #FF7A00 40%, #FF9F4D 100%);
        color: white;
        border-radius: 20px;
        padding: 28px 32px;
        box-shadow: 0 12px 30px rgba(0,0,0,0.15);
        position: relative;
        overflow: hidden;
    }
    .hero h1 { font-size: 34px; margin: 0 0 6px 0; }
    .hero p { margin: 0; color: rgba(255,255,255,0.9); }
    .glow {
        position: absolute;
        width: 280px;
        height: 280px;
        background: radial-gradient(circle, rgba(255,255,255,0.3) 0%, rgba(255,255,255,0) 70%);
        top: -80px;
        right: -80px;
        filter: blur(10px);
        animation: float 6s ease-in-out infinite;
    }
    @keyframes float {
        0% { transform: translateY(0px); }
        50% { transform: translateY(12px); }
        100% { transform: translateY(0px); }
    }
    .badge {
        display: inline-block;
        padding: 6px 10px;
        border-radius: 999px;
        background: rgba(255,255,255,0.2);
        color: white;
        font-size: 12px;
        font-weight: 600;
        margin-right: 8px;
    }
    /* Card box with orange border (Configuration-style), rounded top only – button sits below as "footer" */
    .home-card {
        background: #FFFFFF;
        border: 1px solid rgba(255, 122, 0, 0.25);
        border-radius: 16px 16px 0 0;
        border-bottom: none;
        padding: 16px 16px 12px 16px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.04);
        text-align: center;
    }
    /* Configure card state: green when activated, grey when not */
    .config-card--active {
        background: #ECFDF5 !important;
        border-color: rgba(34, 197, 94, 0.4) !important;
    }
    .config-card--active .config-card__title { color: #15803D !important; }
    .config-card--active .config-card__desc { color: #166534 !important; }
    .config-card--inactive {
        background: #F3F4F6 !important;
        border-color: rgba(107, 114, 128, 0.35) !important;
    }
    .config-card--inactive .config-card__title { color: #4B5563 !important; }
    .config-card--inactive .config-card__desc { color: #6B7280 !important; }
    .home-card h3 { margin: 0 0 8px 0; font-size: 16px; color: #B35A00; font-weight: 600; }
    .home-card p { margin: 0; color: #4B5563; font-size: 13px; }
    .home-card__hint { margin: 0; font-size: 12px; color: #6B7280; font-style: italic; margin-top: 6px; }
    /* Arrow button in same box as .home-nav-card – blue (buttons only) */
    div:has(.home-nav-card) [data-testid="stButton"] { margin-top: 0 !important; }
    div:has(.home-nav-card) [data-testid="stButton"] button {
        border-radius: 0 0 16px 16px !important;
        border: 1px solid rgba(59, 130, 246, 0.4) !important;
        border-top: none !important;
        width: 100% !important;
        background: #3B82F6 !important;
        color: white !important;
        font-size: 1.25rem !important;
    }
    div:has(.home-nav-card) [data-testid="stButton"] button:hover {
        background: #2563EB !important;
    }
    .model-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 16px;
        align-items: stretch;
        padding: 16px;
    }
    .model-grid .card {
        background: #FFFFFF;
        border: 1px solid rgba(255, 122, 0, 0.25);
        border-radius: 16px;
        padding: 16px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.04);
        text-align: center;
        display: flex;
        flex-direction: column;
        align-items: center;
    }
    .model-grid .card h3 { margin: 0 0 8px 0; font-size: 16px; color: #B35A00; font-weight: 600; line-height: 1.3; }
    .model-grid .card p { margin: 0 0 12px 0; font-size: 13px; color: #4B5563; line-height: 1.45; flex: 1; min-height: 2.8em; }
    .model-grid .card .pill { margin-top: auto; }
    .landing-section {
        background: #FFFFFF;
        border: 1px solid rgba(255, 122, 0, 0.15);
        border-radius: 12px;
        padding: 20px 24px;
        margin-bottom: 1rem;
    }
    .landing-section h3 { font-size: 18px; color: #B35A00; margin: 0 0 10px 0; font-weight: 600; text-align: center; }
    .landing-section p, .landing-section li { color: #374151; font-size: 14px; line-height: 1.5; margin: 0 0 8px 0; }
    .landing-section ul { margin: 8px 0 0 16px; padding: 0; }
    .core-one-outline {
        background: #FFFFFF;
        border: 1px solid rgba(255, 122, 0, 0.15);
        border-radius: 12px;
        padding: 20px 24px;
        margin-bottom: 1rem;
    }
    .core-one-outline h3 { font-size: 18px; color: #B35A00; margin: 0 0 16px 0; font-weight: 600; text-align: center; }
    .core-one-outline .core-row { display: flex; gap: 1.5rem; align-items: flex-start; }
    .core-one-outline .core-row .core-img-wrap {
        flex: 0 0 42%;
        max-width: 42%;
        display: flex;
        flex-direction: column;
        align-items: center;
        min-width: 0;
    }
    .core-one-outline .core-row .core-img-wrap img {
        width: 100%;
        max-width: 100%;
        height: auto;
        border-radius: 8px;
        object-fit: contain;
    }
    .core-one-outline .core-row .core-img-wrap p {
        margin: 8px 0 0 0;
        font-size: 13px;
        color: #6B7280;
        text-align: center;
    }
    .core-one-outline .core-row .core-bullets { flex: 1; min-width: 0; }
    .core-one-outline .core-row .core-bullets ul { margin: 0 0 0 16px; padding: 0; }
    .core-one-outline .core-row .core-bullets li { color: #374151; font-size: 14px; line-height: 1.5; margin: 0 0 8px 0; }
    .overview-step {
        background: #FFFFFF;
        border: 1px solid rgba(255, 122, 0, 0.2);
        border-radius: 12px;
        padding: 16px 18px;
        text-align: center;
        height: 100%;
    }
    .overview-step .step-icon { font-size: 28px; margin-bottom: 8px; line-height: 1; }
    .overview-step .step-title { font-size: 15px; color: #B35A00; font-weight: 600; margin: 0 0 6px 0; }
    .overview-step .step-desc { font-size: 13px; color: #4B5563; line-height: 1.4; margin: 0; }
    .overview-arrow { font-size: 18px; color: rgba(179, 90, 0, 0.5); text-align: center; margin-top: 1.5rem; }
    /* Flow diagram: horizontal stages with icon, label, description, and arrows */
    .flow-diagram {
        display: flex;
        align-items: stretch;
        justify-content: space-between;
        gap: 0;
        flex-wrap: wrap;
        margin-bottom: 0.5rem;
    }
    .flow-node {
        flex: 1;
        min-width: 200px;
        max-width: 320px;
        text-align: center;
        padding: 16px 14px;
        background: #FFFFFF;
        border: 1px solid rgba(255, 122, 0, 0.25);
        border-radius: 12px;
    }
    .flow-node .flow-label {
        font-size: 18px;
        font-weight: 600;
        color: #B35A00;
        margin: 0 0 10px 0;
        line-height: 1.3;
    }
    .flow-node .flow-desc {
        font-size: 14px;
        color: #374151;
        line-height: 1.5;
        margin: 0 0 8px 0;
    }
    .flow-arrow {
        font-size: 22px;
        color: #9CA3AF;
        align-self: center;
        margin: 0 4px;
        flex-shrink: 0;
    }
    @media (max-width: 900px) {
        .flow-diagram { flex-direction: column; align-items: stretch; }
        .flow-arrow { transform: rotate(90deg); margin: 8px 0; }
        .flow-node { max-width: 100%; }
    }
    .pill {
        background: #FFF4EB;
        color: #C2410C;
        border: 1px solid #FFE4D0;
        border-radius: 999px;
        padding: 6px 10px;
        font-size: 12px;
        font-weight: 600;
        display: inline-block;
        margin-top: 8px;
    }
    /* System status checkpoint banners */
    .status-banner {
        border-radius: 12px;
        padding: 18px 22px;
        margin-bottom: 12px;
        font-size: 15px;
        line-height: 1.45;
        border: 1px solid;
        display: flex;
        align-items: flex-start;
        gap: 12px;
    }
    .status-banner--inactive {
        background: #FFFBEB;
        border-color: rgba(245, 158, 11, 0.4);
        color: #92400E;
    }
    .status-banner--inactive .status-banner__title { color: #B45309; font-weight: 600; }
    .status-banner--active {
        background: #ECFDF5;
        border-color: rgba(34, 197, 94, 0.4);
        color: #166534;
    }
    .status-banner--active .status-banner__title { color: #15803D; font-weight: 600; }
    .status-banner__icon { font-size: 22px; line-height: 1; flex-shrink: 0; }
    .status-banner__text { flex: 1; }
    .status-banner__title { margin: 0 0 4px 0; font-size: 15px; }
    .status-banner__desc { margin: 0; font-size: 14px; opacity: 0.95; }
    /* Divider between action blocks and learning content */
    .home-learning-divider {
        height: 1px;
        background: linear-gradient(90deg, transparent, rgba(255, 122, 0, 0.25), transparent);
        margin: 1.5rem 0 1rem 0;
    }
    @media (max-width: 1200px) { .model-grid { grid-template-columns: repeat(2, 1fr); } }
    @media (max-width: 700px) { .model-grid { grid-template-columns: 1fr; } }
    </style>
    """,
    unsafe_allow_html=True,
)

with st.container():
    st.markdown(
        """
        <div class="hero">
            <div class="glow"></div>
            <span class="badge">Real Time Monitoring</span>
            <span class="badge">Industrial Ready</span>
            <span class="badge">Explainable</span>
            <h1>HVAC Fault Detection & Diagnosis</h1>
            <p>Fast insights for operators, clear explanations for decision‑makers.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    # --- 2. Analyze System Health ---
    st.markdown('### <span class="material-symbols-outlined home-icon">monitoring</span>Analyze System Health', unsafe_allow_html=True)
    col_overall, col_single = st.columns(2)
    with col_overall:
        st.markdown(
            """
            <div class="home-card home-nav-card">
                <h3><span class="material-symbols-outlined home-icon">public</span>Global Overview</h3>
                <p>Compare alerts and risk across all units.</p>
                <p class="home-card__hint">Best for daily monitoring and prioritization.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("→", key="nav_fleet", use_container_width=True):
            st.switch_page("pages/4_Global_Overview.py")
    with col_single:
        st.markdown(
            """
            <div class="home-card home-nav-card">
                <h3><span class="material-symbols-outlined home-icon">precision_manufacturing</span>Single Core View</h3>
                <p>Select a core and model, review KPIs and timelines.</p>
                <p class="home-card__hint">Best for investigating a specific unit.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("→", key="nav_dashboard", use_container_width=True):
            st.switch_page("pages/1_Core_Dashboard.py")

    # --- Divider; learning content below (expandable) ---
    st.markdown(
        """
        <div class="home-learning-divider" aria-hidden="true"></div>
        """,
        unsafe_allow_html=True,
    )

    # --- 3. Learn About Anomalyze ---
    st.markdown('### <span class="material-symbols-outlined home-icon">menu_book</span>Learn About Anomalyze', unsafe_allow_html=True)
    # --- Expandable: How Anomalyze Works ---
    with st.expander("How Anomalyze Works", expanded=False):
        st.markdown(
            """
            <div class="flow-diagram">
                <div class="flow-node">
                    <div class="flow-label"><span class="material-symbols-outlined home-icon">monitoring</span> Time Series Sensor Data</div>
                    <p class="flow-desc">Raw sensor streams from HVAC pump units are ingested and aligned by equipment ID and timestamp so every prediction is tied to a specific asset and time window.</p>
                </div>
                <span class="flow-arrow">→</span>
                <div class="flow-node">
                    <div class="flow-label"><span class="material-symbols-outlined home-icon">settings</span> ML Models</div>
                    <p class="flow-desc">Multiple detection models (baseline Random Forest, Isolation Forest + RF, LSTM Autoencoder + RF, and a three class variant) run on this data to output fault probabilities and alerts per unit.</p>
                </div>
                <span class="flow-arrow">→</span>
                <div class="flow-node">
                    <div class="flow-label"><span class="material-symbols-outlined home-icon">dashboard</span> Dashboard</div>
                    <p class="flow-desc">Probabilities, alert rates, risk scores, and prioritization are visualized per unit (Single Core View) and across all units (Global Overview) so you can compare models and spot the highest risk equipment quickly.</p>
                </div>
                <span class="flow-arrow">→</span>
                <div class="flow-node">
                    <div class="flow-label"><span class="material-symbols-outlined home-icon">engineering</span> Engineers</div>
                    <p class="flow-desc">Teams use the dashboard to decide which units to inspect or maintain first, tune alert thresholds to balance sensitivity and false alarms, and act on model driven insights in the field.</p>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # --- Expandable: Understanding the System ---
    with st.expander("Understanding the System", expanded=False):
        cc1, cc2 = st.columns(2)
        with cc1:
            _hvac_img = Path(__file__).resolve().parent / "image" / "hvac_pump.png"
            _img_b64 = ""
            if _hvac_img.is_file():
                _img_b64 = base64.b64encode(_hvac_img.read_bytes()).decode()
            st.markdown(
                """
                <div class="core-one-outline">
                    <h3><span class="material-symbols-outlined home-icon">precision_manufacturing</span> What Is A &ldquo;Core&rdquo;?</h3>
                    <div class="core-row">
                        <div class="core-img-wrap">
                            """
                + (f'<img src="data:image/png;base64,{_img_b64}" alt="HVAC pump"/><p>HVAC pump</p>' if _img_b64 else "")
                + """
                        </div>
                        <div class="core-bullets">
                            <ul>
                                <li>A <strong>core</strong> is one physical asset you monitor (e.g. an HVAC pump).</li>
                                <li>Each core has a unique <strong>core_id</strong> in your dataset so the system can track and compare units.</li>
                                <li>Use the <strong>Single Core View</strong> to drill into a single unit, or <strong>Global Overview</strong> to rank and compare many cores by risk.</li>
                            </ul>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with cc2:
            st.markdown(
                """
                <div class="landing-section">
                    <h3><span class="material-symbols-outlined home-icon">analytics</span> What Do Fault Probability Scores Mean?</h3>
                    <ul>
                        <li>Each time window gets a <strong>probability from 0 to 1</strong> (or 0 to 100%) that the unit is in a fault or failure state.</li>
                        <li><strong>Higher scores</strong> mean the model is more confident something is wrong; you set an <strong>alert threshold</strong> (e.g. 0.80) so scores above it count as alerts.</li>
                        <li>These scores drive <strong>alert rate</strong>, <strong>risk scores</strong>, and <strong>prioritization</strong> so you know which units to inspect or maintain first.</li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with st.expander("Model Types", expanded=False):
        st.markdown(
            """
            <div class="model-grid">
                <div class="card">
                    <h3><span class="material-symbols-outlined home-icon">account_tree</span> Baseline Random Forest</h3>
                    <p>Uses current sensor values to classify Normal vs Failure. Fast and easy to explain.</p>
                    <span class="pill">Binary</span>
                </div>
                <div class="card">
                    <h3><span class="material-symbols-outlined home-icon">radar</span> Isolation Forest + Random Forest</h3>
                    <p>Adds anomaly detection to catch subtle problems, then classifies failure risk.</p>
                    <span class="pill">Binary</span>
                </div>
                <div class="card">
                    <h3><span class="material-symbols-outlined home-icon">timeline</span> LSTM Autoencoder + Random Forest</h3>
                    <p>Detects unusual time series patterns before classifying failure risk.</p>
                    <span class="pill">Binary</span>
                </div>
                <div class="card">
                    <h3><span class="material-symbols-outlined home-icon">stairs</span> Isolation Forest + Random Forest (3 Class)</h3>
                    <p>Predicts Normal, Pre Failure, and Failure for early warning.</p>
                    <span class="pill">3 Class</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
