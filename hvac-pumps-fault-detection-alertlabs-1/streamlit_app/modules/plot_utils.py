"""Plotting utilities for the dashboard."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

from sklearn.metrics import confusion_matrix

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

def _add_label_regions(fig, t: pd.Series, y_pos: np.ndarray, color_map_light: dict[int, str]):
    """Shade contiguous regions of TRUE labels based on y positions."""
    start = 0
    for i in range(1, len(y_pos) + 1):
        if i == len(y_pos) or y_pos[i] != y_pos[i - 1]:
            lab_pos = int(y_pos[i - 1])
            fig.add_vrect(
                x0=t.iloc[start],
                x1=t.iloc[i - 1],
                fillcolor=color_map_light.get(lab_pos, "rgba(0,0,0,0)"),
                layer="below",
                line_width=0,
            )
            start = i

# ============================================================
# PLOTTING FUNCTIONS
# ============================================================
def plot_timeline(df: pd.DataFrame, y_true: np.ndarray, y_pred: np.ndarray, prob: np.ndarray | None, title: str, is_3label: bool = False, threshold: float | None = None):
    """Plot timeline of true vs predicted labels with probability overlay. Optional threshold line on prob/score axis."""
    t = df["timestamp"]
    fig = go.Figure()

    if is_3label:
        # Color mapping for 3-label: 0=green, 2=orange (pre-failure), 1=red (failure)
        color_map = {0: 'rgb(34, 139, 34)', 2: 'rgb(255, 165, 0)', 1: 'rgb(220, 20, 60)'}
        color_map_light = {0: 'rgba(34, 139, 34, 0.2)', 2: 'rgba(255, 165, 0, 0.3)', 1: 'rgba(220, 20, 60, 0.3)'}
        label_names = {0: 'Normal', 2: 'Pre-Failure', 1: 'Failure'}
        
        # Add shaded background regions for true labels
        current_label = y_true[0]
        start_idx = 0
        
        for i in range(1, len(y_true)):
            if y_true[i] != current_label or i == len(y_true) - 1:
                end_idx = i if y_true[i] != current_label else i + 1
                
                # Add shaded region
                fig.add_vrect(
                    x0=t.iloc[start_idx],
                    x1=t.iloc[end_idx - 1],
                    fillcolor=color_map_light[current_label],
                    layer="below",
                    line_width=0,
                )
                
                start_idx = i
                current_label = y_true[i]
        
        # Plot true labels as horizontal lines at their label value
        for label_val in [0, 2, 1]:
            mask = y_true == label_val
            if mask.any():
                # Create segments for continuous lines
                y_line = y_true.copy().astype(float)
                y_line[~mask] = None  # Break line where label changes
                
                fig.add_trace(go.Scatter(
                    x=t,
                    y=y_line,
                    mode="lines",
                    name=f"True {label_names[label_val]}",
                    line=dict(color=color_map[label_val], width=3),
                    connectgaps=False,
                    hovertemplate=f"t=%{{x}}<br>true={label_names[label_val]}<extra></extra>"
                ))
        
        # Plot predicted labels with markers
        for label_val in [0, 2, 1]:
            mask = y_pred == label_val
            if mask.any():
                fig.add_trace(go.Scatter(
                    x=t[mask], 
                    y=y_pred[mask], 
                    mode="markers",
                    name=f"Pred {label_names[label_val]}",
                    marker=dict(
                        size=10, 
                        color=color_map[label_val], 
                        symbol='x',
                        line=dict(width=0.05, color='white')
                    ),
                    hovertemplate=f"t=%{{x}}<br>pred={label_names[label_val]}<extra></extra>"
                ))
    else:
        # Binary classification (original code)
        fig.add_trace(go.Scatter(
            x=t, y=y_true, mode="lines+markers", name="True label",
            line=dict(width=2),
            hovertemplate="t=%{x}<br>true=%{y}<extra></extra>"
        ))

        fig.add_trace(go.Scatter(
            x=t, y=y_pred, mode="lines+markers", name="Pred label",
            line=dict(width=2),
            hovertemplate="t=%{x}<br>pred=%{y}<extra></extra>"
        ))

    if prob is not None:
        fig.add_trace(go.Scatter(
            x=t, y=prob, mode="lines", name="Risk level",
            yaxis="y2",
            line=dict(color='rgba(128, 128, 128, 0.5)', width=1),
            hovertemplate="t=%{x}<br>Risk level=%{y:.1%}<extra></extra>"
        ))
        if threshold is not None:
            fig.add_hline(y=float(threshold), line_dash="dash", opacity=0.8, line_color="rgba(255, 122, 0, 0.9)", yref="y2", annotation_text=f"Alert line = {threshold:.0%}")

    fig.update_layout(
        height=360,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=0, r=0, t=0, b=10),
        yaxis=dict(title="Label / Class", rangemode="tozero"),
        yaxis2=dict(title="Risk level (%)", overlaying="y", side="right", rangemode="tozero", tickformat=".0%"),
        plot_bgcolor='rgba(0,0,0,0.05)'
    )
    st.plotly_chart(fig, use_container_width=True)

# import numpy as np
# import pandas as pd
# import plotly.graph_objects as go
# import streamlit as st

# def _add_label_regions(fig, t, labels, color_map_light):
#     """Shade contiguous label regions across time."""
#     labels = np.asarray(labels)
#     start = 0
#     for i in range(1, len(labels) + 1):
#         if i == len(labels) or labels[i] != labels[i - 1]:
#             lab = labels[i - 1]
#             fig.add_vrect(
#                 x0=t.iloc[start],
#                 x1=t.iloc[i - 1],
#                 fillcolor=color_map_light.get(lab, "rgba(0,0,0,0)"),
#                 layer="below",
#                 line_width=0,
#             )
#             start = i

# def plot_timeline(
#     df: pd.DataFrame,
#     y_true: np.ndarray,
#     y_pred: np.ndarray,
#     prob: np.ndarray | None,
#     title: str,
#     is_3label: bool = False,
#     threshold: float | None = None,
# ):
#     t = pd.to_datetime(df["timestamp"])
#     y_true = np.asarray(y_true)
#     y_pred = np.asarray(y_pred)

#     fig = go.Figure()

#     if is_3label:
#         color_map = {0: "rgb(34,139,34)", 2: "rgb(255,165,0)", 1: "rgb(220,20,60)"}
#         color_map_light = {0: "rgba(34,139,34,0.15)", 2: "rgba(255,165,0,0.18)", 1: "rgba(220,20,60,0.18)"}
#         label_names = {0: "Normal", 2: "Pre-Failure", 1: "Failure"}

#         # Background shading for TRUE labels (contiguous regions)
#         _add_label_regions(fig, t, y_true, color_map_light)

#         # TRUE: segmented lines per class (no markers)
#         for label_val in [0, 2, 1]:
#             mask = (y_true == label_val)
#             if mask.any():
#                 y_line = y_true.astype(float).copy()
#                 y_line[~mask] = np.nan  # breaks line on changes
#                 fig.add_trace(go.Scatter(
#                     x=t,
#                     y=y_line,
#                     mode="lines",
#                     name=f"True: {label_names[label_val]}",
#                     line=dict(color=color_map[label_val], width=3),
#                     connectgaps=False,
#                     hovertemplate="t=%{x}<br>true=%{y}<extra></extra>"
#                 ))

#         # PRED: markers only (X) per class
#         for label_val in [0, 2, 1]:
#             mask = (y_pred == label_val)
#             if mask.any():
#                 fig.add_trace(go.Scatter(
#                     x=t[mask],
#                     y=y_pred[mask],
#                     mode="markers",
#                     name=f"Pred: {label_names[label_val]}",
#                     marker=dict(size=8, symbol="x", color=color_map[label_val], line=dict(width=1, color="white")),
#                     hovertemplate="t=%{x}<br>pred=%{y}<extra></extra>"
#                 ))

#         # y-axis: force ticks to 0,2,1 and nice labels
#         fig.update_yaxes(
#             tickmode="array",
#             tickvals=[0, 2, 1],
#             ticktext=["Normal (0)", "Pre-Fail (2)", "Fail (1)"],
#             title="Class",
#         )

#     else:
#         # ===== Binary: step lines (no markers) + event markers only at faults =====
#         true_fault = (y_true == 1)
#         pred_fault = (y_pred == 1)

#         # TRUE step line
#         fig.add_trace(go.Scatter(
#             x=t,
#             y=y_true,
#             mode="lines",
#             name="True label",
#             line=dict(width=2),
#             line_shape="hv",
#             hovertemplate="t=%{x}<br>true=%{y}<extra></extra>"
#         ))

#         # PRED step line
#         fig.add_trace(go.Scatter(
#             x=t,
#             y=y_pred,
#             mode="lines",
#             name="Pred label",
#             line=dict(width=2),
#             line_shape="hv",
#             hovertemplate="t=%{x}<br>pred=%{y}<extra></extra>"
#         ))

#         # TRUE fault points only
#         fig.add_trace(go.Scatter(
#             x=t[true_fault],
#             y=np.ones(true_fault.sum()),
#             mode="markers",
#             name="True fault points",
#             marker=dict(size=9, symbol="circle"),
#             hovertemplate="t=%{x}<br>TRUE fault<extra></extra>",
#         ))

#         # PRED fault points only
#         fig.add_trace(go.Scatter(
#             x=t[pred_fault],
#             y=np.ones(pred_fault.sum()),
#             mode="markers",
#             name="Pred fault points",
#             marker=dict(size=9, symbol="x"),
#             hovertemplate="t=%{x}<br>PRED fault<extra></extra>",
#         ))

#         fig.update_yaxes(title="Label", tickmode="array", tickvals=[0,1], ticktext=["Normal (0)", "Fault (1)"], range=[-0.1, 1.1])

#     # Probability / score overlay
#     if prob is not None:
#         fig.add_trace(go.Scatter(
#             x=t,
#             y=prob,
#             mode="lines",
#             name="Prob/Score",
#             yaxis="y2",
#             line=dict(width=1, color="rgba(120,120,120,0.65)"),
#             hovertemplate="t=%{x}<br>prob=%{y:.4f}<extra></extra>"
#         ))
#         if threshold is not None:
#             fig.add_hline(y=threshold, line_dash="dash", opacity=0.7, yref="y2")

#     fig.update_layout(
#         height=360,
#         legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
#         margin=dict(l=10, r=10, t=50, b=10),
#         plot_bgcolor="rgba(0,0,0,0.03)",
#         xaxis=dict(title="Time"),
#         yaxis=dict(rangemode="tozero"),
#         yaxis2=dict(title="Prob/Score", overlaying="y", side="right", rangemode="tozero"),
#     )

#     st.plotly_chart(fig, use_container_width=True)


def plot_scores(df: pd.DataFrame, score_col: str, title: str):
    """Line plot for anomaly scores."""
    if score_col not in df.columns:
        st.info(f"No column `{score_col}` found for this model/core.")
        return
    fig = px.line(df, x="timestamp", y=score_col, title=title)
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=50, b=10))
    st.plotly_chart(fig, use_container_width=True)

def plot_confusion(
    y_true,
    y_pred,
    labels,
    class_names,
):
    """
    Rows = Actual state
    Columns = Model prediction
    """

    cm = confusion_matrix(y_true, y_pred, labels=labels)

    fig = px.imshow(
        cm,
        text_auto=True,
        aspect="auto",
        x=class_names,
        y=class_names,
        color_continuous_scale="Blues",
    )

    fig.update_layout(
        height=360,
        margin=dict(l=10, r=10, t=10, b=10),
        xaxis_title="Model prediction",
        yaxis_title="Actual state",
    )

    # Put predictions on top (more intuitive for non-ML users)
    fig.update_xaxes(side="top")

    fig.update_traces(
        hovertemplate=(
            "<b>Actual:</b> %{y}<br>"
            "<b>Predicted:</b> %{x}<br>"
            "<b>Count:</b> %{z}<extra></extra>"
        )
    )

    st.plotly_chart(fig, use_container_width=True)
