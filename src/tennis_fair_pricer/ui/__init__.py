"""Interactive Streamlit + Plotly dashboard for tennis-fair-pricer."""

from tennis_fair_pricer.ui.dashboard import (
    build_model_comparison_figure,
    build_pit_figure,
    build_pmf_figure,
    build_reliability_figure,
)

__all__ = [
    "build_model_comparison_figure",
    "build_pit_figure",
    "build_pmf_figure",
    "build_reliability_figure",
]
