# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT

"""Scenario picker and base-versus-stressed comparison table.

Results are labelled as hypothetical stress outcomes, not predictions,
with the shock assumptions stated next to the results. Base inputs are
never mutated (see quantv2.core.stress_scenarios).
"""

from typing import Mapping

import pandas as pd
import streamlit as st

from quantv2.core.stress_scenarios import HYPOTHETICAL_LABEL, SCENARIOS, run_stress_scenario


def render_stress_scenario_panel(base_equity: float, positions: Mapping[str, float]) -> None:
    """Render the stress-scenario picker for the current portfolio."""
    st.subheader("Portfolio stress testing")
    st.caption(HYPOTHETICAL_LABEL + ". Base results are unchanged.")
    if not positions:
        st.info("No open positions to stress.")
        return
    scenario_name = st.selectbox("Stress scenario", list(SCENARIOS), key="stress_scenario")
    result = run_stress_scenario(base_equity, positions, SCENARIOS[scenario_name])

    table = pd.DataFrame(
        [
            {"Metric": metric, "Base": base, "Stressed": stressed}
            for metric, base, stressed in result.comparison_rows()
        ]
    )
    st.dataframe(table, hide_index=True, use_container_width=True)
    st.caption(
        f"{result.label}. Stressed equity {result.stressed_equity:,.2f} "
        f"({result.equity_change_pct:+.1%} versus base), "
        f"drawdown {result.drawdown_pct:.1%}."
    )
    if result.forced_derisking:
        st.warning(
            "Risk limits would have forced de-risking: " + "; ".join(result.risk_limit_breaches)
        )
    else:
        st.success("No stated risk limit breached under this scenario.")
    with st.expander("Shock assumptions"):
        for line in result.assumptions:
            st.write(f"- {line}")
