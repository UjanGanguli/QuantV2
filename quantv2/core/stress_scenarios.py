# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT

"""Deterministic portfolio stress-testing scenarios.

Shocks are pure functions: inputs are copied, never mutated, and the same
inputs always produce the same result. Shocks compose in one documented
order:

1. Overnight gap: every position's market value moves by ``gap_pct``
   (cash, i.e. equity not held in positions, is unchanged), so equity
   changes by ``sum(positions.values()) * gap_pct`` for a long book.
2. Volatility spike: position sizing is rescaled by
   ``1 / volatility_multiplier`` (a doubling of volatility halves the
   position sizes, mirroring volatility targeting). The resulting
   turnover is the traded amount.
3. Liquidity widening: the traded amount (volatility resizing turnover
   plus any hypothetical forced exit) is charged the widened
   spread/slippage, ``base_slippage_bps * liquidity_multiplier`` basis
   points, and that cost is deducted from stressed equity.

Results are hypothetical stress outcomes, not predictions.
"""

import math
from dataclasses import dataclass, field
from typing import Dict, Mapping, Optional, Sequence, Tuple

HYPOTHETICAL_LABEL = "Hypothetical stress outcome - not a prediction"


@dataclass(frozen=True)
class StressScenario:
    """Shock assumptions for one deterministic stress scenario."""

    name: str
    gap_pct: float = 0.0
    volatility_multiplier: float = 1.0
    liquidity_multiplier: float = 1.0
    base_slippage_bps: float = 5.0
    forced_exit_fraction: float = 0.0
    max_drawdown_limit: Optional[float] = None
    gross_exposure_limit: Optional[float] = None

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("scenario name must not be empty")
        for label, value in (
            ("gap_pct", self.gap_pct),
            ("volatility_multiplier", self.volatility_multiplier),
            ("liquidity_multiplier", self.liquidity_multiplier),
            ("base_slippage_bps", self.base_slippage_bps),
            ("forced_exit_fraction", self.forced_exit_fraction),
        ):
            if not math.isfinite(value):
                raise ValueError(f"{label} must be finite")
        if self.gap_pct <= -1.0:
            raise ValueError("gap_pct must be greater than -1 (a -100% gap wipes out positions)")
        if self.volatility_multiplier <= 0:
            raise ValueError("volatility_multiplier must be positive")
        if self.liquidity_multiplier < 0:
            raise ValueError("liquidity_multiplier must not be negative")
        if self.base_slippage_bps < 0:
            raise ValueError("base_slippage_bps must not be negative")
        if not 0.0 <= self.forced_exit_fraction <= 1.0:
            raise ValueError("forced_exit_fraction must be between 0 and 1")
        if self.max_drawdown_limit is not None and not 0.0 <= self.max_drawdown_limit <= 1.0:
            raise ValueError("max_drawdown_limit must be between 0 and 1")
        if self.gross_exposure_limit is not None and self.gross_exposure_limit < 0:
            raise ValueError("gross_exposure_limit must not be negative")

    @property
    def sizing_scale(self) -> float:
        """Position-size multiplier implied by the volatility shock."""
        return 1.0 / self.volatility_multiplier

    @property
    def effective_slippage_bps(self) -> float:
        """Spread/slippage in basis points after liquidity widening."""
        return self.base_slippage_bps * self.liquidity_multiplier

    def assumptions(self) -> Tuple[str, ...]:
        """Human-readable shock assumptions, shown next to results."""
        lines = [
            "Order: gap, then volatility sizing, then liquidity cost.",
            f"Overnight gap: {self.gap_pct:+.1%} on position market values; cash unchanged.",
            (
                f"Volatility x{self.volatility_multiplier:g}: positions rescaled "
                f"x{self.sizing_scale:.4g} (volatility targeting)."
            ),
            (
                f"Liquidity x{self.liquidity_multiplier:g}: spread/slippage "
                f"{self.effective_slippage_bps:g} bps charged on traded amount."
            ),
        ]
        if self.forced_exit_fraction:
            lines.append(
                f"Hypothetical forced exit of {self.forced_exit_fraction:.0%} of "
                "remaining positions at the widened spread."
            )
        if self.max_drawdown_limit is not None:
            lines.append(f"Risk limit: drawdown beyond {self.max_drawdown_limit:.1%} forces de-risking.")
        if self.gross_exposure_limit is not None:
            lines.append(f"Risk limit: gross exposure above {self.gross_exposure_limit:g}x equity forces de-risking.")
        lines.append(HYPOTHETICAL_LABEL + ".")
        return tuple(lines)


@dataclass(frozen=True)
class StressResult:
    """Base versus stressed outcome for one scenario."""

    scenario_name: str
    base_equity: float
    stressed_equity: float
    base_positions: Dict[str, float]
    stressed_positions: Dict[str, float]
    turnover: float
    transaction_cost: float
    assumptions: Tuple[str, ...]
    risk_limit_breaches: Tuple[str, ...] = field(default_factory=tuple)
    label: str = HYPOTHETICAL_LABEL

    @property
    def equity_change(self) -> float:
        return self.stressed_equity - self.base_equity

    @property
    def equity_change_pct(self) -> float:
        if self.base_equity == 0:
            return 0.0
        return self.equity_change / self.base_equity

    @property
    def drawdown_pct(self) -> float:
        """Stressed drawdown from base equity, as a positive fraction."""
        return max(0.0, -self.equity_change_pct)

    @property
    def base_gross_exposure(self) -> float:
        return sum(abs(v) for v in self.base_positions.values())

    @property
    def stressed_gross_exposure(self) -> float:
        return sum(abs(v) for v in self.stressed_positions.values())

    @property
    def forced_derisking(self) -> bool:
        """Whether a stated risk limit would have forced de-risking."""
        return bool(self.risk_limit_breaches)

    def comparison_rows(self) -> Tuple[Tuple[str, float, float], ...]:
        """(metric, base, stressed) rows for a comparison table."""
        return (
            ("Equity", self.base_equity, self.stressed_equity),
            ("Gross exposure", self.base_gross_exposure, self.stressed_gross_exposure),
            ("Drawdown from base equity (%)", 0.0, self.drawdown_pct * 100.0),
            ("Transaction cost", 0.0, self.transaction_cost),
        )


def apply_gap_shock(positions: Mapping[str, float], gap_pct: float) -> Dict[str, float]:
    """Return a new positions mapping after an overnight gap; input unchanged."""
    if not math.isfinite(gap_pct) or gap_pct <= -1.0:
        raise ValueError("gap_pct must be finite and greater than -1")
    return {symbol: float(value) * (1.0 + gap_pct) for symbol, value in positions.items()}


def apply_gap_to_series(values: Sequence[float], gap_pct: float, exposure: float = 1.0) -> list:
    """Return a copy of an equity series level-shifted by a gap shock.

    ``exposure`` is the invested fraction of equity; cash does not gap.
    The input sequence is never mutated.
    """
    if not math.isfinite(gap_pct) or gap_pct <= -1.0:
        raise ValueError("gap_pct must be finite and greater than -1")
    if not math.isfinite(exposure):
        raise ValueError("exposure must be finite")
    factor = 1.0 + gap_pct * exposure
    return [float(value) * factor for value in values]


def run_stress_scenario(
    base_equity: float,
    positions: Mapping[str, float],
    scenario: StressScenario,
) -> StressResult:
    """Apply ``scenario`` to a portfolio, in gap/volatility/liquidity order.

    ``positions`` maps symbol to signed market value. Cash is implied as
    ``base_equity - sum(positions.values())`` and is not shocked by the
    gap. Neither input is mutated.
    """
    if not math.isfinite(base_equity):
        raise ValueError("base_equity must be finite")
    base_positions = {symbol: float(value) for symbol, value in positions.items()}
    if not all(math.isfinite(v) for v in base_positions.values()):
        raise ValueError("position values must be finite")

    # 1. Gap shock on position market values.
    gapped = apply_gap_shock(base_positions, scenario.gap_pct)
    equity_after_gap = base_equity + sum(gapped.values()) - sum(base_positions.values())

    # 2. Volatility spike rescales position sizing.
    scale = scenario.sizing_scale
    resized = {symbol: value * scale for symbol, value in gapped.items()}
    resize_turnover = sum(abs(gapped[s] - resized[s]) for s in gapped)

    # 3. Liquidity widening charges the traded amount at the widened spread.
    exit_amount = sum(abs(v) for v in resized.values()) * scenario.forced_exit_fraction
    stressed_positions = {
        symbol: value * (1.0 - scenario.forced_exit_fraction) for symbol, value in resized.items()
    }
    turnover = resize_turnover + exit_amount
    transaction_cost = turnover * scenario.effective_slippage_bps / 10_000.0
    stressed_equity = equity_after_gap - transaction_cost

    breaches = []
    drawdown = 0.0
    if base_equity > 0:
        drawdown = max(0.0, (base_equity - stressed_equity) / base_equity)
    if scenario.max_drawdown_limit is not None and drawdown > scenario.max_drawdown_limit:
        breaches.append(
            f"Stressed drawdown {drawdown:.1%} exceeds the {scenario.max_drawdown_limit:.1%} limit"
        )
    gross = sum(abs(v) for v in stressed_positions.values())
    if (
        scenario.gross_exposure_limit is not None
        and stressed_equity > 0
        and gross / stressed_equity > scenario.gross_exposure_limit
    ):
        breaches.append(
            f"Stressed gross exposure {gross / stressed_equity:.2f}x equity exceeds "
            f"the {scenario.gross_exposure_limit:g}x limit"
        )

    return StressResult(
        scenario_name=scenario.name,
        base_equity=float(base_equity),
        stressed_equity=stressed_equity,
        base_positions=base_positions,
        stressed_positions=stressed_positions,
        turnover=turnover,
        transaction_cost=transaction_cost,
        assumptions=scenario.assumptions(),
        risk_limit_breaches=tuple(breaches),
    )


SCENARIOS: Dict[str, StressScenario] = {
    "Overnight gap -10%": StressScenario(
        name="Overnight gap -10%", gap_pct=-0.10, max_drawdown_limit=0.15
    ),
    "Overnight gap -20%": StressScenario(
        name="Overnight gap -20%", gap_pct=-0.20, max_drawdown_limit=0.15
    ),
    "Volatility spike x2": StressScenario(
        name="Volatility spike x2", volatility_multiplier=2.0, max_drawdown_limit=0.15
    ),
    "Liquidity widening x4 (forced exit)": StressScenario(
        name="Liquidity widening x4 (forced exit)",
        liquidity_multiplier=4.0,
        forced_exit_fraction=1.0,
        max_drawdown_limit=0.15,
    ),
    "Combined: gap -20%, volatility x2, liquidity x4": StressScenario(
        name="Combined: gap -20%, volatility x2, liquidity x4",
        gap_pct=-0.20,
        volatility_multiplier=2.0,
        liquidity_multiplier=4.0,
        max_drawdown_limit=0.15,
    ),
}
