# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT

from datetime import date

import pytest

from quantv2.ui import data_controls as data


def test_membership_reconciliation_and_ledger():
    records = [
        {"symbol": "AAA", "start": date(2024, 1, 1), "end": None},
        {"symbol": "BBB", "start": date(2024, 1, 1), "end": date(2025, 1, 1)},
    ]
    assert data.membership_as_of(records, date(2025, 6, 1)) == ["AAA"]
    assert data.reconcile({"A": 1.0}, {"A": 1.01}, 0.02)["matched"] is True
    assert data.reconcile({"A": 1.0}, {"B": 1.0}, 0.1)["mismatches"] == ["A", "B"]
    entry = data.ledger_entry("genesis", {"rows": 10})
    assert len(str(entry["digest"])) == 64


def test_identifiers_contracts_and_anomalies():
    assert data.valid_isin("US0378331005") is True
    assert data.valid_isin("US0378331006") is False
    assert data.contract_roll(3, 5, 1.0)["roll"] is True
    assert data.anomaly_score(10.0, [1.0, 1.1, 0.9, 1.0]) > 5
    assert data.consensus_revision(100.0, 110.0, 5) == pytest.approx(0.05)


def test_lake_calendar_restatement_freshness_lineage():
    assert data.lake_partition("prices", date(2026, 12, 26)) == "prices/year=2026/month=12/day=26"
    assert data.business_days(date(2026, 12, 24), 2) == [date(2026, 12, 25), date(2026, 12, 28)]
    assert data.restatement_diff({"A": 1.0}, {"A": 1.5, "B": 2.0}) == {"A": 0.5, "B": 2.0}
    assert data.freshness_status(5.0, 15.0)["fresh"] is True
    assert len(str(data.lineage_record("prices", ["vendor"], "clean")["digest"])) == 64


@pytest.mark.parametrize(
    "call",
    [
        lambda: data.lake_partition("Bad Name", date(2026, 1, 1)),
        lambda: data.freshness_status(-1.0, 10.0),
        lambda: data.lineage_record("prices", [], "clean"),
        lambda: data.consensus_revision(0.0, 1.0, 3),
    ],
)
def test_data_rejects_unsafe_inputs(call):
    with pytest.raises(ValueError):
        call()
