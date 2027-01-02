# SPDX-FileCopyrightText: 2026 Ujan Ganguli
# SPDX-License-Identifier: MIT
from quantv2.data.data_layer import _safe_log_value


def test_safe_log_value_removes_line_breaks_and_controls():
    value = _safe_log_value("ABC\r\nFORGED\x00\x1b[31m")
    assert "\r" not in value and "\n" not in value
    assert "\x00" not in value and "\x1b" not in value
    assert value.startswith("ABC??FORGED")
