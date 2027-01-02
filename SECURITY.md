# Security Policy

## Supported Versions

Security updates and vulnerability fixes are applied to the latest state of the `main` branch.

| Version / Branch | Supported |
|------------------|-----------|
| `main` (latest)  | Yes       |
| Older commits    | No        |

## Reporting a Vulnerability

Please do **not** report security vulnerabilities through public GitHub issues, pull requests, or discussions.

Instead, report vulnerabilities privately through GitHub Security Advisories:

- Open a private security advisory at:
  https://github.com/UjanGanguli/QuantV2/security/advisories/new

### What to Include

To help maintainers investigate and resolve the issue quickly, please include:

- A clear description of the vulnerability and its potential impact
- Affected file(s), dependency, or configuration
- Step-by-step reproduction instructions or a minimal proof of concept
- Any suggested remediation or patch, if available

## Response Expectations

- **Initial acknowledgment**: Within 5 business days of receiving the report
- **Triage and assessment**: Maintainers will verify reproducibility and severity
- **Resolution**: Confirmed issues will be patched on a private branch/advisory and disclosed once a fix is merged into `main`

## Scope Notes

QuantEngine is a local research and backtesting tool that fetches public market data via `yfinance`. Issues arising solely from upstream Yahoo Finance API availability or third-party data accuracy are outside the scope of security vulnerabilities unless they introduce unsafe parsing, code execution, or credential exposure in this repository.

## Shared Cache Isolation Rules

All shared Streamlit caches (`@st.cache_data` / `@st.cache_resource`) must declare explicit `ttl` and `max_entries` bounds and key on every output-affecting input (symbol, range, interval, adjustment, provider, and schema version). Secrets, `st.session_state`, uploaded files, and per-user data must never be placed in shared caches.
