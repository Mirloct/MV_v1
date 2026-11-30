"""Suite-wide test policy: browser runtime gate and deprecation gate.

Data sources / inputs: environment (REQUIRE_BROWSER_TESTS, PLAYWRIGHT_MODULE, CHROME_PATH), the
local node/Playwright install.
Created: 2026-11-30
Last modified: 2026-11-30
Changelog: 2026-11-30 — browser tests skip locally with the exact remedy when
node/Playwright/Chromium is missing, and fail when REQUIRE_BROWSER_TESTS=1 (CI); FutureWarning and
Pandas4Warning are errors so the next major version cannot change behaviour
silently.
"""
from __future__ import annotations

import functools
import os
import shutil
import subprocess
import pytest

_PROBE = r"""
const {chromium} = require(process.env.PLAYWRIGHT_MODULE || 'playwright');
const fs = require('fs');
const exe = process.env.CHROME_PATH || chromium.executablePath();
if (!fs.existsSync(exe)) { console.error('browser executable not found: ' + exe); process.exit(2); }
console.log(exe);
"""
_REMEDY = ("Install it with `npm install --no-save playwright@1.62.1 && npx playwright install "
           "chromium`, then set PLAYWRIGHT_MODULE=<that dir>/node_modules/playwright "
           "(or CHROME_PATH to an installed Chrome).")


@functools.lru_cache(maxsize=1)
def browser_runtime_problem() -> str | None:
    """None when node, Playwright and a Chromium executable are usable, else why not."""
    node = shutil.which("node")
    if node is None:
        return "Node.js is not on PATH."
    try:
        probe = subprocess.run([node, "-e", _PROBE], capture_output=True, text=True,
                               encoding="utf-8", timeout=60)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"node could not run the Playwright probe ({exc})."
    if probe.returncode != 0:
        return "Playwright/Chromium unavailable: " + (probe.stderr.strip().splitlines() or ["?"])[-1]
    return None


def _browser_required() -> bool:
    # Set by the locked CI job. Not GitHub's own CI=true, which every job has,
    # including latest-deps where no browser is installed on purpose.
    return os.environ.get("REQUIRE_BROWSER_TESTS", "") == "1"


def pytest_configure(config):
    config.addinivalue_line("markers", "browser: needs node + Playwright + Chromium")
    # Deprecation gate: behaviour announced to change in the next major
    # version must fail here, not in production after an upgrade. Tests that
    # deliberately set the deprecated pandas options to emulate pandas 2 are
    # exempt from those two messages only.
    config.addinivalue_line("filterwarnings", "error::FutureWarning")
    if hasattr(__import__("pandas").errors, "Pandas4Warning"):
        config.addinivalue_line("filterwarnings", "error::pandas.errors.Pandas4Warning")
        for option in ("future.infer_string", "mode.copy_on_write"):
            config.addinivalue_line("filterwarnings", f"ignore:The '{option}' option is deprecated")


def pytest_runtest_setup(item):
    if item.get_closest_marker("browser") is None:
        return
    problem = browser_runtime_problem()
    if problem is None:
        return
    message = f"Browser test cannot run: {problem} {_REMEDY}"
    if _browser_required():
        pytest.fail(message, pytrace=False)
    pytest.skip(message)

