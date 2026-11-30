# Live monitor connection state

Data sources / inputs: src/reporting/flow_visualization.py; /state HTTP responses;
artifacts/logs/run_events.jsonl; tests/test_live_progress.py; browser response oracle.
Created: 2026-11-29
Last modified: 2026-11-29
Changelog: 2026-11-29 — bounded connection-state characterization and correction.

## Ownership and plan before implementation

Own only src/reporting/flow_visualization.py, tests/test_live_connection_state.py
and this document. Other workers own lifecycle, training, dashboards, publication,
CONTEXT.md and release notes. No commits; no baseline edits. Lead must integrate
this evidence into shared release/context records and run integrated CI.

Inventory: full renderer read; static replay uses _read_events -> _select_run ->
_build_nodes -> _render_html. Live daemon ThreadingHTTPServer binds loopback and
rebuilds /state from JSONL, then _annotate_live supplies elapsed times. Inline JS
polls every second and paints function/bar clocks every 250 ms. Two failed polls
currently call markInterrupted, inventing process death and failed node states.
There is no independent process-liveness evidence in that branch. Dependencies:
stdlib HTTP/JSON/threading, project logging/paths; browser Fetch/DOM/timers.
Existing tests exercise real HTTP state and Python event aggregation, not browser
transport-loss behavior; no interrupted-string assertion found in test_live_progress.py.

Environment: Windows PowerShell; py -3.13 = CPython 3.13.1; headless Playwright
Chromium 149.0.7827.55 available. `python` resolves to nonfunctional Store alias.
Git creation evidence: `git log --follow --format="%ad %h" --date=short --
src/reporting/flow_visualization.py` oldest record 2026-08-22, 2ba949c.

Before production edits: create executable browser characterization using the real
HTML with independently controlled /state responses. Demonstrate continuing source
availability separately from browser-only failures. Compare preserving current
terminal inference, bounded connection-unknown UI, and a reconnect/liveness backend.
Choose bounded UI if characterization confirms the false inference: retain two-poll
threshold and reload recovery, stop timers/animations, distinguish transport from
event-confirmed success/failed/cancelled. No new backend or reconnect framework.

Authoritative semantics: WHATWG Fetch Living Standard (updated 2026-11-20),
[Response.ok](https://fetch.spec.whatwg.org/#dom-response-ok) and
[Body.json](https://fetch.spec.whatwg.org/#dom-body-json). HTTP success and JSON
decoding are separate checks; neither transport nor decoding failure is a run event.
Project terminal evidence: _build_nodes consumes run_ended into run.status.

## Pre-change executable evidence and decision

Command: `py -3.13 -m pytest tests/test_live_connection_state.py -q --tb=short`.
Environment: CPython/Chromium above; real loopback handler reading temporary JSONL;
browser-only request aborts, malformed JSON or HTTP 503 containing success JSON.
Expected: unknown connection state without terminal claims while direct urllib
requests still report running and the HTTP thread remains alive. Actual: 7 failed,
4 passed in 20.05 s. Network/JSON failures say interrupted; HTTP 503 is accepted as
success; indeterminate bars keep animating; success with an unclosed phase still
looks active; no-state startup remains '--'; empty run is labelled running.
These are synthetic implementation characterizations, not operational quality claims.

Route comparison executed against the same source: keeping terminal inference fails
the independent HTTP oracle; bounded unknown UI can satisfy it without modifying
run events; a liveness/reconnect backend would add protocol/ownership requirements
without evidence of need. Select bounded UI. Trade-off: two misses stop automatic
polls, so a recovered endpoint requires reload. Keep original two-miss policy.
Open-phase success rendering will show unknown on that phase, while preserving the
confirmed run result; it cannot manufacture a phase completion.

## Implemented state machine and operations

Only inline live-view code changed; HTTP backend, event aggregation, static replay,
event files and lifecycle producers remain unchanged. markConnectionLost replaces
markInterrupted. After two consecutive unusable responses, the monitor stops polls,
freezes clocks at the observed drift, stops activity animations, labels formerly
running phase cards unknown, and identifies function/bar rows as last observations.
Completed/failed cards and the received payload remain intact. The run summary
explicitly becomes unknown rather than repeating a stale running badge. The banner
names /state reading failure, possible network/HTTP/JSON causes, reload, and event/log
inspection. HTTP errors cannot publish terminal JSON; a minimal run/nodes shape check
rejects null or unusable payloads before rendering. Failure counts reset only after
successful rendering. A successful response after one miss resets the threshold.

Confirmed run_ended statuses success/failed/cancelled stop polling and show their
actual result, including a run with zero phases. A success event with an unclosed
phase cannot establish phase completion: the live card shows unknown, and that
phase no longer appears as an executing function. An empty run is labelled unknown
and waits for events. No phase completion or terminal run event is synthesized.

```mermaid
flowchart TD
    A[Load monitor] --> B[Fetch state]
    B --> C{HTTP and JSON usable?}
    C -- No --> D[Increment consecutive failures]
    D --> E{Two failures?}
    E -- No --> W[Wait one second]
    W --> B
    E -- Yes --> U[Connection lost / execution unknown]
    U --> F[Freeze timers and activity / retain last observations]
    F --> R[Operator checks logs and reloads]
    R --> A
    C -- Yes --> G[Render source snapshot / reset failures]
    G --> H{Confirmed terminal run status?}
    H -- No --> W
    H -- Yes --> T[Show success / failed / cancelled and stop polling]
```

Reload is the existing recovery mechanism. The page never writes source events;
transport loss cannot establish process death. To roll back, restore the owned
source diff only and reload the browser. Do not restore shared files or the whole
working tree. Source metadata creation is derived from Git, not this patch date.

## Four bounded adversarial rounds

Final browser harness uses the repository's existing Node acceptance runtime:
Node 24.18.0, Playwright 1.62.1, headless installed Chrome 158.0.8127.38 on Windows;
CPython 3.13.1 runs pytest and the real loopback HTTP server. CI already installs
Node Playwright/Chromium and supplies PLAYWRIGHT_MODULE. Tests use that variable
and the same local runtime/CHROME_PATH conventions as existing browser acceptance
tests. No Python Playwright dependency or optional skip is required. Initial
characterization used Python Playwright 1.61.0 / Chromium 149.0.7827.55; its first
corrected run passed all 11 original scenarios in 20.77 s before adapting the harness.

| Round | Command | Expected | Actual | Limits |
|---|---|---|---|---|
| 1: science/data contracts | `py -3.13 -m pytest tests/test_live_connection_state.py -q -k 'transport_loss or empty_run' --tb=short` | Independently readable source remains running during browser-only network/JSON/HTTP failures; completed phase retained; empty source unknown | 4 passed, 7 deselected, 14.89 s | Synthetic lifecycle data, real HTTP/DOM; no real model run or detection-quality inference |
| 2: state/integration | `py -3.13 -m pytest tests/test_live_connection_state.py -q -k 'run_ended or single_failure or reload_recovers' --tb=short` | All three confirmed results preserved; no phantom execution; one-miss reset and reload recovery | 5 passed, 6 deselected, 20.45 s | Poll calls explicitly driven in browser for deterministic ordering; queued poll delays counted |
| 3: failures/security | `py -3.13 -m pytest tests/test_live_connection_state.py -q -k 'freezes or before_first' --tb=short` | Startup loss unknown; clocks do not rewind or advance; spinner/dot/indeterminate animations stop | 2 passed, 9 deselected, 12.04 s | HTTP 503 carrying forged success also covered in round 1; not a general security audit |
| 4: user flows/release | `py -3.13 -m pytest tests/test_live_progress.py -q --tb=short` | Existing bridge, elapsed-time, phase progress, console, and live HTTP contracts preserved | 25 passed, 7.67 s | Existing tests untouched; integrated root run and remote CI are lead-owned |

Additional final-review finding: resetting the failure count before render could
prevent two consecutive valid-JSON-but-null responses from reaching unknown. Added
the null-response oracle and shallow payload validation, and moved reset after
render. This adds one scenario to the original 11. Final combined command:
`py -3.13 -m pytest tests/test_live_connection_state.py tests/test_live_progress.py -q --tb=short`.
Expected: all 12 browser scenarios and all 25 existing tests pass with no skips.
Actual: **37 passed in 36.83 s**, no failures or skips.

Quality command: `py -3.13 scripts/quality_gate.py --base-ref HEAD`.
Expected: no new complexity debt or weakened assertions/baseline. Actual: QUALITY
PASSED (legacy debt remains: 93 existing exceptions). An earlier run rejected the
transport test at complexity 12; extracting its seven independent UI assertions
into assert_unknown_connection retained every assertion and reduced maximum new
Python function complexity to 8. No baseline changes. The quality gate was rerun
after the final null-payload correction and passed again.

`git diff --check -- src/reporting/flow_visualization.py` passed; Git reports the
repository's existing LF-to-CRLF checkout convention, with no whitespace errors.
Inventory/status shows concurrent changes in other workers' files; this task
modified only its three assigned files, without committing.

## Residual limits and handoff

The monitor intentionally stops after two failures; a recovered endpoint requires
reload. A fetch that never resolves has no timeout (unchanged; outside this bounded
patch). The shallow response check is not a full event schema validator. Phase
cards with a confirmed successful run but missing phase completion remain unknown;
the source lifecycle is not repaired by the monitor. The artifact header/timeline
still names the live monitor after polling stops, while the visible banner and
activity explicitly identify the stale snapshot. Terminal badges depend on the
trusted local event producer, not an independent process health check.

Synthetic tests establish browser implementation behavior only. No deployment,
remote CI, merge, publication, baseline edit, or real training run was performed.
Lead owns full-root integration, CONTEXT.md, release notes and shared evidence.

Resume point: owned source/tests/docs complete; hand off for lead's integrated run.
