# Dashboard state-machine review

Data sources / inputs: `src/reporting/analyst_dashboard.py`, `src/reporting/analyst_selection.py`, owned dashboard tests, `configs/pipeline.yaml`, root `AGENTS.md`, and the lead's `docs/state_machine_review_2026-11-29.md` ledger.
Created: 2026-11-29
Last modified: 2026-11-29
Changelog: 2026-11-29 — inventory, bounded characterization plan and dashboard evidence.

## Ownership and plan before implementation

Own only the two reporting modules, `tests/test_analyst_dashboard.py`, `tests/test_triaged_selection.py`, and this file. The lead owns publication, run freshness, locks, the shared ledger, CONTEXT and release notes. Another worker owns training. Preserve concurrent changes. No commits, service, database or site.

1. Read both reporting modules and owned tests; inventory configuration, callers and runtime.
2. Characterize independently before changing behavior: first setup, daily edits, weekly reload, monthly profile remapping, all four tabs, search, modal, CSV, two-tab synchronization and responsive widths.
3. Compare executable alternatives for any reproduced failure. Prefer a minimal browser-local repair over new infrastructure; do not claim transactional guarantees.
4. Run bounded rounds for science/data, state/integration, failure/security and user flows/release. Record commands, expected/actual outcomes and limitations. Run quality gate and scoped diff checks.

Initial state: only the lead's new ledger was untracked. No implementation edits yet. Previous CI 620 passing and no open PR are lead-supplied context, not freshly verified here.

## Inventory

- `build_analyst_dashboard` resolves selection, embeds only selected profiles/history, and emits static HTML/CSS/JavaScript. Python/pandas build time; browser DOM, localStorage, Blob/URL at runtime. No case backend.
- `resolve_dashboard_selection`: no selection defaults to pending; ready requires nonempty run/policy IDs, selected IDs in candidates and decisions, valid priority/justification. Explicit technical mode alone enables legacy quantiles. Upstream policy/package/full-coverage validation belongs to the publication layer.
- Tabs: IF only, VAE only, intersection, reviewed. Default intersection; tab/search are volatile and reset on reload. Search filters the active tab; KPIs describe the whole tab. Reviewed membership includes both in-review and closed cases.
- Case status is independent of detector membership. Storage key is `analyst-case-status:v1:` plus pathname; entity IDs, not profile ordinals, identify persisted cases. Reset deletes one saved entity. Storage events reload rows, modal, counts and current filters; unrelated keys/storage areas are ignored.
- Modal opens by profile ordinal, displays separate detector evidence and agent rationale, and downloads retained complete history. Reviewed export includes every managed selected profile, regardless of current tab/search. Empty exports are disabled.
- Existing tests include Node VM DOM characterization and real headless Chrome downloads/native two-tab reset. Root dependency ranges include pandas>=2.2 and numpy>=1.26; no pyproject.toml exists.

## Environment and resume point

Windows PowerShell; Node v24.18.0. `python` fails because it is a Windows Store alias; use `py -3`. Browser runner already uses bundled Playwright and installed headless Chrome. No user browser control required.

Resume: execute baseline checks, then reproduce stale independent two-tab writes and characterize visible search/status behavior. No bug is required; only reproduceable defects justify code changes.

## Characterization and route selection before repair

Environment: Python 3.13.1, pandas 2.3.1, NumPy 2.2.6, pytest 9.1.1, Node 24.18.0, bundled Playwright 1.62.1, installed Chrome 158.0.8127.38 headless; synthetic fixtures in unique temporary directories. No operational artifacts or user browser state touched.

- `py -3 -m pytest tests/test_analyst_dashboard.py tests/test_triaged_selection.py -q --tb=short`: expected existing behavior passes; actual **45 passed, 20 subtests passed**, 20.16s.
- Added browser characterization in the owned dashboard tests, then ran `py -3 -m pytest tests/test_analyst_dashboard.py -k operational_replays -q --tb=short`: expected no match searching `cerrado` before any case is reviewed; actual **1 failed**, one unreviewed row matched. Root cause: row `textContent` includes all dropdown option labels.
- Repeated that command with an executable comparison: actual `{raw:true, rendered:true, cells:false}` for whether the unreviewed row contains `cerrado`. Both `textContent` and `innerText` falsely match; explicit data-cell text plus current status does not. Select the explicit-cell route; keep source values searchable and append current status/date. Trade-off: depends on the existing `.casecell` table marker, avoids layout-dependent text extraction and a second server-rendered search index.
- Node VM scenario through `CaseStateTests._run`: external close of one entity, then local review of another; expected both saved states retained, actual **PASS**. A first inline PowerShell quoting attempt failed with Python SyntaxError before exercising code; the corrected single-quoted here-string passed. This does not establish simultaneous-write safety.

Authoritative decision evidence: [WHATWG DOM textContent definition](https://dom.spec.whatwg.org/#dom-node-textcontent), Living Standard updated 2026-11-25, defines descendant text rather than selected display values. [WHATWG HTML Web storage](https://html.spec.whatwg.org/multipage/webstorage.html), Living Standard updated 2026-11-27, provides shared browser storage and explicitly assumes no locking mechanism. The executable Chrome comparison determines the actual select behavior. Skeptical objection resolved: replacing `textContent` with `innerText` alone is insufficient. Unresolved: no transactional cross-tab or multi-user guarantee; no new infrastructure is justified by this bounded repair.

Second reproduced defect, before CSS repair: the same operational browser test reached width 390, where the table wrapper had `scrollWidth=1266`, `clientWidth=1266`, overflow auto. The shell hides overflow, so zero document overflow concealed inaccessible right-hand table columns. A second run with fonts blocked measured 1258/1258, confirming the failure is not specific to downloaded fonts. Executable temporary DOM style comparison returned `width: {scroll:1186, client:348}` and `shrink: {scroll:1186, client:348}`. Both alternatives restore local horizontal scrolling. Choose mobile `.col-table` width 100%: a single explicit container bound preserves the previous content-based vertical sizing (`flex:none`) rather than changing its flex behavior. Apply only within the existing mobile breakpoint. Primary layout reference: [CSS Flexible Box Layout §7.1.1](https://www.w3.org/TR/css-flexbox-1/#flex-initial), `flex:none` is inflexible and uses width/height for sizing. Skeptical objection resolved: a page-level overflow check alone is insufficient; test the actual scroll container and its right-hand reachability.

## Implemented machines and invariants

```mermaid
flowchart TD
    Input[Selection and retained history] --> Mode{Selection supplied?}
    Mode -->|No, default| Pending[Pending: zero profiles]
    Mode -->|No, explicit technical flag| Legacy[Nonoperational legacy quantiles]
    Mode -->|Yes| Valid{Queue contract valid?}
    Valid -->|No| Error[Reject rendering]
    Valid -->|Pending with zero IDs| Pending
    Valid -->|Ready| Ready[Exact agent order and selected history]
    Ready --> Tabs[IF only / VAE only / intersection / reviewed]
    Legacy --> Tabs
    Pending --> Tabs
    Tabs --> Filter[Search active tab using current status]
    Filter --> Modal[Open selected profile]
    Modal --> History[CSV: complete retained entity history]
    Tabs --> Export[CSV: all managed selected cases]
    Modal --> Edit[Change case status]
    Edit --> Save{localStorage writable?}
    Save -->|Yes| Persist[Persist by entity ID and pathname]
    Save -->|No| Warn[Visible warning; session export remains available]
    Persist --> Refresh[Refresh rows / modal / counts / active filter]
    Warn --> Refresh
    Storage[Matching external storage event or clear] --> Refresh
```

```mermaid
stateDiagram-v2
    [*] --> sin_revision: absent / invalid saved entry
    sin_revision --> en_revision: row or modal select
    sin_revision --> cerrado: row or modal select
    en_revision --> cerrado: select
    cerrado --> en_revision: reopen
    en_revision --> sin_revision: reset deletes entity entry
    cerrado --> sin_revision: reset deletes entity entry
```

- Case state never changes model/agent classification or selected membership. Reviewed means either `en_revision` or `cerrado`; reset removes it from reviewed immediately.
- Selected identity is the entity ID; profile ordinals may change on monthly replacement. Reload restores entity state but resets tab/search/modal presentation.
- Tab KPIs intentionally describe the whole active tab, not the search subset. Search persists across tab clicks and case/storage refreshes; all four tabs must remain clickable at tested widths.
- Exports never expand the selected queue. Pending and ready-empty expose no profiles or persisted-case downloads. History contains all retained periods, not only OOT; removed source rows cannot be recovered.
- Ready-empty and pending are distinct visible states. Legacy is explicitly technical and cannot become an operational percentile fallback.
- Browser persistence is same-browser/pathname convenience, not an audit log or multi-user system. Different paths do not share the case key; same path replacement intentionally retains state. Clearing storage resets cases. Simultaneous writes may overwrite; no transactional boundary is claimed.
- Full candidate coverage, approved evidence/policy semantics and active-run freshness are upstream publication responsibilities. Renderer checks are not independent proof that an agent result is publishable.

Rollback: reverse only the focused owned-file repair and its regression additions, preserving the preexisting storage key and data contracts. No data migration or operational artifact regeneration is needed. Lead handles release/CONTEXT/publication notes.

## Four bounded adversarial rounds

All commands use the environment above. Expected pass means observable fixture behavior, not operational detection quality or investigative correctness.

| Round | Command | Expected | Actual | Limit |
|---|---|---|---|---|
| Science/data contracts | `py -3 -m pytest tests/test_analyst_dashboard.py tests/test_triaged_selection.py -k 'OfficialScoreSelectionTests or selection or pending or ready or injection' -q --tb=short` | Exact selection/order, inclusive ties, finite raw scores, retained selected history, ready/pending isolation | 25 passed, 21 deselected, 8 subtests passed; 7.64s | Synthetic scores and local renderer contracts; upstream policy/freshness delegated |
| State/integration | `py -3 -m pytest tests/test_analyst_dashboard.py -k CaseStateTests -q --tb=short` | Review/reset KPIs, row/modal synchronization, recovery and prototype-safe IDs | 7 passed, 20 deselected, 12 subtests passed; 9.70s | VM adapter checks emitted JS but is not real DOM; browser round supplements it |
| Failures/security | `py -3 -m pytest tests/test_analyst_dashboard.py tests/test_triaged_selection.py -k 'storage or malicious or injection or non_finite or invalid or prototype' -q --tb=short` | Invalid storage and scores fail safely; escaped injection; native tab reset and real CSV bytes | 12 passed, 34 deselected, 20 subtests passed; 13.31s | Chromium only; raw CSV preserves original values and is not spreadsheet-formula neutralization |
| User flows/release | `py -3 -m pytest tests/test_analyst_dashboard.py -k operational_replays -q --tb=short` | Setup, daily changes, weekly reload, actual same-path monthly replacement, tabs/profile/CSV at 390/768/1440, pending and ready-empty | First exposed search defect, then mobile clipping defect; final **1 passed**, 26 deselected, 58.35s, page errors empty | Replay analogs, not a new production run; web fonts blocked for deterministic geometry |

`py -3 scripts/quality_gate.py`: **QUALITY PASSED (legacy debt remains)** after both focused changes. Existing `build_analyst_dashboard` stays CC 50, baseline unchanged. New Python browser test CC 2; new JavaScript search helper has one conditional and no loop branches beyond callbacks. `git diff --check -- src/reporting/analyst_dashboard.py tests/test_analyst_dashboard.py`: **PASS**. No owned selection-module defect was reproduced, so `analyst_selection.py` and `test_triaged_selection.py` remain unchanged.

Failed hypotheses retained: `innerText` alone repairs status search (rejected); page-level overflow implies reachable table columns (rejected); sequential cross-tab update loses independent edits (not reproduced). Browser comparisons, rather than extra infrastructure or broad refactoring, selected both repairs.

## Final validation and handoff

`py -3 -m pytest tests/test_analyst_dashboard.py tests/test_triaged_selection.py tests/test_triaged_dashboard.py tests/test_review_policy.py tests/test_oot_report.py -q --tb=short`: expected owned regressions and downstream publication/report behavior remain compatible; actual **81 passed, 44 subtests passed, 1 warning**, 73.24s. Warning is the existing constant-input Spearman correlation fixture in `report_content.py`, outside owned scope. This run includes the final operational browser replay and existing technical-legacy browser download check after both repairs. No tests were skipped. Final scoped diff/whitespace inspection passed.

Changed only `src/reporting/analyst_dashboard.py`, `tests/test_analyst_dashboard.py`, and this evidence file. Metadata changelog updated in touched files. Two demonstrated defects fixed: status-option false matches and clipped mobile horizontal scrolling. No selection behavior, storage key, classification, publication, training or infrastructure changes. Concurrent lead/training files observed in status were left untouched. No commits or publication performed; current remote CI is not independently refreshed by this worker.

Assumption: preserve existing entity/pathname persistence across monthly regeneration, including reopening previously managed entities. Limits: Chromium/headless and synthetic fixtures only; exact investigation policy, true concurrency, production model quality, other browsers and font rendering remain unproven. Mermaid diagrams capture implemented behavior, not a proposed shared case system. CSS source version used above is W3C Candidate Recommendation Draft 14 October 2025.

Resume point for lead: integrate these two fixes/evidence into `docs/state_machine_review_2026-11-29.md`, CONTEXT and release notes, then apply the lead's independent final CI/publication controls. No dashboard implementation work remains from this bounded review.
