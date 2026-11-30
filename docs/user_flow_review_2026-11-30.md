# User-flow walk, cross-surface consistency and second-pass interface (2026-11-30)

Data sources / inputs: main 9b5274f, synthetic panel (500 people x 13 then 14 months),
seed 42, `--quick`, Python 3.13.18, Linux, Chrome 151 via Playwright 1.62.1.
Created: 2026-11-30. Last modified: 2026-11-30.
Synthetic runs establish implementation behaviour only, not detection quality.
Builds on [state_machine_inventory.md](state_machine_inventory.md) (M01–M32); this
document adds what walking the flows end to end found, and does not repeat that inventory.

## Release and CI triage

| Item | Evidence | State |
|---|---|---|
| PRs #1–#4 | `git ls-remote` refs/pull/*, tree diff vs squash commits on main | All merged; 0 open |
| CI on main | GitHub Actions "Quality" run #23 on 9b5274f | Passed (5m18s) |
| Historical CI failures #1,#2,#9–#12 | Actions list | Superseded by later green runs on the same branches |
| Stale branches | `codex/*`, `reporte-validacion-2026-09-07` (1 unmerged docs commit, 37 behind) | Candidates for deletion by the owner; nothing to merge |
| Local gate | `python scripts/quality_gate.py --base-ref main` | Passed after ratcheting run_pipeline 196→194 |

## Flows walked

```mermaid
sequenceDiagram
    autonumber
    actor Op as Operator
    participant M as main.py
    participant A as artifacts/reports
    participant G as External agent
    participant B as build_triaged_dashboard
    actor An as Analyst (browser)
    Op->>M: setup_validator.py, then main.py --quick (first run, 8m18s)
    M->>A: Excel P95 x2, P95 package (46 cases), pending dashboard, report
    Op->>G: batches + instructions.json
    G-->>Op: 46 decisions (8 selected)
    Op->>B: cases + response + approved review policy
    B->>A: dashboard with 8 selected (2 IF, 5 IF+VAE, 1 both)
    An->>A: tabs, close case, reload (state persists)
    Op->>M: same-data rerun --reuse-trained
    M->>A: dashboard -> pending at start; same 46 entities, new case_ids
    Op->>B: replay old run response
    B-->>Op: exit 1 "package is not the current active run"
    Op->>M: new month appended, --reuse-trained
    M-->>Op: exit 1 Phase 4 "Reuse input fingerprint changed"; state stays preparing
    Op->>M: new month, retrain
```

## Cross-surface consistency (first run)

| Quantity | Report cards | Excel | Agent manifest | Dashboard | Verdict |
|---|---|---|---|---|---|
| P95 union persons | 46 | 25 IF + 25 IF+VAE, overlap 4 | case_count 46 | n/a (agent selects) | Consistent |
| OOT population | 500 | — | oot_population_count 500 | "de 500" | Consistent |
| Selected | — | — | — | 8 = 2+5+1 tabs | Consistent |
| Dashboard rule | said "únicamente P99" | — | publication_contract P95 | agent selection | **Fixed**: text |
| "Marcados (n)" | 325 for both models | — | — | — | **Fixed**: label/glossary (it is top-5% of all 6,500 rows) |
| anomaly_rate / n_anomalies | 0 / 0 while pending | — | — | pending | **Fixed**: omitted while no queue |
| OOT explanation | "último período", "decil superior" | 3 OOT months, P95+ | 3 OOT months | 3 months | **Fixed**: text |

Monthly retrain on the 14-month panel: split slid one month (OOT 2026-05..07), report
45 = 25 IF + 25 IF+VAE − 5 both, manifest 45, Excel 25/25 over the three new OOT months.
Publishing with a dictionary-less approved policy exited 1 with the remedy message; with
the dictionary it published 10 (3 + 6 + 1 tabs). CUST_000136, closed during month 1, was
re-selected and showed "alerta nueva en esta publicación" while staying closed.

The model report is a snapshot taken before the agent step: after publication it still
says "pendiente" while the dashboard shows 8 cases. That is the documented contract
(M30); the hero text says so. Excel/report files keep fixed names and carry no run_id,
so after a failed later run they still show the last successful run (see residuals).

## Implicit state machines added or sharpened by this walk

```mermaid
stateDiagram-v2
    [*] --> Trained: run with fit
    Trained --> Reused: same data and preprocessor
    Trained --> ReuseRejected: any new month (matrix fingerprint changes)
    ReuseRejected --> Trained: rerun without --reuse-trained
    note right of ReuseRejected
      active_run stays preparing, dashboard pending,
      previous Excel/report remain on disk unmarked
    end note
```

```mermaid
stateDiagram-v2
    [*] --> SinRevision
    SinRevision --> Managed: analyst sets en_revision/cerrado
    Managed --> ManagedReAlert: later publication selects the same entity (changed_at < package created)
    ManagedReAlert --> Managed: analyst changes state again
    Managed --> SinRevision: reset
```

The second machine existed implicitly: state is keyed by entity and page path, so a case
closed last month silently appeared closed on a new alert. The state is still kept
(case state is independent of the model), but the row now says
"alerta nueva en esta publicación". Replaying the same package does not re-flag, because
the anchor is the package `created` time, not the page build time.

## Second-pass filter: interface contract for an in-place addition

```mermaid
flowchart LR
    L[load_or_generate_panel] --> I[_resolve_identification_columns -> schema.identification_columns]
    I --> Z[drop_exact_zero_rows df,schema,logger,cutoff -> df,stats]
    Z -. insertion point .-> F[second-pass filter df,schema,decisions -> df,stats]
    F --> V[assumptions.validate_panel]
    V --> S[chronological_split]
    S --> P[fit_transform_panel fit on train]
    P --> IF[IF fit/score] --> ST[stack] --> VAE[VAE fit/score]
    VAE --> R[review_ids P95/P97/P99 OOT per person]
    R --> X[Excel] & AG[agent package] & C[report cards]
    K[key_columns schema] -.excluded from.-> Z & P & MV[mixed_view] & SN[sensitivity] & STAT[statistics]
```

| Contract | Value to preserve |
|---|---|
| Input `df` | Raw panel, one row per entity-period, keys `schema.entity_col`, `schema.time_col`; numeric, bool (possibly nullable), object categoricals |
| Output | Fresh index-reset frame + stats dict (before/dropped/after, reason); same columns unless a feature exclusion set is used |
| Feature exclusion | Use a separate set unioned inside `key_columns`; do not overload `identification_columns` (it drives a health check and identity semantics) |
| Side effects | OOT population, P95 cutoffs, card denominators, agent case set and dataset fingerprint all change; `--reuse-trained` must reject pass-1 models |
| Collision | Deliverable paths and `active_run.json` are fixed: a second pass needs its own namespace and a link to the pass-1 run_id, or it overwrites pass 1 and takes over publication |
| Evidence | Agent history is `retained_panel`; filtered rows disappear from agent evidence unless the package records the filter decision |

## Fixes in this change

| Finding | Root cause | Fix | Test |
|---|---|---|---|
| Report said dashboard is P99 | Text not updated when P95 agent selection replaced P99 (2026-11-29) | Corrected card text | `test_report_cards_state_the_agent_selected_p95_dashboard_contract` |
| "Marcados (n)" glossed as calibrated alerts | Label reused for the quantile split inside `unsupervised_metrics` | Relabel + glossary | Covered by report render; metric validity → modeling review |
| Pending report shows 0 anomalies | Phase 9b forces count 0, report printed it | `_report_headline_counts` omits fields | `test_report_dataset_table_omits_zero_queue_while_agent_is_pending` |
| Approved review publishes without dictionary | Gate checked approver/timestamps only | `_verified_dictionary` for approved/review | 7 parametrized cases in `test_triage_results.py` |
| `pd.NA` boolean crashes OOT scoring | `np.asarray(..., float32)` and `to_numpy(dtype=bool)` cannot hold NA | NA → NaN in `_to_float32` and `_passthrough_array` | `test_nullable_boolean.py` (fails on main) |
| Every synthetic run "completed with 1 failed health check" | Real-data identity columns cannot exist in a generated panel | Check passes on synthetic, still records missing | `test_missing_columns_fail_the_health_check_only_on_a_real_panel` |
| Closed case silently closed on a new alert | Entity-keyed browser state across publications | Re-alert marker | `test_case_closed_before_this_publication_is_flagged_as_a_new_alert` (fails on main) |
| One browser test ignored CHROME_PATH | Hard-coded Windows path | Honour CHROME_PATH | Suite run on Linux |

## Patterns considered (connection pooling, outbox, optimistic locking)

Re-checked against the flows above. There is still no shared database or broker: Optuna
uses local SQLite with NullPool, case state is per-browser localStorage, publication is a
file under an OS lock with run-id ownership. Pooling has nothing to pool; an outbox needs a
transaction that writes state and event together; optimistic locking needs a shared record
with a version. The existing equivalents are the OS lock (pessimistic, single writer),
run-id ownership (stale writers rejected, verified: replay exits 1) and atomic replace. If case
management moves to a shared backend (e.g. Dataverse), adopt ETag/version checks on case
updates and a transactional outbox for "case published/changed" events at that point.

## Residual issues and recommendations (not changed here)

1. Monthly cadence always retrains: `--reuse-trained` rejects any new month because the
   fingerprint covers the whole matrix and the preprocessor is refit on the shifted train
   window. A frozen "score-only" mode (persisted preprocessor + models, scoring only new
   OOT months, retrain on schedule or drift) is the usual practice; it needs a design
   decision about drift monitoring, so it is not implemented here.
2. After a failed run, previous Excel/report files remain at fixed paths without a run_id;
   write run_id into each workbook (metadata sheet) and the report header.
3. A rerun takes the dashboard down until a new agent response is validated, even when
   the candidate set is identical (verified: same 46 entities). Consider archiving the
   last published page per run_id for read-only access.
4. Dashboard tab and badge text say "IF+VAE" even when `stack_iforest_into_vae=false`.
5. Sensitivity "null" scenario for `is_digital_active` yields non-finite VAE scores and is
   skipped with a warning; the production path handles NaN booleans (tested), so the cause
   is in the sensitivity perturbation route. Not root-caused yet.
6. VAE trials 1, 2 and 4 had 0 active latent units (posterior collapse) in the quick run;
   handed to the modeling review.

## Red-team rounds on this change

1. Science/data contracts: NA handling only turns NA into NaN; non-null booleans keep 0/1;
   old pickled pipelines call the same function name, so the reuse fingerprint is unchanged.
2. State/integration: re-alert anchor uses package `created`, so idempotent replays do not
   re-flag (initial build-time anchor would have; changed before merge). Headline fields
   are omitted, not zeroed; hero still reports pending/unavailable.
3. Failures/security: `PUBLISHED_AT` is JSON-escaped; invalid dates disable the flag;
   dictionary gate needs literal `true` and rejects blank/DRAFT versions.
4. User flows/release: existing approved/review policies without a dictionary are now
   rejected with a remedy message. This is intended by AGENTS.md but operators must
   add `variable_dictionary` before their next publication.
