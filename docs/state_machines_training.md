# Training state machine review

Data sources / inputs: main.py; configs/pipeline.yaml; src/data/loader.py;
src/evaluation/splits.py; src/models/*.py; src/utils/reuse_contract.py;
src/evaluation/model_acceptance.py; focused tests; requirements.txt; local runtime.
Created: 2026-11-29
Last modified: 2026-11-29
Changelog: 2026-11-29 — inventory and executable characterization of training states.

Owner: Banach. Shared ledger: docs/state_machine_review_2026-11-29.md (lead owned).
Scope: data source/split/mode, training/tuning/checkpoints/reuse/health/Optuna.
Exclude dashboard/publication. No commits. No model changes before reproducing and
coordinating findings with lead. Other workers' changes must remain untouched.

## Plan and resume point

1. Inventory source, temporal/entity boundaries and training persistence.
2. Execute focused existing tests and temporary counterexamples; compare retaining
   current behavior, a local state guard, and broader redesign before any fix.
3. Report reproduced defects to lead before implementation. No broad redesign.
4. Four bounded rounds: science/data; state/integration; failures/security;
   training operator/release flow. Run quality gate; document limits and recovery.

Initial observation: only the lead's ledger was untracked at start. User reports
main CI 620 passed and no open PRs; remote CI has not been independently queried.
Historical pandas dtype failure is out of scope/already fixed per lead.
The `python` command resolves to Windows Store alias and cannot execute Python;
`py -0p` identifies Python313/python.exe. Use `py -3.13` for equivalent checks.
Resume: run runtime inventory, focused tests and temporary recovery/identity probes.

## Initial state inventory

| Machine | Stack | States / transitions | Invariants / recovery |
|---|---|---|---|
| Source | src/data/loader.py; main.py phase 2 | path missing -> generate synthetic + provenance; existing -> read + infer schema/marker; synthetic -> development model/study paths | Real and synthetic model/YAML/study destinations differ. Assumption gate rejects invalid panel before preprocessing. Inspect marker/content drift separately. |
| Split | src/evaluation/splits.py; main.py phases 3a/4/5 | validate panel -> reserve trailing OOT -> shrink val/test if needed -> fit preprocessing on train -> verify masks after transform | train < val < test < OOT; no test/OOT in X_in; rows remain aligned. Entity overlap across months is intended forecasting, not unseen-entity validation. IF entity-blocked fallback applies only without temporal mask. |
| Mode | main.py PipelineConfig and CLI | tune / no-tune / reuse; best-params aliases reuse | CLI reuse forces tune=False. Direct config overlap needs characterization. Synthetic training must not contaminate real model state. |
| IF | src/models/iforest.py | unfitted -> study/create/resume -> optimize -> selection/replication -> refit -> saved; no-tune -> fit; reuse -> loaded | All objective fit/evaluation indices partition X_in. Labels only held-out and sufficient; otherwise visible unsupervised fallback. Completed trials budget resume. No COMPLETE -> fail. |
| VAE | src/models/vae.py; mixed_vae.py | prepared -> fresh/resumed -> epoch train/evaluate -> best + latest checkpoint -> plateau/budget -> restore best -> fitted -> save/load | Compatibility includes matrix/split/config/architecture; incompatible pairs quarantined. Epoch writes atomic individually, not pair transaction. Resume restores optimizer/RNG/counters. |
| Optuna | both tuners; _optuna_storage.py; _tuning_stop.py | WAITING -> RUNNING -> COMPLETE/FAIL; previous RUNNING -> FAIL on entry; remaining budget -> optimize or skip -> refit | Fingerprint-derived study names isolate comparable trials unless explicit study_tag overrides. SQLite NullPool. Single-process ownership assumption: no liveness/heartbeat check before failing RUNNING trials. |
| Reuse | src/utils/reuse_contract.py; main.py phase 4/7 | missing/invalid/drift -> retrain error; matching matrix/features/preprocessor + hashes -> load | Manifest atomic replacement; both detectors required. Reuse does no fitting. Training contract saved after health acceptance. |
| Health | vae.py collapse_verdict; main.py phase 7; model_acceptance.py | measure -> ok/warning/critical; exception -> empty verdict; critical collapse -> raise | Measurement and acceptance separate. Full X_vae used for diagnostics (includes holdouts); scope/optional-diagnostic policy needs lead decision. No publication work in this review. |

## Alternatives before implementation

Retain behavior if characterization establishes intentional semantics. Prefer a
small compatibility/identity guard for a reproduced state defect: preserves model
architecture and scientific partitioning. Broad checkpoint transaction systems,
parallel database coordination or model redesign are rejected without demonstrated
need. Trade-offs and executable evidence will be added per finding.

```mermaid
flowchart TD
    A[Load or generate panel] --> B[Infer source and validate assumptions]
    B --> C[Chronological train val test OOT]
    C --> D[Fit preprocessing on train]
    D --> E{Mode}
    E -->|reuse| F[Validate input and model hashes]
    F --> G[Load compatible detectors]
    E -->|tune| H[Create or resume fingerprinted studies]
    H --> I[Train on train and select on val]
    I --> J[Select and refit detectors]
    E -->|no tune| K[Fit detectors with temporal validation]
    J --> L[VAE latest and best checkpoints]
    K --> L
    L --> M[Restore best weights]
    M --> N[Measure latent health]
    G --> N
    N --> O{Critical collapse}
    O -->|yes| P[Fail acceptance]
    O -->|no| Q[Save training reuse contract]
```

## Reproduced findings for lead coordination (implementation not started)

### T1 — IF Optuna identity omits supervised metric and random seed (high)

Location: src/models/iforest.py::tune_iforest, fingerprint_extra near line 945.
`objective_name` is `supervised(labels)` for both PR-AUC and ROC-AUC; neither
`metric_name` nor `random_state` enters this identity when an explicit temporal
mask fixes the split. Existing COMPLETE trials can satisfy the new request's
budget, preventing any evaluation of the newly requested metric/seed.

Executed against temporary SQLite, 80x4 normal matrix (NumPy generator seed 17),
60 train and 20 val rows, alternating 0/1 labels, one trial, selection_top_k=0:

| Request | Study | Completed trials | Returned best value |
|---|---|---|---|
| pr_auc, seed 1 | iforest_a2cc1b92f3 | 1 | 0.48856860760498527 |
| roc_auc, seed 1 | iforest_a2cc1b92f3 | 1 | 0.48856860760498527 |
| pr_auc, seed 99 | iforest_a2cc1b92f3 | 1 | 0.48856860760498527 |

Independent oracle: fit the trial's forest on the 60 train rows, score only the
20 val rows, call sklearn.metrics.average_precision_score and roc_auc_score.
Actual values: AP=0.48856860760498527; ROC-AUC=0.38. Thus the resumed ROC request
reports the previous metric's value, not the requested metric. No test/OOT data
were used. Defaults still enforce 300 trees despite passing n_estimators=4.

Scope/limit: reproduced through supported tuner API; main currently uses its
default metric, but changing main's seed also traverses this identity path.
Callable objective identity also deserves an explicit policy before a fix;
this pass has not demonstrated arbitrary callback equivalence or fingerprinting.
An explicit study_tag intentionally bypasses automatic identity and is not itself
reported as a defect.

Routes compared: (a) keep current identity: the executable collision fails the
objective invariant; (b) include effective supervised metric and seed: an
executable `_study_fingerprint` spike with added metric/seed produces three
separate identities b9e293732e / 1b952cb5ea / 7d6b3d9ceb; (c) random study name:
would prevent legitimate resume, so reject. Prefer (b), after agreeing callback
identity semantics. Trade-off: old studies no longer automatically resume under
new identities; preserve them as historical evidence, never rewrite old values.

### T2 — VAE best checkpoint bypasses run compatibility (high, recovery)

Location: src/models/vae.py::VAEDetector._restore_best near line 1009.
The latest checkpoint is checked against full training identity; the best file
is loaded by matching tensor shapes only. Train A(seed=1,X) and B(seed=2,X+5),
copy B/best_model.pth into A's directory, resume A at its completed 2-epoch
budget. Actual: result retains A.data_fingerprint_, but its scores exactly equal
B's scores and differ from A's scores. A mixed checkpoint pair silently becomes
a fitted model with contradictory provenance. This is controlled local artifact
replacement, not a demonstrated spontaneous crash occurrence or remote exploit.
The outer reuse SHA-256 manifest does not protect this intermediate fit path.

Routes compared: (a) current shape-only load: counterexample returns foreign
weights; (b) check existing `_checkpoint_compatible(best)` before mutation:
executed spike returns False for the foreign payload; (c) introduce checkpoint
transactions/shared DB: unnecessary for this isolated identity guard. Prefer
(b), with an explicit phase/cause/remedy error (or an agreed fresh restart),
not a warning that silently returns a latest model represented as best. A fix
must also handle missing/corrupt best files and same-run early-stop recovery.
No implementation has been selected on the lead's behalf.

### Coordination status

Findings persisted here before any model edits. The app messaging tool rejected
sending to this session's native ancestor and suggested native collaboration or
final handoff; no native collaboration tool is exposed in this worker. Therefore
model code and focused tests remain unchanged pending lead coordination. This is
an assigned coordination constraint, not an approval request to the end user.

## Executable counterexample command

From repository root in PowerShell, pipe the following Python block using
`@' ... '@ | py -3.13 -`. All files are inside TemporaryDirectory; no real data.

```python
import tempfile, pathlib, shutil
import numpy as np
from src.models.iforest import tune_iforest
from src.models.vae import VAEDetector
X = np.random.default_rng(17).normal(size=(80, 4)).astype('float32')
vm = np.arange(80) >= 60
y = np.tile([0., 1.], 40)
with tempfile.TemporaryDirectory() as tmp:
    p = pathlib.Path(tmp)
    kw = dict(X=X, y=y, valid_mask=vm, n_trials=1, n_estimators=4,
              max_samples_range=(16, 32), selection_top_k=0,
              early_stopping_patience=None, min_eval_positives=1,
              storage='sqlite:///' + (p/'if.db').as_posix(),
              best_params_path=str(p/'if.yaml'), model_out=str(p/'if.joblib'))
    a = tune_iforest(objective_metric='pr_auc', random_state=1, **kw)
    b = tune_iforest(objective_metric='roc_auc', random_state=1, **kw)
    c = tune_iforest(objective_metric='pr_auc', random_state=99, **kw)
    print([(s.study_name, len(s.trials), s.best_value) for s in (a, b, c)])
    base = dict(latent_dim=3, hidden_dim=8, n_layers=1, batch_size=64,
                epochs=2, device='cpu')
    a = VAEDetector(random_state=1, **base).fit(
        X, valid_mask=vm, checkpoint_dir=str(p/'a'))
    b = VAEDetector(random_state=2, **base).fit(
        X+5, valid_mask=vm, checkpoint_dir=str(p/'b'))
    shutil.copyfile(p/'b'/'best_model.pth', p/'a'/'best_model.pth')
    r = VAEDetector(random_state=1, **base).fit(
        X, valid_mask=vm, checkpoint_dir=str(p/'a'))
    print(r.data_fingerprint_ == a.data_fingerprint_,
          np.allclose(r.score_samples(X), b.score_samples(X)),
          np.allclose(r.score_samples(X), a.score_samples(X)))
```

Expected: different IF study identities; foreign best rejected or clearly
restarted before producing an accepted result. Actual: same IF study identity;
VAE prints True/True/False. Exit 0 indicates characterization ran successfully,
not that the observed behavior meets the invariant.

## Runtime and validation evidence

Environment: Windows/PowerShell, cwd C:/Users/Marco/Documents/Proyectos/Modelo-v0.1;
Python 3.13.1 MSC v.1942 AMD64; executable
C:/Users/Marco/AppData/Local/Programs/Python/Python313/python.exe.
NumPy 2.2.6, pandas 2.3.1, torch 2.9.1, Optuna 4.9.0, sklearn 1.7.2,
SQLAlchemy 2.0.51, pytest 9.1.1. CPU for VAE counterexamples.

| Command / check | Expected | Actual | Limits |
|---|---|---|---|
| `py -0p` and `py -3.13 -c` runtime metadata | Working interpreter and exact versions | Installed Python313 and versions above | `python` alias failed; use launcher equivalent |
| Counterexample block above | Objective/run identity preserved | T1/T2 reproduced; process exit 0 | Synthetic behavior, not detection quality or real incident frequency |
| Independent metric oracle / identity spike via stdin | Requested metrics differ; identity-input guard separates requests | AP=0.48856860760498527, ROC=0.38; 3 distinct guard identities | Spike is a candidate route, not integrated fix |
| 42 chronological split geometry probes via stdin | Exhaustive masks, each block nonempty, strict time order | Passed: periods 4..17; (val,test)=(1,1),(2,3),(8,8); OOT=1 | Does not prove arbitrary types/counts |
| Missing-period assumption probe via stdin | Reject NaT before split | TemporalSplitAssumptionError | Standalone split assigns unrecognized times by complement; pipeline gate is essential |
| Existing compatibility predicate applied to foreign best | False before loading weights | False | Existing restore path does not call this predicate |
| `py -3.13 -m pytest tests/test_schema_inference.py tests/test_zero_row_filter.py tests/test_identification_columns.py -q` | Source/identity contracts pass | 20 passed in 3.01s | Focused synthetic/unit coverage |
| `py -3.13 scripts/quality_gate.py` | No ratchet increase/new CC>10 | QUALITY PASSED; 93 legacy functions >10 | Legacy debt remains; no baseline changed |

The first exploratory `rg` command accidentally used PowerShell's `-ErrorAction`
as an rg argument and failed to parse; corrected by inventorying existing files.
No conclusion depends on that failed search.

## Bounded adversarial rounds and rejected hypotheses

1. Science/data: 42 chronological mask/order checks and 20 source/identity tests;
   NaT rejected by validate_panel. Hypothesis that short-panel shrinking overlaps
   test and OOT was refuted in the checked range. Same people across time is
   expected deployment forecasting, not an unseen-person performance claim.
2. State/integration: T1/T2 controlled probes plus guard route spikes. Both defects
   reproduced. Broad integration closure awaits lead-coordinated fixes and reruns.
3. Failures/security: focused reuse and architecture tests running in the recorded
   suite (completion recorded below). Trust boundary: torch weights_only=False and
   joblib load accept trusted local files; no untrusted executable payload was run.
   Concurrent Optuna callers are outside the actual single-run ownership contract;
   RUNNING-to-FAIL cleanup has no lease and must not be sold as multiworker safety.
4. Training operator/release: existing CLI mode tests in the same recorded suite;
   quality gate passed. No remote release, operational artifact or browser review.

These are worker-scoped bounded checks; they do not replace the lead's later
cross-worker four-round review or CI validation after any fix.

## Remaining invariants and operating recovery

- IF trials fit train only; deployed IF refits train+val after selection. VAE keeps
  temporal validation for best-epoch selection. A separate train-only forest feeds
  stacking; scaler/vocabularies fit train only. Test/OOT must never select params.
- Main catches tuner errors and fits documented defaults, recording warning-level
  tuning completion status. A stale YAML does not supply fallback params.
- VAE schedule is capped at 15 epochs, KL warmup 3, patience 3, relative delta .005.
  Epoch budget and patience are intentionally not checkpoint-identity dimensions;
  changing data/config/architecture quarantines both checkpoint files.
- Latest and best saves use temporary file plus atomic replacement individually.
  Restoring compatible latest also restores optimizer, CPU torch/NumPy RNG and
  patience counters. CUDA RNG replay was not exercised; this is not a bitwise GPU
  replay guarantee. Interrupted RUNNING Optuna trials are failed and replaced,
  not resumed with the same trial number, despite per-trial checkpoint capability.
- Empty configured identity lists are valid; excluded structural/identity fields
  do not become model features. Duplicate entity/time rows and non-finite model
  matrices are blocked in main's gates. Standalone detector APIs differ in their
  raw-input guards; do not assume those gates exist outside main.
- Health measurement main.py uses full X_vae, including holdouts, while tuning
  health uses X_in. This may affect acceptance cohort semantics; documented as a
  policy/science limit for lead, not a measured tuning leakage incident. Diagnostic
  exceptions leave an empty verdict which acceptance tolerates; optional status
  semantics need explicit policy rather than an uncoordinated scope expansion.
- Recovery for T1 now: isolate new metric/seed requests in separate storage/name
  or a deliberate unique study_tag; preserve historical databases. Do not mix old
  objective values. T2 now: do not assemble mixed checkpoint pairs; isolate or
  quarantine the whole affected directory and retrain from trusted inputs.
- Rollback: this pass changes only this review file; no model rollback is needed.
  Future identity guard rollout must retain old artifacts and explain changed
  resume behavior. No complexity baseline, model architecture or thresholds changed.

## Primary evidence and applicable versions

- [Optuna 4.9.0 create_study](https://optuna.readthedocs.io/en/v4.9.0/reference/generated/optuna.create_study.html):
  load_if_exists returns the existing study on name collision; it does not
  validate application objective semantics. T1 is the application identity bug.
- [Optuna 4.9.0 RDB resume](https://optuna.readthedocs.io/en/v4.9.0/tutorial/20_recipes/001_rdb.html):
  persistent studies reopen by name/storage. Persisted sampler replay requires
  its own handling; a DB alone does not establish identical suggestion replay.
- [PyTorch 2.9 serialization](https://docs.pytorch.org/docs/2.9/notes/serialization.html):
  state_dict loading restores module state; run/data identity is an application
  responsibility. weights_only=False is appropriate only for trusted checkpoints.
- [scikit-learn 1.7.2 cross-validation](https://scikit-learn.org/1.7/modules/cross_validation.html#time-series-split):
  time-aware validation protects forecasting estimates. Entity-disjoint and
  time-disjoint splits answer different questions; preserve the intended boundary.

A skeptical domain expert should reject treating these unit probes as proof of
operational anomaly detection quality, calibration, or absence of all leakage.
No real dataset fitting, performance claim, infrastructure addition or publication
claim is made. CONTEXT/release-note integration remains lead owned to avoid edits
outside the assigned file ownership; this document is the handoff source.

## Final handoff boundary

Lead update received: lead owns main.py, observability.py, publication_state.py,
triaged_dashboard.py and publication/run-lifecycle tests. This worker will not
edit or revalidate their publication/terminal fixes. Current checks may overlap
in wall-clock time with their changes; they establish this worker's bounded
training observations, not validation of a frozen final release tree.

Model implementation remains deferred to lead coordination on T1/T2. Do not
interpret this review document as approval to publish a trained model. Final
resume point: agree the two small guards, then add focused regression tests,
rerun affected model checks/quality ratchet, and integrate into the lead ledger,
CONTEXT and release notes under the lead's file ownership. No commits created.

## Completed validation and handoff

`py -3.13 -m pytest tests/test_tuning_vae.py tests/test_tuning_iforest.py tests/test_reuse_contract.py tests/test_mixed_vae.py -q`
finished with **116 passed, 12 subtests passed in 298.20s**, exit 0. Expected:
existing training/recovery/reuse/architecture/CLI regressions pass. Actual: pass.
Limits: these existing tests do not cover T1/T2; the independent counterexamples
above establish those defects despite the green suite. Round 3 reuse corruption,
missing files/manifests, feature/preprocessor drift and architecture cases pass;
round 4 CLI training-mode cases pass. No additional model behavior fix or new test
was introduced in this review.

Final document check: `py -3.13 -c` verified Mermaid presence and no trailing
whitespace; passed. `git diff --check` exited 0 (other workers' tracked changes
were present). Scoped `git status --short -- docs/state_machines_training.md
src/models tests/test_tuning_vae.py tests/test_tuning_iforest.py
tests/test_reuse_contract.py tests/test_mixed_vae.py` showed only this new doc.
No model/test ownership conflict, baseline change or commit from this worker.

Inventory/review complete; T1/T2 remain open for lead-coordinated fixes.
Initial resume instructions above are historical; resume from the handoff boundary.

## Approved implementation pass — 2026-11-29

Lead approved scoped T1/T2 fixes in iforest.py/vae.py and focused tests. New
regressions retained in tests/test_training_provenance.py before implementation.
Selected routes: deterministic IF study suffix includes version, metric, seed and
configuration even when a study_tag is provided; tagged legacy studies remain
historical. VAE latest checkpoints store SHA-256 of the exact best file, and both
files carry checkpoint version 2. Restore validates digest and full compatibility
before loading into a candidate model. Invalid/missing/corrupt best fails with a
retrain remedy; legacy latest pairs follow existing quarantine-and-retrain design.
Trade-offs: one-time restart of old checkpoint pairs and new study names; one
best-file hash per latest save/restore. No imported helper signature changes,
model/search algorithm changes or data-boundary changes. Broad transactions/DB
coordination rejected as unnecessary. Callable objective closure identity is not
made verifiable by string metric identity; callers remain responsible for explicit
study separation when changing custom behavior (existing scope limit).

Primary basis remains Optuna 4.9.0 create_study (application identity required on
name reuse) and PyTorch 2.9 serialization (state_dict shape compatibility does not
validate training provenance), linked above. Full downstream tests remain lead
owned. Four bounded rounds will cover metric/scientific boundaries, resume/pair
integration, artifact corruption, and training operator recovery/quality ratchet.

## Scoped fixes completed — final implementation handoff

This section supersedes the earlier review-only resume point. T1/T2 are fixed in
src/models/iforest.py and src/models/vae.py; independent regressions are retained
in tests/test_training_provenance.py. No imported helper signatures changed.
No main/publication/observability/acceptance/dashboard files were edited here.
Other workers' simultaneous changes were preserved. No commits.

IF now includes identity=v2, requested built-in metric and seed in the existing
complete data/split/objective/search fingerprint. `study_tag` is an optional name
label followed by that fingerprint, so it cannot bypass changed configuration.
Old named studies are preserved and no longer selected automatically. Same exact
configuration reuses its completed trial (checked via original trial timestamp).
Aliases such as pr_auc/average_precision can create separate safe studies; this
conservative isolation avoids changing metric evaluation or the search algorithm.
Custom callable state is not automatically fingerprinted; changing a custom
objective still requires a new study_tag/name/storage. No callable identity API
was added in this scoped built-in metric/seed fix.

VAE checkpoint format 2 records an actual SHA-256 of the best file in each latest
checkpoint. Best saves update the in-memory digest; latest saves bind that digest.
Resume restores the expected digest. Best restore verifies exact file bytes,
expected config/matrix/split/architecture and best epoch/objective before loading.
Weights load into a candidate network before replacing the live model, preventing
partial mutation on a tensor-shape failure. Candidate construction preserves CPU
RNG via torch.random.fork_rng(devices=[]), retaining the existing CPU trajectory.
Malformed/missing/foreign best raises RuntimeError with phase, cause and retrain
remedy; the pair remains available for investigation. Legacy latest pairs lack
format 2 and follow the existing quarantine/fresh-training route. Detector save/
load format and model/search algorithms are unchanged; no OOT tuning was added.

### Retained failing characterization and corrected test-harness hypotheses

Before model edits:
`py -3.13 -m pytest tests/test_training_provenance.py -q --tb=short`
returned exit 1: 12 failed (including subtest reports), 1 passed, 1 error in
18.80s. Numeric metric/seed/legacy-study assertions failed and old restore accepted
foreign or absent best files. The additional teardown error was an independently
created Optuna test storage retaining a SQLite pooled connection on Windows;
fixture now constructs RDBStorage with SQLAlchemy NullPool, matching existing
project storage ownership without changing production storage code.

First implementation check of the original eight tests: 8 passed, 5 subtests
passed in 22.23s. Expanded corruption checks initially reported 1 failed, 4 passed,
7 subtests in 10.94s: production correctly raised a multiline tensor-shape error
with recovery remedy, but the test regex did not span newlines. Corrected the test
regex with DOTALL; no production behavior was loosened. Affected checks reran green.

### Four bounded adversarial rounds after implementation

Same Windows/Python 3.13.1/CPU and package environment recorded above. Commands run
from repository root; matrices are seeded synthetic train/validation inputs only.

| Round | Command | Expected | Actual | Limits |
|---|---|---|---|---|
| 1 science/data | `py -3.13 -m pytest tests/test_training_provenance.py::StudyProvenanceTests tests/test_tuning_iforest.py::TestBlockedSplit tests/test_tuning_iforest.py::TestObjectiveModes -q --tb=short` | Independent AP/ROC/seed oracle agrees; stale study isolated; entity/time fallback contracts hold | 12 passed in 78.99s | Fixed small matrix validates behavior, not operational quality |
| 2 state/integration | `py -3.13 -m pytest tests/test_tuning_vae.py::TestCheckpointResume tests/test_mixed_vae.py::TestCheckpoints tests/test_training_provenance.py::BestCheckpointProvenanceTests::test_exact_pair_replays_weights_and_persists_a_real_file_digest tests/test_training_provenance.py::BestCheckpointProvenanceTests::test_legacy_pair_is_preserved_and_retrained_instead_of_unsafe_resume -q --tb=short` | Exact CPU resume, architecture separation, real file digest and retained legacy quarantine | 13 passed in 17.09s | CPU only; concurrent/GPU replay not established |
| 3 failures/security | `py -3.13 -m pytest tests/test_training_provenance.py::BestCheckpointProvenanceTests -k 'not exact_pair and not legacy_pair' -q --tb=short` | Genuine foreign matrix/split weights, incompatible provenance, missing/corrupt files, wrong epoch/tensor shape rejected before live weight mutation | 5 passed, 7 subtests passed, 2 deselected in 10.18s | Trusted local files; deliberately rebinding test digest exercises metadata checks independently; no authenticity claim against an attacker controlling both files |
| 4 operator/release | `py -3.13 -m pytest tests/test_tuning_iforest.py::TestPipelineConfigWiring tests/test_tuning_iforest.py::TestReuseAndSuiteFlags tests/test_tuning_vae.py::TestPersistedSchedule -q --tb=short` | CLI modes, fixed schedule and detector save/load unchanged | 11 passed in 9.52s | Training operator paths only; lead owns full downstream/release validation |

Total across the four scoped rounds: **41 passed, 7 subtests passed**. Tests compare
requested metric values against a separately fitted sklearn IsolationForest and
sklearn metrics, not just hashes. VAE tests deserialize actual tensors, compare
latest/live weights exactly, show genuine foreign scores differ, and substitute
real matrix/split training artifacts. Independently computed hashlib.sha256 over
file bytes checks the stored digest; deliberately rewritten digest plus foreign
config proves compatibility checks are not merely the same hash assertion.

`py -3.13 scripts/quality_gate.py --base-ref HEAD` -> QUALITY PASSED. Baseline stays
93 legacy exceptions. Scoped AST/Radon comparison to HEAD: tune_iforest unchanged
CC=53, VAEDetector.fit unchanged CC=32; _checkpoint_compatible 4->7, _save_state 1->2,
_restore_best 3->2; new _verified_best_checkpoint CC=5, _checkpoint_sha256 CC=2;
all new test functions CC<=2. No legacy exception increased or baseline edited.
`git diff --check -- src/models/iforest.py src/models/vae.py` -> exit 0.

### Updated recovery flow

```mermaid
flowchart TD
    A[Prepare expected config and input identity] --> B{Compatible format 2 latest}
    B -->|legacy or incompatible| C[Quarantine existing pair]
    C --> D[Train fresh with unchanged algorithm]
    B -->|yes| E[Restore latest state and expected best digest]
    E --> F[Continue remaining epochs if needed]
    D --> G[Write best then hash its bytes]
    F --> G
    G --> H[Write latest with best digest]
    H --> I[Validate best bytes config data split architecture epoch]
    E -->|budget complete| I
    I -->|invalid or missing| J[Fail with cause and retrain remedy]
    I -->|valid| K[Load candidate weights]
    K -->|shape error| J
    K -->|valid| L[Replace model and return matching provenance]
```

Recovery/rollback: do not rename old studies into the new identity. Keep them as
historical evidence. For invalid best pairs, retrain with resume=False in a fresh
checkpoint directory and preserve evidence. Legacy pairs retrain automatically
through quarantine. Rolling back code also removes format-2 pair enforcement;
keep validated artifacts separate and revalidate before operational use. This is
not an infrastructure/algorithm migration or a release authorization.

Residual limits: callable identity remains caller supplied; whole-file digest is
integrity pairing, not authentication; atomic latest/best files remain separate
writes, and an interrupted pair may require retraining. GPU/concurrent reproducible
resume is unproven. Full downstream tests, final CI, CONTEXT and release-note
integration belong to lead; no pending worker implementation step remains.

## Frozen worker handoff and source-only health review

2026-11-29: Lead approved T1/T2 review and reported 20 acceptance tests passing.
This worker reviewed the actual model_acceptance.py, its focused acceptance tests
and main.py wiring without editing those files or rerunning lead-owned tests.
Source-only AST check via `@' ... '@ | py -3.13 -` verified exactly one main call
`measure_training_health(vae_detector, X_vae, in_mask)`, `in_mask = train_mask |
val_mask`, and `detector.latent_diagnostics(matrix[mask])` in the helper. Expected:
only in-time rows reach the acceptance measurement. Actual: check passed, exit 0.
Same environment as above; static wiring confirmation is not runtime validation.

Scientific assessment: no blocking objection to the implemented cohort choice.
Acceptance is a model decision, so using the already-spent train/validation
cohort preserves test/OOT independence. It does not constitute independent
out-of-sample evidence of anomaly detection quality. The helper checks mask shape,
boolean type and at least two rows, then measurement presence/finiteness and basic
latent dimensions. Measurement/validation failures occur before verdict assignment
in main, leaving an empty verdict that require_acceptable_health rejects. Critical
verdicts reject too. The cohort change and stricter availability guard do not alter
VAE loss, optimizer, fitted weights, tuning space or collapse thresholds. The
minimum-row check is a numerical guard, not a claim of statistical adequacy.
These points resolve the earlier all-row health-cohort concern in this document;
the user's reported 20-test result remains lead evidence rather than a new worker
runtime claim. No additional acceptance/science scope was opened.

Enforced identity trade-off: IF study_tag no longer overrides semantic identity;
even the same operator tag receives a different name when metric/seed/data/split
contract changes. Existing tagged study names therefore do not reopen directly;
retain their historical evidence and permit the new compatible study to run.
A caller-supplied custom metric callback still has opaque code/closure/external
state: this patch does not automatically identify that state. Such callers must
change study_tag/name/storage when changing callback behavior. No new helper API
or claim of complete custom-objective fingerprinting was introduced.

Worker implementation and documentation are now finished. Stop worker edits here
so lead can run full-root and reuse validation against a frozen final tree. Owned
handoff files remain iforest.py, vae.py, tests/test_training_provenance.py and this
document. No further source/test edits, model redesign, additional review scope or
commits are pending from this worker. Full-root/reuse/CI/release integration remains
lead owned.
