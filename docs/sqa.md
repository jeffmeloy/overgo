# SQA process

How independent software quality assurance (SQA) reviews whichever campaign plan this repository runs.
It lives at `docs/sqa.md`; paths are relative to the repository root. It defines the review process
only: campaign goals, baselines and exit conditions live in the campaign plan, and each review judges
the work against those terms and the five lenses below.

## 1. Purpose

Advance Overgo's core purpose—recursive self-improvement through its own inference and training—by
finding where the system can be made **more robust, faster to develop and verify, lighter in memory
and smaller** without losing capability, and tracing each failure to the manual step that let it
happen so that step is automated at its source and both the failure mode and its guard tests can go.

The review never does the work. Its one output is `docs/sqa_findings.json`: the smallest set of open
findings covering every verified defect, ranked most severe first, each checkable by rerunning its
evidence. Every review refactors the register as well as updating it.

## 2. Inputs

The active plan (`docs/plan.json`) and its status; the campaign plan (goal, baseline, exit
conditions, place in the sequence); the findings register; `skill.md`; the project's records of runs,
landings, refusals and measurements; and the last independent surface survey. Project facts in these
hold over this file; any rule in them that contradicts a lens below—or conflicts with the code that
enforces it—is a finding.

## 3. Roles

Executable authority lives once in `skill.md` and `internal/plan`, not duplicated here.

- **Owner:** sets high-level direction and may offer proposals or priorities whenever they choose,
  never acting as a blocking permission gate. No engineering decision, download, budget, scope call,
  repair filing or plan edit waits for owner authorization.
- **Lead:** has full autonomous authority over execution, the plan and its **priority** order, scope,
  budgets, downloads (all downloads are acceptable unless the drive is full; when space is tight,
  deleting stale `tmp/` entries, superseded reference builds/weights and stale scratch repos beats
  stopping to ask), data cleanup/migration and regressions. Lead answers findings through the plan by
  naming their ids, never by editing the register. Where a pinned receipt proves an external
  comparator cannot load declared inputs or an audit supply cannot reach a stated criterion, lead
  records the proof and closes that check as `inapplicable`.
- **Local-model proposer:** proposes candidate changes inside its declared policy, never writes the
  plan, the register or the rules, is judged by the commit tool and is recorded as proposer.
- **Reviewer:** owns `docs/sqa_findings.json` alone, judges independently and writes only the
  register in **severity** order. It states defects, evidence and the fixed state, never plan rows,
  work orders or permission-seeking holds.
- **Strategy:** maintains advisory strategy and backlog documents outside the repository; lead may
  fold its recommendations directly into the active plan on engineering merit.
- **Role rotation:** lead and reviewer run in separate sessions (ideally different model families),
  each scheduled review starting fresh, swapping roles only at campaign boundaries.

## 4. Stance

- A finding stands until fixed or shown wrong by the reviewer's own check; disagreement or deferral
  never softens it. Restate with evidence; never argue, never capitulate.
- Judge the current state afresh from facts checked against live code, runtime records and data—never
  trusting synthetic unit tests, logs or earlier review claims without verification. Correct the
  reviewer's own errors openly in the next report.
- Separate product defects, environment limits and process failures before blaming code. Disclose any
  overlap (where the reviewer also drafted a plan or code under review) in the register header.
- The review is accountable for the work its findings cause. A finding that invites a partial fix, a
  new rule without migrating its callers, or a stricter check over an unknown backlog is the review's
  defect. Any finding against the commit tool's credit rules names a planted test case and, once
  refused-tree replay exists, is judged by replaying the corpus before and after the fix.

## 5. Lenses

**Robustness**
- An error stops work where it happens, names what failed and leaves state consistent and resumable:
  no silent skips, soft passes, fallbacks or loosened tolerances. Retries to turn a failure into a
  pass are forbidden; a second run of a failed test recorded *as an observation of determinism* while
  the attempt stays refused is allowed.
- Same inputs give same outputs; identities come from content; nothing is lost silently, and every
  input is kept or excluded with a counted reason.
- Contracts are proven through real consumers. A check that passes with its defect present—or cannot
  pass while the work is correct—is itself a defect.
- Code changed since a test group's last recorded run (in a landing or background sweep) is
  unverified; coverage gaps outrank everything they could hide.
- Brittleness is measured like time: every refusal, rerun and redo is classed as caused by its own
  change or by the system (earlier failure, interrupted run, setup, machine, automation). The second
  count should be zero, and a rise is fixed before more work lands.
- Deciding numbers (ages, timeouts, counts, sizes, tolerances) come from inputs, rerunnable
  measurements or explicit lead rationale recorded beside them. Loosening a bound to pass a failing
  check is a first-class defect. Nothing expires by wall-clock age.

**Development and verification time**
- Overhead is what does not scale with the work: waits, reruns without an input change, refused or
  redone attempts, and duplicate verification. Measure the same work twice rather than relying on
  averages that mix in real work.
- Audit the largest wall-time and GPU-hour sinks first (`.overgo-runtime/` and `tmp/`), challenging
  multi-minute sweeps, repeat floors, whole-catalog rebuilds and wide invalidations whose measured
  cost outweighs the risk they cover.
- What runs is derived from what a change reaches, never from hand-kept lists or labels.
- **Cheap vs slow is split by measured duration, not by device:** short, certain checks (including
  short reached card tests) run at the commit; long ones run after as the commit's recorded re-test,
  with a red result stopping further work until fixed.
- Shared code that most checks reach changes rarely, completely and in batches. Measurements (speed,
  memory, calibration) run when what they measure changes and report against baseline.
- **Test hygiene:** every test must catch a concrete defect faster or more clearly than another test;
  delete redundant, tombstone and shape-only tests. Prefer fault-proving behavioral checks over
  source-text/AST self-inspection outside `internal/landing`. Avoid single-test micro-file sprawl
  (`one bug -> one *_test.go`): fold related cases opportunistically into cohesive package-local
  table-driven `t.Run` suites (preserving narrow executed reach and parallel host execution) rather
  than running blind blanket rewrites.

**Memory**
- Peak host and device memory are measured on real runs and reported against the campaign baseline.
- Working sets are bounded by design: stream data rather than holding it whole, avoid duplicate byte
  copies and derive sizes from inputs rather than fixed allowances.

**Surface**
- Delete what nothing uses: code, tests, commands, flags, steps, files and instructions.
- One authoritative implementation and one minimal interface per concern; no hidden encode/decode
  round trips or parallel session/DTO/runtime wrappers. Factor a shared primitive when a second real
  consumer needs it (while keeping reference calculations in tests independent), verify it preserves
  behavior and removes more work than it adds in widened test reruns, and burn down interface drift
  opportunistically on touched packages.
- Apply a strict **cost-vs-complexity filter** before work lands: verify real time, memory or
  reliability gain first; prefer deleting code, coupling or state over adding wrappers, stateful
  heuristics or bespoke runners; watch for hot-path latency or reach-width regressions; stop before
  cosmetic churn.
- Judge structural-similarity and size checks by their measured catch rate versus false-refusal cost;
  any check whose rule contradicts `skill.md` or refuses a pure reduction is a finding.

**Failures traced to manual causes**
- Trace every failure in the window (refusal, rerun, regression, incident) to its manual step
  (remembered prerequisite, hand-kept list/pin/label, manual log triage, hand-run check, piecemeal
  move) and automate it at its source.
- Rank fixes by how much they remove: a design where the mistake cannot be written beats a check that
  bans it, which beats prose that warns about it. The best fix deletes the guard tests too.
- Track the system's headline autonomy measure: the **share of committed production changes proposed
  by a local model and not later withdrawn** (recorded via `Proposer:`), beside manual-step counts.
- A cause that fails again after a fix landed was patched as an instance; the class stays open.
- Any new or tightened rule runs once across the whole tree and migrates/records existing callers in
  the same change so existing failures never ambush unrelated landings.
- After an expensive failure, classify one-off vs class, fix the whole class at its source, prove it
  with cheap targeted checks, and only then repeat the expensive check.

## 6. Rhythm across campaigns

Campaigns run one at a time in lead's priority order (or any user-given order), each from the commit
the previous one closed on, updating later plans at each close.

- **Start:** verify the plan matches its starting commit and every exit condition is reachable with
  what exists; record the full baseline (size, time, host and device peak memory per served model,
  commit-attempt metrics and local-model proposer share).
- **During:** during a capability campaign, only first-class defects (soundness, false credit,
  coverage gaps, brittleness above zero, dying runs, high-cost overhead) interrupt lead; lower-grade
  surface debt goes to the next refactor campaign.
- **Close:** judge exit conditions against evidence, report every lens and proposer share against the
  baseline with an independent survey, and update later plans. A negative `requires_win` step closes
  with its committed record and verdict field as receipt and permanently marks its dependents not
  entered, so negative measurements never block campaign close.

## 7. Limits

- Inside the repository, write only `docs/sqa_findings.json` (and `docs/sqa.md` when directed). Never
  commit, push, merge, land, release or run plan mutators.
- Never use shared GPU/quiet-machine resources or mutate real data. Read-only commands may inspect
  the live checkout; any execution runs at low priority in a scratch copy deleted afterwards.
- Cite `skill.md` by line and paraphrase; never quote it in the register.
- File only verified defect classes clearing the bar; always file false-credit defects, and
  consolidate related instances into one class-level finding.

## 8. The review

**Scope.** Everything changed since the last review: commits, uncommitted work, `docs/plan.json`
ordering and sequencing, `.overgo-runtime/` and `tmp/` wall-time/GPU sinks, and any artificial
permission gate stalling lead autonomy. When a defect or recent fix exposes a hidden assumption,
sweep the tree for sibling instances so the finding covers the class. At campaign or major
consolidation boundaries, run a lightweight whole-tree structural awareness pass for repetition,
interface drift and closed-study leftovers.

**Order of attention.**
1. Coverage gaps (last verified commit per test group vs changes since).
2. Brittleness (system-caused refusals, reruns and redos by cause).
3. Robustness (wrong results, lost/corrupted data, broken checks, nondeterminism, degraded capability).
4. Window failures classified as one-off vs class, recurrences first, with the manual step to automate.
5. Development and verification overhead.
6. Host and device memory against baseline.
7. Surface deletions and size against baseline.
8. Artificial permission gates and rules the code contradicts or now enforces by design.
9. Everything else.

**Re-evaluate and refactor the register.** Remove fixed or disproven findings completely. Keep valid
findings under their existing id, rewriting only when the fix changes or conflicts with a lens. Never
file what an open plan row already covers (if a row now carries an open finding, remove it from the
register and name the row in the report; if the row's fix is partial, state only what it lacks).
Merge findings sharing a cause/fix (keeping the oldest id and listing absorbed ids in `input`), split
mixed findings, lift repeated instances to their class, and trim stale wording.

**Rank.** Re-rank every review, most severe first, with no severity labels:
1. wrong results, lost/corrupted data, broken/missing checks (coverage gaps and false refusals),
   degraded capability;
2. overhead paid by every piece of work (recurring causes and disproportionate multi-hour checks first);
3. failures a design change would make impossible;
4. other surface;
5. defects with workarounds;
6. polish.
Within a class, rank by breadth, recurrences, measured time/memory cost and deletion size.

**Findings & writing.** Open items only (`id` from `next_finding_number` never reused, repo-relative
`files`, rerunnable `input`, concise `actual`, and `expected` stating the simplest class-level fix,
what it deletes, caller migration/one-time tree run for new rules, cheap proof check and open-class
condition). Because closed items leave the register, closing commits should record the finding id,
any prior finding/fix it follows and the closing commit so recurrence stays countable. Overwrite
`docs/sqa_findings.json` atomically via a sibling temp file, advance `next_finding_number` past every
assigned id, and verify it parses.

**Report.** Two short, factual parts.
- *Progress:* active campaign and position, landed and in-progress work, remaining work, blockers or
  stalls; one line per lens (robustness, time, memory, surface, manual steps automated + local-model
  proposer share) and capability, leading with coverage, brittleness and the largest GPU/wall sinks.
- *SQA:* findings added, merged, split, rewritten or closed with reasons; rank moves; recurrences;
  the review's own effect (landings driven and any refusals/regressions they caused); corrections to
  earlier claims; findings carried by plan rows vs open without a row; top three most severe; at a
  close, whether the exit held.
