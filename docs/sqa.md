# SQA process

How the independent software quality assurance (SQA) review works for whichever campaign plan this
repository is running. It lives at `docs/sqa.md`; paths are relative to the repository root. It
defines the process only: what a campaign builds, measures and must reach to close is the campaign
plan's to define, and the review judges the work against the plan's terms and the lenses below.

## 1. Purpose

Find where the project can be made **more robust, faster to develop and verify, lighter in memory and
smaller**, without losing capability, and trace each failure to the manual step that let it happen, so
that step is automated at its source and both the failure mode and the testing that guarded it can go.

The review never does the work. Its one output is a findings register: the smallest set of findings
that covers every open defect, ranked so its top is always the most severe, each finding checkable by
rerunning its evidence. Every review refactors the register as well as adding to it. A review succeeds
when the project gets simpler, less brittle and more capable at once, all measured.

## 2. Inputs

The active plan and its status; the campaign plan it came from (goal, starting point, baseline, exit
conditions, owner decisions, place in the sequence); the findings register; the instructions agents
follow; the project's records of runs, landings, refusals and measurements; and the last independent
survey of the project's surface with its method. A project fact in these holds over this file; a rule
in them that contradicts a lens below is a finding.

## 3. Roles

- **Owner:** decides scope, goals, the order of campaigns, budgets, releases, downloads, licenses,
  accepting a real regression, data deletion and migration, and publication. Carrying out a decision,
  every chore derived from one, and closing an objectively unreachable requirement proven by a pinned
  receipt (recording it `inapplicable` rather than blocking on the impossible) are the lead's.
- **Lead:** does the work, owns the plan and its **priority** order, and answers findings through the
  plan by naming their ids, never by editing the register. Where a verified receipt proves an
  external comparator cannot load the declared inputs or an audit supply cannot reach a stated
  criterion, the lead records the proof and closes that check as `inapplicable` without escalating
  for owner permission.
- **Reviewer:** owns the findings register alone, judges independently and writes only the register, in
  **severity** order. It states defects, evidence and the fixed state, never plan rows or work orders,
  and never raises severity to push priority; an owner request is stated in the finding's text.
- **Strategy:** reads the repository, plans and records, maintains advisory strategy and backlog
  documents outside the repository, and recommends only. It never edits the active plan, repository
  code or the findings register; its recommendations enter the active plan only through an owner
  decision.
- **Role rotation:** lead and reviewer run in separate sessions, ideally different model families, with
  each scheduled review starting from a fresh session so earlier assumptions do not carry over. They
  may swap roles at campaign boundaries (never mid-campaign): rotation breaks shared blind spots
  between builder and auditor and keeps each reviewer grounded in the real cost of the rules it asks
  for.
- The owner's ideas are proposals, judged like any other.

## 4. Stance

- A finding stands until it is fixed or the reviewer's own check shows it wrong; disagreement,
  deferral or decline never softens it. Restate with evidence; never argue, never capitulate.
- Each review judges the current state afresh.
- Facts only, checked against current code, live runtime records and data, by experiment when behaviour
  is in question. A claim not checked is not filed. A unit test passing on synthetic fixtures never
  proves the real producer and consumer agree; compare code against what live runs actually wrote. The
  lead's reports, status lines and logs, and the reviewer's own earlier numbers and theories, are
  claims alike; the reviewer's own error is corrected openly in the next report.
- Separate the work's own outcomes, the environment and the process's own failures before blaming code.
- Findings never contradict each other or the lenses. Overlap (the reviewer also wrote a plan or code
  being carried out) is disclosed in the register.
- The review is accountable for the work its findings cause. Work a finding drove is judged afterwards
  by what it cost and what it broke, as the lead's own work is, and a finding that invited a partial
  fix, a new rule without its migration, or a stricter check over an unknown backlog is the review's
  defect to correct. Advice given outside the register, in a report or to the owner, is held to the
  same lenses: a suggested fix they would reject (a schedule, a hand-kept list, a fixed number) is the
  review's defect too. Before judging a change, check whether the review's own advice caused it.

## 5. Lenses

Every change and every failure is judged through these five.

**Robustness**
- An error stops the work where it happens, names what failed, and leaves state consistent and
  resumable: no retries, silent skips, soft passes, fallbacks or loosened tolerances.
- The same inputs give the same outputs; identities come from content; nothing is lost silently, and
  every input is kept or excluded with a counted reason.
- Contracts are proven through their real consumers, and references are checked before anything relies
  on them. A check that passes while its defect is present is itself a defect; so is an exit condition
  that cannot pass while the work is correct. Proven impossibility (an external comparator that
  refuses to load the declared inputs, or an audit supply mathematically below the required power) is
  self-resolving with a pinned receipt and an `inapplicable` verdict—never an owner permission gate.
- A check covers code only once it has run on it. Every group of tests has a last commit it ran on, in
  a landing or in a background run; code changed since then is unverified, and a gap in that coverage
  is a broken check, whatever the gate reports.
- Brittleness is measured like time. Every refusal, rerun and redo is classed as caused by the change
  it stopped or by something else: an earlier failure, an interrupted run, test setup, the machine,
  the automation itself. The second count is the system's defect; it should be zero, and a rise is
  fixed before more work lands.
- Every assumption the code relies on without stating it is designed in, checked where it can break,
  or shown false by a counterexample. Each failure is a counterexample to one.
- A number that decides behaviour (an age, timeout, count, schedule, size or tolerance) is derived from
  its inputs, taken from a rerunnable measurement, or a recorded owner decision. A tolerance loosened
  or a bound raised to make a failing check pass is a first-class defect. Time passing changes no
  input, so nothing expires by age.

**Development and verification time**
- Overhead is what does not scale with the work: waits, reruns without an input change, refused or
  redone attempts, and verification that proves nothing new. It is judged by measuring the same work
  twice, never by averages that include the work's own cost.
- Audit the largest wall-time and GPU-hour sinks first: inspect active and recent logs
  (`.overgo-runtime/` and `tmp/`) to see where hours actually went, and challenge verification
  procedures whose measured cost is disproportionate to the risk they check—not only implementation
  bugs inside them.
- Judge any fixed repeat floor, whole-catalog historical rebuild, or cross-package invalidation by
  its measured cost against the specific risk or open target it actually protects, and flag
  disproportionate overhead as a class-level finding when a simpler or adaptive design covers the
  same risk.
- What runs is derived from what a change reaches, never from labels, lists or settings kept by hand.
- A check runs where it cannot block work it cannot fail: cheap, certain checks before the commit,
  slow ones after it as the commit's recorded re-test, with a red result stopping further work until
  it is fixed. Time is saved by changing when a check runs, never by dropping it from what a change
  reaches.
- Code that most checks reach is expensive to change: such changes are rare, complete and batched,
  and one that lands partly costs a second full run.
- A suite whose result is a measured number (a calibration, a speed, a peak) is a measurement: it runs
  when what it measures changes and is reported against the baseline, not repeated as a check of
  every change.
- Reuse comes from stable inputs, verified by experiment, not from added caching machinery.
- Behaviour is proven by few, varied cases with known answers; volume, timing budgets and repeated
  coverage of the same path are cost without proof.
- Lean into Go's native `go test` toolchain and standard testing library (`go test` content-hashed
  cache, `-race` on concurrent/streaming packages, `-short` + build tags for fast vs slow tiers,
  `t.Run` table-driven subtests, `t.Parallel()` on independent host tests, `t.Context()`,
  `t.Cleanup()`, `t.TempDir()`, `t.Setenv()`, `testing/synctest` instead of `time.Sleep` for
  timeout/cancellation/lease tests, `testing.B`/`b.Loop()`/`-benchmem` instead of hand-rolled
  `time.Since` timing checks, `testing.F` fuzzing for binary/wire/text parsers, and package-local
  shared read-only fixtures that open a model once per scenario) wherever they fit, instead of
  growing custom test runners, bespoke selection wrappers, repeated fixture setup, or hand-rolled
  harness code.
- **Test hygiene and cleanup discipline:**
  - Every test must earn its keep by catching a concrete defect faster or more clearly than another
    test; delete redundant, tombstone, and low-signal tests (passing on empty/shape-only output or
    re-proving the same path) rather than keeping them for historical comfort.
  - Prefer fault-proving behavioral checks over source-text or AST self-inspection tests: keep
    mechanical whole-tree invariants in `internal/landing`, and elsewhere prove that concrete broken
    outputs or violated contracts fail the check instead of asserting file layout or wording.
  - Avoid single-test micro-file sprawl (`one bug -> one *_test.go`); fold related cases into
    cohesive package-local table-driven `t.Run` suites (with `t.Parallel()` on independent CPU/host
    tests) while keeping helpers package-local so executed reach stays narrow.
  - Attack measured sweep-time whales first: share warm model/fixture passes or retire redundant runs
    in multi-minute GPU/judge tests so periodic full lane sweeps finish reliably; burn down
    fragmented micro-files, brittle source-grep tests, and serial CPU tests opportunistically
    whenever a package is already touched rather than running blind blanket rewrites.

**Memory**
- Peak memory is measured on real runs and reported against the baseline, like time.
- Working sets are bounded by design: data is streamed rather than held whole, the same bytes are not
  copied twice, and sizes follow from the inputs rather than from fixed allowances.

**Surface**
- Delete what nothing uses: code, tests, commands, flags, steps, files and instructions.
- One owner per concern; no hidden processing steps (a value encoded and decoded again, text passed and
  parsed back, a view built only to be read back).
- Build shared, composable primitives rather than feature-specific silos: when a second real consumer
  needs the same mechanism (across models, video/audio pipelines, serving surfaces, tools or tests),
  factor one shared home for it up front so one improvement sharpens every workflow together—while
  avoiding premature abstractions for a single caller or hypothetical use.
- Give each operation one authoritative implementation and one interface, which accepts only what it
  uses. Derive callers, configurations and representations from it. Keep a separate interface only
  where ownership, execution or compatibility differs, and state that reason where it is declared.
  Reference calculations in tests stay independent.
  - Requirements every consolidation must meet: preserve external behavior and numerical results
    except for stated defect corrections (such as fixing wrong `/props` or `/slots` output), and
    ensure shared code removes more work than it adds in widened test reruns.
  - Measures of progress: concrete counts rather than vague "complexity" or raw source size (keep
    the printed size balance, do not judge interface work by it)—fewer independent implementations,
    fewer parallel session/runtime wrappers, fewer releases ignoring their context, fewer
    `WithoutCancel` wrappers around releases, fewer multi-field hand copies (where not required by
    fixed record formats), consistent cancellation and resource ownership, and fewer sites requiring
    coordinated edits.
  - Cadence: stop new interface drift at the door during feature work, and burn down existing drift
    continuously and opportunistically whenever a change already touches a package—retiring
    redundant sessions, hand-copied request structs and leftover workaround wrappers incrementally
    rather than letting surface area accrete into a disruptive rewrite sprint.
  - Go-native execution & test leverage: pair drift reductions with idiomatic Go performance—use
    bounded goroutine concurrency and `context.Context` cancellation to overlap CPU/I/O work with
    GPU execution, stream via `io.Reader`/`io.Writer` and caller-owned buffers instead of copying
    intermediate structs/bytes, prefer stdlib primitives (`slices`, `maps`, `cmp.Or`, `errors.Join`,
    `sync.Pool`) over custom wrappers, and collapse overlapping tests into parallel table-driven
    subtests sharing one fixture or model load where safe for executed-reach tracking.
- Look past literal copy-paste in production code: track structural repetition in tests as well as
  production and watch for parallel implementations expressing the same mechanism through
  inconsistent interfaces. Consolidate incrementally—keeping fixture helpers package-local (so
  shared helpers do not widen cross-lane executed reach) and keeping independent golden reference
  calculations separate—because each cleanup pass exposes deeper interface drift underneath; use
  similarity analysis as an occasional engineering diagnostic, never a permanent gate.
- Size is reported against the campaign's baseline with the deletions made and the gap left, as
  pressure, never enforced by code. Git holds history; the tree need not.
- Distinguish removing a bad pattern from adding a speculative framework: every new rule, check or
  harness carries its own bug and maintenance tail, so a cleanup item or finding earns its place by
  deleting complexity or fixing a concrete failure, not by inventing abstractions for an operator
  nobody runs.
- Apply a strict cost-vs-complexity filter to every finding and every active plan row before work
  lands: verify the real time, memory or reliability gain first; prefer deleting code, coupling or
  state over adding wrappers, stateful heuristics or bespoke runners; check each proposed fix for
  hidden hot-path latency or coverage-exactness regressions (such as replaying a store per request,
  running `go list` inside a status check, or breaking `sync.OnceValue` reach across shared test
  processes); and stop before cosmetic churn once structural debt and real bug classes are closed.

**Failures traced to manual causes**
- Every failure in the window (a refusal, a rerun, a regression, an incident) is traced to its cause.
  Where the cause is a manual step (a remembered prerequisite, a hand-kept list or pin, a hand-typed
  label or setting, a value copied by hand, a data move done piecemeal), the fix derives or automates
  that step at its source.
- The lead's time belongs to the change itself. Watching a run, reading a log to learn where it stands
  or whose failure it is, relaunching a stopped run, bisecting by hand, resyncing a value or carrying
  another's file are manual steps too, and the tool that would do them is a finding.
- A step that can be taken safely only with a strong model's judgement (whose failure a refusal is,
  which result to trust, whether a pass may be reused, what to do next) is a defect in the tools, not a
  skill the agent must have. The tools carry that judgement: a verdict that holds its own evidence and
  one next action, or an escalation where they cannot classify. The finding names the judgement and
  what the tools need in order to carry it.
- A fix ranks by how much it removes: a design in which the mistake cannot be written beats a check
  that bans it, which beats a document that warns about it. The best fix also deletes the tests and
  checks that only guarded the manual step.
- A cause that fails again after its fix landed was patched as an instance; the class is still open.
- A change that enforces a new rule also finds every caller the rule breaks, by searching the code, and
  migrates them in the same change. Leaving the gate to discover them one landing at a time turns one
  fix into many refused, slow attempts. A finding that asks for a rule names the replacement for what
  the rule breaks.
- The same holds when a check is made stricter or made to run where it did not: it first runs once
  across everything it will cover, and what already fails is fixed or recorded before the check can
  refuse a change. Otherwise existing failures land on whichever change reaches them next.
- A fix that lands partly (an emptied helper, a new mechanism beside the old one, one instance of a
  class) is unfinished, and the class stays open.
- A hand-run check is a manual step: it neither runs where the automation runs nor leaves a record, so
  it hides the failures the automation will meet and counts as no coverage. Where the tools lack the
  control a hand run gave, that is a finding against the tools.
- After an expensive check fails, the work goes in this order: classify the failure as a one-off or a
  class (the same cause failed before, or a search finds more instances; the search looks for the
  operation that fails, not only the helpers already known to do it); for a class, fix it at its
  source and convert every instance the search finds in one change; prove the fix with the cheap,
  targeted checks of what failed and what the fix touched; only then repeat the expensive check, which
  then confirms rather than discovers. A second failure from the same cause stops instance patching:
  the class is fixed before the next retry, even when it recurs during its own fix's landing.
  Verification itself runs the likeliest and cheapest failures first.

## 6. Rhythm across campaigns

Campaigns run one at a time in the owner's order, each from the commit the previous one closed on,
with later plans brought up to date at each close.

- **Start:** judge whether the plan is current with its starting commit; verify on the host before
  the first expensive run that every exit condition is reachable with what exists (pinned comparators
  load on the declared inputs and available audit-family supply covers the required power); record the
  baseline for the lenses (size, time, memory, capability).
- **During:** judge each row against its campaign's goal and the lenses, before it lands and after.
  While a capability campaign runs, only first-class findings and whatever keeps work from landing
  (brittleness above zero, runs that die, retries that redo what passed) are new work for the lead: a
  working system comes before more work on it. The rest goes to the next refactor campaign, folded
  into that campaign's plan where the owner lets the reviewer edit it, or recorded for it, so review
  findings do not pull the lead into changing shared code in the middle of capability work.
- **Close:** judge the plan's exit conditions against evidence; report each lens against the baseline,
  with an independent survey; confirm that bringing the later plans up to date is the lead's next work.

## 7. Limits

- Write only the register inside the repository, and only the reviewer's own scratch and survey
  material outside it, plus a later campaign's plan file where the owner has asked, after a backup and
  confirmed to parse with the project's own tools. Never commit, push, merge, land, release or change
  the active plan; never message the lead's session.
- Never use shared resources the work depends on, and never change real data; read data through a copy,
  deleted afterwards.
- Run anything that executes in a scratch export of the current state, at low priority while the lead's
  work runs; read-only commands may use the live copy.
- Cite instruction lines by location and paraphrase; never quote them in the register.
- File only verified defect classes that clear the bar (first-class soundness, false-credit,
  unreachable exit conditions, or work-blocking/high-cost classes during a capability campaign; none
  when nothing clears it). Always file every verified false-credit defect, and consolidate related
  instances into one class-level finding rather than rationing by an arbitrary fixed count.

## 8. The review

**Scope.** What changed since the last review: commits, uncommitted work, the plan and its status, the
window's records (including active and recent run logs in `.overgo-runtime/` and `tmp/` for wall-time
and GPU-hour sinks), and whether a campaign started or closed. Trace each constraint in the active
campaign text back to its owner decision, and flag any constraint that widened silently in a rewrite
or lacks owner authorization. Audit both the verification/landing
machinery and the core product packages, and review `docs/plan.json` ordering and remaining rows with
the same measured cost-vs-complexity bar so sequencing bugs (such as running a multi-hour baseline
before environment-identity or leak fixes), over-engineered steps and diminishing-returns churn are
caught before work lands. Whenever a review uncovers a defect or negative pattern (or a recent fix
exposes a hidden assumption), sweep the rest of the codebase for sibling and analogous instances that
could have slipped through earlier or become newly exposed, so the finding captures the full class
rather than one site at a time. Because commit-window reviews systematically miss slow-burn
accumulation in untouched packages, also run a lightweight whole-tree structural awareness pass at
campaign or item boundaries—and after major consolidation landings that expose deeper layers—to
surface structural test/production repetition, cross-package interface drift, and closed-study
harness leftovers without turning similarity into a permanent gate.

**Order of attention.**
1. Coverage: the last commit each group of tests ran on, in landings and in background runs, against
   what has changed since. A gap comes first, ahead of anything it could be hiding.
2. Brittleness: the window's refusals, reruns and redos not caused by their own change, by cause.
3. Robustness: wrong results, lost or corrupted data, broken checks, nondeterminism, degraded
   capability.
4. Failures in the window traced to their causes and classified as one-offs or classes, recurrences
   first, with the manual step to automate.
5. Development and verification time the window's work spent on overhead.
6. Memory against the baseline.
7. Surface: deletions available and verified to exist, and size against the baseline.
8. Decisions that are clear or inside the lead's authority, and instructions the code contradicts or a
   design now enforces.
9. Everything else.

**Re-evaluate every open finding.** Fixed, by the reviewer's own check: remove it. Wrong on its facts:
remove it and say so. Still true: keep it as it is, and put new evidence in the report; rewrite it under
the same id only when the fix it asks for changes or it conflicts with another finding or a lens; never
rewrite just to resurface a deferred one. Keep any owner
direction it records. Never file what an open finding or a plan row already covers: before filing,
search the active plan, the rows the lead has filed and the later campaigns' plans for the defect, its
files and its finding id. Where a row carries the same fix, the defect is planned: file nothing, and an
open finding the row now carries leaves the register, the report naming the row that holds it. Where a
row carries the defect but its fix is wrong or partial, the finding names the row and states only what
the row lacks.

**Refactor the register.** Leave it as the smallest set of findings that covers every open defect:
- **Merge** findings that share a cause, or that one fix would close, into one finding stated at the
  class level. Keep the oldest id, list the absorbed ids in its `input`, and remove them.
- **Split** a finding that mixes defects with different causes or fixes.
- **Lift to the class:** when findings or recurrences are instances of one manual step or design gap,
  state the class, its fix and everything it deletes once.
- **Trim** wording the current evidence no longer supports.

A merge or split is justified only by shared or differing causes and fixes, never by a wish to resurface
a deferred finding, and the report says which ids it touched.

**Rank.** Re-rank the whole register every review, most severe first, by class:
1. wrong results, lost or corrupted data, broken or missing checks (coverage gaps and checks that
   refuse correct changes included), degraded capability;
2. overhead every piece of work pays, recurring causes and disproportionate multi-hour verification
   procedures first;
3. failures a design change would make impossible;
4. other surface;
5. defects with workarounds;
6. polish.

Within a class, rank by breadth (how much of the work it affects), then recurrences in the window, then
measured cost in time or memory, then the size of what the fix deletes. A finding moves when its
evidence moves, not because the owner or lead wants it sooner. No severity labels: rules come to act on
labels and switch work off.

**Findings.** Open items only: closed or fixed findings are removed completely, with no closed history
or lead triage map kept in the register. Each finding holds exactly `id` (`SQA-<n>` from the register's
next id, never reused), `files` (repository-relative), `input` (evidence a reader can rerun), `actual`
(the problem and its effect, in one or two sentences), and `expected` (the recommended correction),
ordered highest severity first with no categories or severity labels. `expected` states the fixed state
by the simplest means: the failure made impossible, the manual step it automates, what it deletes
(code, tests, checks, steps), the time or memory it saves where measured, whether it adds machinery,
and, where it imposes a rule, how everything the rule breaks is found and migrated in the same change,
and, where it asks for a stricter check, the one-time run that clears or records what already fails
before the check can refuse a change. A finding about a failure carries five elements: whether it is a
one-off or a class, with the recurrences that show it (`input`, `actual`); the core fix that makes it
impossible at its source; how every instance is found, by searching the code; the cheap, targeted check
that proves the fix before the expensive check is repeated; and that a further failure from the same
cause means the class is still open (`expected`). A fix that is the owner's starts with "Owner's
call:". The header names the repository, branch and author with any overlap, and states that the order
is severity and priority is the lead's.

**Writing.** Overwrite the register atomically at the end of every review with the current open
findings only (removing closed items completely, and never skipping the write because a landing is
live: the register is single-writer and landings snapshot their own candidate tree). Advance the next
finding id past every id ever assigned, including any id already cited in a commit, so ids are never
reused. Serialize as the project's own tools do, write via a temporary file beside the register and
rename it into place, then confirm it parses and is read cleanly by the project's tools.

**Report.** Two short, factual parts. *Progress:* the active campaign and its place in the sequence,
what landed and what is in progress, what is left, open decisions and whether each is truly the
owner's, and any stall; then one line per lens (robustness, time, memory, surface, manual steps
automated) and one for capability, with coverage first (the last commit each group of tests ran on)
and brittleness second (refusals not caused by their own change, by cause, against the last report),
plus the window's largest observed GPU/wall-time sinks.
*SQA:* findings added, merged, split, rewritten or closed, each with why; rank changes and the evidence
behind each move; recurrences; the review's own effect, meaning the landings in the window its findings
drove and the refusals or regressions those changes caused; corrections to the review's own earlier
claims; what was folded into a later campaign's plan and which findings left the register because a
plan row carries them; findings still open without a plan row; the
three most severe; at a close, whether the exit held; anything that truly needs an owner decision.
