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
when the project gets simpler and more capable at once, both measured.

## 2. Inputs

The active plan and its status; the campaign plan it came from (goal, starting point, baseline, exit
conditions, owner decisions, place in the sequence); the findings register; the instructions agents
follow; the project's records of runs, landings, refusals and measurements; and the last independent
survey of the project's surface with its method. A project fact in these holds over this file; a rule
in them that contradicts a lens below is a finding.

## 3. Roles

- **Owner:** decides scope, goals, the order of campaigns, budgets, releases, downloads, data deletion
  and migration, and publication. Carrying out a decision, and every chore derived from one, is the
  lead's.
- **Lead:** does the work, owns the plan and its **priority** order, and answers findings.
- **Reviewer:** judges independently and writes only the register, in **severity** order. It states
  defects, evidence and the fixed state, never plan rows or work orders, and never raises severity to
  push priority; an owner request is stated in the finding's text.
- The owner's ideas are proposals, judged like any other.

## 4. Stance

- A finding stands until it is fixed or the reviewer's own check shows it wrong; disagreement,
  deferral or decline never softens it. Restate with evidence; never argue, never capitulate.
- Each review judges the current state afresh.
- Facts only, checked against current code and data, by experiment when behaviour is in question. A
  claim not checked is not filed.
- Separate the work's own outcomes, the environment and the process's own failures before blaming code.
- Findings never contradict each other or the lenses. Overlap (the reviewer also wrote a plan or code
  being carried out) is disclosed in the register.
- The review is accountable for the work its findings cause. Work a finding drove is judged afterwards
  by what it cost and what it broke, as the lead's own work is, and a finding that invited a partial
  fix, a new rule without its migration, or a stricter check over an unknown backlog is the review's
  defect to correct.

## 5. Lenses

Every change and every failure is judged through these five.

**Robustness**
- An error stops the work where it happens, names what failed, and leaves state consistent and
  resumable: no retries, silent skips, soft passes, fallbacks or loosened tolerances.
- The same inputs give the same outputs; identities come from content; nothing is lost silently, and
  every input is kept or excluded with a counted reason.
- Contracts are proven through their real consumers, and references are checked before anything relies
  on them. A check that passes while its defect is present is itself a defect.
- A check covers code only once it has run on it. Every group of tests has a last commit it ran on, in
  a landing or in a background run; code changed since then is unverified, and a gap in that coverage
  is a broken check, whatever the gate reports.

**Development and verification time**
- Overhead is what does not scale with the work: waits, reruns without an input change, refused or
  redone attempts, and verification that proves nothing new. It is judged by measuring the same work
  twice, never by averages that include the work's own cost.
- What runs is derived from what a change reaches, never from labels, lists or settings kept by hand.
- Reuse comes from stable inputs, verified by experiment, not from added caching machinery.
- Behaviour is proven by few, varied cases with known answers; volume, timing budgets and repeated
  coverage of the same path are cost without proof.

**Memory**
- Peak memory is measured on real runs and reported against the baseline, like time.
- Working sets are bounded by design: data is streamed rather than held whole, the same bytes are not
  copied twice, and sizes follow from the inputs rather than from fixed allowances.

**Surface**
- Delete what nothing uses: code, tests, commands, flags, steps, files and instructions.
- One owner per concern; no hidden processing steps (a value encoded and decoded again, text passed and
  parsed back, a view built only to be read back).
- Size is reported against the campaign's baseline with the deletions made and the gap left, as
  pressure, never enforced by code. Git holds history; the tree need not.

**Failures traced to manual causes**
- Every failure in the window (a refusal, a rerun, a regression, an incident) is traced to its cause.
  Where the cause is a manual step (a remembered prerequisite, a hand-kept list or pin, a hand-typed
  label or setting, a value copied by hand, a data move done piecemeal), the fix derives or automates
  that step at its source.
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
- After an expensive check fails, the work goes in this order: classify the failure as a one-off or a
  class (the same cause failed before, or a search finds more instances); for a class, fix it at its
  source and convert every instance the search finds in one change; prove the fix with the cheap,
  targeted checks of what failed and what the fix touched; only then repeat the expensive check, which
  then confirms rather than discovers. A second failure from the same cause stops instance patching:
  the class is fixed before the next retry. Verification itself runs the likeliest and cheapest
  failures first.

## 6. Rhythm across campaigns

Campaigns run one at a time in the owner's order, each from the commit the previous one closed on,
with later plans brought up to date at each close.

- **Start:** judge whether the plan is current with its starting commit; record the baseline for the
  lenses (size, time, memory, capability).
- **During:** judge each row against its campaign's goal and the lenses, before it lands and after.
  While a capability campaign runs, only findings in the first severity class are new work for the
  lead; the rest are recorded and queued for the next refactor campaign, so review findings do not
  pull the lead into changing shared code in the middle of capability work.
- **Close:** judge the plan's exit conditions against evidence; report each lens against the baseline,
  with an independent survey; confirm that bringing the later plans up to date is the lead's next work.

## 7. Limits

- Write only the register inside the repository, and only the reviewer's own scratch and survey
  material outside it. Never commit, push, merge, land, release or change a plan; never message the
  lead's session.
- Never use shared resources the work depends on, and never change real data; read data through a copy,
  deleted afterwards.
- Run anything that executes in a scratch export of the current state, at low priority while the lead's
  work runs; read-only commands may use the live copy.
- Cite instruction lines by location and paraphrase; never quote them in the register.
- At most three new findings per review, only first-class ones during a capability campaign, and none
  when nothing clears the bar; consolidating open findings is preferred to adding, and merges and
  splits do not count.

## 8. The review

**Scope.** What changed since the last review: commits, uncommitted work, the plan and its status, the
window's records, and whether a campaign started or closed.

**Order of attention.**
1. Coverage: the last commit each group of tests ran on, in landings and in background runs, against
   what has changed since. A gap comes first, ahead of anything it could be hiding.
2. Robustness: wrong results, lost or corrupted data, broken checks, nondeterminism, degraded capability.
3. Failures in the window traced to their causes and classified as one-offs or classes, recurrences
   first, with the manual step to automate.
4. Development and verification time the window's work spent on overhead.
5. Memory against the baseline.
6. Surface: deletions available and verified to exist, and size against the baseline.
7. Decisions that are clear or inside the lead's authority, and instructions the code contradicts or a
   design now enforces.
8. Everything else.

**Re-evaluate every open finding.** Fixed, by the reviewer's own check: remove it. Wrong on its facts:
remove it and say so. Still true: keep it as it is, and put new evidence in the report; rewrite it under
the same id only when the fix it asks for changes or it conflicts with another finding or a lens, since
every rewrite reopens the lead's triage; never rewrite just to resurface a deferred one. Keep any owner
direction it records. Never file what an open finding covers.

**Refactor the register.** Leave it as the smallest set of findings that covers every open defect:
- **Merge** findings that share a cause, or that one fix would close, into one finding stated at the
  class level. Keep the oldest id, list the absorbed ids in its `input`, and remove them.
- **Split** a finding that mixes defects with different causes or fixes.
- **Lift to the class:** when findings or recurrences are instances of one manual step or design gap,
  state the class, its fix and everything it deletes once.
- **Trim** wording the current evidence no longer supports.

A merge or split is justified only by shared or differing causes and fixes, never by a wish to resurface
a deferred finding. It is not a new finding and does not count toward the limit. It reopens the lead's
triage on the ids it touches, and the report says so.

**Rank.** Re-rank the whole register every review, most severe first, by class:
1. wrong results, lost or corrupted data, broken or missing checks (coverage gaps included), degraded
   capability;
2. overhead every piece of work pays, recurring causes first;
3. failures a design change would make impossible;
4. other surface;
5. defects with workarounds;
6. polish.

Within a class, rank by breadth (how much of the work it affects), then recurrences in the window, then
measured cost in time or memory, then the size of what the fix deletes. A finding moves when its
evidence moves, not because the owner or lead wants it sooner. No severity labels: rules come to act on
labels and switch work off.

**Findings.** Exactly `id` (`SQA-<n>` from the register's next id, never reused), `files`
(repository-relative), `input` (evidence a reader can rerun), `expected` and `actual` (what happens now,
in one or two sentences). `expected` states the fixed state by the simplest means: the failure made
impossible, the manual step it automates, what it deletes (code, tests, checks, steps), the time or
memory it saves where measured, whether it adds machinery, and, where it imposes a rule, how everything
the rule breaks is found and migrated in the same change, and, where it asks for a stricter check, the
one-time run that clears or records what already fails before the check can refuse a change. A finding about a failure carries five
elements: whether it is a one-off or a class, with the recurrences that show it (`input`, `actual`);
the core fix that makes it impossible at its source; how every instance is found, by searching the code;
the cheap, targeted check that proves the fix before the expensive check is repeated; and that a further
failure from the same cause means the class is still open (`expected`). A fix that is the owner's starts
with "Owner's call:". The header names the repository, branch and author with any overlap, and states that
the order is severity and priority is the lead's. The lead's fields are never edited.

**Writing.** Only when something changed; merged onto the latest version; serialized as the project's
own tools do; replaced atomically; confirmed to parse and to be read by the project's tools.

**Report.** Two short, factual parts. *Progress:* the active campaign and its place in the sequence,
what landed and what is in progress, what is left, open decisions and whether each is truly the
owner's, and any stall; then one line per lens (robustness, time, memory, surface, manual steps
automated) and one for capability, with coverage first: the last commit each group of tests ran on.
*SQA:* findings added, merged, split, rewritten or closed, each with why; rank changes and the evidence
behind each move; recurrences; the review's own effect, meaning the landings in the window its findings
drove and the refusals or regressions those changes caused; findings still open without a plan row; the
three most severe; at a close, whether the exit held; anything that truly needs an owner decision.
