---
name: overgo-iteration
description: The rules for Overgo development, written as one logical statement per line. Use for implementation and explicit continue, resume or loop requests. Refactor as needed to optimize development pace, reduce code and test surface area and improve processing times and memory usage based on observed behavior.
---

# Intent

- overgo = one Go-native system that serves, trains, evaluates and composes models on consumer hardware (check: internal/repoanalysis TestRSIRuntimeIsGoOnly, internal/repoanalysis TestPythonLivesOnlyInItsIgnoredPlace)
- purpose = recursive self-improvement through its own inference and training, unattended up to a judged candidate, where a person chooses what runs and what training starts from (check: internal/loop TestCycleFilesDeclinesAndAcceptsNothing)
- a trained model lives beside its base with its base recorded and its scorecard row read against the base, never replacing it as a default (check: internal/scorecard TestATrainedModelsRowReadsAgainstItsBase)
- goal = improvement on the scorecard (`go run ./cmd/validate -scorecard`) across `first-output`, `throughput`, `held-out-quality`, `failure-rate`, `load-time`, `peak-device-memory` and `setup-steps`, with every cell compared against its newest earlier measurement and never a "passed" state (check: cmd/validate TestScorecardHasNoUnexplainedCell, internal/scorecard TestEarlierIsEachCellsNewestEarlierMeasurement, internal/plan TestLivePlanRejectsRetainedCompletionState)
- `go run ./cmd/loop -improve` publishes requested timings and files only the kinds of gaps the campaign takes. Close on the named targets met or explicitly accepted, current timings, no observed request failures and standing lane and paired evidence. Report other declines, unknowns and process history for review. Only attribute a driver shift on matching code and requests, using prior variation. A direct serving result can meet the exact filed limit for the same request without attributing a change (check: internal/scorecard TestRestorationReplaysTheFiledAllowanceOnce, cmd/loop TestAPublicationFilesOnlyItsCampaignsGaps, cmd/loop TestCampaignVerdictRequiresPublishedAndRetestEvidence, internal/scorecard TestTheCampaignClosesOnItsNamedTargets, internal/scorecard TestServingEnvironmentChangeIsUnknown, cmd/validate TestADeclineIsFixedOrWaitsOnTheOwner)
- the configured trunk takes landings, local `main` is unread GitHub staging, and a push happens only when asked (check: internal/landing TestWorktreeCandidateIsIntegratedOntoTheTrunk, cmd/loop TestPushPushesTheNamedCommitOnlyWhenAsked)
- this file holds the written doctrine with no person's preferences, `docs/plan.json` holds only rows and open decisions, OvergoDB holds durable state, and session memory stays a one-line pointer here (check: internal/repoanalysis TestRuleTextLivesOnlyInSkillAndThePointer, internal/plan TestSinglePlanAuthority, internal/overgodb TestProjectionPublicationIsAtomic, internal/repoanalysis TestTheProjectKeepsNoSessionMemory)
- requests and models propose while executable policy admits and activates, staying inside scope, budgets, stops and downloads set from outside, and a landing adds no row or step, rewrites no campaign line or gap kinds and loosens no bound, which are edited in `docs/plan.json` and committed by hand (check: internal/plan TestAStopIsTheOwnersOrAnOutsideNeed, internal/landing TestALandingRejectsUnauthorizedScopeChanges)
- any changed check or file list is written old and new in the commit (check: internal/landing TestAChangedCheckOrCountIsWrittenInTheCommit)
- every refused landing classifies its cause, counts recurrences and reports the failed attempt in the day's status (check: internal/landing TestRecoveryDrills, cmd/loop TestTheStatusSaysTheDaysFiveMeasures)

## Terms

A term used in this file is plain English or is defined here.

- lead = the session holding the main checkout, ranking the plan and keeping this doctrine current
- row and step = a work item in `docs/plan.json` and one landing's slice of it with a `verify` check
- run step = a step with `-run` and `-record`: its command writes the record its check reads, and the landing commits that record
- code step = a step listing `-files` whose landing commits the files its plan lists when it lands, the plan and regenerated outputs, widening the list in the same commit by what a worktree's or ref's change writes, while leaving and naming any other dirty path
- gate, landing, lane, cycle and cell = the automated commit checks, a commit landed through them, a longer test run (device, browser, cuda), the measurement run (`go run ./cmd/loop -improve`) and one scorecard measure
- home = the one package owning a mechanic
- leftover and place = an unreferenced run or build file and a declared directory where leftovers accumulate
- sqa = the independent quality assurance review process in `docs/sqa.md`, whose register is `docs/sqa_findings.json`

Notation: `A => B` (if A then B), `A <=> B` (A iff B), `A -> B` (A then B), `A = B` (A is B), `A != B` (A is not B), `A > B` (prefer A over B), `never A`, `A because B`, `A except B`. Rules outside Terms and Judgement cite `(check: <package> <test>, ...)`.

## Writing

- every rule outside Terms and Judgement cites its checks, every Judgement line states `because <reason>`, and no rule uses a semicolon, a date, a commit id or a duplicate line (check: internal/repoanalysis TestEverySkillLineOutsideJudgementCitesItsCheck, internal/repoanalysis TestAJudgementLineSaysWhyNoCodeHoldsIt, internal/repoanalysis TestTheDoctrineHoldsItsOwnForm)
- doc comment's first line = `Name <verb> ...`, one plain sentence (check: internal/repoanalysis TestGoStyleCensus)

## Fewer components

- each campaign records its baseline size shown on status and landing messages as pressure without per-landing count refusals (check: internal/plan TestCampaignBaselineRecordsAndValidatesSize, internal/landing TestCampaignBaselineReportedWithoutRefusal, cmd/loop TestRefactorCampaignCloseShowsBaselineWithoutRefusing)
- never parse structured data with a regex, never leave a path reachable only from tests, and never put behavior control in markdown (check: internal/repoanalysis TestNoRegexParsesStructuredData, internal/repoanalysis TestEveryProcessDeclarationIsReachedByACommand, internal/repoanalysis TestRSIRuntimeIsGoOnly)

## Working loop

1. dispatch = `go run ./cmd/plan -next`, honoring dependencies, lanes, stops, card availability (giving non-card work first while the card is held) and other sessions' changes (check: internal/plan TestEnforceCurrentFirstOpenStep, internal/plan TestWhileTheCardIsHeldDispatchGivesAStepThatNeedsNone, internal/landing TestALandingRefusesWhatDispatchWouldPass)
2. file or verify a check with `go run ./cmd/plan -verify` before work so it fails meaningfully and never passes vacuously (check: internal/plan TestOpenStepRequiresVerifier, cmd/plan TestRunVerifyRejectsSkippedGoTest)
3. land = `go run ./cmd/loop -land <item>/<step>` (never a raw commit, merge via `git merge --no-ff --no-commit <branch>` then land, and a delegate's clean clone or branch with `-from <clone directory>:<branch>`, no patch applied and no plan-only commit first), which writes its own message plus `-message-file`, records `Landed-Row:`, restores each check's production changes regardless of line count and requires the check to fail on an assertion (skip only when there is no production change beyond comments and layout, record `Undo-Evidence: none` when the check fails before an assertion), and moves the trunk only through the Git hook (check: cmd/loop TestRowSequenceStateMachine, internal/landing TestTheLandingUndoesItsChangeAndTheCheckFails, internal/landing TestAShrinkingFixIsProvedByUndo, internal/landing TestOnlyALandingMovesTheTrunkInGit, internal/landing TestALandingTakesACleanRefDirectly)
4. dispatch runs independent rows while a decision is open, takes an ordinary recommendation when nothing else is ready, and directs the lead to answer a standing rule or matched comparison before its row runs, with a different answer requiring a rewrite or retirement (check: internal/plan TestDispatchPassesRowsAwaitingADecision, internal/plan TestAQuestionNeverHoldsTheLoop, internal/plan TestADoctrineDecisionIsNeverTakenByRecommendation, internal/plan TestMatchedControlIsALeadDecision, cmd/plan TestNextDirectsTheLeadToAnswerAControl, cmd/loophook TestAnAutonomousTurnCannotWaitOnAMatchedControl, internal/plan TestARowRunsOnlyUnderTheAnswerItWasWrittenFor)
5. the lead records each matched comparison against its exact pin and frozen protocol before measurement, and accepting a new fixed value requires an explicit scope change for each environment it is read in. A workflow value accepted in the committed campaign holds only for its measured request and never grants reference parity (check: internal/scorecard TestAnAcceptedWorkflowLevelDoesNotGrantParity, internal/scorecard TestReplacementEvidenceCannotRewriteHistoricalRecovery, internal/plan TestAReplacementIsApprovedForOneKeyPinAndControl, internal/plan TestAnAcceptedValueIsApprovedForOneKeyAndPin, cmd/validate TestUnapprovedControlsStartNoWork, cmd/validate TestFiledLoadControlPreservesHistory)

- landing returns to dispatch until an explicit pause (`go run ./cmd/plan -stop`), lifted by `-resume-stop` or its `-clears-when` check, and a typed message ends once answered while a notification continues the row (check: cmd/loop TestTheScheduledSessionPromptWorksThePlan, cmd/loophook TestStopDecision, cmd/loophook TestATurnTheOwnerStartedEndsWhenAnswered)
- one committing session per checkout with one lock per worktree, extra sessions in their own worktree or review-only, never touching another session's work, and off-scope findings parked with `go run ./cmd/finding` (check: cmd/loophook TestSecondImplementingSessionIsSentToAWorktreeOfItsOwn, internal/guard TestReviewSessionEditsNothingTracked, cmd/finding TestRecordFindingRequiresVerifierAndUsesTypedStore)
- independent work continues while a row awaits a decision or a landing waits on a run, and deleting or replacing a step records `Retired-Row:` in the commit (check: internal/plan TestDispatchPassesRowsAwaitingADecision, internal/landing TestALandingWaitingOnARunLeavesTheCheckoutFree, internal/landing TestALandingThatDeletesARowNamesIt)

### Gate and cycle

- the gate judges the tree alone without store side effects (space floor first on preflights and landings alike, native `go test` over every package, lane reach read from compiled test binaries, no fixed timers or second selectors, and every rule refusal printing its clearing edit) (check: internal/landing TestReachInvariants, internal/landing TestCommitChecksRefuseBelowTheFreeSpaceFloor, internal/landing TestEveryRuleRefusalFixesOrPrintsItsEdit)
- measure named requests when needed and start a closing run only for a dispatched close, using `-reached` for the dry run, preflight, outstanding lane tests and one serving or user-size timing per request, reusing matching results through interruptions and publication, reserving repeated timings for explicit investigations and historical comparisons for named keys (`-measure-baseline COMMIT -baseline-keys KEYS`), and running background proofs and coverage only on request (`-run -cells -model MODEL -capture-reach`) (check: cmd/loop TestAHandStartedRunWaitsForTheTrigger, cmd/validate TestScopedRunStartsNoUnrelatedWork, cmd/validate TestScopedMeasurementIsReusedOnlyForTheSameCell, cmd/loop TestABaselineIsMeasuredAtItsOwnCommit, cmd/loop TestInterruptedCycleResumesAtItsFirstUnpassedPhase, internal/landing TestATimedMeasurementAndALandingNeverRunTogether)

## Evidence and robustness

- bind source, model, data, recipe, policy and environment identities exactly, reuse or resume only when inputs and contracts match, keep replay bit-identical, and let one run serve every matching obligation (check: internal/evaluation TestInstructionResumeRejectsDifferentBindings, internal/capabilityruntime TestStoredResultIsReusedOnlyUnderItsOwnIdentity, internal/evaluation TestEvaluationAtAnUnchangedPlanReusesItsCampaign)
- a run never judges its own output, unknown provenance earns no compatible credit, evaluation decides on complete contracts over identical protocols, spreads inside round ranges are no move, failed serving requests count beside rates, and aggregate gains never hide a required regression (check: internal/runrecord TestTrainingDecisionWithholdsPromotionUntilEvaluation, internal/scorecard TestComparisonIsTyped, internal/scorecard TestServingCountsWhatUsersHit)
- persist terminal truth and obligations, keep publishes and retries idempotent without turning a failed write into a pass, recover from durable state, keep inputs immutable, validate rollback before retiring originals, and expose missing, invalid or partial state (check: internal/overgodb TestCommitIsIdempotentByKeyAndContent, internal/overgodb TestCheckpointGenerationsSurviveATornWrite, cmd/overgodb TestFailedReplacementKeepsTheLivePath)
- keep execution, verification and activation separate where verification is a recorded state rather than a run gate, honor guards and authorization, never silently reset or weaken acceptance, and fix failing checks rather than relabeling them (check: internal/modelrecipe TestActivateCapabilityRequiresBoundVerification, internal/modelrecipe TestModelStateReadsFromItsRecords, internal/guard TestGuardCorpus)
- a supervised verification of a recipe is ceilinged by an agent task contract or a delegation under one, published from its spec with `go run ./cmd/loop -publish-task <spec>` or `-publish-delegation <spec>` (check: internal/recipe TestAgentTaskContractIdentity, internal/modelrecipe TestPrototypeRecipeLifecycleAndRollback)
- one home per resource, bound workers, OS locks only (never stolen), and inside the machine a clock measures, reports and schedules rather than ending work, waiting on events, OS process exit or requester cancellation (check: internal/repoanalysis TestEntryAuthoritiesHoldOverTheTree, internal/processlock TestAcquireReleasedAfterProcessDeath, internal/repoanalysis TestNoClockEndsWorkInsideTheMachine)

## Efficiency and compute

- measure whole attempts with elapsed and summed parallel time apart, count repeated loads, reacquire only on invalidation, normalize external text at the boundary, select device checks by what each test executed, restrict promoted method changes to packages that can use them, run a test with no record by its lane's package reach, keep CPU work off GPU claims, remove unused code, and never rerun for a favorable result (check: internal/processmeasure TestStagesDivideARequest, internal/landing TestWhatAChangeReruns, internal/landing TestOnlyAnEmbeddingTestCanPromoteTheCommandsMethod, internal/landing TestAMethodSetChangeOwesTheTestsThatAskForIt, internal/landing TestALandingRunsNoCycleLane)
- run A/B speed checks on one loaded model with forced token ids and interleaved arms, round growing arenas up, lend memory between uses rather than freeing and reallocating, free the coldest expert slots across layers, and document every tuning value's minimized cost and measured inputs in its owning comment (check: cmd/benchmark TestPairedComparison, internal/cuda/executor TestPromptMemoryGivesBackItsLoan, internal/modeldevice TestReleaseKeepsTheHottestExperts, internal/repoanalysis TestTuningValuesNameTheirCost)
- treat installed capacity as distinct from budget, derive placement, chunking, residency, thresholds and optimizer settings from declarations, observations or math, keep parallel dispatch width-invariant and numerical contracts bit-exact, and wait or report limits when nothing fits (check: internal/server TestResidentFitAdmitsADeviceRunOnlyBesideTheServedModel, internal/hostmath TestDispatchSchedulingPreservesResults, internal/trainingprogram TestBuiltinOptimizerPolicyDerivesConfig)

## Training

- derive optimizer rates and momentum from `internal/trainingprogram/optimizer_policy.json` (`P^-0.6` fine-tuning, `P^-0.5` from init, momentum from N=30), keep optimizer math on device with only scalars crossing to host, and enter training through `cmd/train` (`-route`, `-objective`) (check: internal/trainingprogram TestBuiltinOptimizerPolicyDerivesConfig, internal/scratchtrain TestScratchResidentTrajectoryParity, cmd/train TestTrainRoutesEveryProbe)
- prefer native quantized fast paths guarded by held-out quality on the scorecard (check: internal/evaluation TestBBHAndMuSRPinnedOracleParity, internal/landing TestReachInvariants)

## Implementation and cleanup

- Go owns runtime, orchestration and tooling, CUDA runs through the kernel manifest, model-family facts live in artifacts and recipes rather than model-specific code, and numerical or gradient changes carry reference comparisons (check: cmd/kernel-manifest TestKernelManifestIsCurrent, internal/inferencesurface TestServingCodeNamesNoArchitecture, internal/optimizer TestDeviceMuonStepPlanMatchesHost)
- operating-system build tags, filename suffixes and `runtime.GOOS` branches live only inside the named OS homes while device paths and tests ask the driver or capability directly (check: internal/repoanalysis TestOperatingSystemCodeLivesInItsHomes)
- keep Python reference scripts in git-ignored `scripts/python_golden_references/` and only the exact SenseNova Euler, MOSS, Qwen4 and combine_sharegpt recorder sources as non-executable digest-checked fixture data, execute no Python through Go or the gate, keep scratch in `tmp/<row id>/`, binaries in `bin/`, `build/` git-ignored in the checkout, models and stores in `OVERGO_DATA_ROOT`, `adaptive_new` strictly read-only with no Go path naming it, llama.cpp for pinned GGML/tokenizer behavior, and exact provenance on external mechanisms (check: internal/repoanalysis TestPythonLivesOnlyInItsIgnoredPlace, internal/repoanalysis TestRecorderSourcesMatchTheirDigests, internal/routedlm TestFlowEulerStepMatchesTheFixtureBitForBit, internal/processcontrol TestProcessControlRefusesPythonAtRuntime, internal/repoanalysis TestOSExecLivesOnlyInProcessHomes, cmd/loop TestTmpEntryBelongsToAnOpenRowOrIsFinished, internal/dataroot TestEnvBaseWinsAndNamesAllRoots, internal/guard TestNoSessionWritesIntoTheReferenceTree)
- cleanup is deterministic code over declared places: keep only entries referenced by the store, git, an open row or a running process, delete finished leftovers on commit or record write, and require every fixture to have a test reader (check: cmd/loop TestCommitClearsWhatNothingHolds, cmd/loop TestLeftoversDeletesOnlyWhatItsTableMarksFinished, internal/repoanalysis TestEveryFixtureHasAReader)
- keep negative and inconclusive results, report denominators, exclusions, scope and environment, run real models one at a time smallest first, and use `cmd/validate` (`-scorecard`, `-run`, `-claims`, `-tests`, `-smoke`, `-parity`, `-receipt`, and `-record-verification` to publish a model's verification record from its committed `docs/verification/*-retained.json` spec) (check: internal/scorecard TestHeldoutReadingStatesItsCasesAndNoise, cmd/validate TestSelectValidation, cmd/validate TestParitySubcommandsReplaceTheirCommands, cmd/validate TestRetainedModelPublicationRecords)

## Sources of truth

| Surface | Holds |
| --- | --- |
| [skill.md](skill.md) | The system's doctrine. Sole root agent-instruction document |
| [docs/plan.json](docs/plan.json) | Rows, dependencies, acceptance and open work, and the decisions the code applies |
| OvergoDB | Artifacts, lineage, runs, decisions, findings, receipts (`go run ./cmd/overgodb query`) |
| [compatibility.json](compatibility.json) | Model and capability verification contracts |
| [kernels/manifest.json](kernels/manifest.json) | Kernel ABI, source and binary identities |
| [API manifest](docs/api_manifest.json) | Public commands, routes, document contracts |

- use existing homes only with contracts in docs, measurements in the store and history in Git, and never build parallel plans, ledgers, schedulers or recovery paths (check: internal/repoanalysis TestAliasMovesHaveOneOwner, internal/plan TestSinglePlanAuthority, cmd/gate TestClosureLedgerGone)

## Judgement

Rules no code can hold stand here, each stating why.

- propose a row only when it closes or speeds the loop or serves inference or training, because a row states its work and never its purpose
- change a costly or mistaken rule and the code that enforces it together, because following a rule that defeats its purpose repeats the harm in every session
- aim every change at capability, performance, development velocity or memory use, because the gate checks labels rather than aim
- prefer bold changes (rewritten slow path, deleted subsystem, new kernel, better data layout) over cautious increments, never shrinking to hand-checkable size, hedging with flags or shims, or deferring for fear of breaking checks, because ambition, scope and hedging are chosen before any diff exists
- before spending time on a check, name the user-visible failure and the decision its result could change, reuse an existing answer or remove the check and its scaffolding first, then seek the cheapest independent observation still missing, because a duplicate pass provides no independent evidence
- ambition is size of the gain rather than size of the change, because no check weighs gain against diff size
- keep correctness and quality intact, because they are broader than any one check while the gate and scorecard hold their parts
- resolve engineering questions from the code and evidence, reproduce suspicious measurements and check the arithmetic without waiting for an external answer, because deciding which explanation the evidence supports takes engineering judgement
- answer questions directly, carry out instructions as work, and bound only the answer to a bounded request rather than stopping the turn, because answering and working are the session's acts
- queue a new request as #1 once current work lands rather than interrupting mid-step, and reorder or split accepted rows from each step's result, because work order belongs to the session and scope does not
- state each predicted scorecard metric by exact name, call out deliberate regressions or internal-only work in words, and combine measured gains of one row into one landing, because intent and batching live outside the gate's syntax checks
- justify distribution, geometry or metric assumptions per model and task, reuse hot-path buffers, and scale up only on measured benefit, because fit and hot paths are measured per change
- adopt a reference's better structure literally and prove it costs here what it costs there rather than squeezing it into ours, because structural comparison requires reading both
- treat any hand step as a system defect (fix it where the current step reaches, else park it for triage, and use the system's path) and prove one real model end-to-end before claiming a path, because hand steps leave no trace and isolated parts do not prove the whole path
- report outcome, material measurements, checks and remaining obligations concisely, because a session's report to its reader is prose
