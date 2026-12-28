package runrecord

import (
	"errors"
	"strings"
	"sync"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// The legacy gate stopped publishing attempts. Its last command reader
// retired in 870bd5a98. Keep the old wire format here to verify stored
// evidence and the causal fixtures without linking a writer into commands.
const AttemptSchema = "overgo/gate-attempt/v1"
const AttemptMediaType = "application/vnd.overgo.gate-attempt+json"

var attemptContract = artifact.DocumentContract{
	Kind: artifact.KindEvidence, MediaType: AttemptMediaType, Schema: AttemptSchema,
}

const maxAttemptStrategyBytes = 128

// attemptSelection mirrors the gate's manifest selection measurements
// without importing the selector package: counts of check dispositions
// and the planning cost, exactly as measured.
type attemptSelection struct {
	Defined       int   `json:"defined"`
	Selected      int   `json:"selected"`
	Excluded      int   `json:"excluded"`
	Uncertainty   int   `json:"uncertainty"`
	CacheEligible int   `json:"cache_eligible"`
	CacheHits     int   `json:"cache_hits"`
	PlanningNS    int64 `json:"planning_ns"`
}

// attemptDiff is the candidate's observed change size.
type attemptDiff struct {
	Files      int `json:"files"`
	Insertions int `json:"insertions"`
	Deletions  int `json:"deletions"`
}

// AttemptRecord binds one gate run to the plan step it served.
type AttemptRecord struct {
	Version           uint16           `json:"version"`
	PlanItem          string           `json:"plan_item"`
	PlanStep          string           `json:"plan_step"`
	Strategy          string           `json:"strategy,omitzero"`
	Result            artifact.ID      `json:"result"`
	Recipe            artifact.ID      `json:"recipe"`
	CodeCommit        string           `json:"code_commit"`
	Outcome           Outcome          `json:"outcome"`
	Failure           string           `json:"failure,omitzero"`
	WallNS            uint64           `json:"wall_ns"`
	BaseManifest      artifact.ID      `json:"base_manifest,omitzero"`
	CandidateManifest artifact.ID      `json:"candidate_manifest,omitzero"`
	Selection         attemptSelection `json:"selection"`
	Diff              attemptDiff      `json:"diff"`
	StrategyID        artifact.ID      `json:"strategy_id,omitzero"`
	TaskContract      artifact.ID      `json:"task_contract,omitzero"`
	WorkLease         artifact.ID      `json:"work_lease,omitzero"`
	Environment       artifact.ID      `json:"environment,omitzero"`
	Trajectory        artifact.ID      `json:"trajectory,omitzero"`
	CostUnits         uint64           `json:"cost_units,omitzero"`
	// Causal explains why the attempt ran; a recovery trigger here
	// replaces the deleted duplicate recovered flag.
	Causal *CausalContext `json:"causal,omitempty"`
	ID     artifact.ID    `json:"-"`
}

var attemptCodec = sync.OnceValue(func() artifact.DocumentCodec[AttemptRecord] {
	return artifact.JSONDocumentCodec(
		"run record gate attempt", attemptContract.Kind, attemptContract.MediaType, attemptContract.Schema,
		canonicalizeAttempt, func(value AttemptRecord) artifact.ID { return value.ID },
		func(value *AttemptRecord, id artifact.ID) { value.ID = id },
	)
})

func canonicalizeAttempt(value *AttemptRecord) error {
	if value == nil || value.Version != artifact.InitialDocumentVersion {
		return errors.New("run record: invalid attempt version")
	}
	if strings.TrimSpace(value.PlanItem) == "" || strings.TrimSpace(value.PlanStep) == "" ||
		strings.ContainsAny(value.PlanItem+value.PlanStep, "/\x00\r\n\t ") {
		return errors.New("run record: attempt requires its plan item and step")
	}
	// Strategy is optional -- an interactive session declares none --
	// but a declared identity is one bounded token, never free text.
	if value.Strategy != "" &&
		(len(value.Strategy) > maxAttemptStrategyBytes || strings.ContainsAny(value.Strategy, " /\x00\r\n\t")) {
		return errors.New("run record: attempt strategy must be one bounded token")
	}
	if value.Result.Kind() != artifact.KindEvidence {
		return errors.New("run record: attempt requires the gate result it binds")
	}
	if !value.Recipe.Valid() {
		return errors.New("run record: attempt requires the gate recipe identity")
	}
	if !validCodeCommit(value.CodeCommit) {
		return errors.New("run record: attempt requires the verifying repository commit")
	}
	switch value.Outcome {
	case OutcomeSucceeded:
		if value.Failure != "" {
			return errors.New("run record: a succeeded attempt carries no failure")
		}
	case OutcomeFailed:
		if strings.TrimSpace(value.Failure) == "" {
			return errors.New("run record: a failed attempt names its failing step")
		}
	default:
		return errors.New("run record: invalid attempt outcome")
	}
	if value.WallNS == 0 {
		return errors.New("run record: attempt requires its measured wall")
	}
	if value.Selection.Defined < 0 || value.Selection.Selected < 0 || value.Selection.Excluded < 0 ||
		value.Selection.Uncertainty < 0 || value.Selection.CacheEligible < 0 ||
		value.Selection.CacheHits < 0 || value.Selection.PlanningNS < 0 ||
		value.Selection.CacheHits > value.Selection.CacheEligible {
		return errors.New("run record: attempt selection counts are not observations")
	}
	if value.Diff.Files < 0 || value.Diff.Insertions < 0 || value.Diff.Deletions < 0 {
		return errors.New("run record: attempt diff counts are not observations")
	}
	if err := validCausal(value.Causal); err != nil {
		return err
	}
	for _, authority := range []struct {
		id   artifact.ID
		kind artifact.Kind
	}{
		{value.StrategyID, artifact.KindProfile},
		{value.TaskContract, artifact.KindRecipe},
		{value.WorkLease, artifact.KindEvidence},
		{value.Environment, artifact.KindEvidence},
		{value.Trajectory, artifact.KindEvidence},
	} {
		if authority.id.Valid() && authority.id.Kind() != authority.kind {
			return errors.New("run record: invalid attempt authority")
		}
	}
	return nil
}

func NewAttemptRecord(record AttemptRecord) (AttemptRecord, error) {
	return attemptCodec().NewInitial(record)
}

func fixtureAttempt(t *testing.T) AttemptRecord {
	t.Helper()
	return AttemptRecord{
		PlanItem: "attempt-records", PlanStep: "do",
		Result:     testutil.ArtifactID(t, artifact.KindEvidence, "gate-result"),
		Recipe:     testutil.ArtifactID(t, artifact.KindRecipe, "gate-recipe"),
		WorkLease:  testutil.ArtifactID(t, artifact.KindEvidence, "work-lease"),
		CodeCommit: strings.Repeat("ab", 20),
		Outcome:    OutcomeSucceeded, WallNS: 42,
		Selection: attemptSelection{Defined: 17, Selected: 12, Excluded: 5, CacheEligible: 3, CacheHits: 2, PlanningNS: 7},
		Diff:      attemptDiff{Files: 2, Insertions: 40, Deletions: 3},
	}
}

// TestAttemptRecordRoundTrip pins the attempt contract: a validated
// record re-parses to the identical identity and observations.
func TestAttemptRecordRoundTrip(t *testing.T) {
	t.Parallel()
	// Earliest gate-attempt/v1 in the local archive, from commit 0f89dc1f0.
	const saved = `{"version":1,"plan_item":"merge-tightening-numeric","plan_step":"do","result":"evidence:sha256:5a98ce97641368a7ebd2643afabd1826a4ef07ab66d7e2e1e1826d0b5755326d","recipe":"recipe:sha256:630bd8e4b0b6ac318ca9331ce08d8ef3accea1581ca950ea073e4a421f7a714d","code_commit":"0f89dc1f0b2d2b91d48d9ea07f3bb50481a6d2c5","outcome":"failed","failure":"claims","wall_ns":35565721500,"base_manifest":"profile:sha256:2e16963a4754117710af69bc87033e3a9333856ee9495d867b0d883db47bb2c6","candidate_manifest":"profile:sha256:9c6305cfec5dbb2da5cec2fa7628689d094bf5c7b1ecf482be53b43f700db11e","selection":{"defined":17,"selected":17,"excluded":0,"uncertainty":2428,"cache_eligible":0,"cache_hits":0,"planning_ns":11410956900},"diff":{"files":73,"insertions":919,"deletions":571}}`
	record := testcheck.Must(attemptCodec().Parse([]byte(saved)))(t)
	content := testcheck.Must(attemptCodec().Content(record))(t)
	if record.ID.String() != "evidence:sha256:2a1875880d97eab1e810e9f328987165cab735128afc4458487555804a41caed" || string(content.Data) != saved || content.Descriptor.ID != record.ID || record.Failure != "claims" || record.Selection.Selected != 17 || record.Diff.Insertions != 919 {
		t.Fatalf("historical attempt changed: %+v", record)
	}
}

// TestAttemptRecordRefusesNonObservations pins fail-closed validation:
// an attempt cannot claim what the gate did not observe.
func TestAttemptRecordRefusesNonObservations(t *testing.T) {
	t.Parallel()
	corrupt := map[string]func(*AttemptRecord){
		"missing plan step":    func(a *AttemptRecord) { a.PlanStep = "" },
		"slash in plan item":   func(a *AttemptRecord) { a.PlanItem = "x/y" },
		"result not evidence":  func(a *AttemptRecord) { a.Result = a.Recipe },
		"placeholder commit":   func(a *AttemptRecord) { a.CodeCommit = "HEAD-at-activation" },
		"success with failure": func(a *AttemptRecord) { a.Failure = "test" },
		"failure without step": func(a *AttemptRecord) { a.Outcome = OutcomeFailed },
		"zero wall":            func(a *AttemptRecord) { a.WallNS = 0 },
		"hits above eligible":  func(a *AttemptRecord) { a.Selection.CacheHits = 9 },
		"negative diff":        func(a *AttemptRecord) { a.Diff.Deletions = -1 },
		"invalid outcome":      func(a *AttemptRecord) { a.Outcome = "maybe" },
		"free-text strategy":   func(a *AttemptRecord) { a.Strategy = "two words" },
		"strategy not profile": func(a *AttemptRecord) { a.StrategyID = testutil.ArtifactID(t, artifact.KindEvidence, "strategy") },
		"task not recipe":      func(a *AttemptRecord) { a.TaskContract = testutil.ArtifactID(t, artifact.KindProfile, "task") },
		"work lease not evidence": func(a *AttemptRecord) {
			a.WorkLease = testutil.ArtifactID(t, artifact.KindProfile, "work-lease")
		},
		"environment not evidence": func(a *AttemptRecord) {
			a.Environment = testutil.ArtifactID(t, artifact.KindProfile, "environment")
		},
		"trajectory not evidence": func(a *AttemptRecord) { a.Trajectory = testutil.ArtifactID(t, artifact.KindRecipe, "trajectory") },
		"negative planning cost":  func(a *AttemptRecord) { a.Selection.PlanningNS = -1 },
	}
	for name, mutate := range corrupt {
		record := fixtureAttempt(t)
		mutate(&record)
		if _, err := NewAttemptRecord(record); err == nil {
			t.Fatalf("%s: accepted a non-observation", name)
		}
	}
}
