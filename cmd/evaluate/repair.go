package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"slices"
	"strings"
	"time"

	"overgo/internal/agenttool"
	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/gitauthority"
	"overgo/internal/landing"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodb"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
)

func repairPanel(ctx context.Context, through, replay string) (err error) {
	var receipt artifact.ID
	if replay != "" {
		receipt, err = artifact.ParseID(replay)
		if err != nil || receipt.Kind() != artifact.KindEvidence {
			return errors.New("evaluate: expected repair evidence ID")
		}
	} else if !gitauthority.ValidObjectID(through) {
		return errors.New("evaluate: expected full history commit")
	}
	roots, err := dataroot.Resolve()
	if err != nil {
		return err
	}
	store, err := overgodb.Open(roots.Store)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, store.Close()) }()
	var summary repairSummary
	if receipt.Valid() {
		summary, err = replayRepairs(ctx, store, ".", receipt)
	} else {
		build, buildErr := runrecord.ExecutableCodeCommit(".")
		if buildErr != nil {
			return buildErr
		}
		summary, err = freezeRepairs(ctx, store, ".", through, build)
	}
	if err != nil {
		return err
	}
	return json.NewEncoder(os.Stdout).Encode(summary)
}

// Only the receipt describes the outcome. Worker inputs have no solution
// commit, production diff, answer, cost, test result or later-wave context.
type repairTask struct {
	Wave int    `json:"wave"`
	Base string `json:"base_commit"`
	Rows string `json:"rows"`
}

// One gate invocation can verify several steps. Charge it once per commit,
// including failed attempts and preflights, never once per trailer or test.
type repairAttempt struct {
	Rows    string        `json:"rows"`
	Start   time.Time     `json:"start"`
	Kind    string        `json:"kind"`
	Outcome string        `json:"outcome"`
	Commit  string        `json:"commit,omitempty"`
	Base    string        `json:"base,omitempty"`
	Wall    time.Duration `json:"wall_ns"`
	CPU     time.Duration `json:"known_cpu_ns"`
}

type repairSource struct {
	Build    string          `json:"build"`
	Through  string          `json:"through"`
	Attempts []repairAttempt `json:"attempts"`
}

type repairCost struct {
	Attempts   int           `json:"attempts"`
	Preflights int           `json:"preflights"`
	Refused    int           `json:"refused"`
	Retries    int           `json:"commit_retries"`
	Wall       time.Duration `json:"summed_gate_wall_ns"`
	CPU        time.Duration `json:"known_cpu_ns"`
	MissingCPU int           `json:"missing_cpu"`
}

// repairLedger keeps missing effects or attribution explicit. A committer
// is not necessarily the proposer. Gate wall and device waits cannot tell
// us the solver's GPU time or an improvement in any scorecard cell.
type repairLedger struct {
	Commit    string     `json:"commit"`
	Rows      string     `json:"rows"`
	Checks    []string   `json:"assertion_checks,omitempty"`
	Decisions []string   `json:"recorded_decisions,omitempty"`
	Proposer  string     `json:"proposer"`
	Predicted string     `json:"predicted_effect"`
	Measured  string     `json:"measured_effect"`
	Cost      repairCost `json:"cost"`
	Excluded  string     `json:"excluded,omitempty"`
}

type repairHarness struct {
	Build       string      `json:"build"`
	Coordinator string      `json:"coordinator"`
	Policy      artifact.ID `json:"serving_policy"`
	// Historical panels carry their original catalog and inactive fields in
	// this order. Only replay reads them. New panels freeze just the bounds.
	Catalog      artifact.ID        `json:"catalog,omitzero"`
	Manuals      []agenttool.Manual `json:"inactive_manuals,omitempty"`
	Turns        int                `json:"turns"`
	Context      int                `json:"context_tokens"`
	Distillation json.RawMessage    `json:"distillation,omitempty"`
	Usage        json.RawMessage    `json:"opt_in_failure,omitempty"`
	Capture      *bool              `json:"capture_enabled,omitempty"`
}

// repairSummary describes a historical gate baseline, with the solver and
// device cost left unmeasured until an independent local repair trial runs.
type repairSummary struct {
	Receipt      artifact.ID    `json:"receipt,omitzero"`
	Source       artifact.ID    `json:"source"`
	Through      string         `json:"through"`
	Series       artifact.ID    `json:"series"`
	Commits      int            `json:"commits"`
	Excluded     map[string]int `json:"excluded"`
	Decisions    int            `json:"decision_records"`
	Verified     int            `json:"verified_fixes"`
	Waves        []int          `json:"waves"`
	All          repairCost     `json:"all_gate_cost"`
	VerifiedCost repairCost     `json:"verified_gate_cost"`
	Unmatched    int            `json:"unmatched_attempts"`
	WallPerFix   time.Duration  `json:"verified_gate_wall_ns_per_fix"`
	SolverGPU    *time.Duration `json:"solver_gpu_ns_per_fix"`
}

type repairArchive struct {
	Summary repairSummary  `json:"summary"`
	Harness repairHarness  `json:"harness"`
	Tasks   []repairTask   `json:"tasks"`
	Ledger  []repairLedger `json:"ledger"`
}

// freezeHarness records the policy and bounds used to identify one series.
func freezeHarness(build string) (repairHarness, error) {
	policy, found, err := modelrecipe.CatalogRuntimePolicy(recipe.TaskGeneration)
	if err != nil || !found || !gitauthority.ValidObjectID(build) {
		return repairHarness{}, errors.Join(err, errors.New("evaluation: missing repair build or serving bounds"))
	}
	h := repairHarness{
		Build: build, Coordinator: "internal/agentloop", Policy: policy.ID,
		Turns: policy.Serving.StoredResponses, Context: policy.Serving.MaxTokens,
	}
	return h, nil
}

func (c *repairCost) add(a repairAttempt) error {
	if a.Wall <= 0 || a.CPU < 0 || a.Wall > math.MaxInt64-c.Wall || a.CPU > math.MaxInt64-c.CPU || a.Rows == "" || a.Start.IsZero() || a.Outcome == "" || (a.Outcome == "landed") != (a.Commit != "") {
		return errors.New("evaluation: invalid repair gate charge")
	}
	c.Attempts++
	c.Wall += a.Wall
	c.CPU += a.CPU
	if a.CPU == 0 {
		c.MissingCPU++
	}
	if a.Kind == "preflight" {
		c.Preflights++
	}
	if a.Outcome != "landed" && a.Outcome != "preflight" {
		c.Refused++
	}
	return nil
}

// gateHistory cuts at the exact recorded landing. Include the first one's
// retries from the preceding interval, but no earlier unbound landings.
func gateHistory(ctx context.Context, root, through, build string) (repairSource, error) {
	s := repairSource{Through: through, Build: build}
	runs, err := landing.GateAttempts(ctx, root)
	if err != nil {
		return s, err
	}
	for _, r := range runs {
		if r.Outcome == "landed" && r.Commit == "" {
			s.Attempts = nil
			continue
		}
		a := repairAttempt{Rows: r.Reference, Start: r.Started.UTC(), Kind: r.Kind, Outcome: r.Outcome, Commit: r.Commit, Base: r.Base, Wall: r.Ended.Sub(r.Started), CPU: r.CPU}
		if r.CPUUnread != "" {
			a.CPU = 0
		}
		s.Attempts = append(s.Attempts, a)
		if r.Commit == through && r.Outcome == "landed" {
			return s, nil
		}
	}
	return s, errors.New("evaluation: boundary has no settled gate record")
}

// readRepairHistory uses ancestry order. Clock timestamps do not establish
// what a repair could have known. Batched and missing records stay visible.
func (s repairSource) readRepairHistory(ctx context.Context, root string) ([]repairCommit, error) {
	first := slices.IndexFunc(s.Attempts, func(a repairAttempt) bool { return a.Commit != "" })
	if first < 0 || !gitauthority.ValidObjectID(s.Attempts[first].Commit) || !gitauthority.ValidObjectID(s.Through) {
		return nil, errors.New("evaluation: missing immutable repair range")
	}
	start := s.Attempts[first].Commit
	log, err := gitauthority.Query(ctx, root, "log", "-z", "--first-parent", "--reverse", "--format=%H%x00%P%x00%(trailers:key=Landed-Row,valueonly,separator=%x2c)%x00%B", start+"^.."+s.Through)
	if err != nil {
		return nil, err
	}
	var commits []repairCommit
	for rest := string(log); rest != ""; {
		var c repairCommit
		for _, dst := range []*string{&c.id, &c.parent, &c.rows, &c.body} {
			var ok bool
			*dst, rest, ok = strings.Cut(rest, "\x00")
			if !ok {
				return nil, errors.New("evaluation: incomplete repair history")
			}
		}
		commits = append(commits, c)
	}
	if len(commits) == 0 || commits[0].id != start {
		return nil, errors.New("evaluation: repair start is outside first-parent history")
	}
	return commits, nil
}

type repairCommit struct{ id, parent, rows, body string }

func (c repairCommit) entry() repairLedger {
	e := repairLedger{Commit: c.id, Rows: c.rows, Proposer: "unknown", Measured: "unknown", Predicted: "unknown"}
	section := func(key string) string {
		_, s, _ := strings.Cut(c.body, "\n"+key+":\n")
		value, _, _ := strings.Cut(s, "\n\n")
		return strings.TrimSpace(value)
	}
	if v := section("Predicted effect"); v != "" {
		e.Predicted = v
	}
	if v := section("Measured effect"); v != "" {
		e.Measured = v
	}
	for line := range strings.Lines(section("Plan, since the last landing")) {
		if tail, ok := strings.CutPrefix(line, "- decision "); ok {
			if id, _, ok := strings.Cut(tail, " answered: "); ok && id != "" {
				e.Decisions = append(e.Decisions, id)
			}
		}
	}
	for line := range strings.Lines(c.body) {
		if who, ok := strings.CutPrefix(line, "Proposer: "); ok && strings.TrimSpace(who) != "" {
			e.Proposer = strings.TrimSpace(who)
		}
	}
	return e
}

// The strategy needs three successive waves to test accumulation. Keep all
// admitted commits in order and divide them as evenly as possible. A batch
// belongs to one wave, even when several checks caught its absence.
const repairWaves = 3

func (s repairSource) assemble(commits []repairCommit, source artifact.ID) (repairArchive, error) {
	var p repairArchive
	if len(commits) == 0 || len(s.Attempts) == 0 || s.Attempts[len(s.Attempts)-1].Commit != s.Through || commits[len(commits)-1].id != s.Through {
		return p, errors.New("evaluation: changed repair boundary")
	}
	harness, err := freezeHarness(s.Build)
	if err != nil {
		return p, err
	}
	series, err := artifact.JSONID(artifact.KindFile, harness)
	if err != nil {
		return p, err
	}
	p.Harness = harness
	total := &p.Summary
	*total = repairSummary{Through: s.Through, Source: source, Series: series, Commits: len(commits), Excluded: map[string]int{}, Waves: make([]int, repairWaves)}
	// A preflight or refusal belongs only to a later landing of its exact
	// reference. Keep abandoned rows in the window's total without guessing
	// which other fix, if any, they helped.
	pending := map[string][]repairAttempt{}
	byCommit := map[string][]repairAttempt{}
	seen := map[time.Time]bool{}
	for _, a := range s.Attempts {
		if seen[a.Start] || a.Kind != "commit" && a.Kind != "preflight" || a.Commit != "" && (a.Kind != "commit" || byCommit[a.Commit] != nil) {
			return p, errors.New("evaluation: repeated or unbound repair attempt")
		}
		seen[a.Start] = true
		if err := total.All.add(a); err != nil {
			return p, err
		}
		pending[a.Rows] = append(pending[a.Rows], a)
		if a.Commit != "" {
			byCommit[a.Commit] = pending[a.Rows]
			delete(pending, a.Rows)
		}
	}
	for _, group := range pending {
		total.Unmatched += len(group)
		attempts := 0
		for _, a := range group {
			if a.Kind == "commit" {
				attempts++
			}
		}
		total.All.Retries += max(0, attempts-1)
	}
	for i, c := range commits {
		if !gitauthority.ValidObjectID(c.id) || !gitauthority.ValidObjectID(c.parent) || i > 0 && c.parent != commits[i-1].id {
			return p, errors.New("evaluation: discontinuous repair history")
		}
		e := c.entry()
		total.Decisions += len(e.Decisions)
		runs := byCommit[c.id]
		delete(byCommit, c.id)
		if len(runs) > 0 {
			last := runs[len(runs)-1]
			if last.Base != "" && last.Base != c.parent || c.rows != "" && last.Rows != c.rows || c.rows == "" && last.Rows != landing.PlanOnlyRef {
				return p, fmt.Errorf("evaluation: changed repair parent or rows at %s", c.id)
			}
			for _, a := range runs {
				if err := e.Cost.add(a); err != nil {
					return p, err
				}
			}
			e.Cost.Retries = e.Cost.Attempts - e.Cost.Preflights - 1
			total.All.Retries += e.Cost.Retries
		}
		switch {
		case len(runs) == 0:
			e.Excluded = "missing gate record"
		case c.rows == "":
			e.Excluded = "no landed row"
		default:
			e.Checks = landing.AssertionChecks(c.body, c.parent)
			if len(e.Checks) == 0 {
				e.Excluded = "no complete assertion proof"
			}
		}
		if e.Excluded != "" {
			total.Excluded[e.Excluded]++
		} else {
			for _, a := range runs {
				if err := total.VerifiedCost.add(a); err != nil {
					return p, err
				}
			}
			total.VerifiedCost.Retries += e.Cost.Retries
			p.Tasks = append(p.Tasks, repairTask{Base: c.parent, Rows: c.rows})
		}
		p.Ledger = append(p.Ledger, e)
	}
	if len(byCommit) != 0 || len(p.Tasks) < repairWaves {
		return p, errors.New("evaluation: unmatched landing or too few repair waves")
	}
	total.Verified = len(p.Tasks)
	total.WallPerFix = total.VerifiedCost.Wall / time.Duration(total.Verified)
	for i := range p.Tasks {
		wave := i * repairWaves / len(p.Tasks)
		p.Tasks[i].Wave = wave + 1
		total.Waves[wave]++
	}
	return p, nil
}

var repairInputs = artifact.DocumentContract{Kind: artifact.KindEvidence, MediaType: artifact.JSONMediaType, Schema: "overgo/repair-attempts/v1"}
var repairEvidence = artifact.DocumentContract{Kind: artifact.KindEvidence, MediaType: artifact.JSONMediaType, Schema: "overgo/repair-panel/v1"}

var repairBounds = artifact.DocumentContract{Kind: artifact.KindFile, MediaType: artifact.JSONMediaType, Schema: "overgo/repair-harness/v1"}

// checkArchive checks the exact recorded series before accepting its
// chronological replay. An archived catalog confers no execution rights.
func (p repairArchive) checkArchive(ctx context.Context, store artifact.Reader, bounds repairHarness) error {
	h := p.Harness
	if h.Build != bounds.Build || h.Policy != bounds.Policy || h.Coordinator != bounds.Coordinator || h.Context != bounds.Context || h.Turns != bounds.Turns {
		return errors.New("evaluation: expired repair series")
	}
	content, err := artifact.RequireTypedContent(ctx, store, p.Summary.Series)
	if err != nil {
		return err
	}
	if err := repairBounds.ValidateContent(content, p.Summary.Series); err != nil {
		return err
	}
	id, err := artifact.JSONID(artifact.KindFile, h)
	if err != nil || id != p.Summary.Series {
		return errors.Join(err, errors.New("evaluation: changed repair harness"))
	}
	if !h.Catalog.Valid() && len(h.Manuals) == 0 && h.Capture == nil && h.Distillation == nil && h.Usage == nil {
		return nil
	}
	if h.Capture == nil || *h.Capture || len(h.Manuals) == 0 || h.Distillation == nil || h.Usage == nil {
		return errors.New("evaluation: invalid archived repair panel")
	}
	if _, err := agenttool.RequireCatalogSnapshot(ctx, store, h.Catalog); err != nil {
		return err
	}
	manuals := make([]agenttool.Manual, len(h.Manuals))
	for i, m := range h.Manuals {
		id, err := artifact.JSONID(artifact.KindRecipe, m)
		if err != nil {
			return err
		}
		manuals[i], err = agenttool.RequireManual(ctx, store, id)
		if err != nil {
			return err
		}
	}
	expected, err := agenttool.NewCatalogSnapshot(manuals)
	if err != nil || expected.ID != h.Catalog {
		return errors.Join(err, errors.New("evaluation: changed repair tool set"))
	}
	return nil
}

// replayRepairs reconstructs a historical receipt using its recorded build.
// It can read the original evidence but cannot publish it for a new build.
func replayRepairs(ctx context.Context, store artifact.Reader, root string, receipt artifact.ID) (repairSummary, error) {
	var zero repairSummary
	held, err := artifact.RequireJSON[repairArchive](ctx, store, repairEvidence, receipt)
	if err != nil {
		return zero, err
	}
	s, err := artifact.RequireJSON[repairSource](ctx, store, repairInputs, held.Summary.Source)
	if err != nil {
		return zero, err
	}
	source, err := artifact.JSONID(artifact.KindEvidence, s)
	if err != nil || source != held.Summary.Source {
		return zero, errors.Join(err, errors.New("evaluation: changed repair attempts"))
	}
	history, err := s.readRepairHistory(ctx, root)
	if err != nil {
		return zero, err
	}
	p, err := s.assemble(history, source)
	if err != nil {
		return zero, err
	}
	if err := held.checkArchive(ctx, store, p.Harness); err != nil {
		return zero, err
	}
	p.Harness, p.Summary.Series = held.Harness, held.Summary.Series
	id, err := artifact.JSONID(artifact.KindEvidence, p)
	if err != nil || id != receipt {
		return zero, errors.Join(err, errors.New("evaluation: repair panel replay changed"))
	}
	p.Summary.Receipt = receipt
	return p.Summary, nil
}

// freezeRepairs records the historical gate costs and chronological tasks.
func freezeRepairs(ctx context.Context, store artifact.Repository, root, through, build string) (repairSummary, error) {
	var zero repairSummary
	s, err := gateHistory(ctx, root, through, build)
	if err != nil {
		return zero, err
	}
	input, err := artifact.JSONContent(repairInputs, s)
	if err != nil {
		return zero, err
	}
	history, err := s.readRepairHistory(ctx, root)
	if err != nil {
		return zero, err
	}
	p, err := s.assemble(history, input.Descriptor.ID)
	if err != nil {
		return zero, err
	}
	bounds, err := artifact.JSONContent(repairBounds, p.Harness)
	if err != nil {
		return zero, err
	}
	record, err := artifact.JSONContent(repairEvidence, p)
	if err != nil {
		return zero, err
	}
	id := record.Descriptor.ID
	_, err = artifact.Publish(ctx, store, artifact.Batch{Key: "evaluation/repair-panel/" + id.String(), Contents: []artifact.Content{input, bounds, record}, Lineage: artifact.DependencyLineage(id, input.Descriptor.ID, p.Summary.Series)})
	if err != nil {
		return zero, err
	}
	p.Summary.Receipt = id
	return p.Summary, nil
}
