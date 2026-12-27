package main

import (
	"context"
	"crypto/rand"
	_ "embed"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"overgo/internal/agentloop"
	"overgo/internal/agenttool"
	"overgo/internal/artifact"
	"overgo/internal/cuda/device"
	"overgo/internal/cuda/driver"
	"overgo/internal/dataroot"
	"overgo/internal/inference"
	"overgo/internal/jsonfile"
	"overgo/internal/model"
	"overgo/internal/modelapi"
	"overgo/internal/modelcli"
	"overgo/internal/overgodb"
	"overgo/internal/processcontrol"
	"overgo/internal/recipe"
	"overgo/internal/verifycmd"
)

// The original Q8_0 release passed all four tool tasks in the paired
// comparison. Pin its installed shards, active recipe and serving policy.
const (
	presenceWorker    = "Qwen4-35B-A3B"
	presenceModel     = "model:sha256:0114bb37da3082d74e39d4935fd8fc11bdbaa52e472e0d30a2df2d274b851509"
	presenceRecipe    = "recipe:sha256:5b211e325d7054858d3e05d3b3c362c9e479bc90aa939f29c2085f0370b4e7ec"
	presencePolicy    = "profile:sha256:6fdf19fbe64ccd1624d5991940be3a7303f81c49cafd402e41c8ddbe00bb3f67"
	presenceSelection = "evidence:sha256:a7243f19b1d2daf34eba560e3d955d3af40ee87b4d940d95707b3dc2c5f2a431"
)

type presenceProtocol struct {
	Panel, Rule, Selection                string
	Worker, Model, Recipe, Policy, Decode string
	Tools                                 artifact.ID
	Prompt                                string
	Turns, Context, Output                int
	Wall                                  time.Duration
	Search                                artifact.ID `json:",omitzero"`
	PositiveControls                      bool        `json:",omitempty"`
	Controls                              string      `json:",omitempty"`
	Information                           string      `json:",omitempty"`
	// Shown is the digest of the texts a run places first in its windows, where it places any.
	Shown string `json:",omitempty"`
}

func freezePresence(manuals []agenttool.Manual, wall time.Duration) (presenceProtocol, error) {
	catalog, err := agenttool.NewCatalogSnapshot(manuals)
	if err != nil {
		return presenceProtocol{}, err
	}
	p := presenceProtocol{presencePanel, presenceRule, presenceSelection, presenceWorker, presenceModel, presenceRecipe, presencePolicy, "plain greedy, thinking off", catalog.ID, repairPrompt, repairTurns, repairContext, repairOutput, wall, artifact.ID{}, false, "", "", ""}
	key, err := artifact.JSONID(artifact.KindProfile, p)
	if err != nil || key.DigestHex() != "7b88a60bafa261336eecdf2e04e8c52d67bb8ec13d0ef99c0de3dcfcd7fcd113" {
		return presenceProtocol{}, errors.Join(err, errors.New("changed worker protocol or budget"))
	}
	return p, nil
}

// freezeSearchPresence keeps the original task, worker, tools and limits.
// Bind the new turn policy separately so the original zero cannot be reused.
func freezeSearchPresence(manuals []agenttool.Manual, wall time.Duration) (presenceProtocol, artifact.ID, error) {
	p, err := freezePresence(manuals, wall)
	if err != nil {
		return presenceProtocol{}, artifact.ID{}, err
	}
	p.Prompt = searchPrompt
	series, err := artifact.JSONID(artifact.KindProfile, p)
	if err != nil || series.DigestHex() != "6255632923123976fcd27dc9667483a034f089d784e1b0106dde51798a9120c4" {
		return presenceProtocol{}, artifact.ID{}, errors.Join(err, errors.New("changed repair search policy"))
	}
	return p, series, nil
}

// Bind both the instructions and the executable selection and turn policy.
// Older protocols omit Search and retain their exact serialized identities.
//
//go:embed repair_source.go
var sourcePolicy string

//go:embed repair_worker.go
var turnPolicy string

//go:embed repair_judge.go
var judgePolicy string

func freezeSourcePresence(manuals []agenttool.Manual, wall time.Duration) (presenceProtocol, artifact.ID, error) {
	p, _, err := freezeSearchPresence(manuals, wall)
	if err != nil {
		return presenceProtocol{}, artifact.ID{}, err
	}
	p.Prompt = strings.Replace(sourcePrompt, "Turn %d of %d. Call one tool.", "Source snapshot at turn %d of %d. Batch independent inspections in one turn, or call repair.patch alone.", 1)
	p.Rule = "panel 1, midpoint sample of 12 from 80 after removing the tuning cases"
	p.Selection = "evidence:sha256:c7fdd53eca90e48ca42a1699b578de5089d475ad916f5f324d78c8e0b35ad3ec"
	// The largest one-file control needed 31991 argument tokens. Leave
	// another window for the request. The panel caps the turn count and
	// the three-minute wall budget still bounds each attempt.
	p.Output = 1 << 15
	p.Context = 2 * p.Output
	p.Turns = 128
	p.PositiveControls = true
	p.Controls = "1050b7b2428c53d2905bbf430e83782c481e78d6a6e0409f16a1812b4479f53c"
	// The added turn marker and stall exception apply only to the advice
	// arm. Pin the extended worker independently before using the original
	// search identity for its unchanged controls and historical receipts.
	worker, err := artifact.JSONID(artifact.KindProfile, []string{sourcePolicy, turnPolicy, judgePolicy, agenttool.RepairPolicy()})
	if err != nil || worker.DigestHex() != "6baa39ddc3265c8dd37e89ab0e08a678780cbf68622261a4d882ae836caf585a" {
		return presenceProtocol{}, artifact.ID{}, errors.Join(err, fmt.Errorf("changed repair worker %s", worker))
	}
	p.Search, err = artifact.ParseID("profile:sha256:" + freshWorker)
	if err != nil {
		return presenceProtocol{}, artifact.ID{}, err
	}
	series, err := artifact.JSONID(artifact.KindProfile, p)
	if err != nil || series.DigestHex() != "5cf272d6ba96ccb380d35125b81974606fd515f7edb4f874b4f46a639ce59528" {
		return presenceProtocol{}, artifact.ID{}, errors.Join(err, fmt.Errorf("changed source policy %s", series))
	}
	return p, series, nil
}

// The ladder's wider levels change what the judge says and the one sentence that
// tells the worker so. Each binds its own series, so no level's result stands in
// for another's.
var presenceInformation = map[string]struct{ says, series string }{
	showOutput: {"Tests are hidden. The judge reports the failing output of the base and of each tested patch.", "d7b77d6f6245e20c2c67761b916a99bcd510fbc339fd34fe179d0a067ff6e205"},
	showTests:  {"The tests are listed and can be read, never edited. The judge reports the failing output of the base and of each tested patch.", "b55f68e616de85ae682bfe69005c5c5fe7b487184678a2520b9b05492b2d18e0"},
}

func (p presenceProtocol) informed(shows string) (presenceProtocol, artifact.ID, error) {
	level, known := presenceInformation[shows]
	if !known {
		return presenceProtocol{}, artifact.ID{}, fmt.Errorf("unknown information level %q", shows)
	}
	p.Information = shows
	p.Prompt = strings.Replace(p.Prompt, "Tests are hidden.", level.says, 1)
	series, err := artifact.JSONID(artifact.KindProfile, p)
	if err != nil || series.DigestHex() != level.series {
		return presenceProtocol{}, artifact.ID{}, errors.Join(err, fmt.Errorf("changed information level %s %s", shows, series))
	}
	return p, series, nil
}

// Measured independently of the worker. Only the offline report sees
// the size and timing of the reference patch.
type repairControl struct {
	Hunks, Tokens int
	Judge         time.Duration
	Script        string
}

type presenceReading struct {
	Controls []repairControl `json:",omitempty"`
	Protocol presenceProtocol
	Cases    []presenceCase
	Started  time.Time
	CardWall time.Duration
	Attempts []presenceAttempt
	Solved   int
	Verdict  string
	// Reused names, for each leading attempt the search did not generate, the receipt it stands in.
	Reused   []artifact.ID  `json:",omitempty"`
	Editor   *editorReply   `json:",omitempty"`
	Stopped  string         `json:",omitempty"`
	Screened []auditedSolve `json:",omitempty"`
}

type presenceExport struct {
	Interpretation                             string `json:",omitempty"`
	CasesTested                                int    `json:",omitempty"`
	Receipt                                    artifact.ID
	Reading                                    presenceReading
	Calibration                                []repairScore
	EstimatedFeasible, SolvedEstimatedFeasible int
	Stages                                     repairStages
	// The audit of the reading's verified patches, and the receipt it is stored under.
	Audit        *solveAudit `json:",omitempty"`
	AuditReceipt artifact.ID `json:",omitzero"`
	// Exposures tallies a search by what each of its repairs had been shown before.
	Exposures map[string]searchCount `json:",omitempty"`
	Price     *lessonPrice           `json:",omitempty"`
	Lessons   *lessonDocument        `json:",omitempty"`
}

// Reproduction and localization count cases. A case may have several
// independent undo assertions and submit several revisions to the judge.
type repairStages struct {
	Reproduced, ReadFile, ReadLine, EditedFile, EditedLine                int
	UndoAssertions, Submitted, Tested, BuildOrIncomplete, AssertionFailed int
	OriginalPassed, NeighborFailed, Verified                              int
	WallLimitRanks                                                        []int
	InterruptedRanks                                                      []int `json:",omitempty"`
	// Withdrawn ranks are verified patches whose credit the audit took back.
	Withdrawn []int `json:",omitempty"`
}

func (s *repairStages) add(a presenceAttempt, score repairScore, rank int) {
	if score.Reproduced {
		s.Reproduced++
		s.UndoAssertions += len(a.Undo)
	}
	if score.ReadFile {
		s.ReadFile++
	}
	if score.ReadLine {
		s.ReadLine++
	}
	if score.EditedFile {
		s.EditedFile++
	}
	if score.EditedLine {
		s.EditedLine++
	}
	s.Submitted += score.Submitted
	s.Tested += score.Tested
	s.BuildOrIncomplete += score.BuildOrIncomplete
	s.AssertionFailed += score.AssertionFailed
	s.OriginalPassed += score.OriginalPassed
	s.NeighborFailed += score.OriginalPassed - score.Verified
	s.Verified += score.Verified
	if a.Outcome == "wall limit" {
		s.WallLimitRanks = append(s.WallLimitRanks, rank)
	}
	if a.Outcome == interrupted {
		s.InterruptedRanks = append(s.InterruptedRanks, rank)
	}
}

// Score the immutable attempts on export. Wall includes preparation and
// judging. A failed build can also report failing tests from another package.
// Count such a patch once, as incomplete.
type repairScore struct {
	EstimatedControlWall                                                            time.Duration
	Reproduced, ReadFile, ReadLine, EditedFile, EditedLine                          bool
	Base                                                                            string
	FailureMatched, SolveMatched                                                    bool
	WallDelta                                                                       time.Duration
	Submitted, Tested, BuildOrIncomplete, AssertionFailed, OriginalPassed, Verified int
}

func (a presenceAttempt) score() repairScore {
	s := repairScore{
		Base: a.Base, Reproduced: len(a.Undo) > 0 && len(a.UndoStreams) >= len(a.Undo), FailureMatched: a.PredictedFailure == a.Undo[0],
		SolveMatched: a.PredictedSolve == (a.Outcome == "verified"), WallDelta: a.Wall - a.PredictedWall,
	}
	for i, turn := range a.Turns {
		if calls := turn.Reply.ToolCalls; len(calls) != 1 || calls[0].Function.Name != "repair.patch" {
			continue
		}
		s.Submitted++
		if len(turn.Streams) == 0 {
			continue
		}
		s.Tested++
		switch {
		case turn.Result == "verified" && a.Outcome == "verified" && i == len(a.Turns)-1:
			s.OriginalPassed++
			s.Verified++
		case turn.verdict() == "protected neighbor failed":
			s.OriginalPassed++
		case strings.HasPrefix(turn.Result, "failed Test"):
			s.AssertionFailed++
		default:
			s.BuildOrIncomplete++
		}
	}
	return s
}

// Feasibility ran the exact successful patches through the repair tools
// and original checks. Reuse stream digests and costs. Keep source and caches separate.
func (p *presenceReading) loadControls(roots dataroot.Roots) error {
	p.Controls = make([]repairControl, len(p.Cases))
	dir := filepath.Join(roots.RoleRoot(dataroot.RoleExperiments), "repair-panel", "b5b1d60943dd", "coupled")
	for i, pin := range presencePins {
		var record struct {
			Case    presenceCase
			Outcome string
			Streams []string
			repairControl
		}
		if err := jsonfile.Decode(filepath.Join(dir, fmt.Sprintf("case-%02d.json", pin.Rank)), &record); err != nil {
			return err
		}
		c := p.Cases[i]
		if record.Outcome != "verified" || record.Case.Base != c.Base || record.Case.Neighbor != c.Neighbor ||
			!slices.Equal(record.Case.Paths, c.Paths) || !slices.Equal(record.Case.Checks, c.Checks) || len(record.Streams) == 0 || record.Judge <= 0 || record.Tokens <= 0 || record.Hunks <= 0 {
			return fmt.Errorf("changed positive controls at rank %d", pin.Rank)
		}
		p.Attempts[i].Base = c.Base
		p.Attempts[i].PositiveStreams = record.Streams
		p.Controls[i] = record.repairControl
	}
	return p.checkControls()
}

func (p presenceReading) controlID() (artifact.ID, error) {
	rows := make([][]string, len(p.Attempts))
	for i, a := range p.Attempts {
		rows[i] = append([]string{a.Base}, a.PositiveStreams...)
	}
	return artifact.JSONID(artifact.KindEvidence, []any{rows, p.Controls})
}

func (p presenceReading) checkControls() error {
	if p.Protocol.Controls == "" {
		return nil // Earlier tuning trials ran their own controls.
	}
	id, err := p.controlID()
	if err != nil || id.DigestHex() != p.Protocol.Controls {
		return errors.Join(err, errors.New("expired repair positive controls"))
	}
	return nil
}

func (p presenceReading) verify(protocol presenceProtocol) error {
	done := len(p.Attempts)
	if p.Stopped != "" {
		done = p.completed()
		if !adviceRule(protocol.Rule) || done == len(p.Attempts) || p.Verdict != "stopped" {
			return errors.New("invalid stopped screen")
		}
	}
	return p.checkAttempts(protocol, done)
}

// interrupted is the outcome of an attempt its run died in. It is charged as it stands and never verified.
const interrupted = "interrupted"

// forfeit charges the attempt a dead run left in flight as interrupted, with the turns it had recorded, and returns
// the next attempt's place. The problem gets no second generation, and the rest of the panel is not lost to it. The
// caller says the run is dead: a living one loses its next publication to this one's.
func (p *presenceReading) forfeit(protocol presenceProtocol) (int, error) {
	next := slices.IndexFunc(p.Attempts, func(a presenceAttempt) bool { return a.Outcome == "" })
	if p.Verdict != "in flight" || next < 0 {
		return 0, errors.New("no worker attempt is in flight")
	}
	p.Attempts[next].Outcome = interrupted
	p.Verdict = "checkpoint"
	if next+1 == len(p.Attempts) {
		p.Verdict = protocol.zeroVerdict()
		if p.Solved > 0 {
			p.Verdict = "presence only"
		}
	}
	return next + 1, p.checkAttempts(protocol, next+1)
}

// Only a checkpoint between attempts may advance. A crash during generation
// leaves an explicit claim, never a second chance at the same problem.
func (p presenceReading) checkpoint(protocol presenceProtocol) (int, error) {
	next := slices.IndexFunc(p.Attempts, func(a presenceAttempt) bool { return a.Outcome == "" })
	if p.Verdict != "checkpoint" || p.Stopped != "" || next <= 0 {
		return 0, errors.New("missing completed worker prefix")
	}
	return next, p.checkAttempts(protocol, next)
}

func (p presenceReading) checkAttempts(protocol presenceProtocol, done int) error {
	selection, err := artifact.JSONID(artifact.KindEvidence, p.Cases)
	if err != nil || selection.String() != protocol.Selection || len(p.Cases) != len(p.Attempts) || p.Protocol != protocol || p.Started.IsZero() || p.CardWall <= 0 ||
		len(p.Attempts) != len(presencePins) && !panelRun(protocol.Rule) || len(p.Reused) > done {
		return errors.Join(err, errors.New("incomplete or expired worker presence"))
	}
	if err := p.checkControls(); err != nil {
		return err
	}
	if !editorRule(protocol.Rule) && len(p.Screened) != 0 {
		return errors.New("unexpected strategy audits")
	}
	solved := 0
	for i, a := range p.Attempts {
		// Later strategy groups carry only their pinned positive controls
		// until the preceding group qualifies.
		if editorRule(protocol.Rule) && i >= done && a.PredictedFailure == "" &&
			a.Base == p.Cases[i].Base && a.Wall == 0 && a.CPU == 0 && len(a.Undo)+len(a.UndoStreams)+len(a.Turns) == 0 && a.Outcome == "" {
			continue
		}
		if a.Base != p.Cases[i].Base || a.PredictedFailure == "" || a.PredictedWall != protocol.Wall || len(a.Undo) != len(p.Cases[i].Checks) || a.Wall <= 0 || a.CPU <= 0 || len(a.Turns) > protocol.Turns {
			return fmt.Errorf("invalid attempt %d", i)
		}
		// A chain stops at its first failing assertion on undo. A solve
		// owes every invocation of every chain and its protected neighbor.
		all, undo := 1, 0
		for n, check := range p.Cases[i].Checks {
			parsed, err := verifycmd.ParseVerify(check)
			if err != nil {
				return err
			}
			segment := slices.IndexFunc(parsed.Segments, func(s verifycmd.VerifySegment) bool { return s.Target.RunsTest(a.Undo[n]) })
			if protocol.PositiveControls && a.Base == cellCreditBase && a.Undo[n] != cellCreditUndo {
				return fmt.Errorf("wrong independent undo assertion %d", i)
			}
			if segment < 0 || n == 0 && a.PredictedFailure != parsed.Segments[0].Target.Names[0] {
				return fmt.Errorf("wrong undo assertion %d", i)
			}
			undo += segment + 1
			all += len(parsed.Segments)
		}
		if len(a.UndoStreams) != undo || a.PredictedSolve || protocol.PositiveControls && len(a.PositiveStreams) != all {
			return fmt.Errorf("missing control evidence %d", i)
		}
		if i >= done {
			if a.Outcome != "" || len(a.Turns) != 0 {
				return fmt.Errorf("attempt %d after a gap", i)
			}
			continue
		}
		if a.Outcome == interrupted {
			// A dead run's attempt is charged with whatever it had recorded, and that may be nothing.
			continue
		}
		if len(a.Turns) == 0 {
			return fmt.Errorf("empty attempt %d", i)
		}
		for _, turn := range a.Turns {
			if turn.Generation <= 0 || turn.PromptTokens <= 0 || turn.PromptTokens+turn.OutputTokens > protocol.Context || turn.OutputTokens > protocol.Output {
				return fmt.Errorf("missing or over-budget generation %d", i)
			}
		}
		last := a.Turns[len(a.Turns)-1]
		switch a.Outcome {
		case "verified":
			if last.Result != "verified" || len(last.Streams) != all || len(last.Reply.ToolCalls) != 1 || last.Reply.ToolCalls[0].Function.Name != "repair.patch" {
				return fmt.Errorf("unverified repair %d", i)
			}
			solved++
		case "no progress":
			if protocol.Prompt == sourcePrompt && !repeatedInspection(a.Turns) || protocol.Prompt != sourcePrompt && !stalled(a.Turns) && !(len(a.Turns) > 1 && len(last.Streams) == 0 && stalled(a.Turns[:len(a.Turns)-1])) {
				return fmt.Errorf("missing repeated inspection %d", i)
			}
		case "turn limit":
			if len(a.Turns) != protocol.Turns {
				return fmt.Errorf("early turn limit %d", i)
			}
		case "no single tool call":
			if len(last.Reply.ToolCalls) == 1 {
				return fmt.Errorf("unanswered call %d", i)
			}
		case "malformed tool call":
			if last.Result != a.Outcome {
				return fmt.Errorf("missing format error %d", i)
			}
		case "wall limit":
			if a.Wall < protocol.Wall {
				return fmt.Errorf("early timeout %d", i)
			}
		default:
			return fmt.Errorf("missing verdict %d", i)
		}
	}
	if done < len(p.Attempts) && solved == p.Solved {
		return nil
	}
	if solved != p.Solved || solved == 0 && p.Verdict != protocol.zeroVerdict() || solved > 0 && p.Verdict != "presence only" {
		return errors.New("wrong worker presence count")
	}
	return nil
}

func (p presenceProtocol) zeroVerdict() string {
	if p.PositiveControls && p.Prompt != sourcePrompt {
		return "no verified repair"
	}
	return "worker ceiling" // Preserve historical receipts.
}

var presenceEvidence = artifact.DocumentContract{Kind: artifact.KindEvidence, MediaType: artifact.JSONMediaType, Schema: "overgo/repair-presence/v1"}

func (p presenceReading) publish(ctx context.Context, path, alias string, previous artifact.ID) (artifact.ID, error) {
	if p.Verdict == "checkpoint" {
		if _, err := p.checkpoint(p.Protocol); err != nil {
			return artifact.ID{}, err
		}
	}
	record, err := artifact.JSONContent(presenceEvidence, p)
	if err != nil {
		return artifact.ID{}, err
	}
	store, err := overgodb.OpenContext(ctx, path)
	if err != nil {
		return artifact.ID{}, err
	}
	id := record.Descriptor.ID
	panel, err := artifact.ParseID(presencePanel)
	if err == nil {
		// Repeating a batch key replays its prior success before checking
		// the alias. Each claimant must win its own compare-and-swap.
		key := "evaluation/worker-presence/" + id.String()
		if p.Verdict == "in flight" || p.Verdict == "editing" {
			key += "/" + rand.Text()
		}
		_, err = artifact.CommitBatch(ctx, store, artifact.Batch{Key: key, Contents: []artifact.Content{record}, Aliases: []artifact.AliasBinding{artifact.AliasMove(alias, id, previous)}, Lineage: artifact.DependencyLineage(id, panel)})
	}
	return id, errors.Join(err, store.Close())
}

func presencePath(roots dataroot.Roots, suffix string) string {
	return filepath.Join(roots.RoleRoot(dataroot.RoleExperiments), "worker-presence"+suffix+".json")
}

func (p presenceReading) export(roots dataroot.Roots, id artifact.ID, protocol presenceProtocol, audit *solveAudit, audited artifact.ID, plan searchPlan) error {
	if err := p.verify(protocol); err != nil {
		return err
	}
	suffix := "-fresh"
	if protocol.PositiveControls && protocol.Prompt != sourcePrompt {
		suffix = "-calibration-" + protocol.Search.DigestHex()[:12]
		if protocol.Information != "" {
			suffix += "-" + protocol.Information
		}
		if protocol.Selection == presenceSelection {
			suffix += "-original"
		}
	}
	stage, ranks, err := freshStageOf(protocol)
	if err != nil {
		return err
	}
	if stage != 0 {
		suffix = fmt.Sprintf("-qualification-%s-stage%d", protocol.Search.DigestHex()[:12], stage)
	}
	var exposures []string
	var control *searchBaseline
	export := presenceExport{Receipt: id, Reading: p, Stages: repairStages{WallLimitRanks: []int{}}, Audit: audit, AuditReceipt: audited}
	if protocol.Rule == fixedRule {
		// A tagged verifier has the exports and history, never the live store.
		export.Lessons = plan.lessons
	}
	kept := false
	if panelRun(protocol.Rule) {
		panel, err := frozenPanel()
		if err != nil {
			return err
		}
		table, err := heldSearch()
		if err != nil {
			return err
		}
		stands, name := table.Run, "search"
		if run, scoped := scopedRunOf(protocol.Rule); scoped {
			scopes, err := scopeTable(run.held, run.table)
			if err != nil {
				return err
			}
			stands, name = scopes.Run, run.name
			if protocol.Shown != "" {
				control = stands
				export.Price, err = plan.price(export, stands)
				if err != nil {
					return err
				}
			}
		}
		suffix, kept = fmt.Sprintf("-%s-%s-wave%d", name, protocol.Search.DigestHex()[:12], panel.Wave), stands != nil && stands.Receipt == id
		for _, c := range p.Cases {
			at := slices.IndexFunc(panel.Repairs, func(r panelRepair) bool { return r.Case != nil && r.Case.Base == c.Base })
			if at < 0 {
				return errors.New("the run read a repair the panel does not hold")
			}
			ranks, exposures = append(ranks, panel.Repairs[at].Rank), append(exposures, panel.Repairs[at].Exposure)
		}
	}
	path := presencePath(roots, suffix)
	for i, a := range p.Attempts {
		if a.Outcome == "" {
			break
		}
		score := a.score()
		if score.Tested > 0 {
			export.CasesTested++
		}
		if len(p.Controls) > 0 {
			// A single known patch at 80 tokens/s plus the measured judge.
			// Excludes thinking, reading and retries. A shorter fix can exist.
			c := p.Controls[i]
			score.EstimatedControlWall = c.Judge + time.Duration(c.Tokens)*time.Second/80
			if c.Tokens <= protocol.Output && score.EstimatedControlWall <= protocol.Wall {
				export.EstimatedFeasible++
				if a.Outcome == "verified" {
					export.SolvedEstimatedFeasible++
				}
			}
		}
		if err := score.localize(context.Background(), p.Cases[i], a); err != nil {
			return err
		}
		rank := (2*i + 1) * 92 / 24
		if len(p.Controls) > 0 {
			rank = presencePins[i].Rank
		}
		if len(ranks) > 0 {
			rank = ranks[i]
		}
		export.Stages.add(a, score, rank)
		withdrawn := a.Outcome == "verified" && audit.withdrawn(a.Base)
		if withdrawn {
			export.Stages.Withdrawn = append(export.Stages.Withdrawn, rank)
		}
		if len(exposures) > 0 {
			if export.Exposures == nil {
				export.Exposures = map[string]searchCount{}
			}
			count := export.Exposures[exposures[i]]
			count.add(i < len(p.Reused), score.Tested > 0, a.Outcome == "verified", withdrawn)
			export.Exposures[exposures[i]] = count
		}
		export.Calibration = append(export.Calibration, score)
	}
	export.Interpretation = p.Verdict
	if plan.screen != nil {
		export.Interpretation = "spent screen only"
		if p.Stopped != "" {
			export.Interpretation = p.Stopped
		}
	}
	if protocol.Rule == citedRule && export.Price != nil {
		export.Interpretation = "null: cited did not earn four net audited gains within the scoped budget"
		if export.Price.Qualifies {
			export.Interpretation = "cited qualifies for the wave one placebo"
		}
	}
	if id.DigestHex() == "35ce14facbf1e752c136a6f8e5507279923cd076ee17f3cd2cd56f4ef3cc20b5" {
		export.Interpretation = "harness limited: all attempts ended at the repeat guard"
	}
	report := map[string]any{
		"receipt": id, "solved": p.Solved, "credited": p.Solved - len(export.Stages.Withdrawn), "audit": audited.String(), "attempts": p.completed(), "verdict": export.Interpretation, "cases_tested": export.CasesTested,
		"estimated_feasible": export.EstimatedFeasible, "solved_estimated_feasible": export.SolvedEstimatedFeasible,
		"stages": export.Stages, "exposures": export.Exposures, "reused": len(p.Reused), "kept": kept,
	}
	if export.Price != nil {
		report["price"] = export.Price
		if plan.scoped != nil && p.Stopped == "" && p.completed() == len(p.Attempts) {
			readings, err := repairArmReadings(*plan.scoped, p, solveAudit{Solves: control.Audited}, *audit, exposures)
			if err != nil {
				return err
			}
			report["paired_attempt_costs"] = readings
		}
	}
	if plan.screen != nil {
		run, _ := scopedRunOf(protocol.Rule)
		report["screen"] = append(plan.screen.Controls, plan.screen.score(run.name, export))
	}
	if err := jsonfile.Write(path, export, 0600); err != nil {
		return err
	}
	return json.NewEncoder(os.Stdout).Encode(report)
}

// originalReading is the reading whose cases and controls the first spent set runs with, held to its digest.
func originalReading(roots dataroot.Roots) (presenceReading, error) {
	var held presenceExport
	if err := jsonfile.DecodeStrict(presencePath(roots, "-stateful"), &held); err != nil {
		return presenceReading{}, err
	}
	id, err := artifact.JSONID(artifact.KindEvidence, held.Reading)
	if err != nil || id.DigestHex() != "d114473bbfbd2bcf0824a626fe3b926bea67c61b8a2c3875dc72489af4e8a7b5" {
		return presenceReading{}, errors.Join(err, errors.New("changed original calibration controls"))
	}
	return held.Reading, nil
}

// workerPresence freezes before the first generation and advances a single
// compare-and-swap binding after each charged attempt. An interrupted panel
// cannot silently rerun a task or publish a ceiling.
//
// A fresh stage scores the worker the ladder measured, at the level it measured, on repairs frozen before it ran.
func workerPresence(ctx context.Context, budget time.Duration, original bool, fresh int, search bool, scoped string, shows string, forfeit bool, action string, attempt func() (context.Context, context.CancelFunc)) (err error) {
	roots, err := dataroot.Resolve()
	if err != nil {
		return err
	}
	manuals, err := agenttool.RepairManuals()
	if err != nil {
		return err
	}
	protocol, series, err := freezeSourcePresence(manuals, budget)
	if err == nil && shows != "" {
		protocol, series, err = protocol.informed(shows)
	}
	if err != nil {
		return err
	}
	var prior presenceReading
	if original {
		if prior, err = originalReading(roots); err != nil {
			return err
		}
		controls, err := prior.controlID()
		if err != nil {
			return err
		}
		protocol.Selection, protocol.Rule, protocol.Controls = presenceSelection, presenceRule, controls.DigestHex()
		series, err = artifact.JSONID(artifact.KindProfile, protocol)
		if err != nil {
			return err
		}
	}
	var frozen []freshControl
	if fresh != 0 {
		held, err := frozenRepairs()
		if err != nil {
			return err
		}
		frozen = held.stage(fresh)
		if len(frozen) != len(presencePins) || original || shows != showTests || budget != held.Budget || protocol.Search.DigestHex() != freshWorker {
			return fmt.Errorf("a fresh stage scores twelve frozen repairs at the tests level and %v a task on worker %s", held.Budget, freshWorker[:12])
		}
		selection, controls, err := freshBinding(frozen)
		if err != nil {
			return err
		}
		protocol.Selection, protocol.Rule, protocol.Controls = selection.String(), fmt.Sprintf("%s; stage %d of 2", freshRule, fresh), controls.DigestHex()
		series, err = artifact.JSONID(artifact.KindProfile, protocol)
		if err != nil {
			return err
		}
	}
	db, err := overgodb.OpenReadOnly(roots.Store)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, db.Close()) }()
	root, err := os.Getwd()
	if err != nil {
		return err
	}
	if action == "qualify" {
		candidate, err := qualifyStrategy(ctx, db, roots, root, protocol, scoped)
		if err != nil {
			return err
		}
		return json.NewEncoder(os.Stdout).Encode(candidate)
	}
	var plan searchPlan
	under, paneled := scopedRunOf(scoped)
	if paneled = paneled || search; paneled {
		if original || fresh != 0 || search && scoped != "" {
			return errors.New("a run over the panel scores the panel once, not a spent set or a fresh stage")
		}
		rule := searchRule
		if scoped != "" {
			rule = under.rule
			plan, err = planScoped(ctx, db, roots, root, protocol, under)
		} else {
			plan, err = planSearch(ctx, db, root, protocol)
		}
		if err != nil {
			return err
		}
		fmt.Fprintf(os.Stderr, "panel run: %d repairs, %d of them standing as attempts already scored\n", len(plan.cases), len(plan.reused))
		if protocol, err = plan.bind(protocol, rule); err != nil {
			return err
		}
		if rule == placeboRule {
			cited := protocol
			cited.Rule = citedRule
			price, err := plan.checkExport(ctx, db, roots, cited, "cited")
			if err != nil {
				return err
			}
			if !price.Qualifies {
				return fmt.Errorf("placebo requires four net audited gains within %v; cited gained %d, lost %d and cost %v", scopedCardWall, price.Gained, price.Lost, price.ChargedWall)
			}
		}
		if series, err = artifact.JSONID(artifact.KindProfile, protocol); err != nil {
			return err
		}
	}
	alias := "evaluation.worker-presence." + series.String()
	previous, resuming, err := db.ResolveAlias(ctx, alias)
	if err != nil {
		return err
	}
	if action == "check" {
		fmt.Fprintf(os.Stderr, "series %s, stored reading %t\n", series, resuming)
		if plan.screen != nil {
			e, err := liveLesson(ctx, db, roots, protocol, scoped)
			if err != nil {
				return err
			}
			score, err := plan.checkAdvice(ctx, root, protocol, e)
			if err != nil {
				return err
			}
			return json.NewEncoder(os.Stdout).Encode(append(plan.screen.Controls, score))
		}
		price, err := plan.checkExport(ctx, db, roots, protocol, scoped)
		if err != nil {
			return err
		}
		return json.NewEncoder(os.Stdout).Encode(price)
	}
	if protocol.Shown != "" && !resuming {
		path := lessonPath(roots, scoped)
		if _, err := os.Stat(path); !errors.Is(err, os.ErrNotExist) {
			return errors.Join(err, fmt.Errorf("no binding for %s beside %s, refusing a duplicate run", series, path))
		}
	}
	// A stage that has begun is resumed, and one that is complete is audited and exported again. The rule gates a start.
	if fresh != 0 && !resuming {
		if err := freshStageDue(fresh); err != nil {
			return err
		}
	}
	cases := plan.cases
	if fresh != 0 {
		cases, err = freshCases(ctx, db, root, frozen)
	} else if !paneled {
		cases, err = presenceCases(ctx, db, root, prior.Cases)
	}
	if err != nil {
		return err
	}
	var p presenceReading
	start := 0
	if resuming {
		p, err = artifact.RequireJSON[presenceReading](ctx, db, presenceEvidence, previous)
		if err != nil {
			return err
		}
		if len(cases) != len(p.Cases) {
			return errors.New("worker selection size changed")
		}
		if protocol.Shown != "" {
			if err := plan.checkReuse(p); err != nil {
				return err
			}
		}
		for i, c := range cases {
			if c.Base != p.Cases[i].Base {
				return errors.New("worker base changed")
			}
			p.Cases[i].solution = c.solution
		}
		switch p.Verdict {
		case "editing":
			if !forfeit || !editorRule(protocol.Rule) || p.Editor != nil || p.completed() != len(p.Reused) {
				return errors.New("editor still active or interrupted, append forfeit only once its run is dead")
			}
			p.Editor = &editorReply{Failure: interrupted, Wall: protocol.Wall}
			p.Verdict, p.Stopped = "stopped", plan.screen.stop(p, p.completed())
			previous, err = p.publish(ctx, roots.Store, alias, previous)
			if err != nil {
				return err
			}
			return p.conclude(ctx, db, roots, cases, previous, protocol, alias, root, plan)
		case "in flight":
			if !forfeit {
				return fmt.Errorf("worker attempt interrupted or active at %s, refusing a duplicate generation (append forfeit to charge it as interrupted once its run is dead)", previous)
			}
			start, err = p.forfeit(protocol)
			if err != nil {
				return err
			}
			previous, err = p.publish(ctx, roots.Store, alias, previous)
			if err != nil {
				return err
			}
			if start == len(cases) {
				return p.conclude(ctx, db, roots, cases, previous, protocol, alias, root, plan)
			}
		case "checkpoint":
			start, err = p.checkpoint(protocol)
			if err != nil {
				return err
			}
		default:
			return p.conclude(ctx, db, roots, cases, previous, protocol, alias, root, plan)
		}
	}
	if plan.screen != nil && resuming && !p.pendingAudit() {
		if stop := plan.screen.stop(p, start); stop != "" {
			p.Verdict, p.Stopped = "stopped", stop
			previous, err = p.publish(ctx, roots.Store, alias, previous)
			if err != nil {
				return err
			}
			return p.conclude(ctx, db, roots, cases, previous, protocol, alias, root, plan)
		}
	}
	selection, err := artifact.JSONID(artifact.KindEvidence, cases)
	if err != nil || selection.String() != protocol.Selection {
		return errors.Join(err, errors.New("changed worker selection"))
	}
	pin, err := model.OpenPinnedRecipe(presenceWorker, roots.ResolveModelPath(presenceWorker))
	if err != nil {
		return err
	}
	path := pin.Paths()[0]
	desc, policy, err := modelcli.ResolveProgram(ctx, db, path)
	if err != nil || desc.Identity.Model.String() != protocol.Model || desc.Identity.Recipe.String() != protocol.Recipe || policy.ID.String() != protocol.Policy {
		return errors.Join(err, errors.New("expired repair worker"))
	}
	scratch := filepath.Join(root, "tmp", "rsi-repair")
	if err = os.MkdirAll(scratch, 0700); err != nil {
		return err
	}
	scratch, err = os.MkdirTemp(scratch, "presence-")
	if err != nil {
		return err
	}
	defer os.RemoveAll(scratch)
	modules, err := processcontrol.Output(ctx, processcontrol.Command{Path: "go", Args: []string{"env", "GOMODCACHE"}})
	if err != nil {
		return err
	}
	private, err := overgodb.Create(filepath.Join(scratch, "tools"))
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, private.Close()) }()
	if _, err = private.Commit(ctx, artifact.Batch{Key: "repair/identity", Artifacts: []artifact.Descriptor{{ID: desc.Identity.Recipe}}}); err != nil {
		return err
	}
	if _, err = agenttool.PublishManualCatalog(ctx, private, manuals); err != nil {
		return err
	}
	tools, err := repairTools(manuals)
	if err != nil {
		return err
	}
	if !resuming {
		p = presenceReading{Protocol: protocol, Cases: cases, Started: time.Now().UTC(), Attempts: make([]presenceAttempt, len(cases))}
		if original {
			for i, a := range prior.Attempts {
				p.Attempts[i].Base, p.Attempts[i].PositiveStreams = a.Base, a.PositiveStreams
			}
			if err := p.checkControls(); err != nil {
				return err
			}
		} else if fresh != 0 {
			for i, control := range frozen {
				p.Attempts[i].Base, p.Attempts[i].PositiveStreams = control.Case.Base, control.Streams
			}
			if err := p.checkControls(); err != nil {
				return err
			}
		} else if paneled {
			// The attempts that already stand lead, and the run generates from the first repair with none.
			copy(p.Attempts, plan.attempts())
			p.Reused, start = plan.sources, len(plan.reused)
			for _, a := range plan.reused {
				if a.Outcome == "verified" {
					p.Solved++
				}
			}
			if err := p.checkControls(); err != nil {
				return err
			}
		} else if err := p.loadControls(roots); err != nil {
			return err
		}
	}
	judges := make([]repairJudge, len(cases))
	views := make([]map[string]string, len(cases))
	// Only trusted bases populate the trial cache. Proposal builds
	// see that cache under a disposable overlay in repairJudge.run.
	cache := filepath.Join(scratch, "cache")
	if err := os.Mkdir(cache, 0700); err != nil {
		return err
	}
	// The card is held only during worker batches. A verified strategy
	// patch ends a batch, with the worker checkpoint already durable.
	generate := func(start, end int) (err error) {
		ordinal := device.DefaultOrdinal()
		card, err := driver.CardTurnOf(ordinal)
		if err != nil {
			return err
		}
		release, err := processcontrol.TakeCard(card, 0, processcontrol.CommandPurpose(), os.Stderr)
		if err != nil {
			return err
		}
		defer func() { err = errors.Join(err, release()) }()
		heldSince := time.Now()
		runner, err := modelcli.OpenRunner(ctx, roots.Store, path, inference.OpenOptions{DeviceOrdinal: ordinal, PromptCacheEntries: 1})
		if err != nil {
			return err
		}
		defer func() { err = errors.Join(err, runner.Close()) }()
		if int(runner.ModelProperties().ContextLength) < protocol.Context {
			return errors.New("worker context below search protocol")
		}
		loaded, err := runner.RecipeRuntimeDescription(recipe.TaskInference)
		if err != nil || loaded.Identity.Model != desc.Identity.Model || loaded.Identity.Recipe != desc.Identity.Recipe || runner.RuntimePolicy().ID != policy.ID {
			return errors.Join(err, errors.New("worker changed on load"))
		}
		id := agentloop.Identity{Recipe: desc.Identity.Recipe, Model: desc.Identity.Model, Node: desc.Outputs[0].Source.Node}
		priorWall := p.CardWall
		reply := func(ctx context.Context, offered []modelapi.ChatTool, q repairRequest) (repairTurn, error) {
			return nativeRepairTurn(ctx, runner, offered, q, protocol)
		}
		if editorRule(protocol.Rule) && p.Editor == nil {
			p.Verdict = "editing"
			p.CardWall = priorWall + time.Since(heldSince) + protocol.Wall
			previous, err = p.publish(ctx, roots.Store, alias, previous)
			if err != nil {
				return err
			}
			bounded, cancel := attempt()
			p.edit(bounded, plan.screen.Prompt, reply)
			cancel()
			p.CardWall = priorWall + time.Since(heldSince)
			p.Verdict = "checkpoint"
			if p.Stopped = plan.screen.stop(p, start); p.Stopped != "" {
				p.Verdict = "stopped"
			}
			previous, err = p.publish(context.WithoutCancel(ctx), roots.Store, alias, previous)
			if err != nil {
				return err
			}
		}
		for i := start; i < end && p.Stopped == ""; i++ {
			if err := ctx.Err(); err != nil {
				return err
			}
			p.CardWall = priorWall + time.Since(heldSince)
			if plan.screen != nil {
				if p.Stopped = plan.screen.stop(p, i); p.Stopped != "" {
					p.Verdict = "stopped"
					previous, err = p.publish(ctx, roots.Store, alias, previous)
					if err != nil {
						return err
					}
					break
				}
			}
			p.Verdict = "in flight"
			if protocol.Shown != "" {
				// A hard crash leaves only this claim. Reserve the attempt's budget until
				// the measured charge below replaces it, including on a reported error.
				p.CardWall += protocol.Wall
			}
			previous, err = p.publish(ctx, roots.Store, alias, previous)
			if err != nil {
				return err
			}
			reserved := p.CardWall
			a := &p.Attempts[i]
			runErr := a.charge(func() error {
				bounded, cancel := attempt()
				defer cancel()
				return a.solve(bounded, judges[i], views[i], private, id, protocol, tools, p.solverReply(i, plan.window(i), reply))
			})
			if runErr != nil && plan.screen != nil {
				// Even a failure recording CPU after a judged patch must leave the
				// claim on this attempt. Forfeiting it cannot consume its successor.
				a.Outcome = ""
			}
			if a.Outcome == "verified" {
				p.Solved++
			}
			p.CardWall = priorWall + time.Since(heldSince)
			if runErr != nil && plan.screen != nil {
				p.CardWall = max(p.CardWall, reserved)
			}
			if runErr == nil {
				p.Verdict = "checkpoint"
			}
			if i+1 == len(cases) && runErr == nil {
				p.Verdict = protocol.zeroVerdict()
				if p.Solved > 0 {
					p.Verdict = "presence only"
				}
			}
			previous, err = p.publish(context.WithoutCancel(ctx), roots.Store, alias, previous)
			if err != nil || runErr != nil {
				return errors.Join(err, runErr)
			}
			fmt.Fprintf(os.Stderr, "worker %d/%d %s in %v\n", i+1, len(cases), a.Outcome, a.Wall)
			if p.pendingAudit() {
				break
			}
		}
		return nil
	}
	var auditDir, auditCache, auditModules string
	for start < len(cases) && p.Stopped == "" {
		end := len(cases)
		if editorRule(protocol.Rule) {
			if p.pendingAudit() {
				if auditDir == "" {
					auditDir, auditCache, auditModules, err = repairBench(ctx, root, "audit-")
					defer os.RemoveAll(auditDir)
					if err != nil {
						return err
					}
				}
				solve, err := cases[start-1].audit(ctx, root, auditDir, auditCache, auditModules, protocol.Information, p.Attempts[start-1])
				if err != nil {
					return err
				}
				p.Screened = append(p.Screened, solve)
				fmt.Fprintf(os.Stderr, "audited %d/%d: %d tests held, %d broken, in %v\n", start, len(cases), solve.Held, len(solve.Broke), solve.Wall.Round(time.Second))
				previous, err = p.publish(context.WithoutCancel(ctx), roots.Store, alias, previous)
				if err != nil {
					return err
				}
			}
			if p.Stopped = plan.screen.stop(p, start); p.Stopped != "" {
				p.Verdict = "stopped"
				previous, err = p.publish(ctx, roots.Store, alias, previous)
				if err != nil {
					return err
				}
				break
			}
			misses := len(p.Reused) + len(rescueRanks)
			switch {
			case start < misses:
				end = misses
			case start < misses+protectedRepairs:
				end = misses + protectedRepairs
			}
		}
		for i := start; i < end; i++ {
			if views[i] != nil {
				continue
			}
			c := cases[i]
			dir := filepath.Join(scratch, c.Base)
			judges[i] = repairJudge{dir, cache, strings.TrimSpace(string(modules)), c, protocol.Information}
			fmt.Fprintf(os.Stderr, "checking base %d/%d\n", i+1, len(cases))
			if err := p.Attempts[i].charge(func() error {
				var err error
				// A restart has a fresh compiler cache. Warm it with only
				// unfinished bases so proposals never pay for a cold rebuild
				// on every patch. Preserve the prior preparation charges.
				a := &p.Attempts[i]
				prior := a.Undo
				a.Undo, a.UndoStreams = nil, nil
				views[i], err = a.prepare(ctx, judges[i], root, protocol.Wall)
				if err != nil {
					return err
				}
				if resuming && (!editorRule(protocol.Rule) || len(prior) != 0) && !slices.Equal(prior, a.Undo) {
					return fmt.Errorf("changed undo assertion at %d", i)
				}
				return nil
			}); err != nil {
				return err
			}
		}
		if err := generate(start, end); err != nil {
			return err
		}
		start = p.completed()
	}
	return p.conclude(ctx, db, roots, cases, previous, protocol, alias, root, plan)
}
