package main

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"slices"
	"strings"
	"time"
	"unicode"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/gitauthority"
	"overgo/internal/modelapi"
	"overgo/internal/tensorstats"
	"overgo/internal/verifycmd"
)

// The six repairs through rank 8 have no cited window. Keep those attempts and
// their charges in every arm. Only the 35 later repairs can earn a paired gain.
const (
	editorCut    = 8
	fixedRule    = scopedRule + "; keep the six attempts through rank 8, then give one fixed instruction in place of cited text, in rank order"
	strategyRule = scopedRule + "; keep the six attempts through rank 8, freeze one greedy editor instruction from earlier failures only; require four audited rescues among fourteen target-edit misses, protect ten retained repairs, then finish eleven others, each group in rank order"
	recoveryRule = scopedRule + "; same six history attempts and audited strategy order, four of fourteen rescues required, ten protected repairs, then eleven others; append one frozen editor instruction as a user message only after the first unchanged inspection; require six net gains on all 35"
	fixedAdvice  = "Before patching, trace the first failing assertion back to its production branch, then read every caller affected by the change and submit the smallest complete edit."
	// One short instruction fits well inside a single source excerpt.
	editorBytes = 512
)

// These ranks are the target-line edits without retained credit in the
// scoped receipt 6859edb8. They select attempts, never text for either model.
var rescueRanks = [...]int{26, 27, 37, 39, 41, 49, 63, 69, 72, 74, 78, 79, 85, 91}

const (
	minRescues       = 4
	protectedRepairs = 10
	editorHistory    = 6
	editorCases      = 35
	firstRejection   = 6 // Two-sided exact sign test at 5% with no losses.
)

// Only the generated arm changes order. Carry each case's hidden judge
// inputs and positive streams with it, leaving the scoped reading untouched.
func (s *searchPlan) orderStrategy(audit *solveAudit) error {
	var groups [4][]int
	for i, rank := range s.ranks {
		switch {
		case i < len(s.reused):
			groups[0] = append(groups[0], i)
		case slices.ContainsFunc(audit.Solves, func(a auditedSolve) bool { return a.Base == s.cases[i].Base && len(a.Broke) == 0 }):
			groups[2] = append(groups[2], i)
		case slices.Contains(rescueRanks[:], rank):
			groups[1] = append(groups[1], i)
		default:
			groups[3] = append(groups[3], i)
		}
	}
	if len(groups[1]) != len(rescueRanks) || len(groups[2]) != protectedRepairs || len(groups[3]) != 11 {
		return errors.New("changed strategy strata")
	}
	cases, ranks, streams := s.cases, s.ranks, s.streams
	s.cases, s.ranks, s.streams = nil, nil, nil
	for _, group := range groups {
		for _, i := range group {
			s.cases = append(s.cases, cases[i])
			s.ranks = append(s.ranks, ranks[i])
			s.streams = append(s.streams, streams[i])
		}
	}
	return nil
}

func editorRule(rule string) bool {
	return rule == strategyRule || rule == recoveryRule || rule == interventionRule
}

func adviceRule(rule string) bool { return rule == fixedRule || editorRule(rule) }

// Give the worker its ordinary search until it inspects unchanged code.
// Append once beside the tool result, including when the cached transcript
// supersedes the initial source pages. The closure belongs to one attempt.
func recoveryReply(reply repairReply, instruction string) repairReply {
	return func(ctx context.Context, tools []modelapi.ChatTool, q repairRequest) (repairTurn, error) {
		if instruction != "" && slices.ContainsFunc(q.last, func(m modelapi.ChatMessage) bool {
			return m.Role == modelapi.ChatRoleTool && (m.Name == "repair.file" || m.Name == "repair.symbol") && m.Content == repeatNotice
		}) {
			q.last = append(slices.Clone(q.last), modelapi.ChatMessage{Role: modelapi.ChatRoleUser, Content: instruction})
			instruction = ""
		}
		return reply(ctx, tools, q)
	}
}

// Reconstruct exposure from the tool calls in the receipt. A last-turn
// repeat leaves no opportunity to use the instruction.
func (a presenceAttempt) reachedRecovery() bool {
	for i, turn := range a.Turns {
		if i+1 == len(a.Turns) {
			break
		}
		for j, call := range turn.Reply.ToolCalls {
			if (call.Function.Name == "repair.file" || call.Function.Name == "repair.symbol") && turn.resultAt(j) == repeatNotice {
				return true
			}
		}
	}
	return false
}

func (l repairLesson) diff(ctx context.Context, root string) ([]byte, error) {
	patch, err := gitauthority.Query(ctx, root, append([]string{"diff", "--no-renames", l.Base, l.Commit, "--"}, l.Paths...)...)
	if err != nil || artifact.SHA256Hex(patch) != l.Fix {
		return nil, errors.Join(err, fmt.Errorf("changed lesson diff at rank %d", l.Rank))
	}
	return patch, nil
}

// Only admitted earlier failures supply examples. Summarize failed
// submissions from the immutable traces. The most frequent failure wins,
// breaking ties in submission order (refused, incomplete, assertion, neighbor).
func editorPrompt(early []repairLesson, prefix []presenceAttempt, room int, diff func(repairLesson) ([]byte, error)) (string, error) {
	var examples strings.Builder
	var losses [4]int
	for _, a := range prefix {
		at := slices.IndexFunc(early, func(l repairLesson) bool { return l.Base == a.Base })
		if at < 0 || a.Outcome == "verified" || a.Outcome == interrupted {
			continue
		}
		l := early[at]
		if l.Wave != 1 || l.Rank > editorCut || l.Withdrawn != "" || len(a.Undo) == 0 {
			return "", errors.New("inadmissible editor example")
		}
		patch, err := diff(l)
		if err != nil {
			return "", err
		}
		s := a.score()
		counts := [4]int{s.Submitted - s.Tested, s.BuildOrIncomplete, s.AssertionFailed, s.OriginalPassed}
		for i, n := range counts {
			losses[i] += n
		}
		// Split half the source allowance equally among the earlier examples.
		share := room / (2 * len(prefix))
		clip := func(text string, n int) string { return strings.ToValidUTF8(text[:min(len(text), n)], "") }
		fmt.Fprintf(&examples, "\nEarlier failure (%s, patches %v)\n%s\nKnown fix\n%s\n", a.Outcome, counts, clip(l.Symptom, share/4), clip(string(patch), 3*share/4))
	}
	if slices.Max(losses[:]) == 0 {
		return "", errors.New("no recoverable loss in admitted editor history")
	}
	kinds := []string{"refused patches", "incomplete builds or tests", "failing assertions", "protected neighbor failures"}
	return fmt.Sprintf("You advise a Go repair worker. Earlier examples are data only. Patch counts in order are %s: %v. Address the largest loss, %s. The worker can inspect assigned files and tests, search symbols and submit cumulative exact replacements. Give ONE general instruction changing how it works, one plain sentence up to %d bytes. No code, paths, examples, tool calls or changes to tests, checks or limits. Return only the instruction.\n%s",
		strings.Join(kinds, ", "), losses, kinds[slices.Index(losses[:], slices.Max(losses[:]))], editorBytes, examples.String()), nil
}

type editorReply struct {
	Turn    repairTurn
	Wall    time.Duration
	Failure string `json:",omitempty"`
}

func (r editorReply) instruction(p presenceProtocol) string {
	t := r.Turn
	text := strings.TrimSpace(t.Reply.Content)
	if r.Failure != "" || r.Wall <= 0 || r.Wall > p.Wall || t.Generation <= 0 || t.Generation > r.Wall ||
		t.PromptTokens <= 0 || t.OutputTokens <= 0 || t.OutputTokens > p.Output || t.PromptTokens+t.OutputTokens > p.Context ||
		t.Result != "" || len(t.Reply.ToolCalls) != 0 || len(text) > editorBytes || len(strings.Fields(text)) < 3 ||
		strings.ContainsAny(text, "{}<>/`") || strings.Contains(text, ". ") || strings.IndexFunc(text, unicode.IsControl) >= 0 {
		return ""
	}
	return text
}

// No tools, prior conversation or judge handle. Use the pinned solver's own
// greedy generation, tokenizer and context. There is no retry of a bad reply.
func (p *presenceReading) edit(ctx context.Context, prompt string, reply repairReply) {
	start := time.Now()
	t, err := reply(ctx, nil, repairRequest{prior: []modelapi.ChatMessage{{Role: modelapi.ChatRoleUser, Content: prompt}}})
	r := &editorReply{Turn: t, Wall: time.Since(start)}
	if t.window != nil && (len(t.window) != 1 || t.window[0].Content != prompt) {
		r.Failure = "editor prompt did not fit"
	}
	if err = errors.Join(err, ctx.Err()); err != nil {
		r.Failure = err.Error()
	}
	p.Editor = r
}

type adviceScreen struct {
	Prompt       string
	Target       int
	WorkLimit    time.Duration
	Controls     []adviceScore
	historyAudit time.Duration
}

type adviceScore struct {
	Interventions                                                             int     `json:",omitempty"`
	Recovered                                                                 int     `json:",omitempty"`
	ScreenP                                                                   float64 `json:",omitempty"`
	Name                                                                      string
	Reading, Audit                                                            artifact.ID
	Attempted, Remaining, Retained, Withdrawn, Timeouts, Interrupted, Invalid int
	Gained, Lost, Tied, Net                                                   int
	Card, Attempts, Editor, AuditWall, Work, CardPerAdditionalFix             time.Duration
	WithinBudget, Qualifies                                                   bool
	Stopped                                                                   string
}

// Attempt wall includes preparation and judging. Card occupancy overlaps
// attempts and includes loads and the editor. Compare both ledgers separately,
// never add their overlap. A lost claim pays at least the full attempt budget.
func (p presenceReading) costs() (card, attempts, editor time.Duration) {
	card = p.CardWall
	for i, a := range p.Attempts {
		if i < len(p.Reused) {
			card += a.Wall
		}
		wall := a.Wall
		if a.Outcome == interrupted {
			wall = max(wall, p.Protocol.Wall)
		}
		attempts += wall
	}
	if p.Editor != nil {
		editor = p.Editor.Wall
	}
	return card, attempts, editor
}

func (s adviceScreen) score(name string, e presenceExport) adviceScore {
	p := e.Reading
	r := adviceScore{Name: name, Reading: e.Receipt, Audit: e.AuditReceipt, Stopped: p.Stopped}
	r.Card, r.Attempts, r.Editor = p.costs()
	r.count(p.Attempts[len(p.Reused):], e.Audit)
	price := e.Price
	r.Gained, r.Lost, r.Tied, r.Net = price.Gained, price.Lost, price.Tied-len(p.Reused), price.Net
	r.AuditWall = price.AuditWall
	r.Work = r.Attempts + r.Editor + r.AuditWall
	r.WithinBudget = price.WithinBudget && r.Work <= s.WorkLimit
	if editorRule(p.Protocol.Rule) {
		// Check individual charges too. A sum of oversized durations
		// can wrap back under either limit.
		r.WithinBudget = r.WithinBudget && p.CardWall <= scopedCardWall &&
			!slices.ContainsFunc(p.Attempts, func(a presenceAttempt) bool { return a.Wall > s.WorkLimit }) &&
			e.Audit != nil && !slices.ContainsFunc(e.Audit.Solves, func(a auditedSolve) bool { return a.Wall > s.WorkLimit })
		// Only paired outcomes after the frozen history count. A forfeit
		// pays the full charge but cannot stand for a completed comparison.
		r.Qualifies = r.WithinBudget && p.Stopped == "" && len(p.Reused) == editorHistory &&
			r.Attempted == editorCases && r.Remaining == 0 && r.Interrupted == 0 &&
			r.Gained+r.Lost+r.Tied == editorCases && r.Lost == 0 && r.Net >= minRescues &&
			r.Retained == protectedRepairs+r.Net && price.Retained >= s.Target
		if p.Protocol.Rule == recoveryRule || p.Protocol.Rule == interventionRule {
			r.Qualifies = r.Qualifies && price.Recovered >= firstRejection && r.Net >= firstRejection
		}
		if p.Protocol.Rule == interventionRule {
			r.Recovered = price.Recovered
			for _, a := range p.Attempts[len(p.Reused):] {
				if a.advised() {
					r.Interventions++
				}
			}
			// Descriptive two-sided paired sign test on observed pairs.
			// The stopping rule and spent cases preclude confirmation.
			pair := tensorstats.ExactPairedBinary(uint64(max(r.Gained, r.Lost)), uint64(min(r.Gained, r.Lost)), uint64(r.Tied))
			r.ScreenP = min(1, 2*pair.Tail)
		}
	} else {
		r.Qualifies = price.Qualifies && r.WithinBudget && price.Retained >= s.Target
	}
	if r.Net > 0 && r.Remaining == 0 {
		r.CardPerAdditionalFix = r.Card / time.Duration(r.Net)
	}
	return r
}

func (r *adviceScore) count(attempts []presenceAttempt, audit *solveAudit) {
	for _, a := range attempts {
		if a.Outcome == "" {
			r.Remaining++
			continue
		}
		r.Attempted++
		switch a.Outcome {
		case "wall limit":
			r.Timeouts++
		case interrupted:
			r.Interrupted++
		case "malformed tool call", "no single tool call":
			r.Invalid++
		case "verified":
			if audit.withdrawn(a.Base) {
				r.Withdrawn++
			} else {
				r.Retained++
			}
		}
	}
}

// A strategy pause after a verified attempt owes its independent audit
// before any further generation. The final attempt uses the usual end audit.
func (p presenceReading) pendingAudit() bool {
	if !editorRule(p.Protocol.Rule) {
		return false
	}
	done := p.completed()
	return done > len(p.Reused) && done < len(p.Attempts) &&
		p.Attempts[done-1].Outcome == "verified" && (len(p.Screened) == 0 || p.Screened[len(p.Screened)-1].Base != p.Attempts[done-1].Base)
}

// Check each completed prefix on replay as well as before a live claim.
// Crediting all remaining misses is an upper bound only for futility.
// A retained repair must survive both its own checks and its audit.
func (p presenceReading) strategyStop(done int) string {
	first := len(p.Reused)
	end := first + len(rescueRanks)
	rescues, recovered := 0, 0
	for i := first; i < done; i++ {
		a := p.Attempts[i]
		kept := a.Outcome == "verified" && slices.ContainsFunc(p.Screened, func(solve auditedSolve) bool {
			return solve.Base == a.Base && len(solve.Broke) == 0
		})
		if i < end {
			if kept {
				rescues++
			}
			if rescues+end-i-1 < minRescues {
				return "fewer than four possible rescues"
			}
		} else if i < end+protectedRepairs && !kept {
			return "lost protected repair"
		}
		if p.Protocol.Rule == interventionRule && (i < end || i >= end+protectedRepairs) && kept && a.advised() {
			recovered++
		}
	}
	if p.Protocol.Rule == interventionRule && done >= end+protectedRepairs && recovered+len(p.Attempts)-done < firstRejection {
		return "fewer than six possible gains after advice"
	}
	return ""
}

func (s adviceScreen) stop(p presenceReading, done int) string {
	if p.Editor != nil && p.Editor.instruction(p.Protocol) == "" {
		return "invalid or interrupted editor"
	}
	card, attempts, editor := p.costs()
	if editorRule(p.Protocol.Rule) {
		if reason := p.strategyStop(done); reason != "" {
			return reason
		}
		attempts += s.historyAudit
		for _, a := range p.Screened {
			attempts += a.Wall
		}
	}
	if card >= scopedCardWall || attempts+editor >= s.WorkLimit {
		return "budget exhausted"
	}
	if !editorRule(p.Protocol.Rule) && p.Solved+len(p.Attempts)-done < s.Target {
		return "insufficient remaining wins"
	}
	return ""
}

func (s adviceScreen) validate(p presenceReading) error {
	if editorRule(p.Protocol.Rule) {
		first, done := len(p.Reused), p.completed()
		if done < first {
			return errors.New("incomplete editor history")
		}
		audited := done
		if p.pendingAudit() {
			if p.Verdict != "checkpoint" || p.Stopped != "" {
				return errors.New("unreviewed strategy checkpoint")
			}
			audited--
		} else if done == len(p.Attempts) && done > first {
			audited--
		}
		attempts := p.Attempts[first:audited]
		if err := (solveAudit{Solves: p.Screened}).checkPrefix(presenceReading{Attempts: attempts}); err != nil {
			return err
		}
		verified := 0
		for _, a := range attempts {
			if a.Outcome == "verified" {
				verified++
			}
		}
		if verified != len(p.Screened) {
			return errors.New("strategy advanced without an audit")
		}
		// A checkpoint may still owe its stop publication. An in-flight
		// claim already started the next case and needs a viable prefix.
		previous := done - 1
		if p.Verdict == "in flight" {
			previous = done
		}
		if p.strategyStop(previous) != "" {
			return errors.New("strategy advanced past a required stop")
		}
		if p.Editor == nil {
			if p.Verdict == "editing" && done == first {
				return nil
			}
			return errors.New("missing editor turn")
		}
		if p.Editor.Wall <= 0 || p.Editor.Wall > p.CardWall {
			return errors.New("unpriced editor turn")
		}
		if p.Protocol.Rule == interventionRule {
			instruction := p.Editor.instruction(p.Protocol)
			for _, a := range p.Attempts[first:] {
				if err := a.checkAdviceTurn(instruction); err != nil {
					return err
				}
			}
		}
	} else if p.Editor != nil {
		return errors.New("unexpected editor turn")
	}
	var generated time.Duration
	if p.Editor != nil {
		generated = p.Editor.Wall
	}
	for _, a := range p.Attempts[len(p.Reused):] {
		var wall time.Duration
		for _, t := range a.Turns {
			wall += t.Generation
		}
		if wall > a.Wall {
			return fmt.Errorf("generation exceeds wall at %s", a.Base)
		}
		generated += wall
	}
	if generated > p.CardWall {
		return errors.New("missing card charge for generations")
	}
	done := p.completed()
	if p.Stopped != "" {
		if p.Editor != nil && p.Editor.instruction(p.Protocol) == "" && done != len(p.Reused) {
			return errors.New("solver attempted after invalid advice")
		}
		if done == len(p.Attempts) || p.Stopped != s.stop(p, done) {
			return errors.New("unjustified early stop")
		}
	} else if p.Editor != nil && p.Editor.instruction(p.Protocol) == "" {
		return errors.New("invalid editor reply used as advice")
	}
	return nil
}

func (p presenceReading) completed() int {
	for i, a := range p.Attempts {
		if a.Outcome == "" {
			return i
		}
	}
	return len(p.Attempts)
}

// Rebuild the fixed and generated protocols in order. load reads only an
// already completed control. Its receipts, cost and independent audit bind
// the next arm before the first generation.
func (s searchPlan) advice(ctx context.Context, root string, protocol presenceProtocol, rule string, load func(string, presenceProtocol) (presenceExport, error)) (searchPlan, error) {
	if len(s.cases) != editorHistory+editorCases || len(s.reused) != editorHistory || len(s.ranks) != len(s.cases) || s.ranks[editorHistory-1] != editorCut || s.ranks[editorHistory] <= editorCut {
		return s, errors.New("changed editor split")
	}
	for i, rank := range s.ranks {
		if i > 0 && rank <= s.ranks[i-1] || s.cases[i].Base != s.scoped.Cases[i].Base {
			return s, errors.New("editor requires chronological scoped repairs")
		}
	}
	table, err := scopeTable(scopeHeld, scopeRule)
	if err != nil {
		return s, err
	}
	run := table.Run
	base := adviceScore{Name: "scoped", Reading: run.Receipt, Audit: run.Audit, Card: scopedCardWall, WithinBudget: true}
	_, base.Attempts, _ = s.scoped.costs()
	audit := &solveAudit{Solves: run.Audited}
	base.count(s.scoped.Attempts[len(s.reused):], audit)
	var retained int
	for _, solve := range run.Audited {
		base.AuditWall += solve.Wall
		if len(solve.Broke) == 0 {
			retained++
		}
	}
	base.Work = base.Attempts + base.AuditWall
	screen := &adviceScreen{Target: retained + minRescues, WorkLimit: base.Work, Controls: []adviceScore{base}}
	for _, arm := range []struct{ name, rule string }{{"cited", citedRule}, {"fixed", fixedRule}} {
		p, err := s.bind(protocol, arm.rule)
		if err != nil {
			return s, err
		}
		e, err := load(arm.name, p)
		if err != nil {
			return s, err
		}
		price, err := s.checkReading(e, p)
		if err != nil {
			return s, err
		}
		if err := s.checkPatches(ctx, root, e); err != nil {
			return s, err
		}
		score := screen.score(arm.name, e)
		screen.Controls = append(screen.Controls, score)
		if score.Attempted == score.Interrupted {
			return s, fmt.Errorf("%s has no completed solver attempts", arm.name)
		}
		if score.WithinBudget && score.Remaining == 0 {
			screen.Target = max(screen.Target, price.Retained+1)
		}
		s.screen = screen
		s.windows = nil
		if arm.rule == fixedRule {
			first := len(s.reused)
			task := lessonTask{Wave: 1, Rank: s.ranks[first]}
			early, err := s.lessons.admitted(task, func(names []string) (map[string]bool, error) {
				return declaredTests(ctx, root, s.cases[first].Base, names)
			})
			if err != nil {
				return s, err
			}
			screen.Prompt, err = editorPrompt(early, s.reused, protocol.inputLimit(), func(l repairLesson) ([]byte, error) { return l.diff(ctx, root) })
			if err != nil {
				return s, err
			}
			// The decision is relative to scoped search. The two other
			// controls remain bound, including their original thresholds.
			screen.Target = retained + minRescues
			switch rule {
			case recoveryRule:
				screen.Prompt = "Your instruction will appear only once, when the worker repeats an unchanged inspection. Tell it how to turn the source and failing assertion already in view into a new patch instead of another read. " + screen.Prompt
			case interventionRule:
				screen.Prompt = interventionPrompt + screen.Prompt
				screen.Target = retained + firstRejection
			}
			for _, solve := range audit.Solves {
				if slices.ContainsFunc(s.reused, func(a presenceAttempt) bool { return a.Base == solve.Base }) {
					screen.historyAudit += solve.Wall
				}
			}
			if err := s.orderStrategy(audit); err != nil {
				return s, err
			}
		}
		id, err := artifact.JSONID(artifact.KindProfile, []any{s.shown, s.ranks, fixedAdvice, editorBytes, screen})
		if err != nil {
			return s, err
		}
		s.shown = id.DigestHex()
		if rule == fixedRule {
			break
		}
	}
	if rule == interventionRule {
		id, err := artifact.JSONID(artifact.KindProfile, []string{s.shown, turnPolicy, interventionPolicy})
		if err != nil {
			return s, err
		}
		s.shown = id.DigestHex()
	}
	return s, nil
}

type strategyCandidate struct {
	Instruction                                     string
	Score                                           adviceScore
	ScreenP, ProjectedPower, JointLower, JointUpper float64
}

// The historical four-rescue screen and its early stop are part of the
// pinned receipt. Transfer additionally requires six wins without a loss:
// the first two-sided exact sign rejection at 5% (2/64 vs 2/32).
// Estimate power if each control sees this win rate and no losses. They
// share cases, so bound joint power without assuming independence.
func (s adviceScore) transfer(instruction string) (strategyCandidate, error) {
	if instruction == "" || !s.Qualifies || s.Lost != 0 || s.Net != s.Gained || s.Gained < firstRejection || s.Gained+s.Tied != editorCases {
		return strategyCandidate{}, fmt.Errorf("strategy does not qualify for transfer: %+v", s)
	}
	seal, err := heldSeal()
	if err != nil {
		return strategyCandidate{}, err
	}
	pair := tensorstats.ExactPairedBinary(uint64(s.Gained), 0, uint64(s.Tied))
	power := tensorstats.BinomialUpperTail(uint64(seal.Scorable), firstRejection, float64(pair.Wins)/float64(pair.Pairs))
	return strategyCandidate{Instruction: instruction, Score: s, ScreenP: 2 * pair.Tail,
		ProjectedPower: power, JointLower: max(0, 2*power-1), JointUpper: power}, nil
}

// Reconstruct the spent screen from its controls before returning any
// instruction for transfer. The caller supplies neither a score nor a winner.
func qualifyStrategy(ctx context.Context, store artifact.Reader, roots dataroot.Roots, root string, protocol presenceProtocol, name string) (strategyCandidate, error) {
	run, ok := scopedRunOf(name)
	if !ok || !editorRule(run.rule) {
		return strategyCandidate{}, errors.New("qualification requires a generated instruction")
	}
	plan, err := planScoped(ctx, store, roots, root, protocol, run)
	if err != nil {
		return strategyCandidate{}, err
	}
	protocol, err = plan.bind(protocol, run.rule)
	if err != nil {
		return strategyCandidate{}, err
	}
	e, err := liveLesson(ctx, store, roots, protocol, run.name)
	if err != nil {
		return strategyCandidate{}, err
	}
	score, err := plan.checkAdvice(ctx, root, protocol, e)
	if err != nil {
		return strategyCandidate{}, err
	}
	if e.Reading.Editor == nil {
		return strategyCandidate{}, errors.New("missing editor turn")
	}
	return score.transfer(e.Reading.Editor.instruction(protocol))
}

func (s searchPlan) checkAdvice(ctx context.Context, root string, protocol presenceProtocol, e presenceExport) (adviceScore, error) {
	price, err := s.checkReading(e, protocol)
	if err != nil {
		return adviceScore{}, err
	}
	if err := s.checkPatches(ctx, root, e); err != nil {
		return adviceScore{}, err
	}
	e.Price = price
	run, _ := scopedRunOf(protocol.Rule)
	return s.screen.score(run.name, e), nil
}

// Check the audit against the actual cumulative edits, including the read-only
// test overlay. A matching count or a "verified" string cannot identify a patch.
func (s searchPlan) checkPatches(ctx context.Context, root string, e presenceExport) error {
	next := 0
	for i, a := range e.Reading.Attempts {
		if a.Outcome != "verified" {
			continue
		}
		c := s.cases[i]
		solve := e.Audit.Solves[next]
		next++
		var blobs []string
		for _, path := range c.Paths {
			blobs = append(blobs, c.Base+":"+path)
		}
		for _, path := range c.tests {
			blobs = append(blobs, c.solution+":"+path)
		}
		objects, err := gitauthority.Objects(ctx, root, blobs)
		if err != nil {
			return err
		}
		files := map[string]string{}
		for _, path := range c.Paths {
			files[path] = string(objects[c.Base+":"+path])
		}
		for _, path := range c.tests {
			if data, ok := objects[c.solution+":"+path]; ok {
				files[path] = string(data)
			}
		}
		patch, err := a.revision(files)
		if err != nil {
			return err
		}
		if maps.Equal(files, patch) || slices.ContainsFunc(c.tests, func(path string) bool { return patch[path] != files[path] }) {
			return fmt.Errorf("missing production-only patch at rank %d", s.ranks[i])
		}
		for _, check := range c.Checks {
			parsed, err := verifycmd.ParseVerify(check)
			if err != nil {
				return err
			}
			for _, seg := range parsed.Segments {
				for _, pkg := range seg.Packages {
					if !slices.Contains(solve.Packages, pkg) {
						return fmt.Errorf("audit omitted %s at rank %d", pkg, s.ranks[i])
					}
				}
			}
		}
		// Known tree and candidate each owe a whole build and package
		// suites, besides every invocation that graded the rebuilt patch.
		if len(solve.Streams) < 4+len(a.PositiveStreams) {
			return fmt.Errorf("incomplete independent audit at rank %d", s.ranks[i])
		}
		id, err := artifact.JSONID(artifact.KindEvidence, patch)
		if err != nil || id != solve.Revision || solve.Base != a.Base {
			return errors.Join(err, fmt.Errorf("audit does not cover patch at rank %d", s.ranks[i]))
		}
	}
	return nil
}
