package composition

import (
	"errors"
	"maps"
	"math"
	"slices"
	"strings"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/runrecord"
	"overgo/internal/tensorstats"
)

// A study freezes cases before reading scores. The same prompt, settings and
// judge are bound by Request. Two disjoint seed sets answer each question.
// Each family is one independent unit across its repeated questions and seeds.
type bridgeCase struct {
	Family  string
	Request artifact.ID
	Seed    uint64
}

type bridgeDraw struct {
	Right    bool
	Fallback bool
	First    time.Duration
	Peak     uint64
}

type bridgeArm struct {
	Model, Receipt artifact.ID
	ControlOnly    bool
	Draws          map[bridgeCase]bridgeDraw
}

type bridgeTotals struct {
	Right    int           `json:"right"`
	Fallback int           `json:"fallback"`
	First    time.Duration `json:"first_ns"`
	Peak     uint64        `json:"peak_bytes"`
}

func (s *bridgeTotals) count(draw bridgeDraw) {
	if draw.Right {
		s.Right++
	}
	if draw.Fallback {
		s.Fallback++
	}
	s.First += draw.First
	s.Peak = max(s.Peak, draw.Peak)
}

type bridgeReading struct {
	Selected bridgeTotals                 `json:"selected"`
	Pooled   bridgeTotals                 `json:"pooled"`
	Arms     map[artifact.ID]bridgeTotals `json:"arms"`
	Families []string                     `json:"families"`
	// Index by the held seed half, then by the same family order as the nets.
	Choices [2]struct {
		Pooled artifact.ID   `json:"pooled"`
		Local  []artifact.ID `json:"local"`
	} `json:"choices"`
	AgainstNative []int64 `json:"against_native"`
	AgainstPooled []int64 `json:"against_pooled"`
	NativeTail    float64 `json:"native_tail"`
	PooledTail    float64 `json:"pooled_tail"`
}

// selectBridge ranks only on this half. Equal quality uses the frozen
// composite order. Neither an ablation nor a regressing arm is a candidate.
func selectBridge(pool []bridgeArm, sums []bridgeTotals) (int, error) {
	native := sums[0]
	var scores []CompositeScore
	index := map[artifact.ID]int{}
	for i, arm := range pool {
		if i == 0 || arm.ControlOnly {
			continue
		}
		s := sums[i]
		dimensions := map[string]CompositeDimension{
			"quality":            {Baseline: float64(native.Right), Candidate: float64(s.Right), Direction: runrecord.DirectionMaximize},
			"first-output":       {Baseline: float64(native.First), Candidate: float64(s.First), Direction: runrecord.DirectionMinimize},
			"peak-device-memory": {Baseline: float64(native.Peak), Candidate: float64(s.Peak), Direction: runrecord.DirectionMinimize},
			"fallback":           {Baseline: float64(native.Fallback), Candidate: float64(s.Fallback), Direction: runrecord.DirectionMinimize},
		}
		index[arm.Model] = i
		scores = append(scores, CompositeScore{Composite: arm.Model, Evaluation: arm.Receipt, Dimensions: dimensions})
	}
	verdicts, err := ScoreCompositeSelection(scores)
	if err != nil {
		return 0, err
	}
	best := 0
	for _, v := range verdicts {
		i := index[v.Composite]
		if v.Fit && (sums[i].Right > sums[best].Right || best == 0) {
			best = i
		}
	}
	return best, nil
}

// crossFitBridges scores a family-specific and a pooled choice on the seeds
// neither saw. Swap the halves, then combine both directions within family.
func crossFitBridges(development map[artifact.ID]string, halves map[uint64]int, pool []bridgeArm) (bridgeReading, error) {
	var result bridgeReading
	if len(pool) < 2 || len(pool[0].Draws) == 0 || pool[0].ControlOnly {
		return result, errors.New("empty bridge comparison")
	}
	result.Arms = map[artifact.ID]bridgeTotals{}
	receipts := map[artifact.ID]bool{}
	for _, arm := range pool {
		_, duplicate := result.Arms[arm.Model]
		if duplicate || receipts[arm.Receipt] || arm.Model.Kind() != artifact.KindModel || arm.Receipt.Kind() != artifact.KindEvidence || len(arm.Draws) != len(pool[0].Draws) {
			return result, errors.New("incomplete or duplicate bridge arm")
		}
		receipts[arm.Receipt] = true
		result.Arms[arm.Model] = bridgeTotals{}
	}
	families := map[string][]bridgeCase{}

	counts := [2]int{}
	for _, half := range halves {
		if half < 0 || half >= len(counts) {
			return result, errors.New("unknown seed split")
		}
		counts[half]++
	}
	if counts[0] == 0 || counts[1] == 0 {
		return result, errors.New("missing seed split")
	}
	// Every arm has as many distinct draws as the native arm. Membership
	// below and cardinality prove coverage without building a Cartesian product.
	n := len(pool[0].Draws)
	if n/len(halves) != len(development) || n%len(halves) != 0 {
		return result, errors.New("incomplete development panel")
	}
	for c := range pool[0].Draws {
		if !artifact.ValidHexDigest(c.Family) || development[c.Request] != c.Family || c.Request.Kind() != artifact.KindEvidence {
			return result, errors.New("case is not a unique development request")
		}

		if _, ok := halves[c.Seed]; !ok {
			return result, errors.New("unbound seed")
		}
		families[c.Family] = append(families[c.Family], c)
		for _, arm := range pool {
			d, ok := arm.Draws[c]
			if !ok || d.First <= 0 || d.Peak == 0 {
				return result, errors.New("missing paired reading")
			}
			sum := result.Arms[arm.Model]
			if d.First > math.MaxInt64-sum.First {
				return result, errors.New("bridge timing overflow")
			}
			sum.count(d)
			result.Arms[arm.Model] = sum
		}
	}
	order := slices.Sorted(maps.Keys(families))
	result.Families = order
	result.AgainstNative = make([]int64, len(order))
	result.AgainstPooled = make([]int64, len(order))
	for held := range counts {
		total := make([]bridgeTotals, len(pool))
		local := make([]int, len(order))
		choices := &result.Choices[held]
		choices.Local = make([]artifact.ID, len(order))
		for i, family := range order {
			sums := make([]bridgeTotals, len(pool))
			for _, c := range families[family] {
				if halves[c.Seed] == held {
					continue
				}
				for j, arm := range pool {
					sums[j].count(arm.Draws[c])
					total[j].count(arm.Draws[c])
				}
			}
			choice, err := selectBridge(pool, sums)
			if err != nil {
				return result, err
			}
			local[i] = choice
			choices.Local[i] = pool[choice].Model
		}
		pooled, err := selectBridge(pool, total)
		if err != nil {
			return result, err
		}
		choices.Pooled = pool[pooled].Model
		for i, family := range order {
			for _, c := range families[family] {
				if halves[c.Seed] != held {
					continue
				}
				selected, shared := pool[local[i]].Draws[c], pool[pooled].Draws[c]
				if selected.First > math.MaxInt64-result.Selected.First || shared.First > math.MaxInt64-result.Pooled.First {
					return result, errors.New("selected bridge timing overflow")
				}
				result.Selected.count(selected)
				result.Pooled.count(shared)
				if selected.Right {
					result.AgainstNative[i]++
					result.AgainstPooled[i]++
				}
				if shared.Right {
					result.AgainstPooled[i]--
				}
				if pool[0].Draws[c].Right {
					result.AgainstNative[i]--
				}
			}
		}
	}
	result.NativeTail = tensorstats.GroupedSignTail(result.AgainstNative)
	result.PooledTail = tensorstats.GroupedSignTail(result.AgainstPooled)
	return result, nil
}

// The attempt order is independent of its outcomes. A failed fit has a charge
// and a refusal instead of scores. Replaying the complete order also catches
// a dropped last failure when the search resumes.
type studyAttempt struct {
	ID        artifact.ID   `json:"id"`
	Model     artifact.ID   `json:"model"`
	Level     *int          `json:"level"`
	View      SliceView     `json:"view"`
	GPU       time.Duration `json:"gpu_ns"`
	Failure   string        `json:"failure,omitempty"`
	Correct   []int         `json:"correct,omitempty"`
	Protected []int64       `json:"protected,omitempty"`
	Swaps     []int64       `json:"swaps,omitempty"`
	Rare      []int64       `json:"rare,omitempty"`
}

type progression struct {
	Cap     time.Duration
	Targets []int
	Pool    []artifact.ID
}

type studyTurn struct {
	Spent time.Duration `json:"spent_ns"`
	Level int           `json:"level"`
	Model artifact.ID   `json:"model,omitzero"`
	Stop  string        `json:"stop,omitempty"`
}

func (p progression) replay(order []artifact.ID, outcomes map[artifact.ID]studyAttempt) (studyTurn, error) {
	var turn studyTurn
	if p.Cap <= 0 || len(p.Targets) == 0 || slices.Min(p.Targets) <= 0 || len(p.Pool) == 0 || len(order) != len(outcomes) {
		return turn, errors.New("incomplete study or attempt ledger")
	}
	for i, model := range p.Pool {
		if model.Kind() != artifact.KindModel || slices.Contains(p.Pool[:i], model) {
			return turn, errors.New("invalid or repeated bridge fit")
		}
	}
	tried := map[artifact.ID]bool{}
	seen := map[artifact.ID]bool{}
	for i := 0; ; i++ {
		switch {
		case turn.Level == len(p.Targets):
			turn.Stop = "target"
		case turn.Spent >= p.Cap:
			turn.Stop = "cap"
		default:
			for _, id := range p.Pool {
				if !tried[id] {
					turn.Model = id
					break
				}
			}
			if !turn.Model.Valid() {
				turn.Stop = "exhausted"
			}
		}
		if i == len(order) {
			return turn, nil
		}
		id := order[i]
		attempt, ok := outcomes[id]
		if turn.Stop != "" || !ok || seen[id] || id.Kind() != artifact.KindEvidence || attempt.ID != id ||
			attempt.Level == nil || *attempt.Level != turn.Level || attempt.Model != turn.Model || attempt.View != DevelopmentView.View() ||
			attempt.GPU <= 0 || attempt.GPU > p.Cap-turn.Spent {
			return turn, errors.New("missing, out of order, sealed or over-budget attempt")
		}
		turn.Spent += attempt.GPU
		tried[turn.Model], seen[id] = true, true
		turn.Model = artifact.ID{}
		if attempt.Failure != "" {
			if len(attempt.Correct)+len(attempt.Protected)+len(attempt.Rare)+len(attempt.Swaps) != 0 || strings.TrimSpace(attempt.Failure) == "" {
				return turn, errors.New("a failed attempt has a score")
			}
			continue
		}
		if len(attempt.Correct) != turn.Level+1 {
			return turn, errors.New("missing prior or current level")
		}
		advance := true
		for level, right := range attempt.Correct {
			if right < 0 {
				return turn, errors.New("negative correct count")
			}
			if right < p.Targets[level] {
				advance = false
			}
		}
		// Each net counts losses minus wins within one protected family.
		// A sparse panel can miss a real loss on a significance test.
		for _, losses := range [][]int64{attempt.Protected, attempt.Swaps, attempt.Rare} {
			if len(losses) == 0 {
				return turn, errors.New("no retention evidence")
			}
			if slices.Max(losses) > 0 {
				advance = false
			}
		}
		if advance {
			turn.Level++
			clear(tried)
		}
	}
}

// BridgeReplay records a development study. Attempt order is recorded
// separately so an unsuccessful result cannot disappear during replay.
type BridgeReplay struct {
	Seeds [][]uint64 `json:"seeds"`
	Arms  []struct {
		Name    string      `json:"name"`
		Model   artifact.ID `json:"model"`
		Receipt artifact.ID `json:"receipt"`
		Draws   []struct {
			Request  artifact.ID   `json:"request"`
			Seed     *uint64       `json:"seed"`
			Right    *bool         `json:"right"`
			Fallback *bool         `json:"fallback"`
			First    time.Duration `json:"first_ns"`
			Peak     uint64        `json:"peak_bytes"`
		} `json:"draws"`
	} `json:"arms"`
	Targets  []int          `json:"targets"`
	Order    []artifact.ID  `json:"order"`
	Attempts []studyAttempt `json:"attempts"`
}

// BridgeReport separates paired development observations from the next
// search decision. Neither choice activates a candidate.
type BridgeReport struct {
	Selection bridgeReading `json:"selection"`
	Next      studyTurn     `json:"next"`
}

// BridgeControl identifies diagnostic arms excluded from both selection and progression.
func BridgeControl(name string) bool {
	return name == "donor-control" || name == "shuffled-match"
}

// Replay compares both seed directions and charges every attempt to
// the measured fixed-order pass. Only the frozen view supplies families.
func (b BridgeReplay) Replay(development map[artifact.ID]string, names []string, native, donor artifact.ID, levels int, cap time.Duration) (BridgeReport, error) {
	var report BridgeReport
	if len(b.Seeds) != 2 || len(names) != len(b.Arms) || len(names) < 2 || names[0] != "native" || b.Arms[0].Model != native || len(b.Targets) != levels {
		return report, errors.New("composition: incomplete bridge study or different native model")
	}
	halves := map[uint64]int{}
	for half, seeds := range b.Seeds {
		for _, seed := range seeds {
			if _, dup := halves[seed]; dup {
				return report, errors.New("composition: repeated study seed")
			}
			halves[seed] = half
		}
	}
	p := progression{Cap: cap, Targets: b.Targets}
	pool := make([]bridgeArm, len(names))
	for i, a := range b.Arms {
		if a.Name != names[i] || a.Name == "donor-control" && a.Model != donor {
			return report, errors.New("composition: changed study pool or donor")
		}
		control := BridgeControl(a.Name)
		if i != 0 && !control {
			p.Pool = append(p.Pool, a.Model)
		}
		arm := bridgeArm{Model: a.Model, Receipt: a.Receipt, ControlOnly: control, Draws: map[bridgeCase]bridgeDraw{}}
		for _, d := range a.Draws {
			if d.Seed == nil {
				return report, errors.New("composition: missing draw seed")
			}
			c := bridgeCase{Family: development[d.Request], Request: d.Request, Seed: *d.Seed}
			if _, duplicate := arm.Draws[c]; duplicate || c.Family == "" || d.Right == nil || d.Fallback == nil {
				return report, errors.New("composition: duplicate, sealed or incomplete development draw")
			}
			arm.Draws[c] = bridgeDraw{Right: *d.Right, Fallback: *d.Fallback, First: d.First, Peak: d.Peak}
		}
		pool[i] = arm
	}
	outcomes := map[artifact.ID]studyAttempt{}
	for _, attempt := range b.Attempts {
		if _, dup := outcomes[attempt.ID]; dup {
			return report, errors.New("composition: repeated bridge attempt")
		}
		outcomes[attempt.ID] = attempt
	}
	turn, err := p.replay(b.Order, outcomes)
	if err != nil {
		return report, err
	}
	paired, err := crossFitBridges(development, halves, pool)
	if err != nil {
		return report, err
	}
	return BridgeReport{Selection: paired, Next: turn}, nil
}
