package modelrecipe

import (
	"context"
	"errors"
	"maps"
	"math"
	"slices"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/recipe"
	"overgo/internal/tensorstats"
)

// RoutingDemand describes the service class and weight budget known at request
// time. A budget on stored weights alone says nothing about runtime residency.
type RoutingDemand struct {
	Request artifact.ID `json:"request"`
	Family  string      `json:"family"`
	Quality bool        `json:"prefer_quality"`
	Bytes   uint64      `json:"max_weight_bytes"`
}

// RoutingMemory binds a verified adapter to a specific version of its table.
type RoutingMemory struct {
	Recipe artifact.ID `json:"recipe"`
	Reader artifact.ID `json:"reader"`
	Table  artifact.ID `json:"table"`
	Alias  string      `json:"alias"`
}

// RoutingWorkload freezes the request sequence and any mutable reader bindings.
type RoutingWorkload struct {
	Seeds    [2]uint64       `json:"seeds"`
	Requests []RoutingDemand `json:"requests"`
	Memory   []RoutingMemory `json:"memory,omitempty"`
	Replay   *RoutingReplay  `json:"replay,omitempty"`
}

// RoutingScreen records eligible activations and three choices for each request.
// The fixed policy uses the cheapest eligible option. The category policy uses
// the requested service class. Only the third policy sees the weight budget.
// A change or fallback still needs a measured charge before any comparison.
type RoutingScreen struct {
	Profile   artifact.ID       `json:"profile,omitzero"`
	Decision  artifact.ID       `json:"decision"`
	Active    []artifact.ID     `json:"active_events"`
	Options   []artifact.ID     `json:"qualified_recipes"`
	Excluded  []artifact.ID     `json:"excluded_recipes,omitempty"`
	Stop      string            `json:"stop,omitempty"`
	Fixed     artifact.ID       `json:"fixed,omitzero"`
	Category  []artifact.ID     `json:"category,omitempty"`
	ByRequest []artifact.ID     `json:"by_request,omitempty"`
	Switches  int               `json:"switches"`
	Fallbacks int               `json:"fallbacks"`
	Contrasts []RoutingContrast `json:"contrasts,omitempty"`
}

// Screen checks current activations after the evaluation gate has reconstructed
// the measured decision. This is an offline comparison, never an invocation.
func (w RoutingWorkload) Screen(ctx context.Context, store artifact.Reader, d RecipeRoutingDecision, passMark float64) (RoutingScreen, error) {
	var out RoutingScreen
	if !d.ID.Valid() || !(passMark > 0 && passMark < 1) {
		return out, errors.New("model recipe: missing routing decision or confidence rule")
	}
	if len(w.Requests) != 0 && w.Seeds[0] == w.Seeds[1] {
		return out, errors.New("model recipe: repeated routing seed")
	}
	checked, err := recipeRoutingDecisionCodec().New(d)
	if err != nil || checked.ID != d.ID {
		return out, errors.Join(err, errors.New("model recipe: changed routing evidence"))
	}
	seen := map[artifact.ID]bool{}
	for _, r := range w.Requests {
		if r.Bytes == 0 || r.Request.Kind() != artifact.KindFile || seen[r.Request] || !artifact.ValidHexDigest(r.Family) {
			return out, errors.New("model recipe: expected unique budgeted comparison requests")
		}
		seen[r.Request] = true
	}
	out.Decision = d.ID
	pins := map[artifact.ID]int{}
	for i, p := range w.Memory {
		if _, dup := pins[p.Recipe]; dup || !slices.ContainsFunc(d.Candidates, func(c RoutingCandidate) bool { return c.Recipe == p.Recipe }) {
			return out, errors.New("model recipe: repeated or foreign memory binding")
		}
		pins[p.Recipe] = i
	}
	var pool []RoutingCandidate
	for _, c := range d.Candidates {
		a, live, err := ActiveRecord(ctx, store, c.Model, d.Signal.Task)
		if err != nil {
			return out, err
		}
		ok := live && a.Definition.ID == c.Recipe && a.Tier != recipe.EvidenceExperimental && c.Quality >= d.Signal.QualityThreshold
		i, pinned := pins[c.Recipe]
		has := func(role recipe.DependencyRole) bool {
			return slices.ContainsFunc(a.Definition.Dependencies, func(dep recipe.Dependency) bool { return dep.Role == role })
		}
		if !pinned && has(recipe.DependencyAdapter) && has(recipe.DependencyDataset) {
			ok = false
		}
		if ok && pinned {
			p := w.Memory[i]
			bound := func(role recipe.DependencyRole, id artifact.ID) bool {
				return id.Valid() && slices.ContainsFunc(a.Definition.Dependencies, func(dep recipe.Dependency) bool { return dep.Role == role && dep.Artifact == id })
			}
			ok = p.Alias != "" && p.Reader != p.Table && bound(recipe.DependencyAdapter, p.Reader) && bound(recipe.DependencyDataset, p.Table)
			if ok {
				current, found, err := artifact.ResolveAlias(ctx, store, p.Alias)
				if err != nil {
					return out, err
				}
				ok = found && current == p.Table
			}
		}
		if !ok {
			out.Excluded = append(out.Excluded, c.Recipe)
			continue
		}
		pool = append(pool, c)
		out.Options = append(out.Options, c.Recipe)
		out.Active = append(out.Active, a.Event.ID)
	}
	if err = out.choose(w.Requests, d.Signal, pool); err != nil {
		return RoutingScreen{}, err
	}
	replay := w.Replay
	w.Replay = nil
	out.Profile, err = artifact.JSONID(artifact.KindProfile, struct {
		Choices  RoutingScreen
		Workload RoutingWorkload
		PassMark float64
	}{out, w, passMark})
	if err == nil && replay != nil {
		err = out.compare(w, *replay, passMark)
	}
	return out, err
}

func (s *RoutingScreen) choose(requests []RoutingDemand, signal RoutingSignal, pool []RoutingCandidate) error {
	if len(pool) == 0 {
		s.Stop = "no qualified option"
		return nil
	}
	fixed, err := selectByDerivation(RoutingDerivationCheapestEligible, signal, pool)
	if err != nil {
		return err
	}
	if slices.ContainsFunc(requests, func(r RoutingDemand) bool { return fixed.ResourceBytes > r.Bytes }) {
		return errors.New("model recipe: no qualified option fits request")
	}
	s.Fixed = fixed.Recipe
	if len(pool) < 2 {
		s.Stop = "one qualified option, keep fixed"
		return nil
	}
	if len(requests) == 0 {
		s.Stop = "no disjoint requests, keep fixed"
		return nil
	}
	prev := s.Fixed
	for _, r := range requests {
		rule := RoutingDerivationCheapestEligible
		if r.Quality {
			rule = RoutingDerivationBestQualityEligible
		}
		category, err := selectByDerivation(rule, signal, pool)
		if err != nil {
			return err
		}
		s.Category = append(s.Category, category.Recipe)
		choice := category
		if choice.ResourceBytes > r.Bytes {
			choice = fixed
			s.Fallbacks++
		}
		s.ByRequest = append(s.ByRequest, choice.Recipe)
		if prev != choice.Recipe {
			s.Switches++
		}
		prev = choice.Recipe
	}
	if slices.Equal(s.ByRequest, s.Category) || !slices.ContainsFunc(s.ByRequest, func(id artifact.ID) bool { return id != s.ByRequest[0] }) {
		s.Stop = "request policy duplicates a control, keep fixed"
	}
	return nil
}

// RoutingObservation records one offline answer and its measured costs. The
// paired requests use the same two seeds for every recipe. A failed attempt
// still consumes a slot and all of its time.
type RoutingObservation struct {
	Recipe  artifact.ID   `json:"recipe"`
	Right   *bool         `json:"right"`
	Failed  bool          `json:"failed"`
	Elapsed time.Duration `json:"elapsed_ns"`
}

// RoutingPair binds the seed repeats and transition charges to one request.
type RoutingPair struct {
	Request  artifact.ID             `json:"request"`
	Seeds    [2]uint64               `json:"seeds"`
	Readings [2][]RoutingObservation `json:"readings"`
	Switch   [2]time.Duration        `json:"switch_ns"`
	Fallback [2]time.Duration        `json:"fallback_ns"`
}

// RoutingReplay supplies a development falsification check, never serving
// evidence. Recompute the choices before reading either seed's outcomes.
type RoutingReplay struct {
	Profile artifact.ID   `json:"profile"`
	Pairs   []RoutingPair `json:"pairs"`
}

// RoutingContrast compares the request policy against one fixed option or
// the category policy. Both repeats must improve within the same cost.
type RoutingContrast struct {
	Control string           `json:"control"`
	Gain    [2]int64         `json:"gain"`
	Extra   [2]time.Duration `json:"extra_ns"`
	Tail    float64          `json:"tail"`
}

// compare rejects incomplete, uncharged or unpaired replays. The family,
// shared across both repeats, is the unit of the uncertainty calculation.
func (s *RoutingScreen) compare(w RoutingWorkload, replay RoutingReplay, passMark float64) error {
	if s.Stop != "" || s.Profile != replay.Profile || len(w.Requests) != len(replay.Pairs) {
		return errors.New("model recipe: changed or unavailable routing screen")
	}
	n := len(s.Options)
	contrasts := make([]RoutingContrast, n+1)
	nets := make([]map[string]int64, n+1)
	for j := range contrasts {
		nets[j] = map[string]int64{}
		contrasts[j].Control = "category"
		if j < n {
			contrasts[j].Control = s.Options[j].String()
		}
	}
	failed := false
	prev := s.Fixed
	for i, r := range w.Requests {
		pair := replay.Pairs[i]
		if pair.Request != r.Request || pair.Seeds != w.Seeds {
			return errors.New("model recipe: changed routing request or seeds")
		}
		choice, category := s.ByRequest[i], s.Category[i]
		for k, readings := range pair.Readings {
			sw, fb := pair.Switch[k], pair.Fallback[k]
			if len(readings) != n || sw < 0 || fb < 0 || (sw > 0) != (choice != prev) || (fb > 0) != (choice != category) {
				return errors.New("model recipe: incomplete routing costs")
			}
			for j, o := range readings {
				if o.Recipe != s.Options[j] || o.Right == nil || o.Failed && *o.Right || o.Elapsed <= 0 {
					return errors.New("model recipe: invalid routing observation")
				}
				failed = failed || o.Failed
			}
			selected := readings[slices.Index(s.Options, choice)]
			if sw > math.MaxInt64-fb || selected.Elapsed > math.MaxInt64-sw-fb {
				return errors.New("model recipe: routing charge overflow")
			}
			for j := range contrasts {
				base := j
				if j == n {
					base = slices.Index(s.Options, category)
				}
				control := readings[base]
				delta := selected.Elapsed + sw + fb - control.Elapsed
				c := &contrasts[j]
				if delta > 0 && c.Extra[k] > math.MaxInt64-delta || delta < 0 && c.Extra[k] < math.MinInt64-delta {
					return errors.New("model recipe: routing total overflow")
				}
				c.Extra[k] += delta
				if *selected.Right != *control.Right {
					gain := int64(1)
					if *control.Right {
						gain = -1
					}
					c.Gain[k] += gain
					nets[j][r.Family] += gain
				}
			}
		}
		prev = choice
	}
	for j, c := range contrasts {
		tail := tensorstats.GroupedSignTail(slices.Collect(maps.Values(nets[j])))
		contrasts[j].Tail = tail
		if failed || slices.Min(c.Gain[:]) <= 0 || slices.Max(c.Extra[:]) > 0 || tail > passMark {
			s.Stop = "uncertain gain, failure or excess cost, keep fixed"
		}
	}
	s.Contrasts = contrasts
	return nil
}
