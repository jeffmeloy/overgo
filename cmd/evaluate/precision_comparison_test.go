package main

import (
	"encoding/json"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/inference"
	"overgo/internal/testcheck"
	"overgo/internal/tokenizer"
)

// answerReference is one model's fixture: for each case of its prompt fixture, the tokens transformers generates
// greedily from the case's tokens with the log-probability of each and its margin over the next likeliest, or the
// log-probability of each continuation the case holds.
type answerReference struct {
	Schema        string       `json:"schema"`
	Model         string       `json:"model"`
	File          string       `json:"file"`
	Protocol      string       `json:"protocol"`
	NewTokens     int          `json:"new_tokens"`
	Source        string       `json:"source"`
	Prompts       string       `json:"prompts"`
	PromptsSHA256 string       `json:"prompts_sha256"`
	Cases         []answerCase `json:"cases"`
}

// answerCase is one case of a reference: its greedy answer, each token's log-probability and margin over the next
// likeliest, and the answer's whole log-probability; or its continuations' log-probabilities.
type answerCase struct {
	Name             string              `json:"name"`
	Generated        []tokenizer.TokenID `json:"generated"`
	LogProbabilities []float64           `json:"log_probabilities"`
	Margins          []float64           `json:"margins"`
	LogProbability   float64             `json:"log_probability"`
	Continuations    []struct {
		Tokens         int     `json:"tokens"`
		LogProbability float64 `json:"log_probability"`
	} `json:"continuations"`
}

// precisionEvidence is one checkpoint's answers on several precision paths, every arm over the same weights, prompts,
// reference answers (fixtures/answer_log_probabilities/<Fixture>.json) and forced continuation, the reference's own
// answer, which each arm scores. Each arm's precision is a level of every component, each component a part of the
// matrix axis or the KV axis, its levels from the least precise.
type precisionEvidence struct {
	Fixture       string                 `json:"fixture"`
	Control       string                 `json:"control"`
	Provenance    string                 `json:"provenance"`
	Components    []precisionComponent   `json:"components"`
	Contexts      []precisionContext     `json:"contexts"`
	Sensitivities []precisionSensitivity `json:"sensitivities"`
	Arms          []precisionArm         `json:"arms"`
}

// precisionComponent is one part of an axis and its levels, from the least precise; one that stores keys and values
// decides, with the others that store, the context a layout holds.
type precisionComponent struct {
	Name   string   `json:"name"`
	Axis   string   `json:"axis"`
	Stores bool     `json:"stores,omitzero"`
	Levels []string `json:"levels"`
}

// precisionContext is the usable context a storage layout holds, as a paired serving record measured it.
type precisionContext struct {
	Storage map[string]string `json:"storage"`
	Tokens  int               `json:"tokens"`
	Source  string            `json:"source"`
}

// precisionSensitivity is what was recorded of how near a case's decisive token stands to moving.
type precisionSensitivity struct {
	Case       string  `json:"case"`
	Token      int     `json:"token"`
	Note       string  `json:"note"`
	Shift      float64 `json:"shift,omitzero"`
	BF16Margin float64 `json:"bf16_margin,omitzero"`
	Margin     float64 `json:"margin,omitzero"`
	Source     string  `json:"source"`
}

// precisionArm is one precision path's answers: its level of every component; where the load's switch ran it, the path
// it asked (inference.ProjectionPath's name), the path the load realized, the digest of the arithmetic it executed and
// the fallback that makes its evidence another path's; the context its layout held, where measured; how many answers
// its source counts the reference's token for token; and its cases, every case where it is complete, else those its
// log names, every other case the reference's token for token within the tolerance.
type precisionArm struct {
	Label     string            `json:"label"`
	Precision map[string]string `json:"precision"`
	Path      string            `json:"path,omitzero"`
	Realized  string            `json:"realized,omitzero"`
	Executed  string            `json:"executed,omitzero"`
	Fallback  string            `json:"fallback,omitzero"`
	Context   int               `json:"context,omitzero"`
	Same      int               `json:"same"`
	Complete  bool              `json:"complete,omitzero"`
	Source    string            `json:"source"`
	Cases     []precisionCase   `json:"cases"`
}

// precisionLevels are the levels of the components a projection path's arm records (TestGemmaPrecisionAxes), by the
// names of its products and its cache: its products' level on every product; int8 for the keys and values where it
// keeps cells, fresh or not, else its cache's level; and the prompt attention reading the stored keys and values, or
// the chunk's own where its cells are read fresh.
func precisionLevels(path inference.ProjectionPath, components []precisionComponent) map[string]string {
	products, cache := path.Products.String(), path.Cache.String()
	levels := make(map[string]string, len(components))
	for _, component := range components {
		switch {
		case component.Axis == "matrix":
			levels[component.Name] = products
		case component.Stores && (cache == inference.CellCache.String() || cache == "fresh-cells"):
			levels[component.Name] = "int8"
		case component.Stores:
			levels[component.Name] = cache
		case cache == "fresh-cells":
			levels[component.Name] = "fresh"
		default:
			levels[component.Name] = "stored"
		}
	}
	return levels
}

// precisionCase is one case's answer on an arm, as the answer comparison judged it: how far the reference's answer
// stood from its reference score a token, whether past the tolerance, the token where the arm's greedy answer parted
// from the reference's and whether the reference held its token there decisively; and, where measured, each reference
// token's log-probability on the arm and the arm's greedy answer.
type precisionCase struct {
	Name      string              `json:"name"`
	Apart     float64             `json:"apart,omitzero"`
	Over      bool                `json:"over,omitzero"`
	PartsAt   *int                `json:"parts_at,omitzero"`
	Flipped   bool                `json:"flipped,omitzero"`
	Tokens    []float64           `json:"tokens,omitempty"`
	Generated []tokenizer.TokenID `json:"generated,omitempty"`
}

// held reports whether the case kept the reference's answer: within the tolerance and parted at a near tie at most.
func (c precisionCase) held() bool { return !c.Over && !c.Flipped }

// precisionComparison is what the evidence says of each case and each arm: each case's partings, which axis changes it
// and how, which arms at the same levels disagree on it and the least precise arms that hold it; the arms that hold
// every case, the arms that do not and those whose evidence is no evidence of their path; the least precise of the
// arms that hold every case; and of those, which keep the control's usable context, the frozen paired run's bound.
type precisionComparison struct {
	Cases        []precisionCaseEffect `json:"cases"`
	Passing      []string              `json:"passing"`
	Negative     []precisionVerdict    `json:"negative"`
	Inconclusive []precisionVerdict    `json:"inconclusive"`
	Smallest     []string              `json:"smallest"`
	Warranted    []precisionWarrant    `json:"warranted"`
}

// precisionVerdict is an arm and why it holds no case or is no evidence.
type precisionVerdict struct {
	Arm     string   `json:"arm"`
	Reasons []string `json:"reasons"`
}

// precisionCaseEffect is one case across the arms whose evidence stands.
type precisionCaseEffect struct {
	Name        string                `json:"name"`
	Sensitivity *precisionSensitivity `json:"sensitivity,omitzero"`
	Partings    []precisionParting    `json:"partings,omitempty"`
	Matrix      precisionAxisEffect   `json:"matrix"`
	KV          precisionAxisEffect   `json:"kv"`
	Undecided   [][2]string           `json:"undecided,omitempty"`
	Holding     []string              `json:"holding"`
}

// precisionParting is an arm whose greedy answer parted from the reference's: where, the reference's margin there and
// whether that margin made it a flip.
type precisionParting struct {
	Arm     string  `json:"arm"`
	Token   int     `json:"token"`
	Margin  float64 `json:"margin"`
	Flipped bool    `json:"flipped"`
}

// precisionAxisEffect is how the pairs of arms that differ in one axis alone read a case: how many pairs, how many hold
// it on one arm and not the other, and the verdict: unread without a pair, no effect without a change, holding as it
// rises where every change between arms one of which is at least the other's precision holds it on the more precise,
// and not monotone where one holds it on the less precise.
type precisionAxisEffect struct {
	Pairs   int    `json:"pairs"`
	Changes int    `json:"changes"`
	Verdict string `json:"verdict"`
}

// The verdicts of an axis on a case (precisionAxisEffect).
const (
	axisUnread      = "unread"
	axisNoEffect    = "no effect"
	axisRising      = "holds it as it rises"
	axisNotMonotone = "not monotone"
)

// precisionWarrant is one of the least precise arms that hold every case, weighed for the frozen paired run: the
// context its layout holds, the verdict against the control's (keeps it, loses it, or unread where no record measured
// its layout), and the cases it holds that arms at the same levels do not, which its levels do not decide.
type precisionWarrant struct {
	Arm       string   `json:"arm"`
	Context   int      `json:"context,omitzero"`
	Verdict   string   `json:"verdict"`
	Undecided []string `json:"undecided,omitempty"`
}

// readPrecisionInputs reads the evidence at path and its reference fixture under root, and refuses evidence that does
// not bind to them: an arm whose precision misses a component or names a level it does not have, a case the reference
// does not hold or a parting past its answer, a count of answers that is not its cases', a control it does not hold.
func readPrecisionInputs(root, path string) (precisionEvidence, answerReference, error) {
	var evidence precisionEvidence
	var reference answerReference
	data, err := os.ReadFile(path)
	if err != nil {
		return evidence, reference, err
	}
	if err := json.Unmarshal(data, &evidence); err != nil {
		return evidence, reference, fmt.Errorf("%s: %w", path, err)
	}
	if data, err = os.ReadFile(filepath.Join(root, "fixtures", "answer_log_probabilities", evidence.Fixture+".json")); err != nil {
		return evidence, reference, err
	}
	if err := json.Unmarshal(data, &reference); err != nil {
		return evidence, reference, err
	}
	return evidence, reference, bindPrecisionEvidence(evidence, reference)
}

// bindPrecisionEvidence refuses evidence that does not bind to its reference (readPrecisionInputs).
func bindPrecisionEvidence(evidence precisionEvidence, reference answerReference) error {
	if !slices.ContainsFunc(evidence.Arms, func(arm precisionArm) bool { return arm.Label == evidence.Control }) {
		return fmt.Errorf("the evidence holds no control arm %q", evidence.Control)
	}
	return bindPrecisionArms(evidence.Arms, evidence.Components, reference)
}

// bindPrecisionArms checks only the cases the caller actually ran.
func bindPrecisionArms(arms []precisionArm, components []precisionComponent, reference answerReference) error {
	answers := make(map[string]answerCase, len(reference.Cases))
	for _, own := range reference.Cases {
		answers[own.Name] = own
	}
	for _, arm := range arms {
		if len(arm.Precision) != len(components) {
			return fmt.Errorf("arm %s names %d components of %d", arm.Label, len(arm.Precision), len(components))
		}
		for _, component := range components {
			if !slices.Contains(component.Levels, arm.Precision[component.Name]) {
				return fmt.Errorf("arm %s holds %s at %q, no level of it", arm.Label, component.Name, arm.Precision[component.Name])
			}
		}
		parted := 0
		for _, item := range arm.Cases {
			own, known := answers[item.Name]
			if !known || item.PartsAt != nil && (*item.PartsAt < 0 || *item.PartsAt >= len(own.Generated)) ||
				item.Tokens != nil && len(item.Tokens) != len(own.Generated) {
				return fmt.Errorf("arm %s holds case %s, which its reference does not answer so", arm.Label, item.Name)
			}
			if item.PartsAt != nil {
				parted++
			}
		}
		if arm.Same != len(reference.Cases)-parted || arm.Complete && len(arm.Cases) != len(reference.Cases) {
			return fmt.Errorf("arm %s counts %d answers the reference's of %d, its cases %d parted", arm.Label, arm.Same, len(reference.Cases), parted)
		}
	}
	return nil
}

// comparePrecision reads what the evidence says of each case and each arm (precisionComparison). An arm that fell back,
// whose load realized another path than it asked, or that executed the same arithmetic as an arm of other levels, is no
// evidence of its levels: it is set aside, its reasons kept, and read nowhere else.
func comparePrecision(evidence precisionEvidence, reference answerReference) precisionComparison {
	var comparison precisionComparison
	levels := func(arm precisionArm, component precisionComponent) int {
		return slices.Index(component.Levels, arm.Precision[component.Name])
	}
	setAside := make(map[string][]string)
	for index, arm := range evidence.Arms {
		if arm.Fallback != "" {
			setAside[arm.Label] = append(setAside[arm.Label], "fell back: "+arm.Fallback)
		}
		if arm.Path != "" && arm.Realized != "" && arm.Realized != arm.Path {
			setAside[arm.Label] = append(setAside[arm.Label], fmt.Sprintf("the load realized %s for %s", arm.Realized, arm.Path))
		}
		for _, other := range evidence.Arms[index+1:] {
			if arm.Executed != "" && arm.Executed == other.Executed && !maps.Equal(arm.Precision, other.Precision) {
				for _, pair := range [][2]precisionArm{{arm, other}, {other, arm}} {
					setAside[pair[0].Label] = append(setAside[pair[0].Label], "executed the same arithmetic as "+pair[1].Label)
				}
			}
		}
	}
	var valid []precisionArm
	for _, arm := range evidence.Arms {
		if reasons, aside := setAside[arm.Label]; aside {
			comparison.Inconclusive = append(comparison.Inconclusive, precisionVerdict{arm.Label, reasons})
			continue
		}
		valid = append(valid, arm)
	}
	holds := func(arm precisionArm, name string) bool {
		at := slices.IndexFunc(arm.Cases, func(item precisionCase) bool { return item.Name == name })
		return at < 0 || arm.Cases[at].held()
	}
	// below reports whether low is at or below high on every component, and the axes of the components they differ in.
	below := func(low, high precisionArm) (bool, map[string]bool) {
		at, axes := true, make(map[string]bool)
		for _, component := range evidence.Components {
			if lowLevel, highLevel := levels(low, component), levels(high, component); lowLevel != highLevel {
				axes[component.Axis] = true
				at = at && lowLevel < highLevel
			}
		}
		return at, axes
	}
	// least are the arms of candidates no other candidate sits strictly below.
	least := func(candidates []precisionArm) []string {
		var labels []string
		for _, arm := range candidates {
			if !slices.ContainsFunc(candidates, func(other precisionArm) bool {
				at, axes := below(other, arm)
				return at && len(axes) > 0
			}) {
				labels = append(labels, arm.Label)
			}
		}
		return labels
	}
	sensitivities := make(map[string]precisionSensitivity)
	for _, sensitivity := range evidence.Sensitivities {
		sensitivities[sensitivity.Case] = sensitivity
	}
	for _, own := range reference.Cases {
		effect := precisionCaseEffect{Name: own.Name}
		if sensitivity, recorded := sensitivities[own.Name]; recorded {
			effect.Sensitivity = &sensitivity
		}
		var holding []precisionArm
		for _, arm := range valid {
			if holds(arm, own.Name) {
				holding = append(holding, arm)
			}
			for _, item := range arm.Cases {
				if item.Name == own.Name && item.PartsAt != nil {
					effect.Partings = append(effect.Partings, precisionParting{arm.Label, *item.PartsAt, own.Margins[*item.PartsAt], item.Flipped})
				}
			}
		}
		effect.Holding = least(holding)
		axes := map[string]*precisionAxisEffect{"matrix": &effect.Matrix, "kv": &effect.KV}
		violated := map[string]bool{}
		for index, first := range valid {
			for _, second := range valid[index+1:] {
				low, high := first, second
				ordered, differing := below(low, high)
				if !ordered {
					low, high = second, first
					ordered, _ = below(low, high)
				}
				changed := holds(first, own.Name) != holds(second, own.Name)
				if len(differing) == 0 {
					if changed {
						effect.Undecided = append(effect.Undecided, [2]string{first.Label, second.Label})
					}
					continue
				}
				if len(differing) != 1 {
					continue
				}
				for axis := range differing {
					axes[axis].Pairs++
					if changed {
						axes[axis].Changes++
						violated[axis] = violated[axis] || ordered && holds(low, own.Name)
					}
				}
			}
		}
		for axis, read := range axes {
			switch {
			case read.Pairs == 0:
				read.Verdict = axisUnread
			case read.Changes == 0:
				read.Verdict = axisNoEffect
			case violated[axis]:
				read.Verdict = axisNotMonotone
			default:
				read.Verdict = axisRising
			}
		}
		comparison.Cases = append(comparison.Cases, effect)
	}
	var passing []precisionArm
	for _, arm := range valid {
		var failed []string
		for _, item := range arm.Cases {
			if !item.held() {
				failed = append(failed, item.Name)
			}
		}
		if len(failed) > 0 {
			comparison.Negative = append(comparison.Negative, precisionVerdict{arm.Label, failed})
			continue
		}
		passing = append(passing, arm)
		comparison.Passing = append(comparison.Passing, arm.Label)
	}
	comparison.Smallest = least(passing)
	context := func(arm precisionArm) int {
		if arm.Context > 0 {
			return arm.Context
		}
		for _, layout := range evidence.Contexts {
			stored := true
			for _, component := range evidence.Components {
				stored = stored && (!component.Stores || layout.Storage[component.Name] == arm.Precision[component.Name])
			}
			if stored {
				return layout.Tokens
			}
		}
		return 0
	}
	control := evidence.Arms[slices.IndexFunc(evidence.Arms, func(arm precisionArm) bool { return arm.Label == evidence.Control })]
	for _, label := range comparison.Smallest {
		arm := passing[slices.IndexFunc(passing, func(arm precisionArm) bool { return arm.Label == label })]
		warrant := precisionWarrant{Arm: label, Context: context(arm)}
		switch {
		case warrant.Context == 0 || context(control) == 0:
			warrant.Verdict = "context unread: no paired record measured its layout"
		case warrant.Context < context(control):
			warrant.Verdict = fmt.Sprintf("loses usable context: %d tokens against the control's %d", warrant.Context, context(control))
		default:
			warrant.Verdict = "keeps the control's usable context"
		}
		for _, effect := range comparison.Cases {
			if len(effect.Undecided) > 0 && holds(arm, effect.Name) {
				warrant.Undecided = append(warrant.Undecided, effect.Name)
			}
		}
		comparison.Warranted = append(comparison.Warranted, warrant)
	}
	return comparison
}

// TestPrecisionComparisonSeparatesCacheAndProjectionEffects replays the answer comparisons recorded on the card for
// gemma-4-12B-it's native BF16 checkpoint (testdata/precision_evidence.json): aa109b1a8's path, 4a5cebea1's, its cache
// change alone and its projection change alone, the probe's splits of the products by group and of the cells by layer,
// and the prompt attention over its own keys and values, every arm over the same weights, reference and forced answer.
// Case 2406, which int8 keys and values flip where the reference held its token by 0.7126, is the KV axis's: every
// KV change that changes it holds it on the more precise arm, and no matrix change changes it; the least precise arms
// that hold it include the prompt attention over its own keys and values with the int8 cells kept. Case 0, whose token
// 4 a perturbation of 0.001 moved 0.2094 and bfloat16 holds by 0.3125 against the reference's 1.2113, is decided by
// neither axis: both change it both ways, and two arms at the same levels (direct-down and packed) disagree on it. The
// near-tie partings fail nothing, the flips fail their arms. Of the arms that hold every case, the least precise that
// keep the control's usable context are the packed arms, which hold the undecided case 0. An arm that executed the same
// arithmetic as an arm of other levels, one whose load realized another path than it asked, and one that fell back
// are set aside, and hold nothing. Every arm the load's switch can run is a projection path it names, at levels the
// evidence holds: native products over cells a prompt reads fresh at direct-native's.
func TestPrecisionComparisonSeparatesCacheAndProjectionEffects(t *testing.T) {
	evidence, reference, err := readPrecisionInputs(testcheck.RepoRoot(t), filepath.Join("testdata", "precision_evidence.json"))
	testcheck.NoError(t, err)
	comparison := comparePrecision(evidence, reference)
	effect := func(name string) precisionCaseEffect {
		t.Helper()
		at := slices.IndexFunc(comparison.Cases, func(effect precisionCaseEffect) bool { return effect.Name == name })
		if at < 0 {
			t.Fatalf("no case %s was compared", name)
		}
		return comparison.Cases[at]
	}
	parting := func(effect precisionCaseEffect, arm string) precisionParting {
		t.Helper()
		at := slices.IndexFunc(effect.Partings, func(parting precisionParting) bool { return parting.Arm == arm })
		if at < 0 {
			t.Fatalf("%s did not part on %s: %+v", arm, effect.Name, effect.Partings)
		}
		return effect.Partings[at]
	}

	flipped := effect("mmlu-pro/default/test/2406")
	if got := parting(flipped, "aa109b1a8"); got.Token != 1 || fmt.Sprintf("%.4f", got.Margin) != "0.7126" || !got.Flipped {
		t.Fatalf("2406 parts on aa109b1a8 as %+v, want a flip at token 1 where the reference held 0.7126", got)
	}
	if flipped.KV.Verdict != axisRising || flipped.Matrix.Verdict != axisNoEffect || len(flipped.Undecided) != 0 ||
		!slices.Contains(flipped.Holding, "direct-native") || flipped.Sensitivity == nil || flipped.Sensitivity.Margin != 0.7126 {
		t.Fatalf("2406 reads the KV axis as %+v and the matrix as %+v, undecided %v, held least by %v (%+v)",
			flipped.KV, flipped.Matrix, flipped.Undecided, flipped.Holding, flipped.Sensitivity)
	}

	sensitive := effect("mmlu-pro/default/test/0")
	if got := parting(sensitive, "cache-only"); got.Token != 4 || fmt.Sprintf("%.4f", got.Margin) != "1.2113" || !got.Flipped {
		t.Fatalf("case 0 parts on the cache change alone as %+v, want a flip at token 4 where the reference held 1.2113", got)
	}
	if sensitive.KV.Verdict != axisNotMonotone || sensitive.Matrix.Verdict != axisNotMonotone ||
		!slices.Contains(sensitive.Undecided, [2]string{"direct-down", "packed"}) ||
		sensitive.Sensitivity == nil || sensitive.Sensitivity.Shift != 0.2094 || sensitive.Sensitivity.BF16Margin != 0.3125 {
		t.Fatalf("case 0 reads the KV axis as %+v and the matrix as %+v, undecided %v (%+v)",
			sensitive.KV, sensitive.Matrix, sensitive.Undecided, sensitive.Sensitivity)
	}

	nearTie := effect("mmlu-pro/default/test/481")
	if got := parting(nearTie, "aa109b1a8"); got.Flipped || fmt.Sprintf("%.4f", got.Margin) != "0.1135" ||
		slices.ContainsFunc(comparison.Negative, func(verdict precisionVerdict) bool { return slices.Contains(verdict.Reasons, nearTie.Name) }) {
		t.Fatalf("481's near tie on aa109b1a8 reads %+v and fails %+v", got, comparison.Negative)
	}
	failing := func(arm string) []string {
		at := slices.IndexFunc(comparison.Negative, func(verdict precisionVerdict) bool { return verdict.Arm == arm })
		if at < 0 {
			return nil
		}
		return comparison.Negative[at].Reasons
	}
	if !slices.Equal(failing("aa109b1a8"), []string{"mmlu-pro/default/test/2406"}) ||
		!slices.Equal(failing("projection-only"), []string{"mmlu-pro/default/test/0", "mmlu-pro/default/test/2406"}) ||
		!slices.Equal(failing("cache-only"), []string{"mmlu-pro/default/test/0"}) {
		t.Fatalf("the flips failed %v", comparison.Negative)
	}

	if want := []string{"compensated-global-cells", "compensated-down", "compensated-ffn-bf16", "packed", "packed-tf32"}; !slices.Equal(comparison.Smallest, want) {
		t.Fatalf("the least precise arms holding every case are %v, want %v", comparison.Smallest, want)
	}
	var kept []string
	for _, warrant := range comparison.Warranted {
		if warrant.Verdict == "keeps the control's usable context" {
			kept = append(kept, warrant.Arm)
			if !slices.Equal(warrant.Undecided, []string{"mmlu-pro/default/test/0"}) {
				t.Errorf("%s holds the undecided cases %v, want case 0", warrant.Arm, warrant.Undecided)
			}
		}
	}
	if !slices.Equal(kept, []string{"packed", "packed-tf32"}) {
		t.Fatalf("the warranted arms keeping the usable context are %v of %+v", kept, comparison.Warranted)
	}

	// Arms whose evidence is another path's: each, though it holds every case, is set aside and passes nothing.
	exact := evidence.Arms[slices.IndexFunc(evidence.Arms, func(arm precisionArm) bool { return arm.Label == "4a5cebea1" })]
	native := evidence.Arms[slices.IndexFunc(evidence.Arms, func(arm precisionArm) bool { return arm.Label == "aa109b1a8" })]
	fallen := evidence
	fallen.Arms = slices.Clone(evidence.Arms)
	twin, unrealized, refused := exact, exact, exact
	twin.Label, twin.Path, twin.Executed = "exact-twin", inference.ExactProjections.String(), "the control's arithmetic"
	native.Label, native.Executed = "native-twin", "the control's arithmetic"
	unrealized.Label, unrealized.Path, unrealized.Realized = "bf16-unrealized", "native-products-bf16-cache", "native-products-f32-cache"
	refused.Label, refused.Fallback = "refused", "inference: the exact path multiplied natively"
	fallen.Arms = append(fallen.Arms, twin, native, unrealized, refused)
	testcheck.NoError(t, bindPrecisionEvidence(fallen, reference))
	set := comparePrecision(fallen, reference)
	for _, label := range []string{"exact-twin", "native-twin", "bf16-unrealized", "refused"} {
		if slices.Contains(set.Passing, label) || !slices.ContainsFunc(set.Inconclusive, func(verdict precisionVerdict) bool { return verdict.Arm == label }) {
			t.Fatalf("%s passes %v and is set aside %+v", label, set.Passing, set.Inconclusive)
		}
	}

	// Every path the load's switch runs is one it names, for the card's measurement of the axes (TestGemmaPrecisionAxes).
	for _, name := range []string{"native", "exact", "native-products-f32-cache", "exact-products-cells-cache", "native-products-bf16-cache", "exact-products-bf16-cache"} {
		path, err := inference.ParseProjectionPath(name)
		if err != nil || path.String() != name {
			t.Fatalf("the projection path %s parses as %s: %v", name, path, err)
		}
	}
	// Each path's measured arm records levels the evidence holds; native's are aa109b1a8's, exact's 4a5cebea1's, and
	// native products over int8 cells a prompt chunk that starts them reads fresh, direct-native's.
	for _, path := range inference.ProjectionPaths() {
		levels := precisionLevels(path, evidence.Components)
		for _, component := range evidence.Components {
			if !slices.Contains(component.Levels, levels[component.Name]) {
				t.Fatalf("the %s path records %s at %q, no level of it", path, component.Name, levels[component.Name])
			}
		}
	}
	for name, label := range map[string]string{"native": "aa109b1a8", "exact": "4a5cebea1", "native-products-fresh-cells-cache": "direct-native"} {
		path, err := inference.ParseProjectionPath(name)
		recorded := evidence.Arms[slices.IndexFunc(evidence.Arms, func(arm precisionArm) bool { return arm.Label == label })]
		if err != nil || path.String() != name || !maps.Equal(precisionLevels(path, evidence.Components), recorded.Precision) {
			t.Fatalf("the projection path %s parses as %s (%v) and records %v, want %s's %v", name, path, err,
				precisionLevels(path, evidence.Components), label, recorded.Precision)
		}
	}
	if testing.Verbose() {
		t.Logf("%s", testcheck.Must(json.MarshalIndent(comparison, "", " "))(t))
	}
}
