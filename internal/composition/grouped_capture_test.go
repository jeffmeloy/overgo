package composition_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"reflect"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/composition"
	"overgo/internal/composition/compositiontest"
	"overgo/internal/strictjson"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// The grouped capture is the one capture and receipt format of a seam study (forward-fit/capture-path): the local study
// and both qualified pilots capture a family's paired seam activations under it. It binds the family and its split, the
// pairs (the family's case digests, in order), the token alignment, the executed graph, the recipe, the kernels, the
// environment and the intervention; it streams the pairs into composition.PairedMoments and keeps only those reusable
// operands, never an activation. A replay is a fresh capture compared against the recorded one, and any difference
// invalidates every fit, audit and routing record the store derived from the recorded capture.
//
// No command captures under it yet: the solve and intervention steps that read a capture come after this one, so the
// format is kept beside its test, and moves to production with its first command caller. Its operands, PairedMoments,
// and the slice views its split names (composition.SliceView and SearchView, which evaluation's control slice assigns)
// are production. seam-align -capture's caption representations are not a capture of this kind: their readers need
// each sample's rows and frame tokens, and they bind no slice, recipe, graph, kernels or environment in the store.

// development is the stage of a capture a search fits or chooses on: the fit and development views of a slice.
type development struct{}

// release is the stage of a capture a release check reads: the fresh comparison view, which no search reads.
type release struct{}

// captureStage is a capture's stage. A capture of one stage is a different type from one of the other, so a
// development capture cannot be handed to what reads a release capture, and a stored one does not parse as one.
type captureStage interface{ development | release }

// captureSplit is a slice view a capture of stage S may be taken on: a search view of the stage's. The sealed audit
// view is no composition.SearchView, so no capture can name it, and a document that names it does not parse.
type captureSplit[S captureStage] struct{ view composition.SearchView }

var (
	fitSplit         = captureSplit[development]{composition.FitView}
	developmentSplit = captureSplit[development]{composition.DevelopmentView}
	comparisonSplit  = captureSplit[release]{composition.ComparisonView}
)

// splitsOf are the views a capture of stage S may be taken on.
func splitsOf[S captureStage]() []captureSplit[S] {
	var splits any
	switch any(*new(S)).(type) {
	case development:
		splits = []captureSplit[development]{fitSplit, developmentSplit}
	case release:
		splits = []captureSplit[release]{comparisonSplit}
	}
	return splits.([]captureSplit[S])
}

// MarshalJSON writes the split as its slice view's name.
func (split captureSplit[S]) MarshalJSON() ([]byte, error) { return json.Marshal(split.view.View()) }

// UnmarshalJSON reads a search view of the capture's stage, and refuses the sealed view and the other stage's.
func (split *captureSplit[S]) UnmarshalJSON(data []byte) error {
	var view composition.SliceView
	if err := json.Unmarshal(data, &view); err != nil {
		return err
	}
	search, searchable := view.Search()
	for _, allowed := range splitsOf[S]() {
		if searchable && allowed.view == search {
			*split = allowed
			return nil
		}
	}
	return fmt.Errorf("composition: a capture of this stage is not taken on the %q view", view)
}

// captureBinding is everything a capture's operands depend on.
type captureBinding[S captureStage] struct {
	Slice          artifact.ID     `json:"slice"`
	Family         string          `json:"family"`
	Split          captureSplit[S] `json:"split"`
	Pairs          []artifact.ID   `json:"pairs"`
	TokenAlignment artifact.ID     `json:"token_alignment"`
	Graph          artifact.ID     `json:"graph"`
	Recipe         artifact.ID     `json:"recipe"`
	Kernels        artifact.ID     `json:"kernels"`
	Environment    artifact.ID     `json:"environment"`
	Intervention   artifact.ID     `json:"intervention,omitzero"`
}

// groupedCapture is one family's capture: its binding and the operands its pairs streamed into. Its identity is its
// receipt.
type groupedCapture[S captureStage] struct {
	Version uint16                    `json:"version"`
	Binding captureBinding[S]         `json:"binding"`
	Moments composition.PairedMoments `json:"moments"`
	ID      artifact.ID               `json:"-"`
}

func groupedCaptureCodec[S captureStage]() artifact.DocumentCodec[groupedCapture[S]] {
	return artifact.JSONDocumentCodec(
		"grouped capture", artifact.KindEvidence,
		"application/vnd.overgo.grouped-capture+json", "overgo/grouped-capture/v1",
		canonicalizeGroupedCapture[S],
		func(value groupedCapture[S]) artifact.ID { return value.ID },
		func(value *groupedCapture[S], id artifact.ID) { value.ID = id },
	)
}

func canonicalizeGroupedCapture[S captureStage](value *groupedCapture[S]) error {
	if value == nil || value.Version != artifact.InitialDocumentVersion {
		return errors.New("composition: invalid grouped capture")
	}
	binding := value.Binding
	if !slices.Contains(splitsOf[S](), binding.Split) {
		return errors.New("composition: a grouped capture names no view of its stage")
	}
	if binding.Slice.Kind() != artifact.KindProfile || binding.Family == "" || len(binding.Pairs) == 0 ||
		binding.TokenAlignment.Kind() != artifact.KindProfile || binding.Graph.Kind() != artifact.KindProfile ||
		binding.Recipe.Kind() != artifact.KindRecipe || !binding.Kernels.Valid() ||
		binding.Environment.Kind() != artifact.KindEvidence ||
		binding.Intervention.Valid() && binding.Intervention.Kind() != artifact.KindProfile {
		return errors.New("composition: a grouped capture's binding is incomplete")
	}
	seen := map[artifact.ID]bool{}
	for _, pair := range binding.Pairs {
		if pair.Kind() != artifact.KindEvidence || seen[pair] {
			return errors.New("composition: a grouped capture's pairs are not distinct case digests")
		}
		seen[pair] = true
	}
	if value.Moments.Pairs != uint64(len(binding.Pairs)) {
		return errors.New("composition: a grouped capture's operands do not hold its pairs")
	}
	return nil
}

// captureGroupedPairs streams the binding's pairs, in its order, into the capture's operands: pair gives the source
// and target activations of the pair at an index, and neither is kept once added.
func captureGroupedPairs[S captureStage](
	binding captureBinding[S], sourceWidth, targetWidth int, pair func(int) ([]float64, []float64, error),
) (groupedCapture[S], error) {
	moments, err := composition.NewPairedMoments(sourceWidth, targetWidth)
	if err != nil {
		return groupedCapture[S]{}, err
	}
	for index := range binding.Pairs {
		source, target, err := pair(index)
		if err != nil {
			return groupedCapture[S]{}, fmt.Errorf("composition: pair %d: %w", index, err)
		}
		if err := moments.Add(source, target); err != nil {
			return groupedCapture[S]{}, fmt.Errorf("composition: pair %d: %w", index, err)
		}
	}
	return groupedCaptureCodec[S]().NewInitial(groupedCapture[S]{Binding: binding, Moments: moments})
}

// lineage binds a capture to every authority its binding names.
func (value groupedCapture[S]) lineage() []artifact.Lineage {
	binding := value.Binding
	parents := append([]artifact.ID{
		binding.Slice, binding.TokenAlignment, binding.Graph, binding.Recipe, binding.Kernels, binding.Environment,
	}, binding.Pairs...)
	if binding.Intervention.Valid() {
		parents = append(parents, binding.Intervention)
	}
	return artifact.UniqueDependencyLineage(value.ID, parents...)
}

// loadGroupedCapture reads a stored capture as one of stage S; a capture of the other stage is refused.
func loadGroupedCapture[S captureStage](ctx context.Context, reader artifact.Reader, id artifact.ID) (groupedCapture[S], error) {
	return groupedCaptureCodec[S]().Require(ctx, reader, id)
}

// captureMismatch is a replay that differs from its recorded capture: what differs, and every record the store derived
// from the recorded capture, which the difference invalidates.
type captureMismatch struct {
	recorded, fresh artifact.ID
	differs         []string
	invalidated     []artifact.ID
}

// Error names the capture, what differs and the records invalidated.
func (mismatch *captureMismatch) Error() string {
	invalidated := make([]string, len(mismatch.invalidated))
	for index, id := range mismatch.invalidated {
		invalidated[index] = id.String()
	}
	return fmt.Sprintf("composition: the replay %s of capture %s differs in %s; it invalidates %s",
		mismatch.fresh, mismatch.recorded, strings.Join(mismatch.differs, ", "), strings.Join(invalidated, ", "))
}

// replayGroupedCapture compares a fresh capture against the recorded one. They agree only when their receipts are one:
// the same binding and operands equal bit for bit. Any difference is a captureMismatch naming what differs and every
// record the store derived from the recorded capture.
func replayGroupedCapture[S captureStage](ctx context.Context, reader artifact.Reader, recorded artifact.ID, fresh groupedCapture[S]) error {
	held, err := loadGroupedCapture[S](ctx, reader, recorded)
	if err != nil {
		return err
	}
	if held.ID == fresh.ID {
		return nil
	}
	left, right := held.Binding, fresh.Binding
	mismatch := &captureMismatch{recorded: held.ID, fresh: fresh.ID}
	for _, field := range []struct {
		name  string
		equal bool
	}{
		{"slice", left.Slice == right.Slice}, {"family", left.Family == right.Family}, {"split", left.Split == right.Split},
		{"pairs", slices.Equal(left.Pairs, right.Pairs)}, {"token alignment", left.TokenAlignment == right.TokenAlignment},
		{"graph", left.Graph == right.Graph}, {"recipe", left.Recipe == right.Recipe}, {"kernels", left.Kernels == right.Kernels},
		{"environment", left.Environment == right.Environment}, {"intervention", left.Intervention == right.Intervention},
		{"operands", reflect.DeepEqual(held.Moments, fresh.Moments)},
	} {
		if !field.equal {
			mismatch.differs = append(mismatch.differs, field.name)
		}
	}
	for frontier := []artifact.ID{held.ID}; len(frontier) > 0; {
		edges, err := reader.Children(ctx, frontier[0])
		if err != nil {
			return err
		}
		frontier = frontier[1:]
		for _, edge := range edges {
			if !slices.Contains(mismatch.invalidated, edge.Child) {
				mismatch.invalidated = append(mismatch.invalidated, edge.Child)
				frontier = append(frontier, edge.Child)
			}
		}
	}
	slices.SortFunc(mismatch.invalidated, func(a, b artifact.ID) int { return strings.Compare(a.String(), b.String()) })
	return mismatch
}

// capturePairs are a tiny family's paired host activations, two source channels to three target channels, with the
// family's case digests in order.
func capturePairs(t *testing.T) ([]artifact.ID, [][]float64, [][]float64) {
	t.Helper()
	var cases []artifact.ID
	var source, target [][]float64
	for index := range 6 {
		cases = append(cases, testutil.ArtifactID(t, artifact.KindEvidence, fmt.Sprintf("capture case %d", index)))
		x, y := float64(index+1), float64((index*index)%5)-1.5
		source = append(source, []float64{x, y})
		target = append(target, []float64{2*x - y, x + 0.25*y*y, 0.5 * x * y})
	}
	return cases, source, target
}

// TestGroupedCaptureReplaysWithExactRecipeAndPairIdentity checks the grouped capture over a published composition
// authority: its streamed operands fit exactly what AlignSeamAdapter fits over the same pairs; a fresh capture of the
// same binding and activations replays; a replay of another recipe, other pair identities or other activations is a
// mismatch that names what differs and invalidates the fit, the routing evidence and the audit the store derived from
// the recorded capture; the sealed audit view does not parse; and a development capture does not satisfy a release
// read, nor a release capture a development one.
func TestGroupedCaptureReplaysWithExactRecipeAndPairIdentity(t *testing.T) {
	ctx := t.Context()
	store, authority := compositiontest.Authority(t)
	cases, source, target := capturePairs(t)
	slice := testutil.ArtifactID(t, artifact.KindProfile, "capture slice")
	alignment := testutil.ArtifactID(t, artifact.KindProfile, "capture token alignment: mean of the prompt's tokens")
	kernels := testutil.ArtifactID(t, artifact.KindProfile, "capture kernels")
	environment := testutil.ArtifactID(t, artifact.KindEvidence, "capture environment")
	intervention := testutil.ArtifactID(t, artifact.KindProfile, "capture intervention: none at the source seam")
	otherCase := testutil.ArtifactID(t, artifact.KindEvidence, "capture case of another family")
	parents := []artifact.Descriptor{{ID: slice, Size: 1}, {ID: alignment, Size: 1}, {ID: kernels, Size: 1}, {ID: environment, Size: 1}, {ID: intervention, Size: 1}, {ID: otherCase, Size: 1}}
	for _, id := range cases {
		parents = append(parents, artifact.Descriptor{ID: id, Size: 1})
	}
	testcheck.Must(store.Commit(ctx, artifact.Batch{Key: "fixture/capture/parents", Artifacts: parents}))(t)

	binding := captureBinding[development]{
		Slice: slice, Family: "family-a", Split: fitSplit, Pairs: cases, TokenAlignment: alignment,
		Graph: authority.Bridge.ID, Recipe: authority.Execution.ID, Kernels: kernels, Environment: environment,
		Intervention: intervention,
	}
	from := func(source, target [][]float64) func(int) ([]float64, []float64, error) {
		return func(index int) ([]float64, []float64, error) { return source[index], target[index], nil }
	}
	recorded := testcheck.Must(captureGroupedPairs(binding, 2, 3, from(source, target)))(t)
	publish := func(batch artifact.Batch) {
		t.Helper()
		testcheck.Must(store.Commit(ctx, batch))(t)
	}
	codec := groupedCaptureCodec[development]()
	publish(testcheck.Must(codec.Batch("fixture/capture/recorded", recorded, recorded.lineage(), nil))(t))

	// The operands are the fit's: the capture's fit is AlignSeamAdapter's over the same pairs, bit for bit.
	adapter, residual, err := recorded.Moments.Fit()
	wantAdapter, wantResidual, wantErr := composition.AlignSeamAdapter(source, target)
	if err != nil || wantErr != nil || !reflect.DeepEqual(adapter, wantAdapter) || residual != wantResidual {
		t.Fatalf("the capture's operands fit %v (residual %v), want AlignSeamAdapter's %v (residual %v)", adapter, residual, wantAdapter, wantResidual)
	}

	// What the store derives from the capture: a fit, the routing evidence it informs, and an audit of the fit.
	fit := testutil.ArtifactID(t, artifact.KindEvidence, "fit of the recorded capture")
	routing := testutil.ArtifactID(t, artifact.KindEvidence, "routing evidence of the recorded capture")
	audit := testutil.ArtifactID(t, artifact.KindEvidence, "audit of the fit")
	publish(artifact.Batch{
		Key:       "fixture/capture/derived",
		Artifacts: []artifact.Descriptor{{ID: fit, Size: 1}, {ID: routing, Size: 1}, {ID: audit, Size: 1}},
		Lineage: append(append(artifact.DependencyLineage(fit, recorded.ID), artifact.DependencyLineage(routing, recorded.ID)...),
			artifact.DependencyLineage(audit, fit)...),
	})
	derived := []artifact.ID{fit, routing, audit}
	slices.SortFunc(derived, func(a, b artifact.ID) int { return strings.Compare(a.String(), b.String()) })

	fresh := testcheck.Must(captureGroupedPairs(binding, 2, 3, from(source, target)))(t)
	if err := replayGroupedCapture(ctx, store, recorded.ID, fresh); err != nil {
		t.Fatalf("a fresh capture of the same binding and activations does not replay: %v", err)
	}

	otherRecipe := binding
	otherRecipe.Recipe = authority.Recipe.ID
	otherPairs := binding
	otherPairs.Pairs = slices.Clone(cases)
	otherPairs.Pairs[len(cases)-1] = otherCase
	nudged := slices.Clone(target)
	nudged[2] = []float64{target[2][0], target[2][1] + 1, target[2][2]}
	for _, replay := range []struct {
		name    string
		binding captureBinding[development]
		target  [][]float64
		differs []string
	}{
		{"another recipe", otherRecipe, target, []string{"recipe"}},
		{"another pair identity", otherPairs, target, []string{"pairs"}},
		{"other activations", binding, nudged, []string{"operands"}},
	} {
		replayed := testcheck.Must(captureGroupedPairs(replay.binding, 2, 3, from(source, replay.target)))(t)
		var mismatch *captureMismatch
		if err := replayGroupedCapture(ctx, store, recorded.ID, replayed); !errors.As(err, &mismatch) {
			t.Errorf("a replay of %s is not a mismatch: %v", replay.name, err)
			continue
		}
		if !slices.Equal(mismatch.differs, replay.differs) || !slices.Equal(mismatch.invalidated, derived) {
			t.Errorf("a replay of %s differs in %q and invalidates %v, want %q and the fit, routing evidence and audit %v",
				replay.name, mismatch.differs, mismatch.invalidated, replay.differs, derived)
		}
	}

	// The sealed audit view parses under neither stage, and a capture's binding names a view of its own stage.
	data := testcheck.Must(codec.ContentBytes(recorded))(t)
	sealed := strings.Replace(string(data), `"split":"fit"`, `"split":"audit"`, 1)
	if sealed == string(data) {
		t.Fatal("the recorded capture names no fit split")
	}
	if _, err := codec.Parse([]byte(sealed)); err == nil {
		t.Error("a development capture of the sealed audit view parses")
	}
	if _, err := groupedCaptureCodec[release]().Parse([]byte(sealed)); err == nil {
		t.Error("a release capture of the sealed audit view parses")
	}
	unnamed := binding
	unnamed.Split = captureSplit[development]{}
	if _, err := captureGroupedPairs(unnamed, 2, 3, from(source, target)); err == nil {
		t.Error("a capture that names no view is made")
	}

	// A development capture does not satisfy a release read: not as a value, nor as a stored document.
	if reflect.TypeFor[groupedCapture[development]]().AssignableTo(reflect.TypeFor[groupedCapture[release]]()) {
		t.Error("a development capture is a release capture")
	}
	if _, err := loadGroupedCapture[release](ctx, store, recorded.ID); err == nil {
		t.Error("the stored development capture reads as a release capture")
	}
	if loaded := testcheck.Must(loadGroupedCapture[development](ctx, store, recorded.ID))(t); loaded.ID != recorded.ID {
		t.Errorf("the stored development capture reads as %s, want %s", loaded.ID, recorded.ID)
	}
	comparison := captureBinding[release]{
		Slice: slice, Family: "family-b", Split: comparisonSplit, Pairs: cases, TokenAlignment: alignment,
		Graph: authority.Bridge.ID, Recipe: authority.Execution.ID, Kernels: kernels, Environment: environment,
	}
	released := testcheck.Must(captureGroupedPairs(comparison, 2, 3, from(source, target)))(t)
	publish(testcheck.Must(groupedCaptureCodec[release]().Batch("fixture/capture/release", released, released.lineage(), nil))(t))
	if _, err := loadGroupedCapture[release](ctx, store, released.ID); err != nil {
		t.Errorf("the stored release capture does not read as one: %v", err)
	}
	if _, err := loadGroupedCapture[development](ctx, store, released.ID); err == nil {
		t.Error("the stored release capture reads as a development capture")
	}
	var decoded groupedCapture[release]
	if err := strictjson.DecodeBytes(testcheck.Must(groupedCaptureCodec[release]().ContentBytes(released))(t), &decoded); err != nil || decoded.Binding.Split != comparisonSplit {
		t.Errorf("the release capture's split decodes as %v (%v), want the comparison view", decoded.Binding.Split, err)
	}
}
