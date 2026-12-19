package modelrecipe

import (
	"fmt"
	"slices"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/dataset"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

func screenOption(t *testing.T, store artifact.Repository, name string, size uint64, extra ...recipe.Dependency) RoutingCandidate {
	t.Helper()
	c := routingCandidateFixture(t, name, size)
	c.Model = testutil.ArtifactID(t, artifact.KindModel, name)
	testutil.PublishArtifact(t, store, c.Model)
	deps := append([]recipe.Dependency{{Role: recipe.DependencyModel, Artifact: c.Model}}, extra...)
	d := testcheck.Must(inference(deps, recipe.PlacementHost, DecodeSessionRequest, recipe.ResidencyHostCache))(t)
	c.Recipe = d.ID
	_, _, err := PublishCandidate(t.Context(), store, "routing/candidate/"+name, d)
	testcheck.NoError(t, err)
	verification := publishVerification(t, store, c.Recipe, "routing/"+name)
	testcheck.NoError(t, ActivateCapability(t.Context(), store, d, verification, recipe.EvidenceVerified, "screen fixture"))
	return c
}

func screenDecision(t *testing.T, candidates ...RoutingCandidate) RecipeRoutingDecision {
	t.Helper()
	return testcheck.Must(DeriveRecipeRoutingDecision(RoutingSignal{Task: recipe.TaskInference, Capability: "answer", QualityThreshold: 0.6, ThresholdEvidence: testutil.ArtifactID(t, artifact.KindEvidence, "baseline")}, candidates))(t)
}

func TestRoutingRequiresTwoQualifiedOptionsForOneTask(t *testing.T) {
	t.Parallel()
	store := overgodbtest.Open(t, t.TempDir())
	fixed := screenOption(t, store, "fixed", 12)
	weak := screenOption(t, store, "weak", 4)
	weak.Quality = 0.5
	absent := routingCandidateFixture(t, "missing", 2)
	w := screenRequests(t, []RoutingDemand{{Bytes: 16}})
	d := screenDecision(t, weak, absent, fixed)
	one := testcheck.Must(w.Screen(t.Context(), store, d, 0.05))(t)
	if one.Stop == "" || one.Fixed != fixed.Recipe || !slices.Equal(one.Options, []artifact.ID{fixed.Recipe}) || len(one.Excluded) != 2 || len(one.ByRequest) != 0 {
		t.Fatal(one)
	}
	foreign := d.Signal
	foreign.Task = recipe.TaskImageGen
	other := testcheck.Must(DeriveRecipeRoutingDecision(foreign, d.Candidates))(t)
	if got := testcheck.Must(w.Screen(t.Context(), store, other, 0.05))(t); got.Fixed.Valid() || got.Stop == "" || len(got.Options) != 0 {
		t.Fatal(got)
	}
	d.Signal.Capability = "changed"
	if _, err := w.Screen(t.Context(), store, d, 0.05); err == nil {
		t.Fatal("changed decision accepted")
	}
}

func TestRoutingPolicyUsesOnlyContextAvailableAtRequestTime(t *testing.T) {
	t.Parallel()
	store := overgodbtest.Open(t, t.TempDir())
	a, b := screenOption(t, store, "small", 8), screenOption(t, store, "strong", 16)
	b.Quality = 0.9
	d := screenDecision(t, b, a)
	if got := testcheck.Must((RoutingWorkload{}).Screen(t.Context(), store, d, 0.05))(t); got.Stop == "" || len(got.Options) != 2 || len(got.ByRequest) != 0 {
		t.Fatal("eligibility without a disjoint panel granted a route", got)
	}
	w := screenRequests(t, []RoutingDemand{{Quality: true, Bytes: 16}, {Quality: true, Bytes: 8}, {Bytes: 16}})
	_, before := store.Head()
	first := testcheck.Must(w.Screen(t.Context(), store, d, 0.05))(t)
	again := testcheck.Must(w.Screen(t.Context(), store, screenDecision(t, a, b), 0.05))(t)
	_, after := store.Head()
	if first.Profile.Kind() != artifact.KindProfile || first.Profile != again.Profile || before != after ||
		first.Stop != "" || first.Fixed != a.Recipe || !slices.Equal(first.Category, []artifact.ID{b.Recipe, b.Recipe, a.Recipe}) ||
		!slices.Equal(first.ByRequest, []artifact.ID{b.Recipe, a.Recipe, a.Recipe}) || first.Switches != 2 || first.Fallbacks != 1 {
		t.Fatal(first)
	}
	w.Requests[1].Bytes = 16
	if got := testcheck.Must(w.Screen(t.Context(), store, d, 0.05))(t); got.Stop == "" || got.Profile == first.Profile || got.Fallbacks != 0 {
		t.Fatal("duplicate control eligible", got)
	}
	w.Requests[1].Bytes = 7
	if _, err := w.Screen(t.Context(), store, d, 0.05); err == nil {
		t.Fatal("ignored capacity")
	}
}

func TestRoutingRejectsUnqualifiedOrStaleMemoryWithoutBlockingOtherOptions(t *testing.T) {
	t.Parallel()
	store := overgodbtest.Open(t, t.TempDir())
	a, b := screenOption(t, store, "small", 8), screenOption(t, store, "strong", 16)
	b.Quality = 0.9
	pin := RoutingMemory{Alias: "routing/current", Reader: testutil.ArtifactID(t, artifact.KindAdapter, "reader"), Table: testutil.ArtifactID(t, artifact.KindDataset, "table")}
	for _, id := range []artifact.ID{pin.Reader, pin.Table} {
		testutil.PublishArtifact(t, store, id)
	}
	c := screenOption(t, store, "memory", 6, recipe.Dependency{Role: recipe.DependencyAdapter, Artifact: pin.Reader}, recipe.Dependency{Role: recipe.DependencyDataset, Artifact: pin.Table})
	pin.Recipe = c.Recipe
	d := screenDecision(t, c, a, b)
	w := screenRequests(t, []RoutingDemand{{Quality: true, Bytes: 8}, {Quality: true, Bytes: 16}})
	check := func(want int) {
		t.Helper()
		got := testcheck.Must(w.Screen(t.Context(), store, d, 0.05))(t)
		if len(got.Options) != want || !slices.Contains(got.Options, a.Recipe) || !slices.Contains(got.Options, b.Recipe) || got.Stop != "" {
			t.Fatal(got)
		}
	}
	check(2)
	w.Memory = []RoutingMemory{pin}
	check(2)
	bind := func(name string, target artifact.ID, prev *artifact.ID) {
		t.Helper()
		_, err := store.Commit(t.Context(), artifact.Batch{Key: name, Aliases: []artifact.AliasBinding{{Name: pin.Alias, Target: target, Previous: prev}}})
		testcheck.NoError(t, err)
	}
	bind("table/current", pin.Table, nil)
	check(3)
	w.Memory[0].Reader = a.Model
	check(2)
	w.Memory[0] = pin
	newer := testutil.ArtifactID(t, artifact.KindDataset, "edited")
	testutil.PublishArtifact(t, store, newer)
	bind("table/update", newer, &pin.Table)
	check(2)
}

func screenRequests(t *testing.T, requests []RoutingDemand) RoutingWorkload {
	t.Helper()
	next := 0
	for i := range requests {
		for {
			next++
			name := fmt.Sprint("request ", next)
			digest := artifact.SHA256Hex([]byte(name))
			if testcheck.Must(dataset.FamilyView(digest))(t) == dataset.SliceViewComparison {
				requests[i].Request = testutil.ArtifactID(t, artifact.KindFile, name)
				requests[i].Family = digest
				break
			}
		}
	}
	return RoutingWorkload{Requests: requests, Seeds: [2]uint64{10, 20}}
}

func TestRoutingScreenRejectsSeedNoiseAndKeepsFixedOption(t *testing.T) {
	t.Parallel()
	store := overgodbtest.Open(t, t.TempDir())
	a, b := screenOption(t, store, "low", 8), screenOption(t, store, "high", 16)
	b.Quality = 0.9
	d := screenDecision(t, a, b)
	demands := slices.Repeat([]RoutingDemand{{Quality: true, Bytes: 16}, {Quality: true, Bytes: 8}}, 6)
	w := screenRequests(t, demands)
	screen := func() RoutingScreen {
		t.Helper()
		return testcheck.Must(w.Screen(t.Context(), store, d, 0.05))(t)
	}
	first := screen()
	if first.Stop != "" || len(first.ByRequest) != len(demands) {
		t.Fatal(first)
	}
	w.Replay = &RoutingReplay{Profile: first.Profile}
	for i, r := range w.Requests {
		pair := RoutingPair{Request: r.Request, Seeds: w.Seeds}
		for k := range pair.Readings {
			pair.Switch[k] = time.Nanosecond
			if i%2 == 1 {
				pair.Fallback[k] = time.Nanosecond
			}
			for _, id := range first.Options {
				win := first.ByRequest[i] == id
				duration := 10 * time.Nanosecond
				if win {
					duration = time.Nanosecond
				}
				pair.Readings[k] = append(pair.Readings[k], RoutingObservation{Recipe: id, Right: &win, Elapsed: duration})
			}
		}
		w.Replay.Pairs = append(w.Replay.Pairs, pair)
	}
	if got := screen(); got.Stop != "" || len(got.Contrasts) != 3 || got.Profile != first.Profile {
		t.Fatal(got)
	}
	for _, p := range w.Replay.Pairs {
		for _, r := range p.Readings[1] {
			*r.Right = !*r.Right
		}
	}
	if got := screen(); got.Stop == "" || got.Fixed != a.Recipe || got.Contrasts[0].Gain[1] >= 0 {
		t.Fatal("accepted reversed seed", got)
	}
	for _, p := range w.Replay.Pairs {
		for _, r := range p.Readings[1] {
			*r.Right = !*r.Right
		}
	}
	pair := &w.Replay.Pairs[1]
	pair.Switch[1] = time.Second
	if got := screen(); got.Stop == "" {
		t.Fatal("lost switching cost")
	}
	pair.Switch[1] = 0
	if _, err := w.Screen(t.Context(), store, d, 0.05); err == nil {
		t.Fatal("free switch")
	}
	pair.Switch[1] = time.Nanosecond
	pair.Fallback[1] = 0
	if _, err := w.Screen(t.Context(), store, d, 0.05); err == nil {
		t.Fatal("free fallback")
	}
	pair.Fallback[1] = time.Nanosecond
	pair.Seeds[1] = pair.Seeds[0]
	if _, err := w.Screen(t.Context(), store, d, 0.05); err == nil {
		t.Fatal("repeated seed")
	}
	pair.Seeds = w.Seeds
	w.Requests[0].Quality = false
	if _, err := w.Screen(t.Context(), store, d, 0.05); err == nil {
		t.Fatal("changed policy after scoring")
	}
}
