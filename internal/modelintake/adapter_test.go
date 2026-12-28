package modelintake

import (
	"encoding/json"
	"errors"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/gitauthority"
	"overgo/internal/hfconvert"
	"overgo/internal/hostmath"
	"overgo/internal/model"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/safetensors"
	"overgo/internal/strictjson"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

func TestAdapterCandidateBindsItsBase(t *testing.T) {
	ctx := t.Context()
	roots, store := overgodbtest.DataRoot(t)
	base := filepath.Join(roots.Models, "base")
	testcheck.NoError(t, os.CopyFS(base, os.DirFS(testutil.Qwen35Directory(t))))
	inspect := func(path string) Candidate {
		t.Helper()
		return testcheck.Must(PrepareInferenceCandidate(ctx, store, path, SessionOverride{}, recipe.ResidencyHybridNative))(t)
	}
	target := inspect(base)
	request := func(items ...adapterRequest) {
		t.Helper()
		testcheck.NoError(t, os.WriteFile(base+".adapters.json", testcheck.Must(json.Marshal(items))(t), 0600))
	}
	before, seq := store.Head()
	request(adapterRequest{Release: "latentport/unverified@main", Directory: "adapter"})
	if err := RegisterCandidate(ctx, store, target); err == nil || !strings.Contains(err.Error(), "unverified") {
		t.Fatalf("unverified adapter release should refuse registration, got %v", err)
	}

	var real adapterCatalog
	testcheck.NoError(t, strictjson.DecodeBytes(adapterReleases, &real))
	if len(real.Releases) != 13 {
		t.Fatalf("release count %d", len(real.Releases))
	}
	const split = "Qwen/Qwen4-35B-A3B@c93e56b88723044caa5fb44d752795e41f7a0cc8"
	recipeName := real.Bases[split].SplitRecipe
	shards := testcheck.Must(model.PinnedWeightDigests(recipeName, split))(t)
	if !slices.Equal(shards, []string{
		"6c05843b3969dfe5cddd363859390cbd3c945442feee71928c03a15ac539ba04",
		"537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e",
	}) {
		t.Fatal("adapter base lost the ordered Q8_0 release shards")
	}
	if _, err := model.PinnedWeightDigests(recipeName, "Qwen/Qwen4-35B-A3B@849378c8db0d4537b7c6731738147378729d8920"); !errors.Is(err, artifact.ErrContentMismatch) {
		t.Fatalf("different upstream revision: %v", err)
	}
	for name, pin := range real.Releases {
		_, rev, _ := strings.Cut(name, "@")
		if !gitauthority.ValidObjectID(rev) || pin.License != "apache-2.0" || len(pin.Files) < 2 {
			t.Fatalf("unverified release %s", name)
		}
		for file, sha := range pin.Files {
			if !artifact.ValidHexDigest(sha) || !filepath.IsLocal(file) {
				t.Fatalf("invalid %s file %s", name, file)
			}
		}
		bases := []string{pin.Target}
		if pin.Source != "" {
			bases = append(bases, pin.Source)
		}
		for _, key := range bases {
			_, revision, _ := strings.Cut(key, "@")
			b := real.Bases[key]
			if !gitauthority.ValidObjectID(revision) || !artifact.ValidHexDigest(b.Shards) || !artifact.ValidHexDigest(b.Config) {
				t.Fatalf("unverified base %q for %s", key, name)
			}
			for _, sha := range b.GGUF {
				if !artifact.ValidHexDigest(sha) {
					t.Fatalf("unverified GGUF for %s", key)
				}
			}
		}
		request(adapterRequest{Release: name, Directory: "adapter", Source: pin.Source})
		if err := RegisterCandidate(ctx, store, target); !errors.Is(err, artifact.ErrContentMismatch) {
			t.Fatalf("wrong real base for %s: %v", name, err)
		}
	}

	dir := filepath.Join(roots.Models, "adapter")
	testcheck.NoError(t, os.Mkdir(dir, 0700))
	config := filepath.Join(dir, "config.json")
	weight := filepath.Join(dir, "lptune.safetensors")
	bias := []float32{1, 2, 3, 4, 11, 12, 13, 14, 21, 22, 23, 24, 31, 32, 33, 34}
	testcheck.NoError(t, safetensors.Save(weight, map[string][]float32{"B": slices.Repeat(bias, 3), "G": make([]float32, 24)}, map[string][]int{"B": {3, 4, 2, 2}, "G": {3, 4, 2, 1}}, nil))
	digest := func(path string) string {
		return testcheck.Must(artifact.IdentifyFile(artifact.KindFile, path))(t).DigestHex()
	}
	cfg := map[string]any{
		"operator": "latentport.lptune.v1", "schema": 1, "base": "base", "schedule": "once_before_consuming_first_generated_token",
		"dtype": "F32", "axes": []string{"layer", "v_head_grouped", "key", "value"}, "layers": testcheck.Must(adapterAxes(target.Resolved.Spec))(t).Layers,
		"scale": 0.07, "strength": 1, "epsilon": 1e-12, "filename": "lptune.safetensors", "sha256": digest(weight),
	}
	testcheck.NoError(t, os.WriteFile(config, testcheck.Must(json.Marshal(cfg))(t), 0600))
	basePin := func(path string) adapterBase {
		shards := map[string]string{"model.safetensors": digest(filepath.Join(path, "model.safetensors"))}
		return adapterBase{Config: digest(filepath.Join(path, "config.json")), Shards: testcheck.Must(artifact.JSONID(artifact.KindTensorSet, shards))(t).DigestHex()}
	}
	source := filepath.Join(roots.Models, "source")
	testcheck.NoError(t, os.CopyFS(source, os.DirFS(base)))
	corrupt := func(path string) func() {
		t.Helper()
		data := testcheck.Must(os.ReadFile(path))(t)
		stat := testcheck.Must(os.Stat(path))(t)
		put := func() {
			data[len(data)-1] ^= 1
			testcheck.NoError(t, os.WriteFile(path, data, 0600))
			testcheck.NoError(t, os.Chtimes(path, stat.ModTime(), stat.ModTime()))
		}
		put()
		return put
	}
	corrupt(filepath.Join(source, "model.safetensors"))
	origin := inspect(source)
	const tune = "latentport/LPTune-fixture@1234567890123456789012345678901234567890"
	const bridge = "latentport/LPBridge-fixture@1234567890123456789012345678901234567890"
	const compact = "latentport/LPCompact-fixture@1234567890123456789012345678901234567890"
	selector := filepath.Join(dir, "model.safetensors")
	testcheck.NoError(t, safetensors.Save(selector, map[string][]float32{"weight": {1, 2}}, map[string][]int{"weight": {2}}, nil))
	gguf := filepath.Join(roots.Models, "base.gguf")
	testcheck.Must(hfconvert.Convert(hfconvert.Options{Directory: base, OutputPath: gguf}))(t)
	converted := inspect(gguf)
	files := map[string]string{"config.json": digest(config), "lptune.safetensors": digest(weight)}
	fixture := adapterCatalog{
		Bases: map[string]adapterBase{"base": basePin(base), "source": basePin(source), "converted": {GGUF: []string{digest(gguf)}}},
		Releases: map[string]adapterRelease{
			tune:    {License: "apache-2.0", Target: "base", Files: files},
			bridge:  {License: "apache-2.0", Target: "base", Source: "source", Files: files},
			compact: {License: "apache-2.0", Target: "converted", Files: map[string]string{"config.json": digest(config), "model.safetensors": digest(selector)}},
		},
	}
	pins := testcheck.Must(json.Marshal(fixture))(t)
	edit := adapterRequest{Release: tune, Directory: "adapter"}
	link := adapterRequest{Release: bridge, Directory: "adapter", Source: "source"}
	request(edit)
	if err := RegisterCandidate(ctx, store, target); err == nil {
		t.Fatal("a local fixture supplied its own trust")
	}
	// A cached view identity from a different model cannot inherit the
	// release binding of the shards actually found in this directory.
	wrongView := testcheck.Must(PrepareInferenceCandidate(ctx, store, base, SessionOverride{}, recipe.ResidencyHybridNative,
		func(string) (artifact.ID, uint64, bool) {
			return origin.Inventory.Claims[0].ID, target.Inventory.Claims[0].Size, true
		}))(t)
	if err := registerCandidate(ctx, store, wrongView, pins); !errors.Is(err, artifact.ErrContentMismatch) {
		t.Fatalf("different served view: %v", err)
	}
	// The view and written conversion have the same served ID. Only the
	// original directory can prove a release pinned solely by HF shards.
	if converted.Inventory.Manifest.ID != target.Inventory.Manifest.ID {
		t.Fatal("fixture conversion changed identity")
	}
	ggufRequest := func(item adapterRequest) {
		testcheck.NoError(t, os.WriteFile(gguf+".adapters.json", testcheck.Must(json.Marshal([]adapterRequest{item}))(t), 0600))
	}
	ggufRequest(edit)
	if err := registerCandidate(ctx, store, converted, pins); !errors.Is(err, artifact.ErrContentMismatch) {
		t.Fatalf("unverified GGUF: %v", err)
	}
	for _, path := range []string{weight, config, filepath.Join(base, "model.safetensors")} {
		restore := corrupt(path)
		err := registerCandidate(ctx, store, target, pins)
		restore()
		if !errors.Is(err, artifact.ErrContentMismatch) {
			t.Fatalf("modified %s accepted or wrong refusal: %v", path, err)
		}
	}
	if err := registerCandidate(ctx, store, target, pins); !errors.Is(err, artifact.ErrContentMismatch) {
		t.Fatalf("stale base: %v", err)
	}
	target = inspect(base)
	wrong := link
	wrong.Source = "base"
	request(edit, wrong)
	if err := registerCandidate(ctx, store, target, pins); !errors.Is(err, artifact.ErrContentMismatch) {
		t.Fatalf("wrong bridge source: %v", err)
	}
	if after, n := store.Head(); before != after || seq != n {
		t.Fatal("invalid adapter published partial facts")
	}

	request(edit, link)
	adapters := testcheck.Must(prepareAdapters(ctx, target, pins))(t)
	axes := testcheck.Must(adapterAxes(target.Resolved.Spec))(t)
	if len(adapters) != 2 || adapters[0].edit == nil || !adapters[0].edit.Fits(target.Inventory.Manifest.ID, axes.KeyStride, uint32(len(axes.GroupedHead)), axes.Layers) {
		t.Fatal("admitted edit does not bind the target's recurrent state")
	}
	ggufRequest(adapterRequest{Release: compact, Directory: "adapter"})
	testcheck.NoError(t, registerCandidate(ctx, store, converted, pins))
	testcheck.NoError(t, registerCandidate(ctx, store, target, pins))
	before, seq = store.Head()
	testcheck.NoError(t, registerCandidate(ctx, store, target, pins))
	if after, n := store.Head(); before != after || seq != n {
		t.Fatal("candidate replay changed store")
	}
	children := testcheck.Must(store.Children(ctx, target.Inventory.Manifest.ID))(t)
	var found []string
	for _, edge := range children {
		if edge.Child.Kind() != artifact.KindRecipe {
			continue
		}
		def := testcheck.Must(recipe.RequireDefinition(ctx, store, edge.Child))(t)
		adapter, ok := def.PrimaryDependency(recipe.DependencyAdapter)
		if !ok {
			continue
		}
		status, published, err := modelrecipe.Status(ctx, store, def.ID)
		if err != nil || !published || status != recipe.StatusCandidate || def.Model != target.Inventory.Manifest.ID {
			t.Fatalf("candidate %v %v: %v", def, status, err)
		}
		if _, err := modelrecipe.CompileCapability(def); err != nil {
			t.Fatal(err)
		}
		profileID, _ := def.PrimaryDependency(recipe.DependencyProfile)
		profile := testcheck.Must(artifact.RequireJSON[adapterProfile](ctx, store, artifact.DocumentContract{Kind: artifact.KindProfile, MediaType: artifact.JSONMediaType, Schema: "overgo/state-adapter/v1"}, profileID))(t)
		found = append(found, profile.Release)
		want := fixture.Releases[profile.Release]
		manifest, present, err := store.Manifest(ctx, adapter)
		if err != nil || !present || len(manifest.Components) != len(want.Files) {
			t.Fatalf("manifest: %+v %v", manifest, err)
		}
		for _, part := range manifest.Components {
			if want.Files[part.Name] != part.Artifact.DigestHex() {
				t.Fatalf("unbound file %v", part)
			}
		}
		if profile.Release == compact {
			if profile.TargetAxes != nil || !slices.Equal(profile.TargetDigest.GGUF, []string{digest(gguf)}) {
				t.Fatal("selector lost its GGUF or acquired a recurrent edit")
			}
			continue
		}
		if profile.TargetDigest.Shards != fixture.Bases[want.Target].Shards {
			t.Fatal("lost base shard digest")
		}
		id, hasSource := def.Dependency(recipe.DependencyModel, 1)
		if profile.Release == bridge {
			if !hasSource || id != origin.Inventory.Manifest.ID || profile.SourceAxes == nil {
				t.Fatal("bridge lost source model")
			}
		} else if hasSource {
			t.Fatal("tuner acquired source model")
		}
		installed := testcheck.Must(artifact.AvailablePath(ctx, store, adapter, artifact.LocationDirectory))(t)
		data := testcheck.Must(safetensors.OpenFile(filepath.Join(installed, "lptune.safetensors")))(t)
		values := testcheck.Must(safetensors.ReadF32(data.Tensors["B"]))(t)
		testcheck.NoError(t, data.Close())
		checkBiasAxes(t, profile.TargetAxes, values[:len(bias)], false)
	}
	slices.Sort(found)
	if !slices.Equal(found, []string{bridge, compact, tune}) {
		t.Fatalf("published adapters %v", found)
	}
	spec := target.Resolved.Spec
	spec.Arithmetic = model.ArithmeticTransformersBF16
	checkBiasAxes(t, testcheck.Must(adapterAxes(spec))(t), bias, true)
	spec.SSMGroupCount = 3
	if _, err := adapterAxes(spec); err == nil {
		t.Fatal("fractional head groups accepted")
	}
}

// A one-hot query reads the first column for key head zero, the second
// for head one. Neither transposing the square bias nor reversing heads
// can give the same answers.
func checkBiasAxes(t *testing.T, axes *recurrentAxes, bias []float32, native bool) {
	t.Helper()
	if axes == nil || len(axes.GroupedHead) != 4 {
		t.Fatalf("axis map: %+v", axes)
	}
	state := make([]float32, len(bias))
	for head, grouped := range axes.GroupedHead {
		for v := range 2 {
			for k := range 2 {
				state[4*head+v*2+k] = bias[4*grouped+uint32(k)*axes.KeyStride+uint32(v)*axes.ValueStride]
			}
		}
	}
	output, _ := hostmath.GatedDeltaNetForward([]float32{1, 0, 0, 1}, make([]float32, 4), make([]float32, 8), make([]float32, 4), make([]float32, 4), state, 2, 2, 2, 4, 1, 1, 1, native)
	want := []float32{1, 2, 23, 24, 11, 12, 33, 34}
	if native {
		want = []float32{1, 2, 11, 12, 23, 24, 33, 34}
	}
	for i, v := range want {
		if output[i] != float32(float64(v)/math.Sqrt2) {
			t.Fatalf("wrong recurrent bias at %d: %v", i, output)
		}
	}
}
