package composition_test

import (
	"archive/tar"
	"bytes"
	"compress/gzip"
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/composition"
	"overgo/internal/composition/compositiontest"
	"overgo/internal/hfbpe"
	"overgo/internal/safetensors"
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

// mossSide is one side of a recorded MOSS request (testdata/moss_donor_requests.json): the text its processor rendered,
// the tokens it read, and the UTF-8 byte of the text at which each token ends.
type mossSide struct {
	Text     string `json:"text"`
	IDs      []int  `json:"ids"`
	ByteEnds []int  `json:"byte_ends"`
}

// referenceAlignment is one alignment the pinned reference made of a request: the donor and native positions it pairs,
// in order, and whether it counts each pair as the prompt's content.
type referenceAlignment struct {
	Donor   []int  `json:"donor"`
	Native  []int  `json:"native"`
	Content []bool `json:"content"`
}

// mossRecordedRequest is one recorded request: its prompt, each side's rendering of it, and the reference's text and
// alignments of it.
type mossRecordedRequest struct {
	Name      string   `json:"name"`
	Prompt    string   `json:"prompt"`
	Native    mossSide `json:"native"`
	Donor     mossSide `json:"donor"`
	Reference struct {
		PresetText    string             `json:"preset_text"`
		SameTokenizer referenceAlignment `json:"same_tokenizer"`
		ByteSpans     referenceAlignment `json:"byte_spans"`
	} `json:"reference"`
}

// mossEncoder is a side's text encoder as its config states it: its layers, width and dtype, and the hidden state a
// request's conditioning taps.
type mossEncoder struct {
	ConfigSHA256 string `json:"config_sha256"`
	Layers       int    `json:"layers"`
	Width        int    `json:"width"`
	DType        string `json:"dtype"`
	Tap          string `json:"tap"`
}

// mossModel is one side's model: its processor's files by digest, the repository fixture that already records that
// processor, and its encoder.
type mossModel struct {
	Model         string            `json:"model"`
	Commit        string            `json:"commit,omitempty"`
	Processor     map[string]string `json:"processor"`
	Fixture       string            `json:"fixture"`
	FixtureSHA256 string            `json:"fixture_sha256"`
	Encoder       mossEncoder       `json:"encoder"`
}

// mossPolicy is how MOSS-Image-SFT's pipeline makes a request of a prompt, which both sides follow: the message's role,
// the chat template's options, the whole sequence's token limit and the padding.
type mossPolicy struct {
	Role                string `json:"role"`
	AddGenerationPrompt bool   `json:"add_generation_prompt"`
	EnableThinking      bool   `json:"enable_thinking"`
	MaxTokens           int    `json:"max_tokens"`
	Padding             string `json:"padding"`
	Source              string `json:"source"`
}

// mossDonorRequests is testdata/moss_donor_requests.json, recorded on the host by
// internal/composition/testdata/record_moss_donor_requests.py from the pinned processors and the pinned ComfyUI-PlatoKeys.
type mossDonorRequests struct {
	Reference struct {
		Repository string            `json:"repository"`
		Commit     string            `json:"commit"`
		Files      map[string]string `json:"files"`
		Preset     struct {
			Name         string `json:"name"`
			SourceLayer  string `json:"source_layer"`
			TargetLayer  string `json:"target_layer"`
			LayerNorm    bool   `json:"layer_norm"`
			StripPrompt  bool   `json:"strip_prompt"`
			SuffixTokens int    `json:"suffix_tokens"`
		} `json:"preset"`
		Layers struct {
			DonorForNativeLast []int `json:"donor_for_native_last"`
		} `json:"layers"`
		TemplatePrefixTokens int `json:"template_prefix_tokens"`
		TemplateSuffixTokens int `json:"template_suffix_tokens"`
		Statistics           struct {
			Fixture        string  `json:"fixture"`
			FixtureSHA256  string  `json:"fixture_sha256"`
			Source         string  `json:"source"`
			Target         string  `json:"target"`
			TokenCount     uint64  `json:"token_count"`
			WeightSum      float64 `json:"weight_sum"`
			SumXNormSq     float64 `json:"sum_x_norm_sq"`
			SumYNormSq     float64 `json:"sum_y_norm_sq"`
			SumXXTrace     float64 `json:"sum_xx_trace"`
			SumXXFrobenius float64 `json:"sum_xx_frobenius"`
			SumXYTotal     float64 `json:"sum_xy_total"`
			SumXYFrobenius float64 `json:"sum_xy_frobenius"`
			SumXNorm       float64 `json:"sum_x_norm"`
			SumYNorm       float64 `json:"sum_y_norm"`
		} `json:"statistics"`
	} `json:"reference"`
	Recorder struct {
		Path         string `json:"path"`
		SHA256       string `json:"sha256"`
		Python       string `json:"python"`
		Transformers string `json:"transformers"`
		Tokenizers   string `json:"tokenizers"`
		Torch        string `json:"torch"`
	} `json:"recorder"`
	Policy   mossPolicy            `json:"policy"`
	Native   mossModel             `json:"native"`
	Donor    mossModel             `json:"donor"`
	Requests []mossRecordedRequest `json:"requests"`
}

// sideBinding is what one side of a MOSS request binds for a capture: its model and processor, the text it rendered,
// its tokens with their mask and positions, the layer whose hidden state it taps (after that many of its layers, the
// final norm applied after the last), and the precision its encoder runs at.
type sideBinding struct {
	Model     string            `json:"model"`
	Processor map[string]string `json:"processor"`
	Text      string            `json:"text"`
	Tokens    []int             `json:"tokens"`
	Mask      []bool            `json:"mask"`
	Positions []int             `json:"positions"`
	Layer     int               `json:"layer"`
	Layers    int               `json:"layers"`
	Precision string            `json:"precision"`
}

// requestBinding is one MOSS request as a donor capture and a native capture both read it: the prompt, the policy both
// sides rendered it by, each side, the donor and native positions that end at one UTF-8 byte of the one text (where
// both encoders have read the same prefix), which of those pairs lie inside the prompt's own bytes, and whether the
// token limit cut the request short.
type requestBinding struct {
	Prompt    string      `json:"prompt"`
	Policy    mossPolicy  `json:"policy"`
	Native    sideBinding `json:"native"`
	Donor     sideBinding `json:"donor"`
	Pairs     [][2]int    `json:"pairs"`
	Content   []bool      `json:"content"`
	Truncated bool        `json:"truncated,omitzero"`
}

// mossTokenAlignment is the token alignment a donor-to-native grouped capture names (captureBinding.TokenAlignment):
// every request it pairs, and how a request becomes the capture's one row a side, the mean of its content pairs.
type mossTokenAlignment struct {
	Requests  []requestBinding `json:"requests"`
	Reduction string           `json:"reduction"`
}

// contentMean is the reduction a MOSS token alignment names: a request's row is the mean of each side's hidden states
// at its content pairs.
const contentMean = "mean of each side's hidden states at the request's content pairs"

// mossProcessor is the processor of one side for binding: its recorded side, the text its template renders for an
// empty prompt (the witness its prompt is located against), and the tokenizer that reads its tokens' bytes.
type mossProcessor struct {
	model    mossModel
	layer    int
	witness  string
	readBack *hfbpe.Tokenizer
}

// byteEnds are the UTF-8 bytes at which each of ids ends, read back from the tokenizer's own bytes for each token.
func byteEnds(tok *hfbpe.Tokenizer, ids []int) ([]int, error) {
	pieces, err := tok.TokenBytes(ids)
	if err != nil {
		return nil, err
	}
	ends, end := make([]int, len(pieces)), 0
	for index, piece := range pieces {
		end += len(piece)
		ends[index] = end
	}
	return ends, nil
}

// promptSpan is where text holds the prompt: the one way to take a stretch out of text that leaves witness, the text
// the same template renders for an empty prompt, and leaves exactly the prompt as the template renders it, its
// surrounding whitespace trimmed (MOSS's template trims a message's content). A text that leaves witness more than one
// way with a stretch that is not empty places the prompt ambiguously.
func promptSpan(text, witness, prompt string) (int, int, error) {
	if len(text) < len(witness) {
		return 0, 0, errors.New("the request is shorter than its template's empty rendering")
	}
	cut := len(text) - len(witness)
	var starts []int
	for start := 0; start+cut <= len(text); start++ {
		if text[:start] == witness[:start] && text[start+cut:] == witness[start:] {
			starts = append(starts, start)
		}
	}
	switch {
	case len(starts) == 0:
		return 0, 0, errors.New("the request is not its template's empty rendering with the prompt in it")
	case cut == 0:
		return starts[0], starts[0], nil
	case len(starts) > 1:
		return 0, 0, fmt.Errorf("the prompt fits the template at %d places", len(starts))
	case text[starts[0]:starts[0]+cut] != strings.TrimSpace(prompt):
		return 0, 0, fmt.Errorf("the template rendered the prompt as %q", text[starts[0]:starts[0]+cut])
	}
	return starts[0], starts[0] + cut, nil
}

// bindMOSSRequest binds one prompt's native and donor requests. Each side's byte ends must be its tokens' own bytes
// read back, rising strictly from its first token's (a token of no bytes would end where another does, and which of
// them pairs is ambiguous) to the end of its text, short of it only where the token limit cut the request; both sides
// must render the one text, the prompt in it at one place. Its pairs are the donor and native positions that end at one
// byte; a side's position that ends where the other's none does pairs with nothing, and is reported as excluded.
func bindMOSSRequest(policy mossPolicy, prompt string, native, donor mossSide, nativeProcessor, donorProcessor mossProcessor) (requestBinding, []string, error) {
	if native.Text != donor.Text {
		return requestBinding{}, nil, errors.New("the donor renders another text than the native request")
	}
	start, end, err := promptSpan(native.Text, nativeProcessor.witness, prompt)
	if err != nil {
		return requestBinding{}, nil, err
	}
	if donorStart, donorEnd, err := promptSpan(donor.Text, donorProcessor.witness, prompt); err != nil || donorStart != start || donorEnd != end {
		return requestBinding{}, nil, fmt.Errorf("the donor places the prompt otherwise: %v", err)
	}
	truncated := false
	bind := func(name string, side mossSide, processor mossProcessor) (sideBinding, error) {
		for index, at := range side.ByteEnds {
			if index > 0 && at <= side.ByteEnds[index-1] || at <= 0 {
				return sideBinding{}, fmt.Errorf("two %s tokens end at byte %d: which pairs is ambiguous", name, at)
			}
		}
		ends, err := byteEnds(processor.readBack, side.IDs)
		if err != nil {
			return sideBinding{}, err
		}
		if !slices.Equal(ends, side.ByteEnds) {
			return sideBinding{}, fmt.Errorf("the %s byte ends %v are not its tokens' bytes %v", name, side.ByteEnds, ends)
		}
		last := side.ByteEnds[len(side.ByteEnds)-1]
		cut := len(side.IDs) == policy.MaxTokens && last < len(side.Text)
		if last != len(side.Text) && !cut || len(side.IDs) > policy.MaxTokens {
			return sideBinding{}, fmt.Errorf("the %s tokens cover %d of the text's %d bytes", name, last, len(side.Text))
		}
		truncated = truncated || cut
		binding := sideBinding{Model: processor.model.Model, Processor: processor.model.Processor, Text: side.Text, Tokens: side.IDs,
			Mask: make([]bool, len(side.IDs)), Positions: make([]int, len(side.IDs)), Layer: processor.layer, Layers: processor.model.Encoder.Layers,
			Precision: processor.model.Encoder.DType}
		for index := range side.IDs {
			binding.Mask[index], binding.Positions[index] = true, index
		}
		return binding, nil
	}
	binding := requestBinding{Prompt: prompt, Policy: policy}
	if binding.Native, err = bind("native", native, nativeProcessor); err != nil {
		return requestBinding{}, nil, err
	}
	if binding.Donor, err = bind("donor", donor, donorProcessor); err != nil {
		return requestBinding{}, nil, err
	}
	binding.Truncated = truncated
	var excluded []string
	paired := map[string][]int{}
	for d, n := 0, 0; d < len(donor.ByteEnds) || n < len(native.ByteEnds); {
		switch {
		case n == len(native.ByteEnds) || d < len(donor.ByteEnds) && donor.ByteEnds[d] < native.ByteEnds[n]:
			paired["donor"] = append(paired["donor"], d)
			d++
		case d == len(donor.ByteEnds) || native.ByteEnds[n] < donor.ByteEnds[d]:
			paired["native"] = append(paired["native"], n)
			n++
		default:
			began := 0
			if n > 0 {
				began = max(native.ByteEnds[n-1], 0)
			}
			if d > 0 {
				began = min(began, donor.ByteEnds[d-1])
			}
			binding.Pairs = append(binding.Pairs, [2]int{d, n})
			binding.Content = append(binding.Content, began >= start && native.ByteEnds[n] <= end)
			d, n = d+1, n+1
		}
	}
	for _, side := range []string{"donor", "native"} {
		if len(paired[side]) > 0 {
			excluded = append(excluded, fmt.Sprintf("%s positions %v pair with nothing", side, paired[side]))
		}
	}
	return binding, excluded, nil
}

// mossFixture reads a repository fixture under fixtures/ and holds it to its recorded digest.
func mossFixture(t *testing.T, path, digest string) []byte {
	t.Helper()
	data := testcheck.Must(os.ReadFile(filepath.Join("..", "..", filepath.FromSlash(path))))(t)
	if sum := sha256.Sum256(data); hex.EncodeToString(sum[:]) != digest {
		t.Fatalf("%s is not the fixture the recording read (%s)", path, digest)
	}
	return data
}

// mossTokenizer loads MOSS's tokenizer from fixtures/moss/tokenizer-source.tar.gz, each file held to the processor
// digest the recording names.
func mossTokenizer(t *testing.T, processor map[string]string) *hfbpe.Tokenizer {
	t.Helper()
	packed := mossFixture(t, "fixtures/moss/tokenizer-source.tar.gz", "d45ccb489f4c3bcd47e23947ffe0fc0536e416cb2931fb40b3df7785850d2865")
	gz := testcheck.Must(gzip.NewReader(bytes.NewReader(packed)))(t)
	defer gz.Close()
	reader, root, seen := tar.NewReader(gz), t.TempDir(), 0
	for {
		header, err := reader.Next()
		if errors.Is(err, io.EOF) {
			break
		}
		testcheck.NoError(t, err)
		data := testcheck.Must(io.ReadAll(reader))(t)
		if sum := sha256.Sum256(data); filepath.Base(header.Name) != header.Name || hex.EncodeToString(sum[:]) != processor[header.Name] {
			t.Fatalf("the MOSS tokenizer source %s is not the processor the recording names", header.Name)
		}
		testcheck.NoError(t, os.WriteFile(filepath.Join(root, header.Name), data, 0o600))
		seen++
	}
	if seen != len(processor) {
		t.Fatalf("the MOSS tokenizer source holds %d of the processor's %d files", seen, len(processor))
	}
	return testcheck.Must(hfbpe.Load(root))(t)
}

// TestDonorAndNativeCapturesBindTheSameMOSSRequests binds the Qwen3.5-4B donor's requests to native MOSS-Image-SFT's
// for MOSS's text conditioning, offline, from fixtures the repository holds and one recorded for this test
// (testdata/moss_donor_requests.json, recorded on the host by internal/composition/testdata/record_moss_donor_requests.py from
// the pinned processors and ComfyUI-PlatoKeys at 0749065b, studied and not ported).
//
// The recording is the repository's: its native processor is fixtures/moss/tokenizer.safetensors's, its native texts,
// ids and masks are that fixture's six requests and its settings are the policy's; its donor processor is
// fixtures/chat_modes/Qwen3.5-4B.json's. The native ids re-encode from MOSS's own tokenizer source, and every side's
// byte ends are its tokens' own bytes read back. Both sides render each request alike, MOSS's pipeline's way (one user
// message, the generation prompt, thinking on, 4096 tokens, unpadded), and read the same ids from the same bytes: each
// request pairs every position with its own, which is the reference's alignment by shared UTF-8 byte ends, and its
// same-tokenizer one. The reference's content labels are not adopted: its fixed five-token suffix counts the template's
// prefix and the closing <|im_end|> line as content, and calls the truncated request's last five prompt tokens
// template; its common-suffix detection finds none over the six requests because that request has no template tail.
// The binding counts as content the pairs inside the prompt's own bytes, located against the template's empty
// rendering. Both encoders tap the hidden state after the final norm of their 32 layers (the reference's proportional
// layer choice maps MOSS's last onto the donor's last) at bfloat16.
//
// The empty request has no content pair, so it gives the capture no row: it is the one exclusion, reported, and the
// truncated request is bound as truncated. The donor and native captures of the pair name one token alignment, whose
// identity holds every bound fact: another processor, role, template option, mask, position, token, layer or precision
// is another alignment, and a capture replayed under it differs in its token alignment, while the same capture again
// replays. Ambiguity is refused: a donor text other than the native one, a prompt that fits its template at two places,
// two tokens that end at one byte, or byte ends that are not the tokens' own.
//
// The reference's streaming statistics are PairedMoments' operands: over the existing paired activations of
// fixtures/moss/model-small-v3-cuda.safetensors (the 22-token request's last layer against its final norm), the pair
// count, target energy, Gram trace and norm, and the cross moment's sum and norm are the reference's within both
// computations' roundings. The reference also keeps first moments, which PairedMoments does not, so it centres where a
// capture's operands cannot; that difference is the select step's.
func TestDonorAndNativeCapturesBindTheSameMOSSRequests(t *testing.T) {
	var recorded mossDonorRequests
	testcheck.NoError(t, strictjson.DecodeBytes(testcheck.Must(os.ReadFile(filepath.Join("testdata", "moss_donor_requests.json")))(t), &recorded))
	if recorded.Recorder.Path != "internal/composition/testdata/record_moss_donor_requests.py" {
		t.Fatalf("unexpected MOSS recorder %q", recorded.Recorder.Path)
	}
	mossFixture(t, recorded.Recorder.Path, recorded.Recorder.SHA256)
	if recorded.Reference.Repository != "https://github.com/Nynxz/ComfyUI-PlatoKeys" || recorded.Reference.Commit != "0749065bca41213d0a3c54b3ce8b887e346cf029" {
		t.Fatalf("the recording's reference is %s at %s, not ComfyUI-PlatoKeys at 0749065b", recorded.Reference.Repository, recorded.Reference.Commit)
	}

	// The recording is the repository's fixtures' requests and processors.
	policy := recorded.Policy
	nativeFixture := testcheck.Must(safetensors.OpenFile(filepath.Join("..", "..", filepath.FromSlash(recorded.Native.Fixture))))(t)
	mossFixture(t, recorded.Native.Fixture, recorded.Native.FixtureSHA256)
	var metadata map[string]string
	for _, held := range nativeFixture.Metadata {
		metadata = held
	}
	var files, prompts, rendered map[string]string
	for name, target := range map[string]*map[string]string{"tokenizer_files": &files, "prompts": &prompts, "rendered_templates": &rendered} {
		testcheck.NoError(t, json.Unmarshal([]byte(metadata[name]), target))
	}
	settings := fmt.Sprintf("add_generation_prompt=%t; enable_thinking=%t; truncation=true; max_length=%d; individual unpadded encoding",
		policy.AddGenerationPrompt, policy.EnableThinking, policy.MaxTokens)
	if !reflect.DeepEqual(files, recorded.Native.Processor) || metadata["source_commit"] != recorded.Native.Commit || metadata["settings"] != settings || policy.Role != "user" {
		t.Fatalf("the recorded native processor %v at %s under %q is not the native fixture's %v at %s under %q",
			recorded.Native.Processor, recorded.Native.Commit, settings, files, metadata["source_commit"], metadata["settings"])
	}
	var chatModes struct {
		Files map[string]string `json:"files"`
	}
	testcheck.NoError(t, json.Unmarshal(mossFixture(t, recorded.Donor.Fixture, recorded.Donor.FixtureSHA256), &chatModes))
	if !reflect.DeepEqual(chatModes.Files, recorded.Donor.Processor) {
		t.Fatalf("the recorded donor processor %v is not the donor fixture's %v", recorded.Donor.Processor, chatModes.Files)
	}
	requests := map[string]mossRecordedRequest{}
	for _, request := range recorded.Requests {
		requests[request.Name] = request
	}
	for name, prompt := range prompts {
		request, held := requests[name]
		if !held || request.Prompt != prompt || request.Native.Text != rendered[name] {
			t.Fatalf("the recording holds no native request %s as the fixture renders it", name)
		}
		for suffix, want := range map[string][]int{"input_ids": request.Native.IDs, "attention_mask": slices.Repeat([]int{1}, len(request.Native.IDs))} {
			item := nativeFixture.Tensors[name+"."+suffix]
			data := testcheck.Must(io.ReadAll(item.Reader()))(t)
			got := make([]int, len(data)/8)
			for index := range got {
				got[index] = int(binary.LittleEndian.Uint64(data[index*8:]))
			}
			if item.DType != "I64" || !slices.Equal(got, want) {
				t.Fatalf("the native fixture's %s %s is not the recorded native request's", name, suffix)
			}
		}
	}

	// Each side's processor, layer and witness; the native ids re-encode from MOSS's own tokenizer.
	tok := mossTokenizer(t, recorded.Native.Processor)
	if recorded.Reference.Preset.Name != "moss_image" || recorded.Reference.Preset.TargetLayer != "last" || recorded.Reference.Preset.SourceLayer != "last" || !recorded.Reference.Preset.LayerNorm {
		t.Fatalf("the reference's preset %+v does not tap MOSS's last hidden state", recorded.Reference.Preset)
	}
	layer := recorded.Reference.Layers.DonorForNativeLast
	for _, model := range []mossModel{recorded.Native, recorded.Donor} {
		if model.Encoder.Tap != "last_hidden_state" || model.Encoder.DType != "bfloat16" || model.Encoder.Layers <= 0 {
			t.Fatalf("the %s encoder %+v does not tap its last hidden state at bfloat16", model.Model, model.Encoder)
		}
	}
	if !slices.Equal(layer, []int{recorded.Donor.Encoder.Layers}) {
		t.Fatalf("the reference maps MOSS's last layer onto the donor's %v, not its last, %d", layer, recorded.Donor.Encoder.Layers)
	}
	empty := requests["empty"]
	nativeProcessor := mossProcessor{model: recorded.Native, layer: recorded.Native.Encoder.Layers, witness: empty.Native.Text, readBack: tok}
	donorProcessor := mossProcessor{model: recorded.Donor, layer: layer[0], witness: empty.Donor.Text, readBack: tok}

	var bound []requestBinding
	var exclusions []string
	for _, request := range recorded.Requests {
		encoded := testcheck.Must(tok.Encode(request.Native.Text))(t)
		if !slices.Equal(encoded[:min(len(encoded), policy.MaxTokens)], request.Native.IDs) {
			t.Fatalf("%s: MOSS's tokenizer encodes the native text as other ids than the recording's", request.Name)
		}
		binding, excluded, err := bindMOSSRequest(policy, request.Prompt, request.Native, request.Donor, nativeProcessor, donorProcessor)
		if err != nil || len(excluded) > 0 {
			t.Fatalf("%s: the request does not bind: %v (excluded %q)", request.Name, err, excluded)
		}
		reference := request.Reference.ByteSpans
		donor, native, content := make([]int, len(binding.Pairs)), make([]int, len(binding.Pairs)), 0
		for index, pair := range binding.Pairs {
			donor[index], native[index] = pair[0], pair[1]
			if binding.Content[index] {
				content++
			}
		}
		identity := make([]int, len(request.Native.IDs))
		for index := range identity {
			identity[index] = index
		}
		same := request.Reference.SameTokenizer
		if !slices.Equal(donor, reference.Donor) || !slices.Equal(native, reference.Native) || !slices.Equal(native, identity) ||
			!slices.Equal(same.Donor, identity) || !slices.Equal(same.Native, identity) {
			t.Fatalf("%s: the binding pairs %v with %v, not the reference's %v with %v by byte ends, every position with its own", request.Name, donor, native, reference.Donor, reference.Native)
		}
		// The reference's fixed suffix counts template tokens as content and the truncated tail as template.
		adds, drops := 0, 0
		for index, counted := range reference.Content {
			adds += boolCount(counted && !binding.Content[index])
			drops += boolCount(!counted && binding.Content[index])
		}
		wantAdds, wantDrops := len(binding.Pairs)-recorded.Reference.Preset.SuffixTokens-content, 0
		if binding.Truncated {
			wantAdds, wantDrops = recorded.Reference.TemplatePrefixTokens, recorded.Reference.Preset.SuffixTokens
		}
		if adds != wantAdds || drops != wantDrops {
			t.Errorf("%s: the reference counts %d template tokens as content and %d content tokens as template, want %d and %d", request.Name, adds, drops, wantAdds, wantDrops)
		}
		if content == 0 {
			exclusions = append(exclusions, request.Name+": no content pair, so no row for the capture")
			continue
		}
		bound = append(bound, binding)
	}
	if !slices.Equal(exclusions, []string{"empty: no content pair, so no row for the capture"}) || len(bound) != len(recorded.Requests)-1 {
		t.Fatalf("the binding excludes %q of %d requests, want the empty request alone", exclusions, len(recorded.Requests))
	}
	truncated := slices.IndexFunc(bound, func(binding requestBinding) bool { return binding.Truncated })
	if truncated < 0 || bound[truncated].Prompt != requests["truncation"].Prompt || recorded.Reference.TemplateSuffixTokens != 0 {
		t.Fatalf("the truncation request is not bound as truncated, or the reference found a common template suffix (%d)", recorded.Reference.TemplateSuffixTokens)
	}

	// Ambiguity is refused.
	english := requests["english"]
	otherText, zeroWidth, otherIDs := english.Donor, english.Donor, english.Donor
	otherText.Text += " "
	zeroWidth.IDs = slices.Insert(slices.Clone(english.Donor.IDs), 4, english.Donor.IDs[3])
	zeroWidth.ByteEnds = slices.Insert(slices.Clone(english.Donor.ByteEnds), 4, english.Donor.ByteEnds[3])
	otherIDs.IDs = slices.Clone(english.Donor.IDs)
	otherIDs.IDs[3], otherIDs.IDs[4] = otherIDs.IDs[4], otherIDs.IDs[3]
	twice := mossSide{Text: strings.Replace(empty.Native.Text, "user\n", "user\n\n", 1), IDs: empty.Native.IDs, ByteEnds: empty.Native.ByteEnds}
	for name, test := range map[string]struct {
		prompt        string
		native, donor mossSide
		reason        string
	}{
		"another donor text":     {english.Prompt, english.Native, otherText, "renders another text"},
		"a prompt at two places": {"\n", twice, twice, "fits the template at 2 places"},
		"a token of no bytes":    {english.Prompt, english.Native, zeroWidth, "end at byte"},
		"bytes not the tokens'":  {english.Prompt, english.Native, otherIDs, "are not its tokens' bytes"},
	} {
		if _, _, err := bindMOSSRequest(policy, test.prompt, test.native, test.donor, nativeProcessor, donorProcessor); err == nil || !strings.Contains(err.Error(), test.reason) {
			t.Errorf("binding %s = %v, want a refusal naming %q", name, err, test.reason)
		}
	}

	// The donor and native captures of the pair name one token alignment, which holds every bound fact.
	alignment := mossTokenAlignment{Requests: bound, Reduction: contentMean}
	alignmentID := testcheck.Must(artifact.JSONID(artifact.KindProfile, alignment))(t)
	changed := func(change func(requests []requestBinding)) artifact.ID {
		var copied []requestBinding
		testcheck.NoError(t, json.Unmarshal(testcheck.Must(json.Marshal(bound))(t), &copied))
		change(copied)
		return testcheck.Must(artifact.JSONID(artifact.KindProfile, mossTokenAlignment{Requests: copied, Reduction: contentMean}))(t)
	}
	for name, change := range map[string]func(requests []requestBinding){
		"another donor processor": func(requests []requestBinding) {
			requests[0].Donor.Processor = map[string]string{"tokenizer.json": "another"}
		},
		"another role":        func(requests []requestBinding) { requests[0].Policy.Role = "system" },
		"thinking off":        func(requests []requestBinding) { requests[0].Policy.EnableThinking = false },
		"a padded position":   func(requests []requestBinding) { requests[0].Native.Mask[0] = false },
		"shifted positions":   func(requests []requestBinding) { requests[0].Donor.Positions[0] = 1 },
		"another token":       func(requests []requestBinding) { requests[0].Donor.Tokens[1]++ },
		"another donor layer": func(requests []requestBinding) { requests[0].Donor.Layer-- },
		"another precision":   func(requests []requestBinding) { requests[0].Native.Precision = "float16" },
	} {
		if changed(change) == alignmentID {
			t.Errorf("the token alignment with %s is the bound one, %s", name, alignmentID)
		}
	}

	ctx := t.Context()
	store, authority := compositiontest.Authority(t)
	slice := testutil.ArtifactID(t, artifact.KindProfile, "MOSS donor slice")
	kernels := testutil.ArtifactID(t, artifact.KindProfile, "MOSS donor capture kernels")
	environment := testutil.ArtifactID(t, artifact.KindEvidence, "MOSS donor capture environment")
	otherAlignment := changed(func(requests []requestBinding) {
		for index := range requests {
			requests[index].Donor.Layer--
		}
	})
	parents := []artifact.Descriptor{{ID: slice, Size: 1}, {ID: kernels, Size: 1}, {ID: environment, Size: 1}, {ID: alignmentID, Size: 1}, {ID: otherAlignment, Size: 1}}
	var cases []artifact.ID
	for _, binding := range bound {
		id := testcheck.Must(artifact.JSONID(artifact.KindEvidence, binding))(t)
		cases = append(cases, id)
		parents = append(parents, artifact.Descriptor{ID: id, Size: 1})
	}
	testcheck.Must(store.Commit(ctx, artifact.Batch{Key: "fixture/moss-donor/parents", Artifacts: parents}))(t)
	binding := captureBinding[development]{
		Slice: slice, Family: "moss-donor/qwen3.5-4b", Split: fitSplit, Pairs: cases, TokenAlignment: alignmentID,
		Graph: authority.Bridge.ID, Recipe: authority.Execution.ID, Kernels: kernels, Environment: environment,
	}
	// rows stands in for each request's mean hidden states at its content pairs, a donor row of two channels and a native
	// row of three, made from the request's own bound counts; the live capture belongs to control-study/compare.
	rows := func(index int) ([]float64, []float64, error) {
		request := bound[index]
		pairs, tokens := float64(len(request.Pairs)), float64(len(request.Native.Tokens))
		return []float64{pairs, float64(index)}, []float64{pairs + tokens, pairs * float64(index+1), tokens}, nil
	}
	recordedCapture := testcheck.Must(captureGroupedPairs(binding, 2, 3, rows))(t)
	testcheck.Must(store.Commit(ctx, testcheck.Must(groupedCaptureCodec[development]().Batch("fixture/moss-donor/capture", recordedCapture, recordedCapture.lineage(), nil))(t)))(t)
	if err := replayGroupedCapture(ctx, store, recordedCapture.ID, testcheck.Must(captureGroupedPairs(binding, 2, 3, rows))(t)); err != nil {
		t.Fatalf("the pair's capture taken again does not replay: %v", err)
	}
	moved := binding
	moved.TokenAlignment = otherAlignment
	var mismatch *captureMismatch
	if err := replayGroupedCapture(ctx, store, recordedCapture.ID, testcheck.Must(captureGroupedPairs(moved, 2, 3, rows))(t)); !errors.As(err, &mismatch) || !slices.Equal(mismatch.differs, []string{"token alignment"}) {
		t.Fatalf("a capture under the alignment with the donor's layer moved = %v, want a mismatch in its token alignment alone", err)
	}

	// The reference's streaming statistics are PairedMoments' operands over the existing paired activations.
	statistics := recorded.Reference.Statistics
	mossFixture(t, statistics.Fixture, statistics.FixtureSHA256)
	activations := testcheck.Must(safetensors.OpenFile(filepath.Join("..", "..", filepath.FromSlash(statistics.Fixture))))(t)
	read := func(name string) [][]float64 {
		item := activations.Tensors[name]
		bits := testcheck.Must(safetensors.ReadBF16(item))(t)
		width := int(item.Shape[len(item.Shape)-1])
		values := make([][]float64, len(bits)/width)
		for row := range values {
			values[row] = make([]float64, width)
			for column := range width {
				values[row][column] = float64(math.Float32frombits(uint32(bits[row*width+column]) << 16))
			}
		}
		return values
	}
	source, target := read(statistics.Source), read(statistics.Target)
	moments := testcheck.Must(composition.NewPairedMoments(len(source[0]), len(target[0])))(t)
	for row := range source {
		testcheck.NoError(t, moments.Add(source[row], target[row]))
	}
	var trace, gramSquares, crossTotal, crossSquares, absoluteGram, absoluteCross, absoluteCrossSquares float64
	for i := range source[0] {
		for j := range source[0] {
			entry, absolute := moments.Gram[min(i, j)][max(i, j)], 0.0
			for row := range source {
				absolute += math.Abs(source[row][i] * source[row][j])
			}
			gramSquares, absoluteGram = gramSquares+entry*entry, absoluteGram+absolute*absolute
			if i == j {
				trace += entry
			}
		}
		for j := range target[0] {
			entry, absolute := moments.Moment[i][j], 0.0
			for row := range source {
				absolute += math.Abs(source[row][i] * target[row][j])
			}
			crossTotal, crossSquares = crossTotal+entry, crossSquares+entry*entry
			absoluteCross, absoluteCrossSquares = absoluteCross+absolute, absoluteCrossSquares+absolute*absolute
		}
	}
	rowsRounded, gramEntries, crossEntries := 2*(len(source)+1), 2*(len(source[0])*len(source[0])+1), 2*(len(source[0])*len(target[0])+1)
	for _, check := range []struct {
		name             string
		got, want, bound float64
	}{
		{"target energy", moments.TargetEnergy, statistics.SumYNormSq, testcheck.MixedRoundingBound(0, 2*(len(target)*len(target[0])+1), statistics.SumYNormSq)},
		{"Gram trace", trace, statistics.SumXXTrace, testcheck.MixedRoundingBound(0, 2*(len(source)*len(source[0])+1), statistics.SumXNormSq)},
		{"Gram norm", math.Sqrt(gramSquares), statistics.SumXXFrobenius, testcheck.MixedRoundingBound(0, rowsRounded, math.Sqrt(absoluteGram)) + testcheck.MixedRoundingBound(0, gramEntries, statistics.SumXXFrobenius)},
		{"cross moment sum", crossTotal, statistics.SumXYTotal, testcheck.MixedRoundingBound(0, rowsRounded+crossEntries, absoluteCross)},
		{"cross moment norm", math.Sqrt(crossSquares), statistics.SumXYFrobenius, testcheck.MixedRoundingBound(0, rowsRounded, math.Sqrt(absoluteCrossSquares)) + testcheck.MixedRoundingBound(0, crossEntries, statistics.SumXYFrobenius)},
	} {
		if math.Abs(check.got-check.want) > check.bound {
			t.Errorf("PairedMoments' %s = %.17g, want the reference's %.17g within %g", check.name, check.got, check.want, check.bound)
		}
	}
	if moments.Pairs != statistics.TokenCount || statistics.WeightSum != float64(statistics.TokenCount) || statistics.SumXXTrace != statistics.SumXNormSq {
		t.Errorf("PairedMoments streamed %d pairs, the reference %d tokens of weight %g", moments.Pairs, statistics.TokenCount, statistics.WeightSum)
	}
}

// boolCount is one for true and none for false.
func boolCount(held bool) int {
	if held {
		return 1
	}
	return 0
}
