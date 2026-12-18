package pilot

import (
	"context"
	"errors"
	"fmt"
	"math"
	"slices"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/curation"
	"overgo/internal/dataroot"
	"overgo/internal/embedding"
	"overgo/internal/evaluation"
	"overgo/internal/overgodb"
	"overgo/internal/roundoff"
	"overgo/internal/runrecord"
)

// RetrievalPair holds a development query and its source document or exact judged image.
type RetrievalPair struct {
	Family string      `json:"family"`
	Query  string      `json:"query"`
	Text   string      `json:"text,omitempty"`
	Image  artifact.ID `json:"image,omitzero"`
}

// ReleaseGalleries derives both galleries from sealed views and the native evidence, with no caller-provided media.
func ReleaseGalleries(ctx context.Context, store *overgodb.Store, roots dataroot.Roots, controls curation.ContextPanel) (ControlSlice, []RetrievalPair, []RetrievalPair, error) {
	text, err := ContextSuite(controls, "retrieval")
	if err != nil {
		return ControlSlice{}, nil, nil, err
	}
	panel, err := nativeDevelopment(roots)
	if err != nil {
		return ControlSlice{}, nil, nil, err
	}
	frozen, _, err := panel.freeze(ctx, store)
	if err != nil {
		return ControlSlice{}, nil, nil, err
	}
	inputs, _, err := evaluation.JudgedMedia(ctx, store, frozen.Declaration.Protocol.NativeDevelopment)
	if err != nil || len(inputs) != 2*len(panel.Draws) {
		return ControlSlice{}, nil, nil, errors.Join(err, errors.New("evaluation: incomplete judged gallery"))
	}
	var images []RetrievalPair
	for i, d := range panel.Draws {
		images = append(images, RetrievalPair{Family: d.Family, Query: d.Item.Caption, Image: inputs[2*i].Content})
	}
	return frozen, text.([]RetrievalPair), images, nil
}

// RetrievalRuntime binds the vector space to both recipes and the processor used through the embedding API.
type RetrievalRuntime struct {
	Model       artifact.ID `json:"model"`
	Recipe      artifact.ID `json:"recipe"`
	Projection  artifact.ID `json:"projection"`
	Processor   artifact.ID `json:"processor"`
	Tokenizer   artifact.ID `json:"tokenizer"`
	Files       artifact.ID `json:"files"`
	Policy      artifact.ID `json:"policy"`
	Kernels     artifact.ID `json:"kernels"`
	Environment artifact.ID `json:"environment"`
	CodeCommit  string      `json:"code_commit"`
	Width       int         `json:"width"`
}

// RetrievalInput identifies exactly what the embedder reads, independent of which gallery asks for it.
type RetrievalInput struct {
	Text  string      `json:"text,omitempty"`
	Image artifact.ID `json:"image,omitzero"`
}

// RetrievalResult reports the matched rank against the whole gallery, counting equal scores against the match.
type RetrievalResult struct {
	Pair       RetrievalPair `json:"pair"`
	Query      artifact.ID   `json:"query_stage"`
	Document   artifact.ID   `json:"document_stage"`
	Rank       int           `json:"rank"`
	Similarity float64       `json:"similarity"`
}

type vectorRequest struct {
	Runtime RetrievalRuntime `json:"runtime"`
	Input   RetrievalInput   `json:"input"`
}

type releaseVector struct {
	Request artifact.ID `json:"request"`
	Tokens  int         `json:"tokens"`
	Values  []float32   `json:"values"`
}

var (
	vectorRequestContract = artifact.DocumentContract{Kind: artifact.KindEvidence, MediaType: artifact.JSONMediaType, Schema: "overgo/retrieval-input/v1"}
	releaseVectorContract = artifact.DocumentContract{Kind: artifact.KindOutput, MediaType: artifact.JSONMediaType, Schema: "overgo/retrieval-vector/v1"}
)

// check requires L2 normalization. The scale and product each round once to float32,
// twice each in the squared norm. Both sums and the square root and reciprocal use float64.
func (v releaseVector) check(request artifact.ID, width int) error {
	if v.Request != request || v.Tokens <= 0 || len(v.Values) != width || width <= 0 {
		return errors.New("evaluation: stale or incomplete retrieval vector")
	}
	var sum float64
	for _, x := range v.Values {
		sum += float64(x) * float64(x)
	}
	u := 4*roundoff.F32 + float64(2*width+4)*roundoff.F64
	if !(math.Abs(sum-1) <= u/(1-u)) {
		return errors.New("evaluation: invalid normalized retrieval vector")
	}
	return nil
}

// ReleaseRetriever resolves each distinct input under the exact producer binding.
// A reader with no Embed can replay a completed release but cannot create a missing vector.
type ReleaseRetriever struct {
	Store         artifact.Repository
	Runtime       RetrievalRuntime
	Embed         func(context.Context, RetrievalInput) ([]float32, int, error)
	Calls, Reused int
}

func (r *ReleaseRetriever) vector(ctx context.Context, input RetrievalInput) (releaseVector, artifact.ID, error) {
	if (input.Text != "") == input.Image.Valid() || input.Image.Valid() && input.Image.Kind() != artifact.KindOutput {
		return releaseVector{}, artifact.ID{}, errors.New("evaluation: ambiguous retrieval payload")
	}
	content, err := artifact.JSONContent(vectorRequestContract, vectorRequest{r.Runtime, input})
	if err != nil {
		return releaseVector{}, artifact.ID{}, err
	}
	op := content.Descriptor.ID
	const node = "embed"
	previous, found, err := runrecord.ResolveStageReceipt(ctx, r.Store, op, node)
	if err != nil {
		return releaseVector{}, artifact.ID{}, err
	}
	if found && previous.State == runrecord.StageCompleted {
		if previous.Operation != op || previous.Node != node || previous.Recipe != r.Runtime.Recipe || len(previous.Outputs) != 1 || previous.Outputs[0].Port != "vector" || len(previous.Outputs[0].Artifacts) != 1 {
			return releaseVector{}, artifact.ID{}, errors.New("evaluation: invalid retrieval stage")
		}
		retained, err := artifact.RequireJSON[vectorRequest](ctx, r.Store, vectorRequestContract, op)
		if err != nil || retained != (vectorRequest{r.Runtime, input}) {
			return releaseVector{}, artifact.ID{}, errors.Join(err, errors.New("evaluation: stale vector request"))
		}
		v, err := artifact.RequireJSON[releaseVector](ctx, r.Store, releaseVectorContract, previous.Outputs[0].Artifacts[0])
		if err != nil {
			return releaseVector{}, artifact.ID{}, err
		}
		if err := v.check(op, r.Runtime.Width); err != nil {
			return releaseVector{}, artifact.ID{}, err
		}
		r.Reused++
		return v, previous.ID, nil
	}
	if r.Embed == nil {
		return releaseVector{}, artifact.ID{}, fmt.Errorf("evaluation: missing retrieval vector for %s", op)
	}
	stage := runrecord.StageReceipt{Recipe: r.Runtime.Recipe, Operation: op, Node: node, Attempt: previous.Attempt + 1, State: runrecord.StageAdmitted}
	if _, err := runrecord.PublishStageReceipt(ctx, r.Store, stage, []artifact.Content{content}, nil); err != nil {
		return releaseVector{}, artifact.ID{}, err
	}
	stage.State = runrecord.StageRunning
	if _, err := runrecord.PublishStageReceipt(ctx, r.Store, stage, nil, nil); err != nil {
		return releaseVector{}, artifact.ID{}, err
	}
	r.Calls++
	values, tokens, err := r.Embed(ctx, input)
	v := releaseVector{op, tokens, values}
	if err == nil {
		err = v.check(op, r.Runtime.Width)
	}
	if err != nil {
		stage.State, stage.Failure = runrecord.StageFailed, "embedding"
		_, recordErr := runrecord.PublishStageReceipt(context.WithoutCancel(ctx), r.Store, stage, nil, nil)
		return releaseVector{}, artifact.ID{}, errors.Join(err, recordErr)
	}
	result, err := artifact.JSONContent(releaseVectorContract, v)
	if err != nil {
		return releaseVector{}, artifact.ID{}, err
	}
	stage.State = runrecord.StageCompleted
	stage.Outputs = []runrecord.StageBinding{{Port: "vector", Artifacts: []artifact.ID{result.Descriptor.ID}}}
	saved, err := runrecord.PublishStageReceipt(ctx, r.Store, stage, []artifact.Content{result}, nil)
	return v, saved.ID, err
}

type galleryBatch struct {
	space     embedding.VectorSpace
	inputs    map[string]RetrievalInput
	stages    map[string]artifact.ID
	retriever *ReleaseRetriever
}

// EmbeddingSpace identifies the exact producer shared by the query and its gallery.
func (b galleryBatch) EmbeddingSpace() embedding.VectorSpace { return b.space }

// EmbedBatch resolves the unique requests and retains each producing stage for replay.
func (b galleryBatch) EmbedBatch(ctx context.Context, keys []string) ([][]float32, error) {
	var vectors [][]float32
	for _, k := range keys {
		v, stage, err := b.retriever.vector(ctx, b.inputs[k])
		if err != nil {
			return nil, err
		}
		b.stages[k] = stage
		vectors = append(vectors, v.Values)
	}
	return vectors, nil
}

// Rank compares every query to every document in its own view, never fitting on protected inputs.
func (r *ReleaseRetriever) Rank(ctx context.Context, pairs []RetrievalPair) ([]RetrievalResult, error) {
	results, _, err := r.rank(ctx, pairs)
	return results, err
}

// rank also returns the unique top document for each query. Abstain on
// ties, consistent with counting equal scores against the matched pair.
func (r *ReleaseRetriever) rank(ctx context.Context, pairs []RetrievalPair) ([]RetrievalResult, []int, error) {
	if len(pairs) < 2 {
		return nil, nil, errors.New("evaluation: empty retrieval gallery or no distractors")
	}
	space, err := artifact.JSONID(artifact.KindProfile, r.Runtime)
	if err != nil {
		return nil, nil, err
	}
	b := galleryBatch{space: embedding.VectorSpace{Model: space.String(), Modality: "text-image", Numerics: "last/l2/float32", Dimensions: r.Runtime.Width}, inputs: map[string]RetrievalInput{}, stages: map[string]artifact.ID{}, retriever: r}
	var keys []string
	for _, p := range pairs {
		if p.Family == "" || p.Query == "" || p.Image.Valid() != pairs[0].Image.Valid() {
			return nil, nil, errors.New("evaluation: mixed or missing retrieval cases")
		}
		for _, in := range []RetrievalInput{{Text: p.Query}, {Text: p.Text, Image: p.Image}} {
			key, err := artifact.JSONID(artifact.KindProfile, in)
			if err != nil {
				return nil, nil, err
			}
			b.inputs[key.String()] = in
			keys = append(keys, key.String())
		}
	}
	index, err := embedding.NewEmbeddingIndex(b.space, len(keys)-1)
	if err != nil {
		return nil, nil, err
	}
	if err := index.Admit(ctx, b, keys); err != nil {
		return nil, nil, err
	}
	var results []RetrievalResult
	top := make([]int, len(pairs))
	for i, p := range pairs {
		nearest, err := index.Nearest(2 * i)
		if err != nil {
			return nil, nil, err
		}
		nearest = slices.DeleteFunc(nearest, func(n embedding.Neighbour) bool { return n.Position%2 == 0 })
		matched := slices.IndexFunc(nearest, func(n embedding.Neighbour) bool { return n.Position == 2*i+1 })
		if matched < 0 || len(nearest) != len(pairs) {
			return nil, nil, errors.New("evaluation: missing matched gallery entry")
		}
		top[i] = nearest[0].Position / 2
		if nearest[0].Score == nearest[1].Score {
			top[i] = -1
		}
		score := nearest[matched].Score
		rank := 1
		for _, n := range nearest {
			if n.Position != 2*i+1 && n.Score >= score {
				rank++
			}
		}
		results = append(results, RetrievalResult{p, b.stages[keys[2*i]], b.stages[keys[2*i+1]], rank, score})
	}
	return results, top, nil
}

// RetrievalReading binds both rankings to the exact text controls, native receipt and producer.
type RetrievalReading struct {
	Runtime  RetrievalRuntime  `json:"runtime"`
	Controls artifact.ID       `json:"controls"`
	Slice    artifact.ID       `json:"slice"`
	Native   artifact.ID       `json:"native"`
	Text     []RetrievalResult `json:"text"`
	Images   []RetrievalResult `json:"images"`
}

// RetrievalCost measures a whole attempt. Separate peak counters need not peak together.
type RetrievalCost struct {
	Calls               int           `json:"calls"`
	Reused              int           `json:"reused"`
	Elapsed             time.Duration `json:"elapsed_ns"`
	LanguagePeakBytes   uint64        `json:"language_peak_bytes"`
	ProjectionPeakBytes uint64        `json:"projection_peak_bytes"`
}

// replay recalculates all ranks from the bound stage receipts before the reading can be used.
func (report RetrievalReading) replay(ctx context.Context, store artifact.Repository) ([]artifact.ID, []int, error) {
	var top []int
	reader := ReleaseRetriever{Store: store, Runtime: report.Runtime}
	inputs := []artifact.ID{report.Runtime.Files, report.Runtime.Projection, report.Native}
	for index, set := range [][]RetrievalResult{report.Text, report.Images} {
		pairs := make([]RetrievalPair, len(set))
		for i, entry := range set {
			if entry.Pair.Image.Valid() != (index == 1) {
				return nil, nil, errors.New("evaluation: wrong retrieval modality")
			}
			pairs[i] = entry.Pair
			inputs = append(inputs, entry.Query, entry.Document)
		}
		replayed, selected, err := reader.rank(ctx, pairs)
		if index == 0 {
			top = selected
		}
		if err != nil || !slices.Equal(replayed, set) {
			return nil, nil, errors.Join(err, errors.New("evaluation: retrieval rank or stage differs from replay"))
		}
	}
	return evaluation.UniqueArtifactIDs(inputs), top, nil
}

var retrievalCostContract = artifact.DocumentContract{Kind: artifact.KindEvidence, MediaType: artifact.JSONMediaType, Schema: "overgo/release-retrieval-cost/v1"}

var retrievalReadingContract = artifact.DocumentContract{Kind: artifact.KindEvidence, MediaType: artifact.JSONMediaType, Schema: "overgo/release-retrieval/v1"}

// Record commits the resolved vector receipts, original cost and bound run together.
// Replaying the same reading recovers the first run without rewriting its measured costs.
func (report RetrievalReading) Record(ctx context.Context, store artifact.Repository, files artifact.Content, cost RetrievalCost) (artifact.ID, error) {
	r := report.Runtime
	if len(report.Text) < 2 || len(report.Images) < 2 || files.Descriptor.ID != r.Files || cost.Elapsed <= 0 {
		return artifact.ID{}, errors.New("evaluation: incomplete release retrieval")
	}
	inputs, _, err := report.replay(ctx, store)
	if err != nil {
		return artifact.ID{}, err
	}
	reading, err := artifact.JSONContent(retrievalReadingContract, report)
	if err != nil {
		return artifact.ID{}, err
	}
	id := reading.Descriptor.ID
	previous, found, err := runrecord.ResolveStageReceipt(ctx, store, id, "rank")
	if err != nil {
		return artifact.ID{}, err
	}
	if found {
		if previous.State != runrecord.StageCompleted || previous.Node != "rank" || previous.Operation != id || previous.Recipe != r.Recipe || len(previous.Outputs) != 1 || previous.Outputs[0].Port != "run" || len(previous.Outputs[0].Artifacts) != 1 {
			return artifact.ID{}, errors.New("evaluation: incompatible retrieval receipt")
		}
		saved, err := runrecord.RequireExactRun(ctx, store, previous.Outputs[0].Artifacts[0])
		if err != nil || saved.Recipe != r.Recipe || saved.Environment != r.Environment || saved.CodeCommit != r.CodeCommit || saved.Outcome != runrecord.OutcomeSucceeded || !slices.Contains(saved.Outputs, id) || !slices.Equal(inputs, saved.Inputs) {
			return artifact.ID{}, errors.Join(err, errors.New("evaluation: incompatible retrieval run"))
		}
		return saved.ID, nil
	}
	measured, err := artifact.JSONContent(retrievalCostContract, cost)
	if err != nil {
		return artifact.ID{}, err
	}
	run, err := runrecord.NewBoundRun(r.Recipe, runrecord.OutcomeSucceeded, inputs, []artifact.ID{id, measured.Descriptor.ID}, "", r.CodeCommit, r.Environment, uint64(cost.Elapsed), nil)
	if err != nil {
		return artifact.ID{}, err
	}
	content, err := run.Content()
	if err != nil {
		return artifact.ID{}, err
	}
	stage := runrecord.StageReceipt{Recipe: r.Recipe, Node: "rank", Attempt: 1, Operation: id, State: runrecord.StageCompleted, Outputs: []runrecord.StageBinding{{Port: "run", Artifacts: []artifact.ID{run.ID}}}}
	_, batch, err := runrecord.PrepareStageReceipt(ctx, store, stage, []artifact.Content{files, reading, measured, content}, nil)
	if err != nil {
		return artifact.ID{}, err
	}
	batch.Lineage = append(batch.Lineage, run.Lineage()...)
	_, err = artifact.Publish(ctx, store, batch)
	return run.ID, err
}
