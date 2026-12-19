package trainingworkflow

import (
	"bytes"
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"slices"

	"overgo/internal/artifact"
	"overgo/internal/dataset"
	"overgo/internal/recipecontract"
	"overgo/internal/trainingdata"
)

type batchAuthority struct {
	Dataset, Split, Processor artifact.ID
}

func tokenBatchesResume(ctx context.Context, raw []byte, steps, maximumSequence int, encode func(string) ([]int, error), resume *trainingdata.StreamState) ([][]int, int, trainingdata.StreamState, batchAuthority, error) {
	authority, materialized, err := materializeText(raw)
	if err != nil {
		return nil, 0, trainingdata.StreamState{}, batchAuthority{}, err
	}
	defer materialized.Close()
	stream, err := trainingdata.NewStream(materialized, resume)
	if err != nil {
		return nil, 0, trainingdata.StreamState{}, batchAuthority{}, err
	}
	batcher, err := trainingdata.NewBatcher(stream, unitBatchPolicy)
	if err != nil {
		return nil, 0, trainingdata.StreamState{}, batchAuthority{}, err
	}
	units := materialized.Records()
	steps = cmp.Or(steps, units)
	batches := make([][]int, steps)
	for step := range batches {
		batch, err := batcher.Next(ctx)
		if err != nil {
			return nil, 0, trainingdata.StreamState{}, batchAuthority{}, err
		}
		tokens, err := encode(string(batch.Examples[0].Values[0].Data))
		if err != nil {
			return nil, 0, trainingdata.StreamState{}, batchAuthority{}, fmt.Errorf("training workflow: encode dataset: %w", err)
		}
		if maximumSequence > 0 && len(tokens) > maximumSequence {
			tokens = tokens[:maximumSequence]
		}
		if len(tokens) < 2 {
			return nil, 0, trainingdata.StreamState{}, batchAuthority{}, fmt.Errorf("training workflow: record has %d tokens", len(tokens))
		}
		batches[step] = tokens
	}
	return batches, units, stream.Snapshot(), authority, nil
}

func materializeText(raw []byte) (batchAuthority, *trainingdata.Dataset, error) {
	if len(raw) == 0 {
		return batchAuthority{}, nil, errors.New("training workflow: empty text dataset")
	}
	authority, processor, err := datasetAuthority(raw, textProcessor)
	if err != nil {
		return batchAuthority{}, nil, err
	}
	materialized, err := trainingdata.MaterializeDocuments(trainingdata.Authority{
		Dataset: authority.Dataset, Split: authority.Split, Processors: []artifact.ID{processor}, Signature: textSignature,
	}, processor, []string{string(raw)}, trainingdata.ProcessorBinding{
		Artifact: processor, Modalities: []recipecontract.Modality{recipecontract.ModalityText},
		Process: trainingdata.Passthrough(trainingdata.RoleInput, recipecontract.ModalityText, "utf-8"),
	})
	return authority, materialized, err
}

// TextStream is the state of the stream a run reads the text dataset raw
// through, the one the dense workflow reads, once it has consumed records.
func TextStream(raw []byte, records uint64) (trainingdata.StreamState, error) {
	_, materialized, err := materializeText(raw)
	if err != nil {
		return trainingdata.StreamState{}, err
	}
	defer materialized.Close()
	stream, err := trainingdata.NewStream(materialized, nil)
	if err != nil {
		return trainingdata.StreamState{}, err
	}
	return trainingdata.StreamState{Identity: stream.Snapshot().Identity, Position: records}, nil
}

type preferenceDocument struct {
	ID, Group, Prompt, Chosen, Rejected string
}

// encodedPreference is a pair as tokens: each response's whole encoding, the first Prompt
// tokens of each the prompt's own.
type encodedPreference struct {
	Chosen, Rejected []int
	Prompt           int
}

type preparedPreference struct {
	id, group string
	encoded   encodedPreference
}

type rolloutDocument struct {
	ID, Group, Prompt, Completion, Evaluator string
	Reward                                   float64
}

type encodedRollout struct {
	ID     string  `json:"id"`
	Tokens []int   `json:"tokens"`
	Reward float64 `json:"reward"`
}

type encodedRolloutGroup struct {
	ID        string           `json:"id"`
	Evaluator artifact.ID      `json:"evaluator"`
	Prefix    int              `json:"prefix"`
	Rollouts  []encodedRollout `json:"rollouts"`
}

func groupedRolloutBatchesResume(ctx context.Context, raw []byte, steps int, encode func(string) ([]int, error), resume *trainingdata.StreamState) ([]trainingdata.RolloutGroup, int, trainingdata.StreamState, batchAuthority, []artifact.ID, error) {
	groups, evaluators, err := parseRollouts(raw, encode)
	if err != nil {
		return nil, 0, trainingdata.StreamState{}, batchAuthority{}, nil, err
	}
	authority, processor, err := datasetAuthority(raw, "grouped-rollout")
	if err != nil {
		return nil, 0, trainingdata.StreamState{}, batchAuthority{}, nil, err
	}
	records := make([]trainingdata.RawRecord, len(groups))
	for index, group := range groups {
		data, err := json.Marshal(group)
		if err != nil {
			return nil, 0, trainingdata.StreamState{}, batchAuthority{}, nil, err
		}
		records[index] = trainingdata.RawRecord{ID: group.ID, Group: group.ID, Data: data}
	}
	materialized, err := trainingdata.MaterializeRecords(trainingdata.Authority{
		Dataset: authority.Dataset, Split: authority.Split, Processors: []artifact.ID{processor}, Signature: textSignature,
	}, processor, records, trainingdata.ProcessorBinding{
		Artifact: processor, Modalities: []recipecontract.Modality{recipecontract.ModalityText},
		Process: trainingdata.Passthrough(trainingdata.RoleInput, recipecontract.ModalityText, "grouped-rollout-json"),
	})
	if err != nil {
		return nil, 0, trainingdata.StreamState{}, batchAuthority{}, nil, err
	}
	defer materialized.Close()
	stream, err := trainingdata.NewStream(materialized, resume)
	if err != nil {
		return nil, 0, trainingdata.StreamState{}, batchAuthority{}, nil, err
	}
	batcher, err := trainingdata.NewBatcher(stream, unitBatchPolicy)
	if err != nil {
		return nil, 0, trainingdata.StreamState{}, batchAuthority{}, nil, err
	}
	if steps == 0 {
		steps = len(groups)
	}
	result := make([]trainingdata.RolloutGroup, steps)
	for step := range result {
		batch, err := batcher.Next(ctx)
		if err != nil {
			return nil, 0, trainingdata.StreamState{}, batchAuthority{}, nil, err
		}
		var encoded encodedRolloutGroup
		if err := json.Unmarshal(batch.Examples[0].Values[0].Data, &encoded); err != nil {
			return nil, 0, trainingdata.StreamState{}, batchAuthority{}, nil, err
		}
		rollouts := make([]trainingdata.Rollout, len(encoded.Rollouts))
		for index, rollout := range encoded.Rollouts {
			rollouts[index] = trainingdata.Rollout{ID: rollout.ID, Reward: rollout.Reward,
				Sequence: trainingdata.PreferenceSequence{Tokens: rollout.Tokens, Completion: completionMask(len(rollout.Tokens), encoded.Prefix)}}
		}
		result[step], err = trainingdata.NewRolloutGroup(encoded.ID, encoded.Evaluator, batch.State, rollouts)
		if err != nil {
			return nil, 0, trainingdata.StreamState{}, batchAuthority{}, nil, err
		}
	}
	return result, len(groups), stream.Snapshot(), authority, evaluators, nil
}

func parseRollouts(raw []byte, encode func(string) ([]int, error)) ([]encodedRolloutGroup, []artifact.ID, error) {
	if len(raw) == 0 || encode == nil {
		return nil, nil, errors.New("training workflow: invalid rollout dataset")
	}
	decoder := json.NewDecoder(bytes.NewReader(raw))
	decoder.DisallowUnknownFields()
	var order []string
	groups := make(map[string]*encodedRolloutGroup)
	prompts := make(map[string]string)
	for {
		var document rolloutDocument
		if err := decoder.Decode(&document); err != nil {
			if errors.Is(err, io.EOF) {
				break
			}
			return nil, nil, fmt.Errorf("training workflow: decode rollout: %w", err)
		}
		evaluator, err := artifact.ParseID(document.Evaluator)
		if document.ID == "" || document.Group == "" ||
			err != nil || evaluator.Kind() != artifact.KindEvidence || math.IsNaN(document.Reward) || math.IsInf(document.Reward, 0) {
			return nil, nil, errors.Join(err, errors.New("training workflow: rollout facts are incomplete"))
		}
		prompt, tokens, err := encodeAtPrompt(encode, document.Prompt, document.Completion)
		if err != nil {
			return nil, nil, fmt.Errorf("rollout %q: %w", document.ID, err)
		}
		group := groups[document.Group]
		if group == nil {
			group = &encodedRolloutGroup{ID: document.Group, Evaluator: evaluator, Prefix: len(prompt)}
			groups[document.Group], order, prompts[document.Group] = group, append(order, document.Group), document.Prompt
		}
		if group.Evaluator != evaluator {
			return nil, nil, errors.New("training workflow: rollout group evaluator differs")
		}
		// A group's rollouts answer one prompt, so the tokens a run learns start at one boundary.
		if prompts[document.Group] != document.Prompt {
			return nil, nil, fmt.Errorf("training workflow: rollout %q answers another prompt than its group %q", document.ID, document.Group)
		}
		group.Rollouts = append(group.Rollouts, encodedRollout{ID: document.ID, Tokens: tokens[0], Reward: document.Reward})
	}
	result := make([]encodedRolloutGroup, len(order))
	evaluatorSet := make(map[artifact.ID]struct{})
	for index, id := range order {
		group := groups[id]
		if len(group.Rollouts) < 2 {
			return nil, nil, errors.New("training workflow: rollout group needs multiple candidates")
		}
		result[index] = *group
		evaluatorSet[group.Evaluator] = struct{}{}
	}
	evaluators := make([]artifact.ID, 0, len(evaluatorSet))
	for evaluator := range evaluatorSet {
		evaluators = append(evaluators, evaluator)
	}
	slices.SortFunc(evaluators, func(left, right artifact.ID) int { return cmp.Compare(left.String(), right.String()) })
	return result, evaluators, nil
}

// preferenceBatchesResume reads the preference dataset raw as batches of
// one pair each. A membership keeps only its records, the membership then
// being the split the batches are read from; nil reads every pair.
func preferenceBatchesResume(ctx context.Context, raw []byte, steps int, encode func(string) ([]int, error), resume *trainingdata.StreamState, membership *dataset.Membership) ([]trainingdata.PreferenceBatch, int, trainingdata.StreamState, batchAuthority, error) {
	documents, err := parsePreferences(raw, encode)
	if err != nil {
		return nil, 0, trainingdata.StreamState{}, batchAuthority{}, err
	}
	records := make([]trainingdata.RawRecord, len(documents))
	for index, document := range documents {
		data, err := json.Marshal(document.encoded)
		if err != nil {
			return nil, 0, trainingdata.StreamState{}, batchAuthority{}, err
		}
		records[index] = trainingdata.RawRecord{ID: document.id, Group: document.group, Data: data}
	}
	materialized, stream, authority, records, err := recordStream(raw, "preference-token-pair", records, membership, resume,
		func(_ context.Context, record trainingdata.RawRecord) (trainingdata.Example, error) {
			var encoded encodedPreference
			if err := json.Unmarshal(record.Data, &encoded); err != nil {
				return trainingdata.Example{}, err
			}
			chosen, err := trainingdata.TokenValue(trainingdata.RoleChosen, encoded.Chosen, completionMask(len(encoded.Chosen), encoded.Prompt))
			if err != nil {
				return trainingdata.Example{}, err
			}
			rejected, err := trainingdata.TokenValue(trainingdata.RoleRejected, encoded.Rejected, completionMask(len(encoded.Rejected), encoded.Prompt))
			return trainingdata.Example{ID: record.ID, Group: record.Group, Values: []trainingdata.Value{chosen, rejected}}, err
		})
	if err != nil {
		return nil, 0, trainingdata.StreamState{}, batchAuthority{}, err
	}
	defer materialized.Close()
	batcher, err := trainingdata.NewBatcher(stream, unitBatchPolicy)
	if err != nil {
		return nil, 0, trainingdata.StreamState{}, batchAuthority{}, err
	}
	if steps == 0 {
		steps = len(records)
	}
	batches := make([]trainingdata.PreferenceBatch, steps)
	for step := range batches {
		batch, err := batcher.Next(ctx)
		if err != nil {
			return nil, 0, trainingdata.StreamState{}, batchAuthority{}, err
		}
		batches[step], err = trainingdata.CompilePreferenceBatch(batch, trainingdata.TokenIDs)
		if err != nil {
			return nil, 0, trainingdata.StreamState{}, batchAuthority{}, err
		}
	}
	return batches, len(records), stream.Snapshot(), authority, nil
}

func parsePreferences(raw []byte, encode func(string) ([]int, error)) ([]preparedPreference, error) {
	if len(raw) == 0 || encode == nil {
		return nil, errors.New("training workflow: invalid preference dataset")
	}
	decoder := json.NewDecoder(bytes.NewReader(raw))
	decoder.DisallowUnknownFields()
	var result []preparedPreference
	for {
		var document preferenceDocument
		if err := decoder.Decode(&document); err != nil {
			if errors.Is(err, io.EOF) {
				break
			}
			return nil, fmt.Errorf("training workflow: decode preference: %w", err)
		}
		if document.ID == "" {
			return nil, errors.New("training workflow: preference requires id, prompt, chosen, and rejected")
		}
		encoded, err := encodePreference(encode, document)
		if err != nil {
			return nil, fmt.Errorf("preference %q: %w", document.ID, err)
		}
		result = append(result, preparedPreference{id: document.ID, group: document.Group, encoded: encoded})
	}
	if len(result) == 0 {
		return nil, errors.New("training workflow: preference dataset empty")
	}
	return result, nil
}

// encodePreference encodes a pair at its declared prompt boundary: both responses' encodings begin
// with exactly the prompt's tokens, and they differ, or the pair is declined with its reason.
func encodePreference(encode func(string) ([]int, error), document preferenceDocument) (encodedPreference, error) {
	prompt, whole, err := encodeAtPrompt(encode, document.Prompt, document.Chosen, document.Rejected)
	if err != nil {
		return encodedPreference{}, err
	}
	if slices.Equal(whole[0], whole[1]) {
		return encodedPreference{}, declined{declineCollapsed, "both responses encode to the same tokens"}
	}
	return encodedPreference{Chosen: whole[0], Rejected: whole[1], Prompt: len(prompt)}, nil
}

// declineReason names why a reader cannot read a record at its declared prompt boundary.
type declineReason string

const (
	// declineEmptyCompletion is a completion with no text: nothing follows the prompt to learn.
	declineEmptyCompletion declineReason = "empty-completion"
	// declinePromptBoundary is a prompt whose own tokens do not begin the encoding of the prompt
	// and its completion: a token spans the boundary (a merge, whitespace, a special token), so
	// no token can be said to be the completion's first.
	declinePromptBoundary declineReason = "prompt-boundary"
	// declineCollapsed is a pair whose two responses encode to the same tokens.
	declineCollapsed declineReason = "collapsed-responses"
)

// declined is a record a reader cannot read at its declared prompt boundary, with its reason.
type declined struct {
	reason declineReason
	detail string
}

// Error says what was declined and why.
func (record declined) Error() string {
	return "training workflow: " + record.detail + " (" + string(record.reason) + ")"
}

// encodeAtPrompt encodes the prompt alone and the prompt followed by each completion, the
// boundary every reader of prompted records keeps: each whole encoding must begin with exactly the
// prompt's tokens and go on past them, so the tokens after the prompt's are the completion's and
// only those are learned. A record that cannot keep it is declined (declined) with its reason.
func encodeAtPrompt(encode func(string) ([]int, error), prompt string, completions ...string) ([]int, [][]int, error) {
	if prompt == "" {
		return nil, nil, declined{declinePromptBoundary, "the record has no prompt"}
	}
	head, err := encode(prompt)
	if err != nil {
		return nil, nil, err
	}
	whole := make([][]int, len(completions))
	for index, completion := range completions {
		if completion == "" {
			return nil, nil, declined{declineEmptyCompletion, fmt.Sprintf("completion %d is empty", index+1)}
		}
		if whole[index], err = encode(prompt + completion); err != nil {
			return nil, nil, err
		}
		if len(head) == 0 || len(whole[index]) <= len(head) || !slices.Equal(whole[index][:len(head)], head) {
			return nil, nil, declined{declinePromptBoundary, fmt.Sprintf("the prompt's %d tokens do not begin the encoding of completion %d after it", len(head), index+1)}
		}
	}
	return head, whole, nil
}

// completionMask marks the tokens of a sequence of length tokens that follow its prompt's first
// prompt tokens: the ones a run learns.
func completionMask(length, prompt int) []bool {
	mask := make([]bool, length)
	for index := prompt; index < length; index++ {
		mask[index] = true
	}
	return mask
}

// recordStream materializes a dataset's prepared records through process
// under the processor processorName names and opens their stream at
// resume. A membership keeps only its records, the membership then being
// the split read; nil reads every record. The caller closes the dataset.
func recordStream(raw []byte, processorName string, records []trainingdata.RawRecord, membership *dataset.Membership, resume *trainingdata.StreamState, process trainingdata.Processor) (*trainingdata.Dataset, *trainingdata.Stream, batchAuthority, []trainingdata.RawRecord, error) {
	authority, processor, err := datasetAuthority(raw, processorName)
	if err != nil {
		return nil, nil, batchAuthority{}, nil, err
	}
	if membership != nil {
		if membership.Source != authority.Dataset {
			return nil, nil, batchAuthority{}, nil, errors.New("training workflow: membership splits another dataset")
		}
		records = slices.DeleteFunc(records, func(record trainingdata.RawRecord) bool {
			return !slices.ContainsFunc(membership.Records, func(member dataset.Record) bool { return member.ID == record.ID })
		})
		if len(records) != len(membership.Records) {
			return nil, nil, batchAuthority{}, nil, errors.New("training workflow: membership names records the dataset lacks")
		}
		authority.Split = membership.ID
	}
	materialized, err := trainingdata.MaterializeRecords(trainingdata.Authority{
		Dataset: authority.Dataset, Split: authority.Split, Processors: []artifact.ID{processor}, Signature: textSignature,
	}, processor, records, trainingdata.ProcessorBinding{
		Artifact: processor, Modalities: []recipecontract.Modality{recipecontract.ModalityText}, Process: process,
	})
	if err != nil {
		return nil, nil, batchAuthority{}, nil, err
	}
	stream, err := trainingdata.NewStream(materialized, resume)
	if err != nil {
		return nil, nil, batchAuthority{}, nil, errors.Join(err, materialized.Close())
	}
	return materialized, stream, authority, records, nil
}

// unpairedDocument is one line of an unpaired preference dataset: a prompt,
// one completion and its label, true for desirable, in TRL's unpaired
// layout, with the record's id and group.
type unpairedDocument struct {
	ID, Group, Prompt, Completion string
	Label                         *bool
}

// encodedUnpaired is an unpaired record's prompt and completion as tokens,
// the first Prompt of them the prompt's, and its label.
type encodedUnpaired struct {
	Tokens    []int `json:"tokens"`
	Prompt    int   `json:"prompt"`
	Desirable bool  `json:"desirable"`
}

// unpairedData is what a run reads of an unpaired dataset: its KTO
// microbatches, the updates one pass over its records takes, the stream
// state after the microbatches, the data authority, and how many of its
// records are desirable and undesirable.
type unpairedData struct {
	batches                []trainingdata.UnpairedBatch
	units                  int
	stream                 trainingdata.StreamState
	authority              batchAuthority
	desirable, undesirable int
}

// ktoMicrobatchExamples is how many unpaired completions one KTO update
// averages, and so how many mismatched pairs its KL estimate z0 averages.
// Two define z0; eight is a judgment between the estimate's spread, which
// narrows with more pairs, and the traces one update holds for its backward
// pass. A dataset with fewer records takes them all in each update.
const ktoMicrobatchExamples = 8

// unpairedProcessor names the processor that reads an unpaired preference
// dataset as labelled token sequences.
const unpairedProcessor = "preference-token-unpaired"

// unpairedBatchesResume reads the unpaired preference dataset raw as steps
// KTO microbatches, of ktoMicrobatchExamples records or of every record
// when it holds fewer; zero steps take one pass over the records. A
// membership keeps only its records, as preferenceBatchesResume does.
func unpairedBatchesResume(ctx context.Context, raw []byte, steps int, encode func(string) ([]int, error), resume *trainingdata.StreamState, membership *dataset.Membership) (unpairedData, error) {
	records, labels, err := parseUnpaired(raw, encode)
	if err != nil {
		return unpairedData{}, err
	}
	materialized, stream, authority, records, err := recordStream(raw, unpairedProcessor, records, membership, resume,
		func(_ context.Context, record trainingdata.RawRecord) (trainingdata.Example, error) {
			var encoded encodedUnpaired
			if err := json.Unmarshal(record.Data, &encoded); err != nil {
				return trainingdata.Example{}, err
			}
			role := trainingdata.RoleRejected
			if encoded.Desirable {
				role = trainingdata.RoleChosen
			}
			value, err := trainingdata.TokenValue(role, encoded.Tokens, completionMask(len(encoded.Tokens), encoded.Prompt))
			return trainingdata.Example{ID: record.ID, Group: record.Group, Values: []trainingdata.Value{value}}, err
		})
	if err != nil {
		return unpairedData{}, err
	}
	defer materialized.Close()
	microbatch := min(ktoMicrobatchExamples, len(records))
	batcher, err := trainingdata.NewBatcher(stream, trainingdata.BatchPolicy{Examples: microbatch, MicrobatchExamples: microbatch, DecodeWorkers: 1})
	if err != nil {
		return unpairedData{}, err
	}
	read := unpairedData{units: (len(records) + microbatch - 1) / microbatch, authority: authority}
	read.batches = make([]trainingdata.UnpairedBatch, cmp.Or(steps, read.units))
	for step := range read.batches {
		batch, err := batcher.Next(ctx)
		if err != nil {
			return unpairedData{}, err
		}
		if read.batches[step], err = trainingdata.CompileUnpairedBatch(batch, trainingdata.TokenIDs); err != nil {
			return unpairedData{}, err
		}
	}
	for _, record := range records {
		if labels[record.ID] {
			read.desirable++
		} else {
			read.undesirable++
		}
	}
	read.stream = stream.Snapshot()
	return read, nil
}

// parseUnpaired encodes each record of an unpaired preference dataset as
// its prompt and completion, requiring the prompt's own tokens to be an
// exact prefix of the whole, so the completion's tokens are exactly those
// after them, and returns the records and each record's label.
func parseUnpaired(raw []byte, encode func(string) ([]int, error)) ([]trainingdata.RawRecord, map[string]bool, error) {
	if len(raw) == 0 || encode == nil {
		return nil, nil, errors.New("training workflow: invalid unpaired preference dataset")
	}
	decoder := json.NewDecoder(bytes.NewReader(raw))
	decoder.DisallowUnknownFields()
	var result []trainingdata.RawRecord
	labels := map[string]bool{}
	for {
		var document unpairedDocument
		if err := decoder.Decode(&document); err != nil {
			if errors.Is(err, io.EOF) {
				break
			}
			return nil, nil, fmt.Errorf("training workflow: decode unpaired preference: %w", err)
		}
		if document.ID == "" || document.Label == nil {
			return nil, nil, errors.New("training workflow: unpaired preference requires id, prompt, completion, and label")
		}
		prompt, tokens, err := encodeAtPrompt(encode, document.Prompt, document.Completion)
		if err != nil {
			return nil, nil, fmt.Errorf("unpaired preference %q: %w", document.ID, err)
		}
		data, err := json.Marshal(encodedUnpaired{Tokens: tokens[0], Prompt: len(prompt), Desirable: *document.Label})
		if err != nil {
			return nil, nil, err
		}
		result = append(result, trainingdata.RawRecord{ID: document.ID, Group: document.Group, Data: data})
		labels[document.ID] = *document.Label
	}
	if len(result) == 0 {
		return nil, nil, errors.New("training workflow: unpaired preference dataset empty")
	}
	return result, labels, nil
}

// textProcessor names the processor that reads a dataset as UTF-8 text.
const textProcessor = "text-utf8"

func datasetAuthority(raw []byte, processorName string) (batchAuthority, artifact.ID, error) {
	dataset, err := artifact.IdentifyBytes(artifact.KindDataset, raw)
	if err != nil {
		return batchAuthority{}, artifact.ID{}, err
	}
	split, err := artifact.IdentifyBytes(artifact.KindDatasetShard, append([]byte("all\x00"), raw...))
	if err != nil {
		return batchAuthority{}, artifact.ID{}, err
	}
	processor, err := artifact.IdentifyBytes(artifact.KindProfile, []byte("overgo/training/"+processorName+"/v1"))
	return batchAuthority{Dataset: dataset, Split: split, Processor: processor}, processor, err
}

var (
	unitBatchPolicy = trainingdata.BatchPolicy{Examples: 1, MicrobatchExamples: 1, DecodeWorkers: 1}
	textSignature   = recipecontract.ModalitySignature{Inputs: []recipecontract.Modality{recipecontract.ModalityText}, Outputs: []recipecontract.Modality{recipecontract.ModalityText}}
)
