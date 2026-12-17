package curation

import (
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"math"
	"slices"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/checked"
	"overgo/internal/dataset"
)

const embeddingsPath = "/v1/embeddings"

// nearTurn is a kept conversation's turn as the near stages read it (store.py cleaned_turns and kept_turn_hashes):
// its role, kind, cleaned text and that text's hash, and a tool call's name and payload.
type nearTurn struct {
	role, kind, text, textHash    string
	toolName, toolCallID, payload *string
}

// nearConversation is a kept conversation: its id, its primary source's priority and its cleaned turns in order.
type nearConversation struct {
	system   *string
	source   string
	id       string
	priority int64
	turns    []nearTurn
}

// textTurns are the conversation's text turns of role, in order.
func (conversation nearConversation) textTurns(role string) []nearTurn {
	var found []nearTurn
	for _, turn := range conversation.turns {
		if turn.kind == dataset.TurnText && turn.role == role {
			found = append(found, turn)
		}
	}
	return found
}

// nearVectorIdentity is the stored text vectors' identity (embed/embed.py VectorIdentity, the embedding_file row) and
// the search identity's other parts (SearchIdentity): the vector key names what the vectors are, the search key binds
// them into a stage's input hash (embed/stage.py vector_binding).
type nearVectorIdentity struct {
	model, form, documentTemplate, documentInstruction string
	dimension, chunkBytes                              int
	queryTemplate, instruction, precision              string
}

// canonicalDigest is the SHA-256 of a value's canonical JSON (canon.py sha256_hex of canonical_json).
func canonicalDigest(value any) (string, error) {
	encoded, err := artifact.EncodeRecordJSON(value)
	if err != nil {
		return "", err
	}
	return artifact.SHA256Hex(encoded.Bytes()), nil
}

// nearRun is one run's state when its near stages start: the kept conversations, their stored turn vectors, the lexical
// index term-df built over them, the recorded model calls, and the models and identity of its roles.
type nearRun struct {
	feedback         *FeedbackPolicy
	fitRecords       []dataset.Record
	systemVariant    string
	phraseVectors    *conversationVectors
	imageGroups      map[string]string
	conversations    map[string]nearConversation
	vectors          map[string][]float32
	identity         nearVectorIdentity
	lexical          *lexicalIndex
	calls            *nearCalls
	embedder         string
	judge            string
	rewriter, scorer string
	batchSize        int
}

// keptIDs are the kept conversations' ids in order (store.py kept_conversations).
func (run *nearRun) keptIDs() []string { return slices.Sorted(maps.Keys(run.conversations)) }

// turnVectors are the stored vectors of a conversation's text turns of role, in order (verify.py PairReader.vectors).
func (run *nearRun) turnVectors(id, role string) [][]float32 {
	var vectors [][]float32
	for _, turn := range run.conversations[id].textTurns(role) {
		vectors = append(vectors, run.vectors[turn.textHash])
	}
	return vectors
}

// meanDirection is the normalized float64 mean of unit vectors, one vector as it is, stored as float32
// (embed/conversation.py mean_direction).
func meanDirection(vectors [][]float32) []float32 {
	if len(vectors) == 1 {
		return slices.Clone(vectors[0])
	}
	mean := make([]float64, len(vectors[0]))
	for _, vector := range vectors {
		for index, value := range vector {
			mean[index] += float64(value)
		}
	}
	var norm float64
	for index := range mean {
		mean[index] /= float64(len(vectors))
		norm += mean[index] * mean[index]
	}
	norm = math.Sqrt(norm)
	values := make([]float32, len(mean))
	for index, value := range mean {
		values[index] = float32(value / norm)
	}
	return values
}

func (run *nearRun) conversationVectors() conversationVectors {
	vectors := conversationVectors{position: map[string]int{}}
	for _, id := range run.keptIDs() {
		questions, answers := run.turnVectors(id, dataset.RoleUser), run.turnVectors(id, dataset.RoleAssistant)
		if len(questions)+len(answers) == 0 {
			continue
		}
		vectors.position[id] = len(vectors.ids)
		vectors.ids = append(vectors.ids, id)
		var question, answer []float32
		if len(questions) > 0 {
			question = meanDirection(questions)
		}
		if len(answers) > 0 {
			answer = meanDirection(answers)
		}
		vectors.question = append(vectors.question, question)
		vectors.answer = append(vectors.answer, answer)
	}
	return vectors
}

// nearCalls are a run's recorded model calls (model/record.py model_call rows) by call key. A call no row records is
// refused, as the reference's replay refuses it (CallBook.get in replay mode), and every key asked is counted.
type nearCalls struct {
	responses map[string]string
	asked     map[string]int
}

// errUnrecordedCall is a call the recording does not hold.
var errUnrecordedCall = errors.New("the call was never recorded")

// post is the recorded response to a request.
func (calls *nearCalls) post(model, path string, request map[string]any) (string, error) {
	_, response, err := calls.recorded(model, path, request)
	return response, err
}

func (calls *nearCalls) recorded(model, path string, request map[string]any) (string, string, error) {
	key, err := canonicalDigest(map[string]any{"model": model, "path": path, "request": request})
	if err != nil {
		return "", "", err
	}
	response, recorded := calls.responses[key]
	if !recorded {
		return "", "", fmt.Errorf("%s %s call %.12s: %w", model, path, key, errUnrecordedCall)
	}
	calls.asked[key]++
	return key, response, nil
}

// embedTexts renders documents or queries with the role's template (embed/embed.py). Each batch returns vectors cut to the
// identity's dimension and renormalized (truncate).
func (run *nearRun) embedTexts(texts []string, template string) ([][]float32, error) {
	var vectors [][]float32
	for first := 0; first < len(texts); first += run.batchSize {
		batch := texts[first:min(first+run.batchSize, len(texts))]
		inputs := make([]any, len(batch))
		for index, text := range batch {
			inputs[index] = strings.ReplaceAll(template, "{text}", text)
		}
		response, err := run.calls.post(run.embedder, embeddingsPath, map[string]any{"input": inputs})
		if err != nil {
			return nil, err
		}
		var body struct {
			Data []struct {
				Index     *int      `json:"index"`
				Embedding []float64 `json:"embedding"`
			} `json:"data"`
		}
		if err := json.Unmarshal([]byte(response), &body); err != nil {
			return nil, err
		}
		if len(body.Data) != len(batch) {
			return nil, fmt.Errorf("embedding-count: %d vectors for %d inputs", len(body.Data), len(batch))
		}
		ordered := make([][]float32, len(batch))
		for _, item := range body.Data {
			if item.Index == nil || *item.Index < 0 || *item.Index >= len(batch) || ordered[*item.Index] != nil {
				return nil, errors.New("dataset: missing, duplicate or invalid embedding index")
			}
			if len(item.Embedding) < run.identity.dimension {
				return nil, fmt.Errorf("the model returned %d values, fewer than dimension %d", len(item.Embedding), run.identity.dimension)
			}
			cut := item.Embedding[:run.identity.dimension]
			var norm float64
			for _, value := range cut {
				norm += value * value
			}
			if !checked.PositiveFinite64(norm) {
				return nil, errors.New("dataset: invalid embedding norm")
			}
			norm = math.Sqrt(norm)
			vector := make([]float32, len(cut))
			for index, value := range cut {
				vector[index] = float32(value / norm)
			}
			ordered[*item.Index] = vector
		}
		vectors = append(vectors, ordered...)
	}
	return vectors, nil
}
