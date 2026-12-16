package embedding

import (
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
	"maps"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"

	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// referenceVectorsArchive holds, unchanged, the combine_sharegpt golden stage run's text vectors, their row index,
// the stage entries that decide which conversations are kept and which turns they hold, and the near-candidate pairs
// the reference found among them (docs/verification/test-data-origins.json says how it was made).
const (
	referenceVectorsArchive = "testdata/combine_sharegpt_vectors.tar.gz"
	referenceVectorsDigest  = "693c2c597293d9ced01243dfa5d3e30ddc6ba2237f15987ff7b760b5353f9c97"
	referenceStages         = "fixtures/golden/stages/"
)

// referenceVectorFiles is each member of the archive and the digest the reference's qualification pin names for it.
var referenceVectorFiles = map[string]string{
	referenceStages + "entries/000-ingest.jsonl.gz":             "80379a7f2af7c7230a782738edc4f1646fb14b252f9dfd4822b2f0b3a6dfad1d",
	referenceStages + "entries/002-clean.jsonl.gz":              "4dff7bc12544852e09a79cd638570935a208ed10c96c88df0f86353be9c64564",
	referenceStages + "entries/003-dedup-exact.jsonl.gz":        "1deca6547017b38962a2b9d82a9ba02d49cc263b2007e6c5f3d078c17c407408",
	referenceStages + "entries/006-near-candidates.jsonl.gz":    "3cc29e2080afff3fd1d4be84af8f698c4dda7b891d2b0144197b29308c67b369",
	referenceStages + "vectors/caches.jsonl.gz":                 "bceb90ffc51b6cafb9d1d520751876837f66b1e457e1f7da7e3f1634be04e08d",
	referenceStages + "vectors/files/text-d64eb8821e5d2f14.f32": "872fa7baccc0888938c9a5d7fb0082e729c97cbe09a08ed505d8873254c6b43b",
}

// The reference's near-candidates defaults (combine_sharegpt/dedup/candidates.py config_keys; the golden run's
// config.yaml sets none): neighbours per conversation, and the floors of the combined and the question-only searches.
const (
	referenceNeighbours     = 10
	referenceEmbeddingFloor = 0.75
	referenceQuestionFloor  = 0.9
)

// referenceRow is one row change of a stage entry file.
type referenceRow struct {
	Op    string          `json:"op"`
	Table string          `json:"table"`
	Row   json.RawMessage `json:"row"`
}

// referenceConversations is the golden run's kept conversations, in id order, as the reference's near-candidates
// stage reads them (combine_sharegpt/embed/conversation.py conversation_vectors and dedup/candidates.py combined).
//   - combined: the question and answer vectors side by side, divided by the square root of the sides present
//   - question: the question vectors of the conversations that have one, and their ids
//   - pairs: the near-candidate pairs with a vector measure, smaller id first, and that measure as written
type referenceConversations struct {
	space            VectorSpace
	ids              []string
	combined         map[string][]float32
	questionIDs      []string
	question         map[string][]float32
	pairs            map[[2]string]string
	vectorDimensions int
}

// readReferenceConversations reads the archive, holding it and each member to their digests.
func readReferenceConversations(t *testing.T) referenceConversations {
	t.Helper()
	root := testutil.ExtractTarGzip(t, referenceVectorsArchive, referenceVectorsDigest)
	files := map[string][]byte{}
	for name, want := range referenceVectorFiles {
		data := testcheck.Must(os.ReadFile(filepath.Join(root, filepath.FromSlash(name))))(t)
		if digest := sha256.Sum256(data); hex.EncodeToString(digest[:]) != want {
			t.Fatalf("the archive's %s digests to %x; the pin names %s", name, digest, want)
		}
		files[name] = data
	}
	rows := func(name string) []referenceRow {
		reader := testcheck.Must(gzip.NewReader(bytes.NewReader(files[referenceStages+name])))(t)
		var found []referenceRow
		for line := range bytes.Lines(testcheck.Must(io.ReadAll(reader))(t)) {
			var row referenceRow
			testcheck.NoError(t, json.Unmarshal(line, &row))
			found = append(found, row)
		}
		return found
	}

	// The vector file and its row index (combine_sharegpt/embed/file.py: raw little-endian float32 rows).
	var file struct {
		Model, Form, File string
		DocumentTemplate  string `json:"document_template"`
		Dimension         int
	}
	rowOf := map[string]int{}
	for _, row := range rows("vectors/caches.jsonl.gz") {
		switch row.Table {
		case "embedding_file":
			testcheck.NoError(t, json.Unmarshal(row.Row, &file))
		case "embedding_row":
			var entry struct {
				TextHash string `json:"text_hash"`
				Row      int
			}
			testcheck.NoError(t, json.Unmarshal(row.Row, &entry))
			rowOf[entry.TextHash] = entry.Row
		}
	}
	matrix := files[referenceStages+"vectors/files/"+file.File]
	vector := func(row int) []float64 {
		values := make([]float64, file.Dimension)
		for index := range values {
			offset := (row*file.Dimension + index) * 4
			values[index] = float64(math.Float32frombits(binary.LittleEndian.Uint32(matrix[offset:])))
		}
		return values
	}

	// The store after dedup-exact: each entry file is a set difference, an update a removal and an addition, so a
	// file's removals apply before its additions (store.py kept_turn_hashes reads the result).
	type message struct {
		ConvID   string `json:"conv_id"`
		Kind     string
		Role     string
		TextHash string `json:"text_hash"`
		TurnIdx  int    `json:"turn_idx"`
	}
	type conversation struct {
		ID       string
		DupOf    *string `json:"dup_of"`
		PrefixOf *string `json:"prefix_of"`
	}
	conversations := map[string]conversation{}
	messages := map[string]map[int]message{}
	cleaned := map[[2]string]string{}
	for _, name := range []string{"entries/000-ingest.jsonl.gz", "entries/002-clean.jsonl.gz", "entries/003-dedup-exact.jsonl.gz"} {
		changes := rows(name)
		removals := slices.DeleteFunc(slices.Clone(changes), func(change referenceRow) bool { return change.Op != "-" })
		additions := slices.DeleteFunc(changes, func(change referenceRow) bool { return change.Op == "-" })
		for _, change := range slices.Concat(removals, additions) {
			switch change.Table {
			case "conversation":
				var entry conversation
				testcheck.NoError(t, json.Unmarshal(change.Row, &entry))
				if change.Op == "-" {
					delete(conversations, entry.ID)
				} else {
					conversations[entry.ID] = entry
				}
			case "message":
				var entry message
				testcheck.NoError(t, json.Unmarshal(change.Row, &entry))
				if messages[entry.ConvID] == nil {
					messages[entry.ConvID] = map[int]message{}
				}
				messages[entry.ConvID][entry.TurnIdx] = entry
			case "clean_message":
				var entry message
				testcheck.NoError(t, json.Unmarshal(change.Row, &entry))
				cleaned[[2]string{entry.ConvID, strconv.Itoa(entry.TurnIdx)}] = entry.TextHash
			}
		}
	}

	// A side's vector is the normalized float64 mean of its turns' unit vectors, one turn as it is, stored as float32.
	side := func(rows []int) []float32 {
		mean := make([]float64, file.Dimension)
		for _, row := range rows {
			for index, value := range vector(row) {
				mean[index] += value
			}
		}
		var norm float64
		for index := range mean {
			mean[index] /= float64(len(rows))
			norm += mean[index] * mean[index]
		}
		values := make([]float32, file.Dimension)
		for index, value := range mean {
			if len(rows) == 1 {
				values[index] = float32(value)
			} else {
				values[index] = float32(value / math.Sqrt(norm))
			}
		}
		return values
	}
	reference := referenceConversations{
		space:    VectorSpace{Modality: "text", Model: file.Model, Template: file.Form + " " + file.DocumentTemplate, Dimensions: 2 * file.Dimension, Numerics: "question and answer means side by side, float32"},
		combined: map[string][]float32{}, question: map[string][]float32{}, pairs: map[[2]string]string{},
		vectorDimensions: file.Dimension,
	}
	for _, id := range slices.Sorted(maps.Keys(conversations)) {
		if kept := conversations[id]; kept.DupOf != nil || kept.PrefixOf != nil {
			continue
		}
		turns := map[string][]int{}
		for _, turn := range slices.Sorted(maps.Keys(messages[id])) {
			entry := messages[id][turn]
			if entry.Kind != "text" || (entry.Role != "user" && entry.Role != "assistant") {
				continue
			}
			hash, wasCleaned := cleaned[[2]string{id, strconv.Itoa(turn)}]
			if !wasCleaned {
				hash = entry.TextHash
			}
			row, stored := rowOf[hash]
			if !stored {
				t.Fatalf("conversation %s turn %d has no stored vector", id, turn)
			}
			turns[entry.Role] = append(turns[entry.Role], row)
		}
		if len(turns) == 0 {
			continue
		}
		combined := make([]float32, 2*file.Dimension)
		scale := float32(math.Sqrt(float64(len(turns))))
		for offset, role := range []string{"user", "assistant"} {
			if len(turns[role]) == 0 {
				continue
			}
			values := side(turns[role])
			for index, value := range values {
				combined[offset*file.Dimension+index] = value / scale
			}
			if role == "user" {
				reference.questionIDs = append(reference.questionIDs, id)
				reference.question[id] = values
			}
		}
		reference.ids = append(reference.ids, id)
		reference.combined[id] = combined
	}
	for _, row := range rows("entries/006-near-candidates.jsonl.gz") {
		var pair struct {
			A, B      string
			Embedding *string
		}
		testcheck.NoError(t, json.Unmarshal(row.Row, &pair))
		if row.Table == "near_candidate" && pair.Embedding != nil {
			reference.pairs[[2]string{pair.A, pair.B}] = *pair.Embedding
		}
	}
	return reference
}

// replayEmbedder answers from recorded vectors and counts its calls, refusing an input it holds none for.
type replayEmbedder struct {
	space   VectorSpace
	vectors map[string][]float32
	calls   *int
}

// EmbeddingSpace is the space the vectors were recorded in.
func (e replayEmbedder) EmbeddingSpace() VectorSpace { return e.space }

// EmbedBatch is the recorded vector of each input, in order.
func (e replayEmbedder) EmbedBatch(_ context.Context, inputs []string) ([][]float32, error) {
	*e.calls++
	vectors := make([][]float32, len(inputs))
	for index, input := range inputs {
		vector, recorded := e.vectors[input]
		if !recorded {
			return nil, errors.New("no recorded vector for " + input)
		}
		vectors[index] = vector
	}
	return vectors, nil
}

// shortEmbedder returns one vector fewer than it is sent.
type shortEmbedder struct{ replayEmbedder }

// EmbedBatch is the recorded vectors of all inputs but the last.
func (e shortEmbedder) EmbedBatch(ctx context.Context, inputs []string) ([][]float32, error) {
	vectors, err := e.replayEmbedder.EmbedBatch(ctx, inputs)
	return vectors[:len(vectors)-1], err
}

// lists is every member's neighbour list.
func lists(t *testing.T, index *EmbeddingIndex) [][]Neighbour {
	t.Helper()
	found := make([][]Neighbour, len(index.members))
	for position := range found {
		found[position] = testcheck.Must(index.Nearest(position))(t)
	}
	return found
}

// TestEmbeddingIndexRefusesIncompatibleVectorSpaces holds the embedding index to its space, its reuse and its search.
//   - an embedder of a space that differs in any one field, an incomplete batch, a vector of another width and a zero
//     vector are refused, each naming its cause, and leave the index as it was
//   - an input that occurs many times is embedded once and every occurrence keeps its position
//   - over the reference's pinned vectors, the combined and question-only searches find exactly the near-candidate
//     pairs the reference found, at its measures within their written precision and the rounding bound of the
//     float32 and float64 dot products, ties going to the earlier conversation
//   - a replay embeds nothing; a membership change embeds only inputs never seen, and rebuilds only the lists it
//     changes, each then equal bit for bit to a fresh index's
func TestEmbeddingIndexRefusesIncompatibleVectorSpaces(t *testing.T) {
	t.Parallel()
	reference := readReferenceConversations(t)
	calls := 0
	embedder := replayEmbedder{space: reference.space, vectors: reference.combined, calls: &calls}
	newIndex := func(neighbours int) *EmbeddingIndex {
		return testcheck.Must(NewEmbeddingIndex(reference.space, neighbours))(t)
	}

	// Refusals: each names its cause, and nothing is admitted.
	for field, change := range map[string]func(*VectorSpace){
		"modality":   func(s *VectorSpace) { s.Modality = "image" },
		"processor":  func(s *VectorSpace) { s.Processor = "another tokenizer" },
		"model":      func(s *VectorSpace) { s.Model = "another model" },
		"template":   func(s *VectorSpace) { s.Template = "query: {text}" },
		"dimensions": func(s *VectorSpace) { s.Dimensions /= 2 },
		"numerics":   func(s *VectorSpace) { s.Numerics = "int8" },
	} {
		other := embedder
		change(&other.space)
		index := newIndex(referenceNeighbours)
		if err := index.Admit(t.Context(), other, reference.ids); err == nil || !strings.Contains(err.Error(), field+" ") ||
			strings.Count(err.Error(), "not ") != 1 || index.work.calls != 0 || len(index.members) != 0 {
			t.Errorf("an embedder of another %s: %v, %d calls, %d members; want a refusal naming that field alone", field, err, index.work.calls, len(index.members))
		}
	}
	for cause, row := range map[string]struct {
		embedder VectorEmbedder
		vectors  map[string][]float32
	}{
		"an incomplete embedding batch: 2 vectors for 3 inputs": {shortEmbedder{embedder}, nil},
		"of input 1 of the batch: 256 values in a space of 512": {embedder, map[string][]float32{reference.ids[1]: reference.question[reference.questionIDs[0]]}},
		"of input 2 of the batch: a zero":                       {embedder, map[string][]float32{reference.ids[2]: make([]float32, reference.space.Dimensions)}},
	} {
		replay, ok := row.embedder.(replayEmbedder)
		if ok {
			replay.vectors = maps.Clone(reference.combined)
			maps.Copy(replay.vectors, row.vectors)
			row.embedder = replay
		}
		index := newIndex(referenceNeighbours)
		if err := index.Admit(t.Context(), row.embedder, reference.ids[:3]); err == nil || !strings.Contains(err.Error(), cause) ||
			len(index.stored) != 0 || len(index.members) != 0 {
			t.Errorf("Admit = %v with %d stored and %d members, want %q and nothing admitted", err, len(index.stored), len(index.members), cause)
		}
	}

	// Identical inputs: each distinct one is embedded once, every occurrence at its position.
	repeated := slices.Concat(reference.ids[:3], reference.ids[:3], reference.ids[1:2])
	calls = 0
	index := newIndex(referenceNeighbours)
	testcheck.NoError(t, index.Admit(t.Context(), embedder, repeated))
	if calls != 1 || index.work.computed != 3 || index.work.reused != 4 || index.work.bytesAvoided != 4*len(reference.ids[0]) ||
		!slices.Equal(index.members, repeated) {
		t.Errorf("repeated inputs: %d calls, %+v, members %d; want 1 call of 3 inputs and 4 occurrences reused in order", calls, index.work, len(index.members))
	}
	for position, input := range repeated {
		nearest := testcheck.Must(index.Nearest(position))(t)
		var twins []int
		for _, entry := range nearest {
			if repeated[entry.Position] == input {
				twins = append(twins, entry.Position)
			}
		}
		occurrences := 0
		for other, candidate := range repeated {
			if candidate == input && other != position {
				occurrences++
			}
		}
		if len(twins) != occurrences || !slices.IsSorted(twins) || (occurrences > 0 && repeated[nearest[0].Position] != input) {
			t.Errorf("position %d: its other occurrences are %v among its neighbours, want all %d of them first, in order", position, twins, occurrences)
		}
	}

	// The reference's pairs: a combined search over every conversation, a question-only search over those with a
	// question, each pair kept where one is among the other's nearest at or above the search's floor.
	calls = 0
	combinedIndex := newIndex(referenceNeighbours)
	testcheck.NoError(t, combinedIndex.Admit(t.Context(), embedder, reference.ids))
	questionSpace := reference.space
	questionSpace.Dimensions = reference.vectorDimensions
	questionIndex := testcheck.Must(NewEmbeddingIndex(questionSpace, referenceNeighbours))(t)
	testcheck.NoError(t, questionIndex.Admit(t.Context(), replayEmbedder{space: questionSpace, vectors: reference.question, calls: &calls}, reference.questionIDs))
	found := map[[2]string]float64{}
	scored := map[[2]string]float64{}
	ties := 0
	for _, search := range []struct {
		index *EmbeddingIndex
		floor float64
	}{{combinedIndex, referenceEmbeddingFloor}, {questionIndex, referenceQuestionFloor}} {
		for position, nearest := range lists(t, search.index) {
			for rank, entry := range nearest {
				pair := [2]string{search.index.members[position], search.index.members[entry.Position]}
				slices.Sort(pair[:])
				if search.index == combinedIndex {
					scored[pair] = entry.Score
				}
				if entry.Score >= search.floor {
					found[pair] = entry.Score
				}
				if rank > 0 && nearest[rank-1].Score == entry.Score {
					ties++
					if nearest[rank-1].Position > entry.Position {
						t.Errorf("%s: equal scores at positions %d then %d, want the earlier first", pair[0], nearest[rank-1].Position, entry.Position)
					}
				}
			}
		}
	}
	if calls != 2 || ties == 0 {
		t.Errorf("the reference's searches took %d embedder calls and met %d ties, want 2 and some", calls, ties)
	}
	if missing, extra := slices.Collect(maps.Keys(reference.pairs)), slices.Collect(maps.Keys(found)); len(found) != len(reference.pairs) ||
		slices.ContainsFunc(missing, func(pair [2]string) bool { _, ok := found[pair]; return !ok }) ||
		slices.ContainsFunc(extra, func(pair [2]string) bool { _, ok := reference.pairs[pair]; return !ok }) {
		t.Fatalf("found %d vector pairs, the reference %d, and they differ", len(found), len(reference.pairs))
	}
	// A measure the reference writes to 6 places of a float32 dot product of unit vectors: ours is the float64 cosine
	// of the same float32 vectors. They differ by at most half the written precision plus the roundings of both dot
	// products over the combined width, and of the two norms ours divides by.
	checked := 0
	for pair, written := range reference.pairs {
		score, inList := scored[pair]
		if !inList {
			continue
		}
		_, decimals, _ := strings.Cut(written, ".")
		want := testcheck.Must(strconv.ParseFloat(written, 64))(t)
		width := reference.space.Dimensions
		bound := math.Pow10(-len(decimals))/2 + testcheck.MixedRoundingBound(width+2, 2*width+2, 1)
		if math.Abs(score-want) > bound {
			t.Errorf("%s ~ %s: %v, the reference writes %s; |difference| exceeds %g", pair[0], pair[1], score, written, bound)
		}
		checked++
	}
	if checked == 0 {
		t.Fatal("no reference measure was compared")
	}
	t.Logf("pairs=%d ties=%d measures_compared=%d combined_work=%+v question_work=%+v", len(found), ties, checked, combinedIndex.work, questionIndex.work)

	// A replay embeds nothing and keeps every list.
	before := combinedIndex.work
	members := slices.Clone(reference.ids)
	testcheck.NoError(t, combinedIndex.Admit(t.Context(), embedder, members))
	lists(t, combinedIndex)
	sent := 0
	for _, id := range members {
		sent += len(id)
	}
	if replay := combinedIndex.work; replay.calls != before.calls || replay.reused-before.reused != len(members) ||
		replay.bytesAvoided-before.bytesAvoided != sent || replay.rebuilt != before.rebuilt || replay.scored != before.scored {
		t.Errorf("a replay did %+v after %+v, want no call, no score and no list rebuilt, and %d occurrences and %d bytes avoided", replay, before, len(members), sent)
	}

	// Membership changes: in the first the first conversation leaves and the last, never seen, joins; the second
	// restores the first membership, whose vectors are all stored.
	first, second := reference.ids[:len(reference.ids)-1], reference.ids[1:]
	calls = 0
	changing := newIndex(referenceNeighbours)
	testcheck.NoError(t, changing.Admit(t.Context(), embedder, first))
	for step, membership := range [][]string{second, first} {
		old := changing.members
		oldLists := lists(t, changing)
		work := changing.work
		testcheck.NoError(t, changing.Admit(t.Context(), embedder, membership))
		fresh := newIndex(referenceNeighbours)
		testcheck.NoError(t, fresh.Admit(t.Context(), replayEmbedder{space: reference.space, vectors: reference.combined, calls: new(int)}, membership))
		want := lists(t, fresh)
		got := lists(t, changing)
		positionOf := map[string]int{}
		for position, id := range membership {
			positionOf[id] = position
		}
		joined := slices.DeleteFunc(slices.Clone(membership), func(id string) bool { return slices.Contains(old, id) })
		affected := 0
		for position, id := range membership {
			if !slices.Contains(old, id) {
				affected++
				continue
			}
			was := oldLists[slices.Index(old, id)]
			changed := len(was) != len(want[position]) || slices.ContainsFunc(was, func(entry Neighbour) bool {
				_, stays := positionOf[old[entry.Position]]
				return !stays
			}) || slices.ContainsFunc(want[position], func(entry Neighbour) bool { return slices.Contains(joined, membership[entry.Position]) })
			if changed {
				affected++
			}
		}
		for position := range want {
			if fmt.Sprint(neighbourBits(got[position])) != fmt.Sprint(neighbourBits(want[position])) {
				t.Errorf("change %d: %s's list differs from a fresh index's", step, membership[position])
			}
		}
		newInputs := len(joined)
		if step == 1 {
			newInputs = 0
		}
		t.Logf("change %d: rebuilt=%d of %d lists, computed=%d, scored=%d", step, changing.work.rebuilt-work.rebuilt, len(membership),
			changing.work.computed-work.computed, changing.work.scored-work.scored)
		if rebuilt := changing.work.rebuilt - work.rebuilt; rebuilt != affected || affected == 0 || affected == len(membership) ||
			changing.work.computed-work.computed != newInputs {
			t.Errorf("change %d rebuilt %d lists and embedded %d inputs; want the %d of %d lists it changes and the %d inputs never seen",
				step, rebuilt, changing.work.computed-work.computed, affected, len(membership), newInputs)
		}
	}
	if calls != 2 {
		t.Errorf("the changes took %d embedder calls, want 2: the first membership and the conversation never seen", calls)
	}
}

// neighbourBits is a list with each score as its bits.
func neighbourBits(list []Neighbour) [][2]uint64 {
	bits := make([][2]uint64, len(list))
	for index, entry := range list {
		bits[index] = [2]uint64{uint64(entry.Position), math.Float64bits(entry.Score)}
	}
	return bits
}
