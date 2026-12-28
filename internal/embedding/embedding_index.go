// Package embedding indexes vectors and finds exact neighbours within one declared vector space.
package embedding

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"math"
	"slices"
	"strings"
)

// VectorSpace is everything a vector was computed under. Two vectors compare only when every field is equal, so an
// index holds one space and every vector it admits comes from an embedder of that space.
type VectorSpace struct {
	// Modality is what the input is: text, image or audio.
	Modality string
	// Processor names what turns the input into the model's input: a tokenizer, or an image processor's recipe.
	Processor string
	// Model names the weights, by content identity.
	Model string
	// Template is how an input is rendered before it is embedded, empty for an input taken as it is.
	Template string
	// Dimensions is the length of every vector.
	Dimensions int
	// Numerics is the numerical policy: pooling, normalization and the precision the vector is stored in.
	Numerics string
}

// differences names each field of space that other does not share, with both values.
func (space VectorSpace) differences(other VectorSpace) []string {
	var differ []string
	for _, field := range []struct {
		name        string
		mine, other string
	}{
		{"modality", space.Modality, other.Modality},
		{"processor", space.Processor, other.Processor},
		{"model", space.Model, other.Model},
		{"template", space.Template, other.Template},
		{"dimensions", fmt.Sprint(space.Dimensions), fmt.Sprint(other.Dimensions)},
		{"numerics", space.Numerics, other.Numerics},
	} {
		if field.mine != field.other {
			differ = append(differ, fmt.Sprintf("%s %q, not %q", field.name, field.other, field.mine))
		}
	}
	return differ
}

// VectorEmbedder computes vectors of one space.
type VectorEmbedder interface {
	// EmbeddingSpace is the space of every vector EmbedBatch returns.
	EmbeddingSpace() VectorSpace
	// EmbedBatch returns one vector for each rendered input, in the inputs' order.
	EmbedBatch(ctx context.Context, inputs []string) ([][]float32, error)
}

// Neighbour is one member near another: its position in the membership and its cosine similarity.
type Neighbour struct {
	Position int
	Score    float64
}

// storedVector is one admitted vector and its float64 Euclidean norm.
type storedVector struct {
	values []float32
	norm   float64
}

// embeddingWork counts what an index did and what it avoided, as stable counts.
//   - calls: embedder calls; computed: inputs sent to them
//   - reused: input occurrences served from a stored vector or from an identical input of the same call
//   - bytesAvoided: the rendered bytes of the reused occurrences, which were not sent
//   - scored: cosine similarities computed; rebuilt: neighbour lists computed
type embeddingWork struct {
	calls, computed, reused, scored, rebuilt int
	bytesAvoided                             int
}

// EmbeddingIndex is the members of one vector space, in order, and their exact nearest neighbours.
//   - a vector is keyed by its rendered input within the index's space, and is kept when its input leaves the
//     membership, so an input that returns is not embedded again
//   - a neighbour list is ranked by cosine similarity computed in float64 in the vectors' order, ties going to the
//     earlier position: the reference's rule (combine_sharegpt/embed/embed.py top and dedup/candidates.py
//     nearest_pairs rank by a stable sort, ties by index)
//   - a membership change keeps the lists it cannot change and rebuilds the others when they are asked for
type EmbeddingIndex struct {
	space      VectorSpace
	neighbours int
	stored     map[string]storedVector
	members    []string
	lists      [][]Neighbour
	work       embeddingWork
}

// NewEmbeddingIndex is an empty index of space whose lists hold up to neighbours members each.
func NewEmbeddingIndex(space VectorSpace, neighbours int) (*EmbeddingIndex, error) {
	if space.Dimensions < 1 || neighbours < 1 {
		return nil, fmt.Errorf("embedding: an embedding index needs vectors of at least one dimension and lists of at least one neighbour, not %d and %d", space.Dimensions, neighbours)
	}
	return &EmbeddingIndex{space: space, neighbours: neighbours, stored: map[string]storedVector{}}, nil
}

// Admit makes inputs the membership, every occurrence at its position. The distinct inputs the index holds no
// vector for are embedded in one call, each once; nothing is admitted unless the embedder is of the index's space
// and returns one finite, non-zero vector of the space's dimensions for each input it was sent.
func (x *EmbeddingIndex) Admit(ctx context.Context, embedder VectorEmbedder, inputs []string) error {
	if differ := x.space.differences(embedder.EmbeddingSpace()); len(differ) > 0 {
		return fmt.Errorf("embedding: an embedder of another vector space: %s", strings.Join(differ, "; "))
	}
	var missing []string
	sent := map[string]bool{}
	for _, input := range inputs {
		if _, stored := x.stored[input]; stored || sent[input] {
			x.work.reused++
			x.work.bytesAvoided += len(input)
			continue
		}
		sent[input] = true
		missing = append(missing, input)
	}
	if len(missing) > 0 {
		vectors, err := embedder.EmbedBatch(ctx, missing)
		x.work.calls++
		x.work.computed += len(missing)
		if err != nil {
			return err
		}
		if len(vectors) != len(missing) {
			return fmt.Errorf("embedding: an incomplete embedding batch: %d vectors for %d inputs", len(vectors), len(missing))
		}
		admitted := make([]storedVector, len(vectors))
		for index, vector := range vectors {
			if admitted[index], err = x.storable(vector); err != nil {
				return fmt.Errorf("embedding: the vector of input %d of the batch: %w", index, err)
			}
		}
		for index, input := range missing {
			x.stored[input] = admitted[index]
		}
	}
	x.lists = x.keptLists(inputs)
	x.members = slices.Clone(inputs)
	return nil
}

// storable is vector as the index stores it, or why the index's space has no place for it.
func (x *EmbeddingIndex) storable(vector []float32) (storedVector, error) {
	if len(vector) != x.space.Dimensions {
		return storedVector{}, fmt.Errorf("%d values in a space of %d dimensions", len(vector), x.space.Dimensions)
	}
	var sum float64
	for _, value := range vector {
		sum += float64(value) * float64(value)
	}
	if norm := math.Sqrt(sum); norm > 0 && !math.IsInf(norm, 0) && !math.IsNaN(norm) {
		return storedVector{values: slices.Clone(vector), norm: norm}, nil
	}
	return storedVector{}, errors.New("a zero or non-finite vector has no direction")
}

// keptLists is, for each position of the new membership, the list of the member it was before when the change
// cannot alter it, with positions renumbered, and nil where it must be rebuilt. The k-th occurrence of an input stays
// the k-th occurrence. A list is rebuilt when it names a member that left, when it is shorter than the new membership
// allows, or when a member that joined ranks above its last entry; every list is rebuilt when members that stay
// change their order, which ties follow.
func (x *EmbeddingIndex) keptLists(inputs []string) [][]Neighbour {
	lists := make([][]Neighbour, len(inputs))
	newPosition := make([]int, len(x.members))
	occurrences := map[string][]int{}
	for position, input := range inputs {
		occurrences[input] = append(occurrences[input], position)
	}
	joined := make([]bool, len(inputs))
	for position := range joined {
		joined[position] = true
	}
	seen := map[string]int{}
	last := -1
	for position, input := range x.members {
		newPosition[position] = -1
		if found := occurrences[input]; seen[input] < len(found) {
			newPosition[position] = found[seen[input]]
			joined[newPosition[position]] = false
			if newPosition[position] < last {
				return lists
			}
			last = newPosition[position]
		}
		seen[input]++
	}
	width := min(x.neighbours, len(inputs)-1)
	for old, list := range x.lists {
		position := newPosition[old]
		if position < 0 || list == nil || len(list) < width {
			continue
		}
		kept := make([]Neighbour, len(list))
		for index, entry := range list {
			kept[index] = Neighbour{Position: newPosition[entry.Position], Score: entry.Score}
		}
		if slices.ContainsFunc(kept, func(entry Neighbour) bool { return entry.Position < 0 }) {
			continue
		}
		outranked := false
		for other := range inputs {
			if joined[other] && other != position {
				candidate := Neighbour{Position: other, Score: x.cosine(inputs[position], inputs[other])}
				if outranked = RankNeighbours(candidate, kept[len(kept)-1]) < 0; outranked {
					break
				}
			}
		}
		if !outranked {
			lists[position] = kept[:width]
		}
	}
	return lists
}

// RankNeighbours orders the nearer first, and of equal scores the earlier position.
func RankNeighbours(a, b Neighbour) int {
	return RankScores(a.Score, b.Score, a.Position, b.Position)
}

// RankScores orders higher scores first, breaking ties by the source key.
func RankScores[K cmp.Ordered](a, b float64, left, right K) int {
	return cmp.Or(cmp.Compare(b, a), cmp.Compare(left, right))
}

// cosine is the cosine similarity of two stored inputs: their float64 dot product in the vectors' order over the
// product of their norms.
func (x *EmbeddingIndex) cosine(a, b string) float64 {
	x.work.scored++
	left, right := x.stored[a], x.stored[b]
	var dot float64
	for index, value := range left.values {
		dot += float64(value) * float64(right.values[index])
	}
	return dot / (left.norm * right.norm)
}

// Nearest is the member at position's nearest other members, nearest first, as many as the index's lists hold or
// the membership has.
func (x *EmbeddingIndex) Nearest(position int) ([]Neighbour, error) {
	if position < 0 || position >= len(x.members) {
		return nil, fmt.Errorf("embedding: position %d of a membership of %d", position, len(x.members))
	}
	if x.lists[position] == nil {
		x.work.rebuilt++
		candidates := make([]Neighbour, 0, len(x.members)-1)
		for other, input := range x.members {
			if other != position {
				candidates = append(candidates, Neighbour{Position: other, Score: x.cosine(x.members[position], input)})
			}
		}
		slices.SortFunc(candidates, RankNeighbours)
		x.lists[position] = candidates[:min(x.neighbours, len(candidates))]
	}
	return slices.Clone(x.lists[position]), nil
}
