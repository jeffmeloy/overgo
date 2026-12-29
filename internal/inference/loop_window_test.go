package inference

import (
	"maps"
	"testing"

	"overgo/internal/tokenizer"
)

// A draft is a deterministic guess. Only the target draws, in output
// order, through the first mismatch or the bonus after the last match.
// Rows after a mismatch are conditional on the wrong history.
func loopWindow(ids, guesses []tokenizer.TokenID, draw func(int) tokenizer.TokenID) []tokenizer.TokenID {
	for i := 0; ; i++ {
		id := draw(i)
		ids = append(ids, id)
		if i == len(guesses) || guesses[i] != id {
			return ids
		}
	}
}

func TestSelfSpeculationKeepsTheSampledDistribution(t *testing.T) {
	// A binary target repeats its previous token with probability 3/4.
	// Enumerate every stream of four-way draws. The independent oracle
	// multiplies transition masses for each complete output string.
	const n = 6
	type sequence [n]tokenizer.TokenID
	want := map[sequence]int{}
	for bits := range 1 << n {
		var out sequence
		mass, previous := 1, tokenizer.TokenID(0)
		for i := range out {
			out[i] = tokenizer.TokenID(bits >> i & 1)
			if out[i] == previous {
				mass *= 3
			}
			previous = out[i]
		}
		want[out] = mass
	}
	for width := 1; width < q8InputSpanColumnsWindow; width++ {
		got := map[sequence]int{}
		for tape := range 1 << (2 * n) {
			var buf sequence
			ids := buf[:0]
			used := 0
			for len(ids) < n {
				previous := tokenizer.TokenID(0)
				if len(ids) > 0 {
					previous = ids[len(ids)-1]
				}
				var guesses sequence
				for i := range guesses {
					guesses[i] = previous ^ tokenizer.TokenID((i+1)%2)
				}
				ids = loopWindow(ids, guesses[:min(width, n-len(ids)-1)], func(i int) tokenizer.TokenID {
					parent := previous
					if i > 0 {
						parent = guesses[i-1]
					}
					draw := tape >> (2 * used) & 3
					used++
					if draw == 0 {
						return parent ^ 1
					}
					return parent
				})
			}
			if used != n {
				t.Fatal("extra target draw", used)
			}
			got[sequence(ids)]++
		}
		if !maps.Equal(got, want) {
			t.Fatalf("width %d: changed joint distribution", width)
		}
	}
}
