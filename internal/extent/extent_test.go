package extent

import "testing"

// TestEachExtentCountsWhatItNames binds each extent to what its comment states: the first position is the index a
// slice gives its first element, one element is a singleton's length and leaves an extent it multiplies unchanged,
// and two and three elements are a pair's and a triple's lengths, a matrix's and a volume's ranks.
func TestEachExtentCountsWhatItNames(t *testing.T) {
	t.Parallel()
	first := []string{"first", "second"}
	matrix, volume := [][]int{{0}}, [][][]int{{{0}}}
	if first[FirstOffset] != "first" {
		t.Errorf("FirstOffset %d gives %q, not the first element", FirstOffset, first[FirstOffset])
	}
	if extent := len(first); SingletonExtent != len([...]string{"one"}) || extent*SingletonExtent != extent {
		t.Errorf("SingletonExtent %d is no one-element length or no multiplicative identity", SingletonExtent)
	}
	if PairedExtent != len([...]string{"one", "two"}) || PairedExtent != len([]int{len(matrix), len(matrix[0])}) {
		t.Errorf("PairedExtent %d is no pair's length or no matrix's rank", PairedExtent)
	}
	if TripleExtent != len([...]string{"one", "two", "three"}) || TripleExtent != len([]int{len(volume), len(volume[0]), len(volume[0][0])}) {
		t.Errorf("TripleExtent %d is no triple's length or no volume's rank", TripleExtent)
	}
}
