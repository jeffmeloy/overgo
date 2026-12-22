package plan

import (
	"fmt"
	"slices"
)

// checkIndices rejects incomplete scope before a reader can drop an input
// or a writer can reuse its missing index for another value.
func checkIndices(key string, indices []int, size int) error {
	for _, index := range indices {
		if index < 0 || index >= size {
			return fmt.Errorf("%s: evidence index %d outside table of size %d", key, index, size)
		}
	}
	return nil
}

// recordTable keeps a record's values once each in its table *values, which the record's entries name by their index
// in it: test_reach.json's function keys and test_passes.json's reads (SQA-761). It answers a value's index, keeping
// the value at the table's end where the table does not hold it yet.
func recordTable[T comparable](values *[]T) func(value T) int {
	var held map[T]int
	return func(value T) int {
		if held == nil {
			held = make(map[T]int, len(*values))
			for index, kept := range *values {
				held[kept] = index
			}
		}
		index, kept := held[value]
		if !kept {
			index = len(*values)
			*values = append(*values, value)
			held[value] = index
		}
		return index
	}
}

// compactTable drops from a record's table values each value no entry of records names by the indices named reads of it, keeping
// the rest in their order and each entry's indices into them, an entry that names none as it was; it says whether it
// dropped any. The table of function keys had kept the functions of every deleted test's reach and of none, 349 of the
// live 10,116 on 2026-12-10 (SQA-749), and the table of reads would keep every digest a path had before it changed.
func compactTable[T, E any](values []T, named func(E) []int, records ...map[string]E) ([]T, bool) {
	used := make([]bool, len(values))
	for _, entries := range records {
		for _, entry := range entries {
			for _, index := range named(entry) {
				used[index] = true
			}
		}
	}
	if !slices.Contains(used, false) {
		return values, false
	}
	moved, kept := make([]int, len(values)), make([]T, 0, len(values))
	for index, value := range values {
		if used[index] {
			moved[index] = len(kept)
			kept = append(kept, value)
		}
	}
	for _, entries := range records {
		for _, entry := range entries {
			indices := named(entry)
			for i, index := range indices {
				indices[i] = moved[index]
			}
		}
	}
	return kept, true
}
