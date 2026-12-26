package main

import (
	"encoding/json"
	"fmt"
	"hash/fnv"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/tabularicl"
	"overgo/internal/testcheck"
)

const (
	// tabfmContextRows and tabfmQueryRows shape each request: the rows whose
	// classes the head reads, then the rows it answers.
	tabfmContextRows = 8
	tabfmQueryRows   = 4
)

// tabfmRequests keeps the original split: registerSplit alternated the
// eight hash pools, so the low bit alone decides held-out vs training.
// A rotation can share context only with others in its own sign group.
func tabfmRequests(t *testing.T, directory string) ([]tabularicl.Request, []string) {
	t.Helper()
	type row struct {
		features []float32
		label    float32
	}
	var sides [2][]row
	seen := map[string]bool{}
	var table tabularicl.Request
	for _, file := range testcheck.Must(filepath.Glob(filepath.Join(directory, "*.json")))(t) {
		var read tabularicl.Request
		testcheck.NoError(t, json.Unmarshal(testcheck.Must(os.ReadFile(file))(t), &read))
		if table.Cols == 0 {
			table = read
		}
		if read.Cols != table.Cols || !slices.Equal(read.CatCols, table.CatCols) {
			t.Fatalf("%s holds %d columns, categorical %v, where the table's first request held %d, %v", file, read.Cols, read.CatCols, table.Cols, table.CatCols)
		}
		for index := range read.Rows {
			features := read.X[index*read.Cols : (index+1)*read.Cols]
			key := fmt.Sprint(features)
			if seen[key] {
				continue
			}
			seen[key] = true
			hash := fnv.New32a()
			hash.Write([]byte(key))
			side := hash.Sum32() % 2
			sides[side] = append(sides[side], row{features: features, label: read.Y[index]})
		}
	}
	rowsPerRequest := tabfmContextRows + tabfmQueryRows
	var tables []tabularicl.Request
	var groups []string
	// Alternate disjoint blocks from each side in registerSplit order. Use
	// as many pairs as fit a complete request on both sides. Distribute
	// whole query batches across blocks. On each side the last incomplete
	// batch supplies context only, so no query is scored twice.
	pairs := min(len(sides[0]), len(sides[1])) / rowsPerRequest
	if pairs == 0 {
		t.Fatal("both sides must have at least one complete request")
	}
	for pair := range pairs {
		for side, rows := range sides {
			batches := len(rows) / tabfmQueryRows
			first := pair * batches / pairs * tabfmQueryRows
			last := (pair + 1) * batches / pairs * tabfmQueryRows
			if pair+1 == pairs {
				last = len(rows)
			}
			members := rows[first:last]
			group := fmt.Sprintf("block-%d-%d", pair, side)
			for query := 0; query+tabfmQueryRows <= len(members); query += tabfmQueryRows {
				request := tabularicl.Request{
					Task: tabularicl.TaskClassification, Rows: rowsPerRequest, Cols: table.Cols, TrainRows: tabfmContextRows, CatCols: table.CatCols,
				}
				start := len(members) + query - tabfmContextRows
				for offset := range rowsPerRequest {
					member := members[(start+offset)%len(members)]
					request.X = append(request.X, member.features...)
					request.Y = append(request.Y, member.label)
				}
				tables, groups = append(tables, request), append(groups, group)
			}
		}
	}
	return tables, groups
}

func TestTabFMIndependentGroups(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	// Two files repeat the same customers, as the real requests do.
	input := tabularicl.Request{Task: tabularicl.TaskClassification, Rows: 1000, Cols: 1}
	for i := range input.Rows {
		input.X = append(input.X, float32(i))
		input.Y = append(input.Y, float32(i%2))
	}
	data := testcheck.Must(json.Marshal(input))(t)
	for _, name := range []string{"a.json", "b.json"} {
		testcheck.NoError(t, os.WriteFile(filepath.Join(dir, name), data, 0600))
	}
	requests, groups := tabfmRequests(t, dir)
	order := make(map[string]int)
	owners := make(map[float32]string)
	queried := make(map[float32]bool)
	for i, req := range requests {
		group := groups[i]
		if _, ok := order[group]; !ok {
			order[group] = len(order)
		}
		if req.TrainRows != tabfmContextRows || req.Rows != tabfmContextRows+tabfmQueryRows {
			t.Fatalf("changed request dimensions: %+v", req)
		}
		for j, id := range req.X {
			if prev, exists := owners[id]; exists && prev != group {
				t.Fatalf("customer %v occurs in %s and %s", id, prev, group)
			}
			owners[id] = group
			hash := fnv.New32a()
			hash.Write([]byte(fmt.Sprint([]float32{id})))
			if int(hash.Sum32()%2) != order[group]%2 {
				t.Fatalf("customer %v crossed the original split", id)
			}
			if j >= req.TrainRows {
				if queried[id] || slices.Contains(req.X[:req.TrainRows], id) {
					t.Fatalf("repeated or exposed query %v", id)
				}
				queried[id] = true
			}
		}
	}
	// Six wins are the minimum that can reach the two-deviate sign tail.
	if len(order)/2 < 6 || len(owners) != input.Rows || input.Rows-len(queried) > 2*(tabfmQueryRows-1) {
		t.Fatalf("got %d groups, %d customers and %d unique queries", len(order), len(owners), len(queried))
	}
}
