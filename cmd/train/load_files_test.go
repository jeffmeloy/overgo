package main

import (
	"encoding/json"
	"flag"
	"io"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/dataroot"
	"overgo/internal/overgodbtest"
	"overgo/internal/runrecord"
	"overgo/internal/tabularicl"
	"overgo/internal/testcheck"
	"overgo/internal/trainingprogram"
)

// TestATrainingLoadNamesTheFilesItReads holds the tabular route, given -load-files, to naming the files its training
// load reads, each with its size, as recipe load-files names a serving load's (runrecord.WriteLoadFiles): the weights
// of the head the objective's metric names, and not the other head's, printed alone and nothing trained, from the
// arguments the recipe's proof runs with. A restoration control freezes TabFM's training load from them; no command had
// named them, so it could not be frozen (restoration-controls/tabfm-load).
func TestATrainingLoadNamesTheFilesItReads(t *testing.T) {
	// Serial: it sets the data root and reads the process's standard output.
	ctx := t.Context()
	roots, store := overgodbtest.DataRoot(t)
	tables := []tabularicl.Request{
		{Task: tabularicl.TaskClassification, Rows: 4, Cols: 1, TrainRows: 2, X: []float32{0, 1, 2, 3}, Y: []float32{0, 1, 0, 1}},
		{Task: tabularicl.TaskClassification, Rows: 4, Cols: 1, TrainRows: 2, X: []float32{1, 1, 2, 3}, Y: []float32{0, 1, 1, 1}},
	}
	registerTableSplit(t, ctx, store, roots.Models, tables, nil, trainingprogram.MetricTableAccuracy)
	testcheck.NoError(t, store.Close())
	model := filepath.Join(roots.Models, "tabfm")
	var want []runrecord.RestorationInput
	for size, head := range tabularicl.Tasks() {
		directory := filepath.Join(model, head)
		testcheck.NoError(t, os.MkdirAll(directory, 0o755))
		testcheck.NoError(t, os.WriteFile(filepath.Join(directory, "config.json"), []byte("{}"), 0o600))
		weights := filepath.Join(directory, "model.safetensors")
		testcheck.NoError(t, os.WriteFile(weights, make([]byte, 16+size), 0o600))
		if head == tabularicl.TaskClassification {
			want = append(want, runrecord.RestorationInput{Path: weights, Bytes: uint64(16 + size)})
		}
	}
	t.Setenv(dataroot.Env, filepath.Dir(roots.Store))
	read, write, err := os.Pipe()
	testcheck.NoError(t, err)
	stdout, out := os.Stdout, filepath.Join(t.TempDir(), "checkpoint")
	os.Stdout = write
	err = trainTabular(ctx, flag.NewFlagSet("tabular", flag.ContinueOnError),
		[]string{"-model", model, "-objective", tableObjectiveAlias, "-proof", "-steps", "3", "-out", out, "-load-files"})
	os.Stdout = stdout
	testcheck.NoError(t, write.Close())
	printed := testcheck.Must(io.ReadAll(read))(t)
	testcheck.NoError(t, err)
	var listed []runrecord.RestorationInput
	if decodeErr := json.Unmarshal(printed, &listed); decodeErr != nil || !slices.Equal(listed, want) {
		t.Fatalf("the training load names %s (%v); want the classification head's weights alone, %+v", printed, decodeErr, want)
	}
	if _, err := os.Stat(out); !os.IsNotExist(err) {
		t.Errorf("listing the load's files made the checkpoint folder %s (%v); want nothing trained or published", out, err)
	}
}
