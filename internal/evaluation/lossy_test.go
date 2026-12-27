package evaluation

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/dataset"
	"overgo/internal/overgodb"
	"overgo/internal/testcheck"
)

func TestLossyCatalogRejectsWrappedPassage(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	root := t.TempDir()
	store := testcheck.Must(overgodb.Open(t.TempDir()))(t)
	defer store.Close()
	if _, err := CheckedLossyInputs(ctx, store); err == nil {
		t.Fatal("an unknown catalog was accepted")
	}
	input := filepath.Join(root, "cases.jsonl")
	manifest := filepath.Join(root, "catalog.json")
	set := testcheck.Must(dataset.LossyPassages())(t)
	for _, leak := range []bool{false, true} {
		prompt := "What changes when a room is painted green?"
		if leak {
			prompt += "\n" + strings.ReplaceAll(set.Passages[0].Text, " ", "   ") + "\nExplain this code."
		}
		testcheck.NoError(t, os.WriteFile(input, testcheck.Must(json.Marshal(map[string]string{"input": prompt}))(t), 0600))
		testcheck.NoError(t, os.WriteFile(manifest, fmt.Appendf(nil, `{"datasets":[{"name":"bbh/task/test","path":"cases.jsonl","spec":{"source":"fixture","revision":"1","sha256":"%s","split":"test","format":"jsonl","conversion":"lm-eval/bbh/v1","fields":[{"source":"input","target":"input"}]}}]}`, testcheck.Must(dataset.HashFile(input))(t)), 0600))
		id := testcheck.Must(CatalogLocalBenchmarks(ctx, store, manifest))(t)
		inputs, err := CheckedLossyInputs(ctx, store)
		if !leak {
			testcheck.NoError(t, err)
			if inputs.Catalog != id || inputs.Records != 1 {
				t.Fatalf("unbound catalog: %+v", inputs)
			}
		} else if err == nil || !strings.Contains(err.Error(), set.Passages[0].Digest.String()) {
			t.Fatalf("planted leak: %v", err)
		}
	}
}
