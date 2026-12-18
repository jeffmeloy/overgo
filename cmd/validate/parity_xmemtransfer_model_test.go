//go:build modeltest

package main

import (
	"bytes"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/dataroot"
	"overgo/internal/safetensors"
	"overgo/internal/testcheck"
)

// TestXMemTransferMatchesPublishedLookupAndReader replays the released Qwen3.5
// table and reader on the open caption rows and two short prefixes.
func TestXMemTransferMatchesPublishedLookupAndReader(t *testing.T) {
	t.Parallel()
	roots := testcheck.Must(dataroot.Resolve())(t)
	path := roots.References("xmemtransfer-4e530863", "reader.safetensors")
	var output bytes.Buffer
	run := func(path string) error {
		output.Reset()
		return runParity([]string{"xmemtransfer", "-model", path}, &output)
	}
	if err := run(path); err != nil {
		t.Fatalf("published reader parity failed: %v\n%s", err, output.String())
	}
	for _, want := range []string{"248066 token IDs", "184432 canonical IDs", "12 sequences", "125 positions", "1000 addresses", "64000 memory values", "125 gates", "320000 contributions"} {
		if !strings.Contains(output.String(), want) {
			t.Fatalf("missing %s in %s", want, output.String())
		}
	}
	t.Log(output.String())
	changed := filepath.Join(t.TempDir(), "reader.safetensors")
	testcheck.NoError(t, safetensors.Save(changed, map[string][]float32{"tables": {1}}, map[string][]int{"tables": {1, 1, 1}}, nil))
	if err := run(changed); err == nil || !strings.Contains(err.Error(), "changed weights") {
		t.Fatalf("did not reject an unbound table at the identity check: %v", err)
	}
}
