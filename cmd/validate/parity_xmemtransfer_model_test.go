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
		return runParity(t.Context(), []string{"xmemtransfer", "-model", path}, &output)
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

// TestXMemTransferMatchesPublishedBackboneAndContinuations compares the
// live released direction against the original wrapper on every arm.
func TestXMemTransferMatchesPublishedBackboneAndContinuations(t *testing.T) {
	t.Parallel()
	roots := testcheck.Must(dataroot.Resolve())(t)
	reference := func(name string) string { return roots.References("xmemtransfer-4e530863", name) }
	var out bytes.Buffer
	err := runParity(t.Context(), []string{"xmemtransfer", "-model", reference("reader.safetensors"), "-live", reference("live-1001bb4d.safetensors")}, &out)
	if err != nil {
		t.Fatalf("live published reader parity failed: %v\n%s", err, out.String())
	}
	for _, want := range []string{"1009 positions", "16144 addresses", "1033216 memory values", "FP32 residency", "native weights with exact products"} {
		if !strings.Contains(out.String(), want) {
			t.Fatalf("missing %q in %s", want, out.String())
		}
	}
	for _, want := range []string{"1 load, 75 calls", "disabled 140 logit rows", "matched 140 logit rows", "wrong 140 logit rows", "0/25 choices changed, 0 ties"} {
		count := 2
		if want == "0/25 choices changed, 0 ties" {
			count = 6
		}
		if strings.Count(out.String(), want) != count {
			t.Fatalf("expected %d reports of %q in %s", count, want, out.String())
		}
	}
	t.Log(out.String())
}
