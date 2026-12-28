package tokenizer

import (
	"archive/zip"
	"bytes"
	"crypto/sha256"
	"fmt"
	"io/fs"
	"os"
	"slices"
	"strings"
	"testing"

	"overgo/internal/gguf"
	"overgo/internal/testcheck"
)

// The inputs and expected IDs are verbatim models/ggml-vocab-*.gguf.{inp,out}
// from shan18/llama.cpp c7a2009584dce855eb7dece379010e89f1ceb521.
// To keep the host fixture small the GGUFs retain the original IDs, spellings
// reachable as substrings of this corpus and relative merge order. Unused
// slots are empty. The model lane repeats every case on the full files.
func TestUpstreamTokenizerCorpus(t *testing.T) {
	t.Parallel()
	raw := testcheck.Must(os.ReadFile("testdata/llama-vocab.zip"))(t)
	if got := fmt.Sprintf("%x", sha256.Sum256(raw)); got != "43c84f068ef7cf263b3be3299d37cb0980bead46861bca8e41fad2b88e48b621" {
		t.Fatalf("projected corpus changed: %s", got)
	}
	corpus := testcheck.Must(zip.NewReader(bytes.NewReader(raw), int64(len(raw))))(t)
	checkTokenizerCorpus(t, corpus, false)
}

func checkTokenizerCorpus(t *testing.T, corpus fs.FS, full bool) {
	for _, pin := range []struct {
		name   string
		cases  int
		sha256 string
	}{
		{"qwen2", 46, "b6bae76e9270f0bcc8fda610bebd8a9dc106d355474ab1b0ee7c384334cc7a9f"},
		{"qwen35", 50, "705c86b10a4f8a14cbd64f9392561e6c47742edac9fb1ae41fcd72d15303198f"},
		{"deepseek-llm", 46, "ad58486b5c17518f38ada69099f49c3e873aca20963baf8ba66372cfa9feb4fd"},
		{"gpt-2", 46, "b26265e1972ca4467b5c6552da700efeb46f19629b8435655927fdc6898a0009"},
		{"llama-spm", 46, "641d1c0a01869944c096a5d7e07243b3da899db10254a7818b24a3a6bf1d95b7"},
		{"llama-bpe", 46, "ac5fde434b02a7a6a4b83acb3649b207718e9b46c62624a12082a13651f8352d"},
		{"bert-bge", 46, "0b413ad3cc327289b6a501d1ecd24eb801ff081a31733a03f2375eb08da90974"},
	} {
		t.Run(pin.name, func(t *testing.T) {
			path := "ggml-vocab-" + pin.name + ".gguf"
			raw := testcheck.Must(fs.ReadFile(corpus, path))(t)
			in := testcheck.Must(fs.ReadFile(corpus, path+".inp"))(t)
			out := testcheck.Must(fs.ReadFile(corpus, path+".out"))(t)
			if full {
				h := sha256.New()
				h.Write(raw)
				h.Write(in)
				h.Write(out)
				if got := fmt.Sprintf("%x", h.Sum(nil)); got != pin.sha256 {
					t.Fatalf("upstream vocabulary, inputs or expected IDs changed: %s", got)
				}
			}
			file := testcheck.Must(gguf.Parse(bytes.NewReader(raw), uint64(len(raw)), gguf.DefaultOptions()))(t)
			vocab := testcheck.Must(Load(file))(t)
			const separator = "\n__ggml_vocab_test__\n"
			text := strings.ReplaceAll(string(in), "\r\n", "\n")
			inputs := strings.Split(strings.TrimSuffix(text, separator), separator)
			lines := strings.Split(strings.TrimSuffix(string(out), "\n"), "\n")
			if len(inputs) != pin.cases || len(lines) != pin.cases {
				t.Fatalf("corpus has %d inputs and %d outputs, want %d of each", len(inputs), len(lines), pin.cases)
			}
			for i, input := range inputs {
				var want []TokenID
				for field := range strings.FieldsSeq(lines[i]) {
					want = append(want, testcheck.Must(ParseTokenID(field))(t))
				}
				got := testcheck.Must(vocab.Encode(input, EncodeOptions{}))(t)
				if !slices.Equal(got, want) {
					t.Fatalf("case %d %q: got %v, want %v", i, input, got, want)
				}
			}
			t.Logf("%d inputs match the pinned IDs", len(inputs))
		})
	}
}
