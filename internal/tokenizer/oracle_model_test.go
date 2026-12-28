//go:build modeltest

package tokenizer

import (
	"os"
	"testing"

	"overgo/internal/dataroot"
	"overgo/internal/testcheck"
)

// The seven triples already in the data root's b13584 checkout are byte
// identical to Dory's. Check each digest before using that copy.
func TestFullUpstreamTokenizerCorpus(t *testing.T) {
	t.Parallel()
	root := testcheck.Must(dataroot.Resolve())(t)
	checkTokenizerCorpus(t, os.DirFS(root.References("llama.cpp-b13584", "models")), true)
}
