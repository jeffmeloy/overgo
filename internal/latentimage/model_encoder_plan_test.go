package latentimage

import (
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/hfgguf"
	"overgo/internal/hfrepo"
	"overgo/internal/safetensors"
	"overgo/internal/tensor/reference"
	"overgo/internal/testcheck"
)

// compileModelEncoder builds the encoder's layers from first to end for a prompt of tokens from a plan of its own, as a
// test reads one range alone; the served encoder builds its ranges from the plan it keeps (modelConditioner.program).
func compileModelEncoder(catalog hfgguf.LanguageCatalog, tokens, first, end int) (*modelEncoderProgram, error) {
	plan, err := planModelEncoder(catalog)
	if err != nil {
		return nil, err
	}
	return compileModelEncoderFrom(plan, catalog, tokens, first, end, nil, nil)
}

// TestAPromptEncodePlansTheModelOnceALoad holds the encoder to one model-wide plan a load: a guided request's two
// prompts pass block by block, each block of each prompt built for its own token count, and the encoder planned all
// its layers again for every one of them, 64 plans of 32 layers through MOSS Ultra's encoder (SQA-511). Every block of
// two prompts of different lengths, and the whole encoder for one, are built here from one plan, as they are built
// on the card, without it.
func TestAPromptEncodePlansTheModelOnceALoad(t *testing.T) {
	t.Parallel()
	_, _, catalog := mossSmallEncoder(t, "model-small-v3-cuda.safetensors", "c96f1e0e709c9569840b10356bc55a47fd002585477fbe2e2692c37bb150786b")
	conditioner := &modelConditioner{catalog: catalog}
	blocks := int(catalog.Spec.BlockCount)
	for _, tokens := range []int{7, 12} {
		for block := range blocks {
			testcheck.Must(conditioner.program(tokens, block, block+1, nil))(t)
		}
	}
	testcheck.Must(conditioner.program(7, 0, blocks, nil))(t)
	if conditioner.plans != 1 {
		t.Fatalf("building %d blocks of two prompts and the whole encoder once planned the model %d times, want once", 2*blocks, conditioner.plans)
	}
}

// TestARecurrentLayerStartsFromZerosWithNoPayload holds the encoder's recurrent layers to zero states the card makes:
// each started a prompt from float32 zeros staged and uploaded, 100.5 MiB a guided request's two prompts through MOSS
// Ultra's encoder (SQA-515). Every zero feed of every block is a shape-only zero, with no host payload.
func TestARecurrentLayerStartsFromZerosWithNoPayload(t *testing.T) {
	t.Parallel()
	_, _, catalog := mossSmallEncoder(t, "model-small-v3-cuda.safetensors", "c96f1e0e709c9569840b10356bc55a47fd002585477fbe2e2692c37bb150786b")
	plan := testcheck.Must(planModelEncoder(catalog))(t)
	zeros := 0
	for block := range int(catalog.Spec.BlockCount) {
		p := testcheck.Must(compileModelEncoderFrom(plan, catalog, 9, block, block+1, nil, nil))(t)
		for node, value := range p.feeds {
			if node == p.input {
				continue
			}
			zeros++
			if value.Storage != reference.ValueImplicitZero || len(value.Data) != 0 {
				t.Fatalf("block %d's feed %s holds %d host values, want a shape-only zero the card makes", block, node.Name, len(value.Data))
			}
		}
	}
	if zeros == 0 {
		t.Fatal("the fixture's encoder starts no recurrent layer from zeros, so nothing was held")
	}
}

// mossSmallEncoder is the small MOSS text encoder the fixture's cases were read through natively: the fixture, the
// directory its weights and config are written to, and its catalog.
func mossSmallEncoder(t *testing.T, fixture, digest string) (*safetensors.Source, string, hfgguf.LanguageCatalog) {
	t.Helper()
	mossFixtureBytes(t, fixture, digest)
	weights := mossFixtureBytes(t, "model-small-v3-weights.safetensors", "b5364f94c71b0134562493d8e09e8884d63859ce328cf4be4daa2a6440784e2e")
	s := testcheck.Must(safetensors.OpenFile(filepath.Join("..", "..", "fixtures", "moss", fixture)))(t)
	t.Cleanup(func() { s.Close() })
	root := t.TempDir()
	if len(s.Metadata) != 1 {
		t.Fatal("native model fixture metadata")
	}
	for _, metadata := range s.Metadata {
		if metadata["torch"] != "2.12.0+cu126" || metadata["transformers"] != "5.14.1" {
			t.Fatal("native source identity")
		}
		testcheck.NoError(t, os.WriteFile(filepath.Join(root, "config.json"), []byte(metadata["config"]), 0600))
	}
	testcheck.NoError(t, os.WriteFile(filepath.Join(root, "model.safetensors"), weights, 0600))
	repo := testcheck.Must(hfrepo.Open(root))(t)
	t.Cleanup(func() { repo.Close() })
	catalog := testcheck.Must(hfgguf.InspectLanguageModel(repo, hfgguf.LanguageHidden))(t)
	return s, root, catalog
}
