package modelrecipe

import (
	"context"
	_ "embed"
	"errors"
	"fmt"
	"path/filepath"

	"overgo/internal/artifact"
	"overgo/internal/hfrepo"
	"overgo/internal/modelartifact"
	"overgo/internal/strictjson"
)

// The ACE-Music/Ace-Step1.5 card declares MIT at the revision in this
// receipt. Its Qwen3-1.7B and Qwen3-Embedding-0.6B bases declare Apache-2.0
// at Qwen revisions 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e and
// 97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3 respectively.
// Only data files participate. Never load the repository's Python modules.
//
//go:embed ace_step_source.json
var aceStepSource []byte

// ACEStepInventory reads the four local component directories. Model and
// tokenizer bytes are identified once, then checked against the pinned
// release. The silence tensor is a companion until the native reader is ready.
func ACEStepInventory(ctx context.Context, root string, identify modelartifact.Identifier) (modelartifact.Inventory, error) {
	var pin hfrepo.SourceReceipt
	if err := strictjson.DecodeBytes(aceStepSource, &pin); err != nil {
		return modelartifact.Inventory{}, err
	}
	return readACEStepFiles(ctx, root, identify, pin)
}

func readACEStepFiles(ctx context.Context, root string, identify modelartifact.Identifier, pin hfrepo.SourceReceipt) (modelartifact.Inventory, error) {
	files := make([]modelartifact.FileSpec, 0, len(pin.Files))
	for _, f := range pin.Files {
		role := artifact.ComponentTokenizer
		switch filepath.Base(f.Path) {
		case "config.json":
			role = artifact.ComponentConfig
		case "model.safetensors", "diffusion_pytorch_model.safetensors":
			role = artifact.ComponentWeights
		case "silence_latent.pt":
			role = artifact.ComponentCompanion
		}
		files = append(files, modelartifact.FileSpec{Name: f.Path, Path: filepath.Join(root, f.Path), Role: role})
	}
	inventory, err := modelartifact.FromFiles(ctx, root, files, identify)
	if err != nil {
		return modelartifact.Inventory{}, err
	}
	if err := checkACEStepFiles(pin, inventory); err != nil {
		return modelartifact.Inventory{}, err
	}
	return inventory, nil
}

func checkACEStepFiles(pin hfrepo.SourceReceipt, inventory modelartifact.Inventory) error {
	if len(inventory.Manifest.Components) != len(pin.Files) || len(inventory.Components) != len(pin.Files) || len(pin.Files) == 0 {
		return errors.New("ACE-Step: incomplete component inventory")
	}
	sizes := make(map[artifact.ID]uint64, len(inventory.Components))
	for _, d := range inventory.Components {
		sizes[d.ID] = d.Size
	}
	for _, part := range inventory.Manifest.Components {
		size, ok := sizes[part.Artifact]
		if !ok || !pin.Covers(hfrepo.SourceFile{Path: part.Name, SHA256: part.Artifact.DigestHex(), Bytes: int64(size)}) {
			return fmt.Errorf("ACE-Step: %s differs from %s at %s", part.Name, pin.Source, pin.Revision)
		}
	}
	return nil
}
