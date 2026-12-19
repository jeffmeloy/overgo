package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/gitauthority"
	"overgo/internal/hfrepo"
	"overgo/internal/modelartifact"
	"overgo/internal/pathidentity"
	"overgo/internal/processcontrol"
)

// licenseFiles are where a model directory keeps its license, in the order a
// declaration prefers them: the license itself before the card that names it.
var licenseFiles = []string{"LICENSE", "LICENSE.txt", "LICENSE.md", modelCardFile}

const (
	// modelCardFile carries the publisher's own declarations in its front matter.
	modelCardFile = "README.md"
	// cardFence opens and closes a model card's front matter.
	cardFence = "---"
	// cardLicenseField is the front matter field that declares the license.
	cardLicenseField  = "license:"
	markdownExtension = ".md"
	markdownMediaType = "text/markdown"
	plainMediaType    = "text/plain"
)

// registrationDeclaration is one entry of the declaration recipe register
// decodes. The command holds its own copy of the shape, and the assembler lives
// here and not beside the registration it serves, because internal/modelartifact
// is inside the inference surface: every non-test file of that package is
// hashed into the digest that validation evidence is keyed to, so campaign
// tooling added there expired the guard record of every model. The test holds
// the two shapes together: register must accept what this writes.
type registrationDeclaration struct {
	Directory        string                `json:"directory"`
	Model            artifact.ID           `json:"model"`
	TensorInventory  artifact.ID           `json:"tensor_inventory"`
	SourceRepository string                `json:"source_repository"`
	SourceCommit     string                `json:"source_commit"`
	SourceReceipt    *hfrepo.SourceReceipt `json:"source_receipt,omitempty"`
	License          struct {
		Path      string      `json:"path"`
		Artifact  artifact.ID `json:"artifact,omitzero"`
		SPDX      string      `json:"spdx"`
		MediaType string      `json:"media_type"`
	} `json:"license,omitzero"`
}

// undeclaredLicenses are card values that name no license.
var undeclaredLicenses = []string{"", "other", "unknown"}

// assembleRegistration binds model, tensor and license identities to verified source bytes.
// Source comes from an immutable receipt or the directory's unchanged Git checkout.
// An inferred license identifier requires a verified model card.
// An explicit identifier records the caller's review of the verified license.
func assembleRegistration(ctx context.Context, root, directory, spdx string, sourceReceipt *hfrepo.SourceReceipt) (json.RawMessage, error) {
	path := filepath.Join(root, filepath.FromSlash(directory))
	contained, err := pathidentity.Contains(root, path)
	if err != nil || !contained || !filepath.IsLocal(directory) {
		return nil, errors.Join(err, fmt.Errorf("assemble %s: model directory escapes root", directory))
	}
	var declared registrationDeclaration
	declared.Directory = filepath.ToSlash(directory)
	if sourceReceipt != nil {
		verified, err := sourceReceipt.Verify(ctx, path)
		if err != nil {
			return nil, err
		}
		declared.SourceReceipt = &verified
		declared.SourceRepository, declared.SourceCommit = verified.Source, verified.Revision
	} else {
		for _, read := range []struct {
			arguments []string
			into      *string
		}{
			{[]string{"rev-parse", "HEAD"}, &declared.SourceCommit},
			{[]string{"remote", "get-url", "origin"}, &declared.SourceRepository},
			{[]string{"diff", "--no-ext-diff", "--no-textconv", "--quiet", "HEAD", "--"}, nil},
		} {
			var output strings.Builder
			receipt, err := processcontrol.Run(ctx, processcontrol.Command{
				Path: "git", Args: append([]string{"--no-replace-objects", "-C", path}, read.arguments...),
				Env: gitauthority.ReaderEnvironment(), Stdout: &output,
			})
			if err != nil {
				return nil, fmt.Errorf("assemble %s: git %s: %w", directory, read.arguments[0], err)
			}
			// The check reads the index as it stands, never refreshing it: a
			// repository copied into place has files newer than its index and
			// reads as changed until its owner runs git status in it once.
			if receipt.ExitCode != 0 {
				return nil, fmt.Errorf("assemble %s: git %s exit=%d: the directory needs its own repository with an origin and unchanged tracked bytes; if nothing was edited, run git status in it once to refresh an index older than its files", directory, read.arguments[0], receipt.ExitCode)
			}
			if read.into != nil {
				*read.into = strings.TrimSpace(output.String())
			}
		}
	}
	inventory, err := modelartifact.FromHFPath(path)
	if err != nil {
		return nil, fmt.Errorf("assemble %s: %w", directory, err)
	}
	if declared.SourceReceipt != nil {
		if err := inventory.VerifySource(path, *declared.SourceReceipt); err != nil {
			return nil, err
		}
	}
	declared.Model, declared.TensorInventory = inventory.Manifest.ID, inventory.TensorInventory.ID
	declared.License.SPDX = spdx
	// A model with no card declares no licence identifier of its own.
	card, err := artifact.ReadContentFile(filepath.Join(path, modelCardFile))
	if err != nil && !errors.Is(err, os.ErrNotExist) {
		return nil, err
	}
	if spdx == "" && !errors.Is(err, os.ErrNotExist) {
		if declared.SourceReceipt != nil {
			id, err := artifact.IdentifyBytes(artifact.KindFile, card)
			if err != nil {
				return nil, err
			}
			if !declared.SourceReceipt.Covers(hfrepo.SourceFile{Path: modelCardFile, SHA256: id.DigestHex(), Bytes: int64(len(card))}) {
				return nil, errors.New("assemble: license identifier comes from a model card absent from the verified source")
			}
		}
		declared.License.SPDX = cardLicense(card)
	}
	// No model is ever distributed, so a licence binds only its local use: one is recorded where the model ships one,
	// and a model that ships none registers without. A card is a licence only where it declares one.
	undeclared := slices.Contains(undeclaredLicenses, strings.ToLower(declared.License.SPDX))
	for _, name := range licenseFiles {
		if name == modelCardFile && undeclared {
			continue
		}
		data, err := artifact.ReadContentFile(filepath.Join(path, name))
		if errors.Is(err, os.ErrNotExist) {
			continue
		}
		if err != nil {
			return nil, err
		}
		declared.License.Path, declared.License.MediaType = name, plainMediaType
		if strings.EqualFold(filepath.Ext(name), markdownExtension) {
			declared.License.MediaType = markdownMediaType
		}
		if declared.License.Artifact, err = artifact.IdentifyBytes(artifact.KindFile, data); err != nil {
			return nil, err
		}
		if declared.SourceReceipt != nil && !declared.SourceReceipt.Covers(hfrepo.SourceFile{Path: name, SHA256: declared.License.Artifact.DigestHex(), Bytes: int64(len(data))}) {
			return nil, errors.New("assemble: license is absent from verified source")
		}
		return json.Marshal(declared)
	}
	declared.License.SPDX = ""
	return json.Marshal(declared)
}

// cardLicense returns the license the model card's front matter declares.
func cardLicense(data []byte) string {
	lines := strings.Split(strings.ReplaceAll(string(data), "\r\n", "\n"), "\n")
	if len(lines) == 0 || strings.TrimSpace(lines[0]) != cardFence {
		return ""
	}
	for _, line := range lines[1:] {
		if strings.TrimSpace(line) == cardFence {
			break
		}
		if value, isLicense := strings.CutPrefix(strings.TrimSpace(line), cardLicenseField); isLicense {
			return strings.Trim(strings.TrimSpace(value), `"'`)
		}
	}
	return ""
}
