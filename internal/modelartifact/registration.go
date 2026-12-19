package modelartifact

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/gitauthority"
	"overgo/internal/hfrepo"
	"overgo/internal/pathidentity"
	"overgo/internal/processcontrol"
	"overgo/internal/strictjson"
)

type modelRegistration struct {
	Directory        string                `json:"directory"`
	Model            artifact.ID           `json:"model"`
	TensorInventory  artifact.ID           `json:"tensor_inventory"`
	SourceRepository string                `json:"source_repository"`
	SourceCommit     string                `json:"source_commit"`
	SourceReceipt    *hfrepo.SourceReceipt `json:"source_receipt,omitempty"`
	Components       []FileSpec            `json:"components,omitempty"`
	License          struct {
		Path      string      `json:"path"`
		Artifact  artifact.ID `json:"artifact,omitzero"`
		SPDX      string      `json:"spdx"`
		MediaType string      `json:"media_type"`
	} `json:"license,omitzero"`
}

// PrepareRegistration verifies a bounded source declaration and every physical
// model, tensor inventory and license before returning one publication batch.
// It references model bytes in place and does not activate or execute models.
func PrepareRegistration(ctx context.Context, root, declaration string) (artifact.Batch, error) {
	if ctx == nil {
		return artifact.Batch{}, errors.New("model registration: nil context")
	}
	data, err := artifact.ReadContentFile(declaration)
	if err != nil {
		return artifact.Batch{}, err
	}
	var specifications []modelRegistration
	if err := strictjson.DecodeBytes(data, &specifications); err != nil {
		return artifact.Batch{}, err
	}
	if len(specifications) == 0 {
		return artifact.Batch{}, errors.New("model registration: empty declaration")
	}
	specID, err := artifact.IdentifyBytes(artifact.KindFile, data)
	if err != nil {
		return artifact.Batch{}, err
	}
	batch := artifact.Batch{Contents: []artifact.Content{{
		Descriptor: artifact.Descriptor{ID: specID, Size: uint64(len(data)), MediaType: artifact.JSONMediaType}, Data: data,
	}}}
	seen := make(map[artifact.ID]bool, len(specifications))
	for _, specification := range specifications {
		if seen[specification.Model] {
			return artifact.Batch{}, errors.New("model registration: duplicate model identity")
		}
		seen[specification.Model] = true
		inventory, license, err := registrationInventory(ctx, root, specification)
		if err != nil {
			return artifact.Batch{}, fmt.Errorf("register %s: %w", specification.Directory, err)
		}
		part, err := inventory.Batch("registration")
		if err != nil {
			return artifact.Batch{}, err
		}
		batch.Artifacts = append(batch.Artifacts, part.Artifacts...)
		batch.Contents = append(batch.Contents, part.Contents...)
		depends := []artifact.ID{specID}
		if license.Descriptor.ID.Valid() {
			if !slices.ContainsFunc(batch.Contents, func(content artifact.Content) bool { return content.Descriptor.ID == license.Descriptor.ID }) {
				batch.Contents = append(batch.Contents, license)
			}
			depends = append(depends, license.Descriptor.ID)
		}
		batch.Manifests = append(batch.Manifests, part.Manifests...)
		batch.Locations = append(batch.Locations, part.Locations...)
		batch.Lineage = append(batch.Lineage, part.Lineage...)
		batch.Lineage = append(batch.Lineage, artifact.DependencyLineage(inventory.Manifest.ID, depends...)...)
	}
	return batch, nil
}

func registrationInventory(ctx context.Context, root string, specification modelRegistration) (Inventory, artifact.Content, error) {
	var empty Inventory
	var noLicense artifact.Content
	if err := ctx.Err(); err != nil {
		return empty, noLicense, err
	}
	if specification.Model.Kind() != artifact.KindModel || specification.TensorInventory.Kind() != artifact.KindTensorInventory ||
		!gitauthority.ValidObjectID(specification.SourceCommit) || specification.SourceRepository == "" {
		return empty, noLicense, errors.New("incomplete identity or source declaration")
	}
	directory := filepath.Join(root, filepath.FromSlash(specification.Directory))
	contained, err := pathidentity.Contains(root, directory)
	if err != nil || !contained || !filepath.IsLocal(specification.Directory) {
		return empty, noLicense, errors.Join(err, errors.New("model directory escapes root"))
	}
	if specification.SourceReceipt != nil {
		verified, err := specification.SourceReceipt.Verify(ctx, directory)
		if err != nil {
			return empty, noLicense, err
		}
		if verified.Source != specification.SourceRepository || verified.Revision != specification.SourceCommit {
			return empty, noLicense, errors.New("source receipt differs from declared repository or revision")
		}
		specification.SourceReceipt = &verified
	} else {
		for _, check := range []struct {
			arguments []string
			expected  string
		}{
			{[]string{"rev-parse", "HEAD"}, specification.SourceCommit},
			{[]string{"remote", "get-url", "origin"}, specification.SourceRepository},
		} {
			arguments := append([]string{"--no-replace-objects", "-C", directory}, check.arguments...)
			var output strings.Builder
			receipt, err := processcontrol.Run(ctx, processcontrol.Command{Path: "git", Args: arguments, Env: gitauthority.ReaderEnvironment(), Stdout: &output})
			if err != nil || receipt.ExitCode != 0 || strings.TrimSpace(output.String()) != check.expected {
				return empty, noLicense, errors.Join(err, errors.New("source repository, commit or tracked bytes differ"))
			}
		}
		if err := verifyGitTrackedBytes(ctx, directory); err != nil {
			return empty, noLicense, errors.New("source repository, commit or tracked bytes differ")
		}
	}
	var inventory Inventory
	if len(specification.Components) == 0 {
		inventory, err = FromHFPath(directory)
	} else {
		specification.Components = slices.Clone(specification.Components)
		for index := range specification.Components {
			component := &specification.Components[index]
			if !filepath.IsLocal(component.Path) {
				return empty, noLicense, errors.New("component path escapes model directory")
			}
			component.Path = filepath.Join(directory, filepath.FromSlash(component.Path))
		}
		inventory, err = FromFiles(ctx, directory, specification.Components, nil)
	}
	if err != nil {
		return empty, noLicense, err
	}
	if specification.SourceReceipt != nil {
		if err := inventory.VerifySource(directory, *specification.SourceReceipt); err != nil {
			return empty, noLicense, err
		}
	}
	if inventory.Manifest.ID != specification.Model || inventory.TensorInventory.ID != specification.TensorInventory {
		return empty, noLicense, errors.New("model or tensor inventory differs from declaration")
	}
	// No model is ever distributed, so a licence binds only its local use: it is recorded where the model ships one,
	// and a model that ships none registers without.
	if specification.License.Path == "" {
		return inventory, noLicense, ctx.Err()
	}
	licensePath := filepath.Join(directory, filepath.FromSlash(specification.License.Path))
	contained, err = pathidentity.Contains(directory, licensePath)
	if err != nil || !contained || !filepath.IsLocal(specification.License.Path) {
		return empty, noLicense, errors.Join(err, errors.New("license path escapes model directory"))
	}
	data, err := artifact.ReadContentFile(licensePath)
	if err != nil {
		return empty, noLicense, err
	}
	if specification.License.MediaType != "text/plain" && specification.License.MediaType != "text/markdown" {
		return empty, noLicense, errors.New("license declaration requires a text media type")
	}
	license := artifact.Content{Descriptor: artifact.Descriptor{ID: specification.License.Artifact, Size: uint64(len(data)), MediaType: specification.License.MediaType}, Data: data}
	if license.Descriptor.ID.Kind() != artifact.KindFile || license.Validate() != nil {
		return empty, noLicense, errors.New("license bytes differ from declaration")
	}
	if specification.SourceReceipt != nil && !specification.SourceReceipt.Covers(hfrepo.SourceFile{Path: filepath.ToSlash(specification.License.Path), SHA256: license.Descriptor.ID.DigestHex(), Bytes: int64(len(data))}) {
		return empty, noLicense, errors.New("license is absent from the verified source")
	}
	return inventory, license, ctx.Err()
}

const maxGitLFSPointerBytes = 1024

// verifyGitTrackedBytes verifies that every tracked file in directory matches
// HEAD. Where a checkout was cloned on another OS (Windows CRLF text or
// materialized Git LFS payloads read without git-lfs installed), each file
// reported dirty by git diff is verified against its HEAD blob directly:
// LFS pointers by exact byte size and SHA-256, and text blobs after CRLF
// normalization.
func verifyGitTrackedBytes(ctx context.Context, directory string) error {
	var diffOut bytes.Buffer
	receipt, err := processcontrol.Run(ctx, processcontrol.Command{
		Path: "git",
		Args: []string{"--no-replace-objects", "-C", directory, "-c", "core.filemode=false",
			"diff", "--no-ext-diff", "--no-textconv", "--name-only", "-z", "HEAD", "--"},
		Env: gitauthority.ReaderEnvironment(), Stdout: &diffOut,
	})
	if err != nil || receipt.ExitCode != 0 {
		return errors.Join(err, errors.New("git diff failed"))
	}
	if diffOut.Len() == 0 {
		return nil
	}
	for entry := range bytes.SplitSeq(diffOut.Bytes(), []byte{0}) {
		if len(entry) == 0 {
			continue
		}
		relative := string(entry)
		if !filepath.IsLocal(relative) {
			return errors.New("tracked path escapes repository")
		}
		target := filepath.Join(directory, filepath.FromSlash(relative))
		contained, err := pathidentity.Contains(directory, target)
		if err != nil || !contained {
			return errors.Join(err, errors.New("tracked path escapes repository"))
		}
		var blob bytes.Buffer
		blobReceipt, err := processcontrol.Run(ctx, processcontrol.Command{
			Path: "git",
			Args: []string{"--no-replace-objects", "-C", directory, "cat-file", "blob", "HEAD:" + relative},
			Env:  gitauthority.ReaderEnvironment(), Stdout: &blob,
		})
		if err != nil || blobReceipt.ExitCode != 0 {
			return errors.Join(errors.New("read HEAD blob failed"), err)
		}
		digest, size, ok, err := parseGitLFSPointer(blob.Bytes())
		if err != nil {
			return err
		}
		if ok {
			file, err := os.Open(target)
			if err != nil {
				return err
			}
			hasher := sha256.New()
			written, copyErr := io.Copy(hasher, file)
			closeErr := file.Close()
			if copyErr != nil || closeErr != nil || written != size || hex.EncodeToString(hasher.Sum(nil)) != digest {
				return errors.Join(errors.New("LFS payload differs from pointer"), copyErr, closeErr)
			}
			continue
		}
		if bytes.IndexByte(blob.Bytes(), 0) >= 0 {
			return errors.New("binary tracked file differs")
		}
		working, err := os.ReadFile(target)
		if err != nil {
			return err
		}
		if !bytes.Equal(bytes.ReplaceAll(working, []byte("\r\n"), []byte("\n")), blob.Bytes()) {
			return errors.New("text tracked file differs")
		}
	}
	return nil
}

// parseGitLFSPointer reads a blob as a Git LFS pointer: one that does not begin as a pointer is none (ok false), and
// one that begins as a pointer and names no digest and size is an error, never a text file to compare.
func parseGitLFSPointer(blob []byte) (digest string, size int64, ok bool, err error) {
	if len(blob) == 0 || len(blob) > maxGitLFSPointerBytes || !bytes.HasPrefix(blob, []byte("version https://git-lfs.github.com/spec/v1\n")) {
		return "", 0, false, nil
	}
	size = -1
	for line := range strings.SplitSeq(string(blob), "\n") {
		if value, found := strings.CutPrefix(line, "oid sha256:"); found {
			digest = value
		} else if value, found := strings.CutPrefix(line, "size "); found {
			parsed, err := strconv.ParseInt(value, 10, 64)
			if err != nil || parsed < 0 {
				return "", 0, false, errors.Join(fmt.Errorf("the Git LFS pointer size %q is no size", value), err)
			}
			size = parsed
		}
	}
	if len(digest) != 64 || size < 0 {
		return "", 0, false, fmt.Errorf("the Git LFS pointer names no sha256 digest and size (digest %q, size %d)", digest, size)
	}
	if _, err := hex.DecodeString(digest); err != nil {
		return "", 0, false, fmt.Errorf("the Git LFS pointer digest %q is no hex: %w", digest, err)
	}
	return strings.ToLower(digest), size, true, nil
}
