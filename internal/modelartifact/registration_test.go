package modelartifact

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/gitauthority"
	"overgo/internal/processcontrol"
	"overgo/internal/testcheck"
)

func TestRegistrationRejectsUnboundedMetadata(t *testing.T) {
	for _, size := range []int64{0, artifact.MaxContentBytes + 1} {
		path := filepath.Join(t.TempDir(), "metadata.json")
		file := testcheck.Must(os.Create(path))(t)
		testcheck.NoError(t, file.Truncate(size))
		testcheck.NoError(t, file.Close())
		if _, err := PrepareRegistration(t.Context(), t.TempDir(), path); err == nil {
			t.Fatalf("accepted metadata size %d", size)
		}
	}
	if _, err := artifact.ReadContentFile(t.TempDir()); err == nil {
		t.Fatal("accepted a directory as metadata")
	}
}

func TestRegistrationVerifiesLFSPointersAndCRLF(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	directory := filepath.Join(root, "cross-os")
	testcheck.NoError(t, os.Mkdir(directory, 0o700))
	header := `{"weight":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}`
	weights := binary.LittleEndian.AppendUint64(nil, uint64(len(header)))
	weights = append(append(weights, header...), 0, 0, 128, 63)
	sum := sha256.Sum256(weights)
	pointer := fmt.Sprintf("version https://git-lfs.github.com/spec/v1\noid sha256:%s\nsize %d\n", hex.EncodeToString(sum[:]), len(weights))
	for name, data := range map[string][]byte{
		"config.json":       []byte("{\n  \"model_type\": \"fixture\"\n}\n"),
		"tokenizer.json":    []byte("{\"version\":\"1.0\"}\n"),
		"model.safetensors": []byte(pointer),
	} {
		testcheck.NoError(t, os.WriteFile(filepath.Join(directory, name), data, 0o600))
	}
	git := func(arguments ...string) string {
		t.Helper()
		var out strings.Builder
		receipt := testcheck.Must(processcontrol.Run(t.Context(), processcontrol.Command{
			Path: "git", Args: append([]string{"-C", directory}, arguments...), Env: gitauthority.ReaderEnvironment(), Stdout: &out,
		}))(t)
		if receipt.ExitCode != 0 {
			t.Fatalf("git %v exited %d", arguments, receipt.ExitCode)
		}
		return strings.TrimSpace(out.String())
	}
	git("init", "-q")
	git("add", ".")
	git("-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", "commit", "--no-gpg-sign", "-qm", "fixture")
	git("remote", "add", "origin", "https://example.invalid/cross-os")
	// Materialize the LFS payload and convert config.json to CRLF as a Windows clone does.
	testcheck.NoError(t, os.WriteFile(filepath.Join(directory, "model.safetensors"), weights, 0o600))
	testcheck.NoError(t, os.WriteFile(filepath.Join(directory, "config.json"), []byte("{\r\n  \"model_type\": \"fixture\"\r\n}\r\n"), 0o600))
	inventory := testcheck.Must(FromHFPath(directory))(t)
	declaration := []map[string]any{{
		"directory": "cross-os", "model": inventory.Manifest.ID, "tensor_inventory": inventory.TensorInventory.ID,
		"source_repository": "https://example.invalid/cross-os", "source_commit": git("rev-parse", "HEAD"),
	}}
	path := filepath.Join(t.TempDir(), "registration.json")
	testcheck.NoError(t, os.WriteFile(path, testcheck.Must(json.Marshal(declaration))(t), 0o600))
	_ = testcheck.Must(PrepareRegistration(t.Context(), root, path))(t)
	// Altering a single weight byte must be rejected.
	tampered := append([]byte(nil), weights...)
	tampered[len(tampered)-1] ^= 0xff
	testcheck.NoError(t, os.WriteFile(filepath.Join(directory, "model.safetensors"), tampered, 0o600))
	if _, err := PrepareRegistration(t.Context(), root, path); err == nil {
		t.Fatal("accepted tampered LFS payload")
	}
}
