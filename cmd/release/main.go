package main

import (
	"archive/zip"
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"flag"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path"
	"path/filepath"
	"slices"
	"sort"
	"strings"
	"syscall"
	"time"

	"overgo/internal/clioptions"
	"overgo/internal/inferencesurface"
	"overgo/internal/processcontrol"
	"overgo/internal/runrecord"
	"overgo/internal/textcheck"
)

var releaseCommands = []string{
	"benchmark",
	"cuda-info",
	"cuda-smoke",
	"diffusion",
	"generate",
	"gguf",
	"overgodb",
	"server",
}

// releaseDocuments go into a release beside its binaries; a directory goes as every file it holds. LICENSE and
// licenses/ are the notices the binaries' compiled-in code requires go with them.
var releaseDocuments = []string{
	"VERSION",
	"LICENSE",
	"licenses",
	"README.md",
	"docs/COMPATIBILITY.md",
	"docs/TRAINING_COMPATIBILITY.md",
	"docs/OVERGODB_IMPORT.md",
	"compatibility.json",
	"SBOM.cdx.json",
	"kernels/manifest.json",
}

const (
	versionFile          = "VERSION"
	releaseDirectoryMode = os.FileMode(0o755)
)

// versionParts is how many numbers a release version has.
const versionParts = 3

// validVersion says a version is three decimal numbers joined by dots.
func validVersion(version string) bool {
	parts := strings.Split(version, ".")
	return len(parts) == versionParts && !slices.ContainsFunc(parts, func(part string) bool { return !textcheck.Only(part, textcheck.Digits) })
}

type archiveEntry struct {
	Name string
	Data []byte
	Mode os.FileMode
}

func main() {
	out := flag.String("out", "dist", "release output directory")
	verify := flag.Bool("verify-reproducible", false, "build twice and require byte-identical archives")
	flag.Parse()
	if flag.NArg() != 0 {
		fmt.Fprintln(os.Stderr, "usage: release [-out directory] [-verify-reproducible]")
		os.Exit(1)
	}
	if err := buildRelease(".", *out, *verify); err != nil {
		fmt.Fprintln(os.Stderr, runrecord.LaneError(runrecord.LaneFailed, err.Error()))
		os.Exit(1)
	}
}

func buildRelease(root, output string, verify bool) error {
	if output == "" {
		return errors.New("release: output directory is empty")
	}
	version, err := readReleaseVersion(root)
	if err != nil {
		return err
	}
	outside, err := executableOutsideBin(root)
	if err != nil {
		return err
	}
	if outside != "" {
		return fmt.Errorf("release: executable outside bin: %s", outside)
	}
	foreign, err := foreignFileInBin(root)
	if err != nil {
		return err
	}
	if foreign != "" {
		return fmt.Errorf("release: non-executable file in bin: %s", foreign)
	}
	if output, err := processcontrol.CombinedOutput(context.Background(), processcontrol.Command{
		Path: "go", Args: []string{"run", "./cmd/kernel-manifest"}, Dir: root, Env: releaseEnvironment(),
	}); err != nil {
		return fmt.Errorf("release: kernel manifest verification failed: %w\n%s", err, output)
	}
	if output, err := processcontrol.CombinedOutput(context.Background(), processcontrol.Command{
		Path: "go", Args: []string{"run", "./cmd/sbom", "-check"}, Dir: root, Env: releaseEnvironment(),
	}); err != nil {
		return fmt.Errorf("release: SBOM verification failed: %w\n%s", err, output)
	}
	if output, err := processcontrol.CombinedOutput(context.Background(), processcontrol.Command{
		Path: "go", Args: []string{"run", "./cmd/validate", "-claims"}, Dir: root, Env: releaseEnvironment(),
	}); err != nil {
		return fmt.Errorf("release: compatibility claims verification failed: %w\n%s", err, output)
	}
	first, err := buildArchive(root)
	if err != nil {
		return err
	}
	if verify {
		second, secondErr := buildArchive(root)
		if secondErr != nil {
			return secondErr
		}
		if !bytes.Equal(first, second) {
			return errors.New("release: repeated builds are not byte-identical")
		}
	}
	if err := os.MkdirAll(output, releaseDirectoryMode); err != nil {
		return err
	}
	archive := releaseArchiveName(version)
	archivePath := filepath.Join(output, archive)
	if err := os.WriteFile(archivePath, first, clioptions.OutputFileMode); err != nil {
		return err
	}
	sum := sha256.Sum256(first)
	checksum := hex.EncodeToString(sum[:]) + "  " + archive + "\n"
	return os.WriteFile(archivePath+".sha256", []byte(checksum), clioptions.OutputFileMode)
}

func buildArchive(root string) ([]byte, error) {
	// Build outside the source tree: the gate verifies this owner inside an
	// immutable candidate worktree, so the tree itself must stay untouched.
	binaryDirectory, err := os.MkdirTemp("", "overgo-release-bin-")
	if err != nil {
		return nil, err
	}
	defer func() { _ = os.RemoveAll(binaryDirectory) }()
	// Every command is linked with the execution identities of the tree it is
	// built from, so a released server gives a stored answer again while the
	// code that gave it is unchanged. They are counted from the sources, so
	// two builds of one tree link the same.
	identities, err := inferencesurface.LinkFlag(context.Background(), root)
	if err != nil {
		return nil, err
	}
	entries := make([]archiveEntry, 0, len(releaseCommands)+len(releaseDocuments)+1)
	for _, name := range releaseCommands {
		output := filepath.Join(binaryDirectory, name)
		if built, buildErr := processcontrol.CombinedOutput(context.Background(), processcontrol.Command{
			Path: "go",
			Args: []string{
				"build",
				"-trimpath",
				"-buildvcs=false",
				"-ldflags=-s -w -buildid= " + identities,
				"-o", output,
				"./cmd/" + name,
			},
			Dir: root,
			Env: releaseEnvironment(),
		}); buildErr != nil {
			return nil, fmt.Errorf("release: build %s: %w\n%s", name, buildErr, built)
		}
		data, readErr := os.ReadFile(output)
		if readErr != nil {
			return nil, readErr
		}
		entries = append(entries, archiveEntry{Name: path.Join("bin", name), Data: data, Mode: 0o755})
	}
	documents, err := releaseFiles(root)
	if err != nil {
		return nil, err
	}
	for _, name := range documents {
		data, readErr := os.ReadFile(filepath.Join(root, filepath.FromSlash(name)))
		if readErr != nil {
			return nil, readErr
		}
		entries = append(entries, archiveEntry{Name: name, Data: data, Mode: clioptions.OutputFileMode})
	}
	sort.Slice(entries, func(i, j int) bool { return entries[i].Name < entries[j].Name })
	var checksums strings.Builder
	for _, entry := range entries {
		sum := sha256.Sum256(entry.Data)
		fmt.Fprintf(&checksums, "%s  %s\n", hex.EncodeToString(sum[:]), entry.Name)
	}
	entries = append(entries, archiveEntry{
		Name: "SHA256SUMS",
		Data: []byte(checksums.String()),
		Mode: clioptions.OutputFileMode,
	})
	sort.Slice(entries, func(i, j int) bool { return entries[i].Name < entries[j].Name })
	return createArchive(entries)
}

// releaseFiles are the files releaseDocuments name under root, a directory's in its order of names.
func releaseFiles(root string) ([]string, error) {
	var files []string
	for _, name := range releaseDocuments {
		entries, err := os.ReadDir(filepath.Join(root, filepath.FromSlash(name)))
		if errors.Is(err, syscall.ENOTDIR) {
			// A name no directory holds is a file of its own.
			files = append(files, name)
			continue
		}
		if err != nil {
			return nil, err
		}
		for _, entry := range entries {
			if !entry.IsDir() {
				files = append(files, path.Join(name, entry.Name()))
			}
		}
	}
	return files, nil
}

func readReleaseVersion(root string) (string, error) {
	raw, err := os.ReadFile(filepath.Join(root, versionFile))
	if err != nil {
		return "", fmt.Errorf("release: read %s: %w", versionFile, err)
	}
	version := strings.TrimSpace(string(raw))
	if !validVersion(version) {
		return "", fmt.Errorf("release: invalid version %q", version)
	}
	return version, nil
}

func releaseArchiveName(version string) string {
	return "overgo-v" + version + "-linux-amd64.zip"
}

func executableOutsideBin(root string) (string, error) {
	raw, err := clioptions.CombinedOutputIn(
		root, os.Environ(), "git", "ls-files", "-co", "--exclude-standard", "-z", "--", ".",
	)
	if err != nil {
		return "", fmt.Errorf("release: enumerate eligible repository files: %w", err)
	}
	var candidates []string
	for name := range strings.SplitSeq(raw, "\x00") {
		name = filepath.ToSlash(name)
		if name == "" || strings.HasPrefix(name, "bin/") {
			continue
		}
		executable, err := isExecutable(filepath.Join(root, filepath.FromSlash(name)))
		if errors.Is(err, fs.ErrNotExist) {
			// git lists a deleted tracked file, which holds nothing to release.
			continue
		}
		if err != nil {
			return "", err
		}
		if !executable {
			continue
		}
		candidates = append(candidates, name)
	}
	slices.Sort(candidates)
	if len(candidates) == 0 {
		return "", nil
	}
	return candidates[0], nil
}

// foreignFileInBin reports the first non-executable file under bin/.
// The directory is the sole executable destination, so anything else
// in it is stray working state a release must not silently absorb.
func foreignFileInBin(root string) (string, error) {
	binRoot := filepath.Join(root, "bin")
	entries, err := os.ReadDir(binRoot)
	if errors.Is(err, os.ErrNotExist) {
		return "", nil
	}
	if err != nil {
		return "", err
	}
	for _, entry := range entries {
		if entry.IsDir() {
			return path.Join("bin", entry.Name()), nil
		}
		executable, err := isExecutable(filepath.Join(binRoot, entry.Name()))
		if err != nil {
			return "", err
		}
		if !executable {
			return path.Join("bin", entry.Name()), nil
		}
	}
	return "", nil
}

func createArchive(entries []archiveEntry) ([]byte, error) {
	var output bytes.Buffer
	writer := zip.NewWriter(&output)
	fixed := time.Date(1980, 1, 1, 0, 0, 0, 0, time.UTC)
	for _, entry := range entries {
		if entry.Name == "" ||
			strings.Contains(entry.Name, "\\") ||
			strings.HasPrefix(entry.Name, "/") ||
			path.Clean(entry.Name) != entry.Name ||
			strings.HasPrefix(entry.Name, "../") {
			return nil, fmt.Errorf("release: invalid archive path %q", entry.Name)
		}
		header := &zip.FileHeader{Name: entry.Name, Method: zip.Store}
		header.SetModTime(fixed)
		header.SetMode(entry.Mode)
		file, err := writer.CreateHeader(header)
		if err != nil {
			return nil, err
		}
		if _, err := io.Copy(file, bytes.NewReader(entry.Data)); err != nil {
			return nil, err
		}
	}
	if err := writer.Close(); err != nil {
		return nil, err
	}
	return output.Bytes(), nil
}

func releaseEnvironment() []string {
	result := make([]string, 0, len(os.Environ())+3)
	for _, value := range os.Environ() {
		key, _, _ := strings.Cut(value, "=")
		switch strings.ToUpper(key) {
		case "CGO_ENABLED", "GOOS", "GOARCH":
			continue
		}
		result = append(result, value)
	}
	// The CUDA libraries are opened through cgo (internal/cuda/dynlib), so the release builds with it, for Linux, which
	// overgo runs on (linux-only/windows-code-goes; SQA-706: it built for Windows without cgo, and could not build).
	return append(result, "CGO_ENABLED=1", "GOOS=linux", "GOARCH=amd64")
}

// elfMagic opens every Linux executable.
var elfMagic = []byte{0x7f, 'E', 'L', 'F'}

// isExecutable says the file at path is a Linux executable: an ELF image, which a build writes and no source is. A
// file shorter than the magic is none.
func isExecutable(path string) (executable bool, err error) {
	file, err := os.Open(path)
	if err != nil {
		return false, err
	}
	defer func() { err = errors.Join(err, file.Close()) }()
	head := make([]byte, len(elfMagic))
	switch _, err = io.ReadFull(file, head); {
	case errors.Is(err, io.EOF), errors.Is(err, io.ErrUnexpectedEOF):
		return false, nil
	case err != nil:
		return false, err
	}
	return bytes.Equal(head, elfMagic), nil
}
