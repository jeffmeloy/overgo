package main

import (
	"archive/zip"
	"bytes"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/testcheck"
)

// TestReleaseCommandsIncludeDiffusion holds the release to commands that
// exist: every one it builds is a command directory holding Go source, the
// diffusion command among them and the store and model-file tools as their
// one command each.
func TestReleaseCommandsIncludeDiffusion(t *testing.T) {
	for _, want := range []string{"diffusion", "gguf", "overgodb"} {
		if !slices.Contains(releaseCommands, want) {
			t.Errorf("release commands %v lack %s", releaseCommands, want)
		}
	}
	for _, command := range releaseCommands {
		if sources, _ := filepath.Glob(filepath.Join("..", command, "*.go")); len(sources) == 0 {
			t.Errorf("release command %s has no source under cmd/%s", command, command)
		}
	}
}

func TestReleaseDocumentsExist(t *testing.T) {
	root := filepath.Join("..", "..")
	for _, name := range releaseDocuments {
		if _, err := os.Stat(filepath.Join(root, filepath.FromSlash(name))); err != nil {
			t.Errorf("release document %s: %v", name, err)
		}
	}
}

func TestReleaseVersionAndArchiveLayout(t *testing.T) {
	root := t.TempDir()
	git := exec.Command("git", "init", "--quiet")
	git.Dir = root
	if output, err := git.CombinedOutput(); err != nil {
		t.Fatalf("git init: %v: %s", err, output)
	}
	testcheck.NoError(t, os.Mkdir(filepath.Join(root, "bin"), 0o755))
	testcheck.NoError(t, os.WriteFile(filepath.Join(root, versionFile), []byte("0.1.1\n"), 0o600))
	version, err := readReleaseVersion(root)
	testcheck.NoError(t, err)
	if version != "0.1.1" || releaseArchiveName(version) != "overgo-v0.1.1-linux-amd64.zip" {
		t.Fatalf("version=%q archive=%q", version, releaseArchiveName(version))
	}
	testcheck.NoError(t, os.WriteFile(filepath.Join(root, "bin", "server"), elfImage, 0o600))
	outside, err := executableOutsideBin(root)
	testcheck.NoError(t, err)
	if outside != "" {
		t.Fatalf("bin executable reported outside bin: %s", outside)
	}
	testcheck.NoError(t, os.WriteFile(filepath.Join(root, "stray"), elfImage, 0o600))
	outside = testcheck.Must(executableOutsideBin(root))(t)
	if outside != "stray" {
		t.Fatalf("outside executable = %q", outside)
	}
	testcheck.NoError(t, os.WriteFile(filepath.Join(root, ".gitignore"), []byte(".tools/\n"), 0o600))
	testcheck.NoError(t, os.Mkdir(filepath.Join(root, ".tools"), 0o755))
	testcheck.NoError(t, os.WriteFile(filepath.Join(root, ".tools", "compiler"), elfImage, 0o600))
	testcheck.NoError(t, os.Remove(filepath.Join(root, "stray")))
	outside, err = executableOutsideBin(root)
	if err != nil || outside != "" {
		t.Fatalf("ignored toolchain executable = (%q, %v)", outside, err)
	}
}

// TestBinHygiene pins the bin/ ownership contract: executables are the
// only admitted residents, and any other working file fails the
// release before an archive exists.
func TestBinHygiene(t *testing.T) {
	root := t.TempDir()
	foreign, err := foreignFileInBin(root)
	if err != nil || foreign != "" {
		t.Fatalf("absent bin = (%q, %v)", foreign, err)
	}
	testcheck.NoError(t, os.Mkdir(filepath.Join(root, "bin"), 0o755))
	testcheck.NoError(t, os.WriteFile(filepath.Join(root, "bin", "server"), elfImage, 0o600))
	foreign, err = foreignFileInBin(root)
	if err != nil || foreign != "" {
		t.Fatalf("executable-only bin = (%q, %v)", foreign, err)
	}
	testcheck.NoError(t, os.WriteFile(filepath.Join(root, "bin", "triage.json"), []byte("{}"), 0o600))
	foreign, err = foreignFileInBin(root)
	if err != nil || foreign != "bin/triage.json" {
		t.Fatalf("foreign file = (%q, %v)", foreign, err)
	}
}

func TestReleaseIntegrityContract(t *testing.T) {
	for _, historical := range []string{
		"docs/IMPLEMENTATION_LOG.md", "docs/adaptive_new_parity_report.md", "docs/training_plan.md",
	} {
		if slices.Contains(releaseDocuments, historical) {
			t.Errorf("chronological assessment shipped in release: %s", historical)
		}
	}
	for _, durable := range []string{"docs/COMPATIBILITY.md", "docs/TRAINING_COMPATIBILITY.md", "docs/OVERGODB_IMPORT.md", "SBOM.cdx.json"} {
		if !slices.Contains(releaseDocuments, durable) {
			t.Errorf("durable release document missing: %s", durable)
		}
	}
}

func TestCreateArchiveIsDeterministic(t *testing.T) {
	entries := []archiveEntry{
		{Name: "bin/tool", Data: []byte("binary"), Mode: 0o755},
		{Name: "README.md", Data: []byte("readme"), Mode: 0o644},
	}
	first := testcheck.Must(createArchive(entries))(t)
	second := testcheck.Must(createArchive(entries))(t)
	if !bytes.Equal(first, second) {
		t.Fatal("archives differ")
	}
	reader := testcheck.Must(zip.NewReader(bytes.NewReader(first), int64(len(first))))(t)
	if len(reader.File) != 2 || reader.File[0].Modified.Year() != 1980 {
		t.Fatalf("archive files = %+v", reader.File)
	}
}

func TestCreateArchiveRejectsUnsafePath(t *testing.T) {
	for _, name := range []string{`..\bad`, "../bad", "/absolute"} {
		if _, err := createArchive([]archiveEntry{{Name: name, Data: []byte("x")}}); err == nil {
			t.Fatalf("unsafe archive path %q was accepted", name)
		}
	}
}

// TestAReleaseCarriesItsNotices holds a release to the notices its binaries' compiled-in code requires go with them:
// on 2026-11-08 releaseDocuments named neither LICENSE nor licenses/, and MIT and Apache notices must go with binaries.
// A release's files hold LICENSE and every file of licenses/.
func TestAReleaseCarriesItsNotices(t *testing.T) {
	t.Parallel()
	root := filepath.Join("..", "..")
	files := testcheck.Must(releaseFiles(root))(t)
	notices := testcheck.Must(os.ReadDir(filepath.Join(root, "licenses")))(t)
	if !slices.Contains(files, "LICENSE") || len(notices) == 0 {
		t.Fatalf("a release holds %v, with no LICENSE or no notices", files)
	}
	for _, notice := range notices {
		if !slices.Contains(files, "licenses/"+notice.Name()) {
			t.Fatalf("a release holds %v, without licenses/%s", files, notice.Name())
		}
	}
}

// elfImage is what a Linux build writes first, which marks an executable for the release's hygiene.
var elfImage = append(slices.Clone(elfMagic), "built"...)
