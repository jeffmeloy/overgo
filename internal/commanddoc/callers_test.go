package commanddoc

import (
	"context"
	"errors"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/gitauthority"
	"overgo/internal/testcheck"
)

// trackedTexts reads the tracked code, document and script files of the
// checkout at root, except the generated manifest and the plan. A tracked file
// the working tree no longer holds, a deletion not staged yet, is absent: the
// tree shows no caller there, and a landing that deletes a file is not refused
// for it.
func trackedTexts(ctx context.Context, root string) (map[string]string, error) {
	listed, err := gitauthority.Query(ctx, root, "ls-files")
	if err != nil {
		return nil, err
	}
	texts := map[string]string{}
	for path := range strings.FieldsSeq(string(listed)) {
		if path == "docs/api_manifest.json" || path == "docs/plan.json" || !strings.HasSuffix(path, ".go") && !strings.HasSuffix(path, ".md") &&
			!strings.HasSuffix(path, ".json") && !strings.HasSuffix(path, ".sh") {
			continue
		}
		data, err := os.ReadFile(filepath.Join(root, filepath.FromSlash(path)))
		if errors.Is(err, fs.ErrNotExist) {
			continue
		}
		if err != nil {
			return nil, err
		}
		texts[path] = string(data)
	}
	return texts, nil
}

// TestTrackedTextsSkipAFileDeletedBeforeItIsStaged holds a deletion in the
// working tree, which git still lists until it is staged, to being absent
// from the texts rather than an error.
func TestTrackedTextsSkipAFileDeletedBeforeItIsStaged(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	git := func(arguments ...string) {
		t.Helper()
		command := exec.Command("git", append([]string{"-c", "user.name=fixture", "-c", "user.email=fixture@example.com", "-c", "commit.gpgsign=false"}, arguments...)...)
		command.Dir = root
		if output, err := command.CombinedOutput(); err != nil {
			t.Fatalf("git %v: %v: %s", arguments, err, output)
		}
	}
	for _, name := range []string{"kept.md", "deleted.md"} {
		testcheck.NoError(t, os.WriteFile(filepath.Join(root, name), []byte("see cmd/tool"), 0o600))
	}
	git("init", "-q")
	git("add", "-A")
	git("commit", "-q", "-m", "tracked")
	testcheck.NoError(t, os.Remove(filepath.Join(root, "deleted.md")))
	texts, err := trackedTexts(t.Context(), root)
	if err != nil || len(texts) != 1 || texts["kept.md"] == "" {
		t.Fatalf("texts of a tree with one file deleted before it is staged = %v, %v, want kept.md alone", texts, err)
	}
}

// namedOutside reports whether any file outside cmd/<name>/ names the command
// as a whole path segment, so cmd/benchmark-report does not count for cmd/benchmark.
func namedOutside(texts map[string]string, name string) bool {
	mention := "cmd/" + name
	for path, text := range texts {
		if strings.HasPrefix(path, mention+"/") {
			continue
		}
		for rest := text; ; {
			at := strings.Index(rest, mention)
			if at < 0 {
				break
			}
			rest = rest[at+len(mention):]
			if rest == "" || !strings.ContainsRune("abcdefghijklmnopqrstuvwxyz0123456789-", rune(rest[0])) {
				return true
			}
		}
	}
	return false
}
