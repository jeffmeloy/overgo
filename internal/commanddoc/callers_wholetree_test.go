//go:build wholetree

// The callers check reads every tracked text of the repository, so go test would key this package's suite on the whole
// tree: built apart, it runs in the landing's invariants stage (SQA-721).

package commanddoc

import (
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/testcheck"
)

// TestEveryCommandHasACaller holds every shipped command to a caller the tree
// shows -- code, a script, a document or a test that names cmd/<name> outside
// the command's own directory -- or to a declared identity in Declared (owner
// directive 2026-09-24: a command nothing refers to is declared, not deleted).
// The generated API manifest and the plan, which name every command or the
// ones under review, are not callers.
func TestEveryCommandHasACaller(t *testing.T) {
	t.Parallel()
	root := filepath.Join("..", "..")
	texts := testcheck.Must(trackedTexts(t.Context(), root))(t)
	commands := testcheck.Must(os.ReadDir(filepath.Join(root, "cmd")))(t)
	for _, command := range commands {
		name := command.Name()
		// A command is a directory holding Go source; one left holding only
		// ignored files, a store a test wrote there, is none.
		sources := testcheck.Must(filepath.Glob(filepath.Join(root, "cmd", name, "*.go")))(t)
		if !command.IsDir() || len(sources) == 0 || Declared()[name].Command.Purpose != "" || namedOutside(texts, name) {
			continue
		}
		t.Errorf("cmd/%s has no caller the tree shows and no declared identity in commanddoc.Declared", name)
	}
	for name, descriptor := range Declared() {
		if descriptor.Command.Name != name || descriptor.Command.Audience == "" {
			t.Errorf("declared command %s is incomplete: %+v", name, descriptor.Command)
		}
	}
}
