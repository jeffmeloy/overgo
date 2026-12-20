package planverify

import (
	"errors"
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/testcheck"
)

// checkModule gives each verifier a private native Go module and an ordered call log.
func checkModule(t *testing.T) (string, string, func() string) {
	t.Helper()
	directory, log := t.TempDir(), filepath.Join(t.TempDir(), "log")
	const mark = `
func mark(name string) {
	file, err := os.OpenFile(os.Getenv("SMOKE_LOG"), os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o600)
	if err != nil {
		panic(err)
	}
	defer file.Close()
	if _, err := file.WriteString(name + "\n"); err != nil {
		panic(err)
	}
}
`
	for name, content := range map[string]string{
		"go.mod": "module fixture\n\ngo 1.26\n",
		"probe_test.go": `package fixture
import (
	"os"
	"testing"
)
` + mark + `
func TestHost(t *testing.T) { mark("host") }
func TestSkipped(t *testing.T) { t.Skip("no fixture") }
func TestFailing(t *testing.T) { t.Fatal("wrong") }
func TestLater(t *testing.T) {
	if os.Getenv("PHRASE") != "a && b" {
		t.Fatal("lost quoting")
	}
	mark("later")
}
`,
		"model_test.go": `//go:build modeltest

package fixture
import "testing"
func TestModel(t *testing.T) { mark("model") }
`,
		"gap/main.go": `package main
import "os"
func main() { mark("gap " + os.Args[1]) }
` + mark,
	} {
		testcheck.WriteTextFile(t, directory, name, content)
	}
	written := func() string {
		data, err := os.ReadFile(log)
		if err != nil && !errors.Is(err, os.ErrNotExist) {
			t.Fatal(err)
		}
		return string(data)
	}
	return directory, log, written
}

// TestEmptySelectorStopsTheNextTest requires each invocation to supply its own evidence.
func TestEmptySelectorStopsTheNextTest(t *testing.T) {
	t.Parallel()
	dir, log, written := checkModule(t)
	env := []string{"SMOKE_LOG=" + log}
	const later = "PHRASE='a && b' go test -count=1 . -run '^TestLater$'"
	for _, name := range []string{"TestMissing", "TestSkipped"} {
		command := "go test . -count=1 -run '^" + name + "$'&&" + later
		_, err := Execute(t.Context(), dir, command, env)
		if !errors.Is(err, ErrVacuous) || written() != "" {
			t.Fatalf("%s: got %v, later calls %q", name, err, written())
		}
	}
	_, err := Execute(t.Context(), dir, later+" && "+later, env)
	testcheck.NoError(t, err)
	if got := written(); got != "later\nlater\n" {
		t.Fatalf("two identical invocations wrote %q", got)
	}
}

// TestACheckRunsOnce counts a standalone host check in the module's log.
func TestACheckRunsOnce(t *testing.T) {
	t.Parallel()
	dir, log, written := checkModule(t)
	_, err := Execute(t.Context(), dir, "go test ./... -count=1 -run '^TestHost$'", []string{"SMOKE_LOG=" + log})
	testcheck.NoError(t, err)
	if got := written(); got != "host\n" {
		t.Fatalf("one invocation wrote %q", got)
	}
}
