package landing

import (
	"fmt"
	"os"
	"strings"
	"testing"

	"overgo/internal/clioptions"
)

// TestARefusalSaysItsReasonBeforeItsCommand holds a refused command's record to its reason (the owner's review,
// 2026-11-14): a command's failure previously opened with the command, so four device lane refusals on record led with
// "go run ./cmd/device-lane -paths-file ...: exit 1". A lane whose step fails with output that is no test's, ending on
// the line that names the failed step, and run with a long paths file, is recorded by that last line.
func TestARefusalSaysItsReasonBeforeItsCommand(t *testing.T) {
	const child, failed = "OVERGO_LANDING_REASON_CHILD", "lane: go test ./internal/cuda/executor failed"
	if os.Getenv(child) != "" {
		fmt.Println("step 2 of 3: go test ./internal/cuda/executor")
		fmt.Fprintln(os.Stderr, failed)
		os.Exit(1)
	}
	t.Setenv(child, "1")
	paths := strings.Repeat("C:/Users/someone/AppData/Local/Temp/", 8) + "overgo-landing-paths.txt"
	_, err := (&landing{}).runIn(t.Context(), t.TempDir(), os.Environ(), os.Args[0], "-test.run=^TestARefusalSaysItsReasonBeforeItsCommand$", "lane", "-paths-file", paths)
	if err == nil {
		t.Fatal("the failing lane's command was taken")
	}
	if refusal := Classify("row/do", "gate: land: lanes: lane cuda: "+testFailure("", err).Error()); !strings.Contains(refusal.Cause, failed) {
		t.Errorf("the lane's refusal is recorded as %q; want its cause to hold the line the lane failed on, %q", refusal.Cause, failed)
	}
}

// TestGoRunRefusalKeepsTheUnderlyingError exercises the wrapper used for
// generated files. The refusal stores only the first line of the error.
func TestGoRunRefusalKeepsTheUnderlyingError(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	writeModule(t, root, map[string]string{"main.go": `package main
import ("fmt"; "os"; "strings")
func main() {
	fmt.Println(strings.Repeat("report row", 500))
	fmt.Fprintln(os.Stderr, "validate: claims differ")
	os.Exit(1)
}
`})
	out, err := (&landing{}).runIn(t.Context(), root, os.Environ(), "go", "run", "main.go")
	if err == nil {
		t.Fatal("failed go run accepted")
	}
	first, tail, _ := strings.Cut(err.Error(), "\n")
	const reason = "validate: claims differ"
	if !strings.HasPrefix(first, reason+" (exit 1, go run main.go)") || !strings.Contains(Classify("row/do", "fix: "+err.Error()).Cause, reason) {
		t.Errorf("lost command error in %q", first)
	}
	if want := clioptions.Tail(out+reason+"\nexit status 1\n", clioptions.DiagnosticTailBytes); tail != want {
		t.Errorf("bounded diagnostic differs, got %q", tail)
	}
}
