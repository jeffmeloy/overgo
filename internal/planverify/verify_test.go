package planverify

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/clioptions"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
)

func TestAdjacentDeviceBuildsShareOneTurn(t *testing.T) {
	var held bool
	var turns, ran int
	v := Verifier{
		CUDA: func(run func() error) error {
			turns++
			held = true
			defer func() { held = false }()
			return run()
		},
		Test: func(test runrecord.VerifySegment) (bool, error) {
			ran++
			if held == (test.Packages[0] == "./host") {
				t.Errorf("turn held %v for %q", held, test.Source)
			}
			return true, nil
		},
	}
	const chain = "go test -tags=modeltest ./a && go test --tags=cudatest ./b && go test ./host && go test --tags integration ./c"
	_, err := v.Execute(t.Context(), t.TempDir(), chain, nil)
	testcheck.NoError(t, err)
	if turns != 2 || ran != 4 {
		t.Fatalf("%d turns for %d invocations", turns, ran)
	}
}

func TestMixedVerifierRepeatEvidence(t *testing.T) {
	for _, test := range []struct {
		name, source, auxiliary, wantError string
	}{
		{
			name:      "ordinary auxiliary output",
			source:    "package probe\nimport \"testing\"\nfunc TestBehavior(t *testing.T) {}\n",
			auxiliary: "printf 'smoke: passed=1 failed=0\\n'",
		},
		{
			name:      "malformed evidence",
			source:    "package probe\nimport \"testing\"\nfunc TestBehavior(t *testing.T) {}\n",
			auxiliary: "printf '{malformed\\n'", wantError: "VACUOUS",
		},
	} {
		t.Run(test.name, func(t *testing.T) {
			directory := t.TempDir()
			for name, content := range map[string]string{
				"go.mod":        "module example.com/probe\n\ngo 1.26\n",
				"probe_test.go": test.source,
			} {
				testcheck.NoError(t, os.WriteFile(filepath.Join(directory, name), []byte(content), 0600))
			}
			verdict, err := Execute(t.Context(), directory, "go test ./... -count=1 && "+test.auxiliary, nil)
			if test.wantError != "" {
				if err == nil || !strings.Contains(err.Error(), test.wantError) {
					t.Fatalf("verdict=%s error=%v; want %s", verdict, err, test.wantError)
				}
				return
			}
			if err != nil || verdict != runrecord.VerdictBitwiseDeterministic {
				t.Fatalf("verdict=%s error=%v", verdict, err)
			}
		})
	}
}

// TestExecuteClassifiesReportedTestFailuresAsAssertions pins SQA-554: a
// test-running command such as cmd/webui-lane reports failed tests on a
// "failed tests/packages: " line; named test failures classify as ErrAssertion
// while package-only build failures and discovery errors stay ErrFailed alone.
func TestExecuteClassifiesReportedTestFailuresAsAssertions(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	for _, tc := range []struct {
		name          string
		line          string
		wantAssertion bool
	}{
		{"browser assertion", "failed tests/packages: overgo/internal/server: TestBrowserPage, overgo/internal/server", true},
		{"interrupted command", "failed tests/packages: probe, probe: TestRead (did not finish)", false},
		{"failed beside interrupted", "failed tests/packages: probe: TestWrite, probe, probe: TestRead (did not finish)", true},
		{"interrupted stream", `{"Action":"run","Package":"probe","Test":"TestRead"}
{"Action":"output","Package":"probe","Test":"TestRead","Output":"probe: TestOther\n"}
{"Action":"fail","Package":"probe"}`, false},
		{"failed beside interrupted stream", `{"Action":"run","Package":"probe","Test":"TestRead"}
{"Action":"fail","Package":"probe","Test":"TestWrite"}
{"Action":"fail","Package":"probe"}`, true},
		{"unread events before command summary", "{malformed event\nfailed tests/packages: probe: TestRead", false},
		{"package build failure", "failed tests/packages: overgo/internal/server", false},
		{"discovery build failure", "webui-lane: browser test discovery exited 1", false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, err := Execute(t.Context(), dir, "printf '%s\\n' '"+tc.line+"' && false", nil)
			if !errors.Is(err, ErrFailed) {
				t.Fatalf("err = %v; want ErrFailed", err)
			}
			if got := errors.Is(err, ErrAssertion); got != tc.wantAssertion {
				t.Fatalf("errors.Is(err, ErrAssertion) = %v, want %v (err=%v)", got, tc.wantAssertion, err)
			}
		})
	}
}

// TestCommandFailureLeadsWithItsCause keeps the reason on the one line
// retained by landing and undo even after a table pushes it past the tail.
func TestCommandFailureLeadsWithItsCause(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	const reason = "validate: what a cycle measures moved"
	const summary = "failed tests/packages: probe: TestRead"
	table := strings.Repeat("model score\n", clioptions.DiagnosticTailBytes/len("model score\n")+1)
	for _, c := range []struct{ output, first string }{
		{table + reason + "\n\n", reason},
		{table + reason + "\nexit status 1\n", reason},
		{table + reason + "\nexit status 125\nexit status 1\n", reason},
		{table + reason + "\nexit status unknown\n", "exit status unknown"},
		{table + summary + "\n" + reason + "\nexit status 1\n", summary},
	} {
		_, err := Execute(t.Context(), root, "printf '%s' '"+c.output+"' && false", nil)
		if !errors.Is(err, ErrFailed) || errors.Is(err, ErrAssertion) != (c.first == summary) {
			t.Fatalf("wrong failure class: %v", err)
		}
		first, rest, _ := strings.Cut(err.Error(), "\n")
		if !strings.HasSuffix(first, c.first) {
			t.Errorf("first line %q, want %q", first, c.first)
		}
		if c.first == reason && rest != clioptions.Tail(c.output, clioptions.DiagnosticTailBytes) {
			t.Error("lost bounded diagnostic tail")
		}
	}
}
