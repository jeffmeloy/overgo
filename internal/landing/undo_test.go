package landing

import (
	"bytes"
	"strings"
	"testing"

	"overgo/internal/plan"
)

const (
	// undoneValue is the fixture's production Go before the change, and undoneCheck the row's check.
	undoneValue = "// Package p is a fixture.\npackage p\n\n// Value is the fixture's value.\nfunc Value() int { return 1 }\n"
	undoneCheck = "go test ./p -run '^TestValue$' -count=1"
	// caughtTest asserts the changed value, which the value before the change fails; unbuiltTest calls a function the
	// change adds, so it does not build without the change.
	caughtTest  = "func TestValue(t *testing.T) {\n\tt.Parallel()\n\tif Value() != 2 {\n\t\tt.Fatal(Value())\n\t}\n}\n"
	unbuiltTest = "func TestValue(t *testing.T) {\n\tt.Parallel()\n\tif Twice() != 2 {\n\t\tt.Fatal(Twice())\n\t}\n}\n"
	// twice is the function the unbuilt change adds.
	twice = "\n// Twice is twice the value.\nfunc Twice() int { return 2 * Value() }\n"
)

// undone runs the gate's verify over a change that writes source as the fixture's production Go and test as its test,
// on a row of class whose check is undoneCheck; it returns the landing it ran.
func undone(t *testing.T, class, source, test string) (*landing, error) {
	t.Helper()
	return undoneBy(t, undoneCheck, class, source, test)
}

// undoneBy is undone with the row's check named, and no test written where test is empty.
func undoneBy(t *testing.T, check, class, source, test string) (*landing, error) {
	t.Helper()
	fixture := newRowFixture(t, map[string]string{"p/p.go": undoneValue})
	editPlan(t, fixture, func(document *plan.Plan) {
		document.Items[0].Class = class
		document.Items[0].Steps[0].Verify = check
	})
	fixture.git("add", "-A")
	fixture.git("commit", "-q", "-m", "the row's check")
	fixture.write("p/p.go", source)
	if test != "" {
		fixture.write("p/p_test.go", "package p\n\nimport \"testing\"\n\n"+test)
	}
	l := fixture.candidate()
	// What the landing prints as it runs is kept, to be read back (printed).
	l.Log = &bytes.Buffer{}
	return l, l.verify(t.Context())
}

// printed is what a landing undone ran printed.
func printed(l *landing) string {
	if log, kept := l.Log.(*bytes.Buffer); kept {
		return log.String()
	}
	return ""
}

// TestTheLandingUndoesItsChangeAndTheCheckFails runs a landed step's check with the change's production Go restored
// and its tests kept: by hand, the lead undid each change and wrote what the check did. A behaviour change whose test
// fails on its assertion without it is caught and says so in the message, which carries no word of missing evidence;
// one whose test passes without it is refused.
// A change whose test does not build without it is TestAChangeWithoutUndoEvidenceLandsSayingSo's.
func TestTheLandingUndoesItsChangeAndTheCheckFails(t *testing.T) {
	t.Parallel()
	caught, err := undone(t, "", strings.Replace(undoneValue, "return 1", "return 2", 1), caughtTest)
	if message := caught.message(); err != nil || !strings.Contains(message, undoSection+"\n- with p/p.go restored to ") || !strings.Contains(message, "TestValue") ||
		strings.Contains(message, undoEvidenceTrailer) || strings.Contains(message, "No undo evidence") || strings.Contains(printed(caught), "has no undo evidence") {
		t.Errorf("a change its test catches without it ended as %v, its message:\n%s\nprinting:\n%s", err, message, printed(caught))
	}
	if _, err := undone(t, "", undoneValue+"\n// Twice is twice the value.\nfunc Twice() int { return 2 }\n",
		"func TestValue(t *testing.T) {\n\tt.Parallel()\n\tif Value() != 1 {\n\t\tt.Fatal(Value())\n\t}\n}\n"); err == nil || !strings.Contains(err.Error(), "production files restored") {
		t.Errorf("a change whose test passes without it ended as %v, want it refused", err)
	}
}

// TestAShrinkingFixIsProvedByUndo requires the same evidence after a net
// deletion as after an addition, including when only structure changed.
func TestAShrinkingFixIsProvedByUndo(t *testing.T) {
	t.Parallel()
	const fix = "package p\nfunc Value() int { return 2 }\n"
	caught, err := undone(t, "", fix, caughtTest)
	if err != nil || undoProof(caught.message()) != undoAssertion {
		t.Errorf("smaller fix missed the assertion: %v, %v", err, caught.undone)
	}
	if _, err := undone(t, "", fix, "func TestValue(t *testing.T) { if Value() < 1 { t.Fatal(Value()) } }\n"); err == nil || !strings.Contains(err.Error(), "proves nothing") {
		t.Errorf("smaller fix accepted a test passing both versions: %v", err)
	}
	// A constant replaces a function returning the same value. Inspect the
	// public binding in both builds so the old one fails an assertion.
	const folded = "package p\nconst Value = 1\n"
	structure, err := undone(t, "", folded, "func TestValue(t *testing.T) { if v, ok := any(Value).(int); !ok || v != 1 { t.Fatal(v, ok) } }\n")
	if err != nil || undoProof(structure.message()) != undoAssertion {
		t.Errorf("structural change missed the assertion: %v, %v", err, structure.undone)
	}
	unbuilt, err := undone(t, "", folded, "func TestValue(t *testing.T) { if Value != 1 { t.Fatal(Value) } }\n")
	if err != nil || undoProof(unbuilt.message()) != undoNoEvidence {
		t.Errorf("unbuildable reversal lost its missing evidence: %v, %v", err, unbuilt.undone)
	}
	t.Run("deleting an obsolete override", func(t *testing.T) {
		fixture := newRowFixture(t, map[string]string{
			"p/p.go":     "package p\nvar Value = 2\n",
			"p/stale.go": "package p\nfunc init() { Value = 1 }\n",
		})
		editPlan(t, fixture, func(document *plan.Plan) { document.Items[0].Steps[0].Verify = undoneCheck })
		fixture.git("add", "-A")
		fixture.git("commit", "-q", "-m", "stale override")
		fixture.git("rm", "p/stale.go")
		fixture.write("p/p_test.go", "package p\nimport \"testing\"\nfunc TestValue(t *testing.T) { if Value != 2 { t.Fatal(Value) } }\n")
		l := fixture.candidate()
		if err := l.verify(t.Context()); err != nil || undoProof(l.message()) != undoAssertion {
			t.Fatalf("deletion missed the assertion: %v, %v", err, l.undone)
		}
	})
}

// TestACommentOnlyChangeOwesNoFailingCheck holds the undo run to what a check can catch (plan-tool-friction): a change
// to production Go's comments and layout alone, as the declaration diff the lanes read says (codeChanges.silent), is
// not restored, so it takes no undo run, whether it rewords a comment, adding as many lines as it deletes, or lays a
// function out anew. A comment's fix could not land alone: its check passed with the change undone, and was refused as
// proving nothing.
func TestACommentOnlyChangeOwesNoFailingCheck(t *testing.T) {
	t.Parallel()
	kept := "func TestValue(t *testing.T) {\n\tt.Parallel()\n\tif Value() != 1 {\n\t\tt.Fatal(Value())\n\t}\n}\n"
	for name, source := range map[string]string{
		"a reworded comment": strings.Replace(undoneValue, "the fixture's value", "what the fixture holds", 1),
		"a function laid out anew, a comment added": strings.Replace(undoneValue, "func Value() int { return 1 }\n", "func Value() int {\n\treturn 1\n}\n", 1) +
			"\n// Unused is gone.\n",
	} {
		l, err := undone(t, "", source, kept)
		if err != nil || !strings.Contains(strings.Join(l.undone, "\n"), "only its comments and layout") {
			t.Errorf("%s of production Go ended as %v, %q; want no undo run", name, err, l.undone)
		}
	}
}

// TestTheUndoRunRunsEveryKindOfCheck holds the undo run to a step's check whatever it runs
// (undo-every-check/every-kind): it ran a check only where it ran a go test, saying "none run: no check runs a go
// test" of any other, so a step checked by a command that passes as well without the change landed unproved. A
// command that passes with the change's production Go restored is refused; one that fails there is the change's
// evidence.
func TestTheUndoRunRunsEveryKindOfCheck(t *testing.T) {
	t.Parallel()
	changed := strings.Replace(undoneValue, "return 1", "return 2", 1)
	if _, err := undoneBy(t, "test -f p/p.go", "", changed, ""); err == nil || !strings.Contains(err.Error(), "proves nothing") {
		t.Errorf("a change checked by a command that passes without it ended as %v, want it refused", err)
	}
	caught, err := undoneBy(t, "grep -q 'return 2' p/p.go", "", changed, "")
	if undone := strings.Join(caught.undone, "\n"); err != nil || !strings.Contains(undone, "grep -q 'return 2' p/p.go fails") {
		t.Errorf("a change checked by a command that fails without it ended as %v, its undo %q; want it caught", err, undone)
	}
}

// TestTheUndoRunJudgesEachStepByItsFiles holds the undo run to each step's own files (undo-every-check/per-step): a
// batch's undo run restored every step's production and ran every check, so on 2026-11-14 identity-gate's check, of a
// change to tests alone, passed beside steps with production and refused the batch. A batch of a step whose check
// catches its production change and a step of tests alone lands: the first's check fails with its production
// restored, the second's takes no undo run.
func TestTheUndoRunJudgesEachStepByItsFiles(t *testing.T) {
	t.Parallel()
	fixture := newRowFixture(t, map[string]string{"p/p.go": undoneValue, "q/q.go": "// Package q is a fixture.\npackage q\n"})
	editPlan(t, fixture, func(document *plan.Plan) {
		document.Items[0].Steps[0].Verify, document.Items[0].Steps[0].Files = undoneCheck, []string{"p"}
		document.Items[0].Steps = append(document.Items[0].Steps, plan.Step{ID: "tests", Title: "q's test",
			Verify: "go test ./q -run '^TestQ$' -count=1", Files: []string{"q/q_test.go"}})
	})
	fixture.git("add", "-A")
	fixture.git("commit", "-q", "-m", "the row's checks")
	fixture.write("p/p.go", strings.Replace(undoneValue, "return 1", "return 2", 1))
	fixture.write("p/p_test.go", "package p\n\nimport \"testing\"\n\n"+caughtTest)
	fixture.write("q/q_test.go", "package q\n\nimport \"testing\"\n\nfunc TestQ(t *testing.T) { t.Parallel() }\n")
	l := fixture.candidateOf("row/do,row/tests")
	l.Log = &bytes.Buffer{}
	err := l.verify(t.Context())
	if undone := strings.Join(l.undone, "\n"); err != nil || !strings.Contains(undone, "with p/p.go restored to ") ||
		!strings.Contains(undone, "go test ./q -run '^TestQ$' -count=1: none run") {
		t.Errorf("a batch of a production step and a step of tests alone ended as %v, its undo:\n%s", err, undone)
	}
}

// TestAMovedTestIsUndoneWhereItMoved holds the undo to a change that moves its test to another file: on 2026-11-11 the
// undo kept the file the change moved it from, so the test was declared in both, the package built in neither, and
// test-reuse's check was refused as no evidence though it failed on its assertion with the old code. The moved test
// runs once in the undone tree and catches the change.
func TestAMovedTestIsUndoneWhereItMoved(t *testing.T) {
	t.Parallel()
	before := "func TestValue(t *testing.T) {\n\tt.Parallel()\n\tif Value() != 1 {\n\t\tt.Fatal(Value())\n\t}\n}\n"
	fixture := newRowFixture(t, map[string]string{"p/p.go": undoneValue, "p/old_test.go": "package p\n\nimport \"testing\"\n\n" + before})
	editPlan(t, fixture, func(document *plan.Plan) {
		document.Items[0].Steps[0].Verify = undoneCheck
	})
	fixture.git("add", "-A")
	fixture.git("commit", "-q", "-m", "the row's check")
	fixture.write("p/p.go", strings.Replace(undoneValue, "return 1", "return 2", 1))
	fixture.git("mv", "p/old_test.go", "p/moved_test.go")
	fixture.write("p/moved_test.go", "package p\n\nimport \"testing\"\n\n"+caughtTest)
	l := fixture.candidate()
	l.Log = &bytes.Buffer{}
	err := l.verify(t.Context())
	if undone := strings.Join(l.undone, "\n"); err != nil || !strings.Contains(undone, "TestValue") || strings.Contains(undone, "before a test asserts") {
		t.Errorf("a change that moves its test ended as %v, its undo:\n%s\nprinting:\n%s", err, undone, printed(l))
	}
}

// TestAChangeWithoutUndoEvidenceLandsSayingSo holds a change none of whose checks builds without it to landing, and to
// saying so where it is read: its log, its message's Change section, which opens with the checks that are no evidence,
// and the trailer Undo-Evidence: none, which git log counts. It was refused unless its step gave a line of reason, and
// 10 of 61 recorded refusals were that one, the reasons one sentence repeated (the owner's review, 2026-11-14).
func TestAChangeWithoutUndoEvidenceLandsSayingSo(t *testing.T) {
	t.Parallel()
	unbuilt, err := undone(t, "", undoneValue+twice, unbuiltTest)
	unbuilt.composed = "subject\n\nCause:\n- a cause\n\nChange:\n- a change\n"
	if message := unbuilt.message(); err != nil || !strings.Contains(message, "\n"+undoEvidenceTrailer+": none\n") ||
		!strings.Contains(message, "Change:\n- No undo evidence: "+undoneCheck) ||
		!strings.Contains(printed(unbuilt), "has no undo evidence: "+undoneCheck) {
		t.Errorf("a change whose check does not build without it ended as %v, its message:\n%s\nprinting:\n%s", err, message, printed(unbuilt))
	}
}

// TestAnUndoRestoresWhatAPackageEmbeds undoes a change to a file its package embeds, which changes what the package
// does as Go would (undo-embeds/do): with the file restored the check fails on its assertion, and the message says so.
// The undo had restored production Go alone, so a change that wrote no Go was said to touch none, and fixed-order/do's
// rebuilt kernels, which the kernel package embeds, stayed in the tree its check passed in with the Go restored.
func TestAnUndoRestoresWhatAPackageEmbeds(t *testing.T) {
	t.Parallel()
	const embedding = "// Package p is a fixture.\npackage p\n\nimport _ \"embed\"\n\n// value is the fixture's value, as its file holds it.\n//\n//go:embed value.txt\nvar value string\n"
	for _, moved := range []bool{false, true} {
		fixture := newRowFixture(t, map[string]string{"p/p.go": embedding, "p/value.txt": "base"})
		editPlan(t, fixture, func(document *plan.Plan) {
			document.Items[0].Steps[0].Verify = undoneCheck
		})
		fixture.git("add", "-A")
		fixture.git("commit", "-q", "-m", "the row's check")
		if moved {
			fixture.git("mv", "p/value.txt", "p/new.txt")
			fixture.write("p/p.go", strings.Replace(embedding, "value.txt", "new.txt", 1))
			fixture.write("p/new.txt", "shipped")
		} else {
			fixture.write("p/value.txt", "shipped")
		}
		fixture.write("p/p_test.go", "package p\n\nimport \"testing\"\n\nfunc TestValue(t *testing.T) {\n\tt.Parallel()\n\tif value != \"shipped\" {\n\t\tt.Fatal(value)\n\t}\n}\n")
		l := fixture.candidate()
		l.Log = &bytes.Buffer{}
		err := l.verify(t.Context())
		if message := l.message(); err != nil || !strings.Contains(strings.Join(l.undone, "\n"), "p/value.txt") || !strings.Contains(message, "TestValue") || strings.Contains(message, undoBeforeAssertion) {
			t.Errorf("a change to an embedded file ended as %v, its message:\n%s\nprinting:\n%s", err, message, printed(l))
		}
	}
}

// TestUndoJudgesNonGoTestChecksFromTheirExecution holds SQA-554: a check whose
// command text does not say "go test" (such as cmd/webui-lane) is judged from
// what its run reported rather than its spelling. A failure before any test
// asserts (such as browser test discovery exiting 1) records Undo-Evidence: none;
// a failure reporting a named test assertion is recorded as undo proof.
func TestUndoJudgesNonGoTestChecksFromTheirExecution(t *testing.T) {
	t.Parallel()
	changed := strings.Replace(undoneValue, "return 1", "return 2", 1)

	discoveryCheck := "grep -q 'return 2' p/p.go || (printf 'webui-lane: browser test discovery exited 1\\n' && false)"
	discovery, err := undoneBy(t, discoveryCheck, "", changed, "")
	discovery.composed = "subject\n\nCause:\n- a cause\n\nChange:\n- a change\n"
	if message := discovery.message(); err != nil || !strings.Contains(message, "\n"+undoEvidenceTrailer+": none\n") ||
		!strings.Contains(message, "fails before a test asserts anything, so it is no evidence") {
		t.Errorf("discovery failure without assertion ended as %v, message:\n%s", err, message)
	}

	assertCheck := "grep -q 'return 2' p/p.go || (printf 'failed tests/packages: overgo/internal/server: TestBrowserPage, overgo/internal/server\\n' && false)"
	asserted, err := undoneBy(t, assertCheck, "", changed, "")
	asserted.composed = "subject\n\nCause:\n- a cause\n\nChange:\n- a change\n"
	if message := asserted.message(); err != nil || strings.Contains(message, undoEvidenceTrailer) ||
		!strings.Contains(message, "FAILED on an assertion") || !strings.Contains(message, "TestBrowserPage") {
		t.Errorf("browser assertion failure ended as %v, message:\n%s", err, message)
	}
}

// TestUndoRestoresAssembly undoes a change to the assembly a package compiles beside its Go, which changes what it does
// as its Go would (SQA-787): an edit of a kernel, and a kernel renamed, which deletes it under its old name and adds it
// under the new. With the kernel restored under both names the check fails, and the message says so. The undo had
// restored production Go and embedded files alone, so host-expert-pairs/do (2b9db2e05) said its check failed with
// internal/hostexpert/rows_amd64.go restored and both of its changed kernels kept.
func TestUndoRestoresAssembly(t *testing.T) {
	t.Parallel()
	for _, change := range []struct {
		name, check, restored string
		make                  func(*repoFixture)
	}{
		{"an edited kernel", "grep -q shipped p/rows.s", "p/rows.s", func(fixture *repoFixture) { fixture.write("p/rows.s", "// shipped\n") }},
		{"a renamed kernel", "test -f p/kernel.s && test ! -f p/rows.s", "p/kernel.s, p/rows.s", func(fixture *repoFixture) {
			fixture.git("mv", "p/rows.s", "p/kernel.s")
			fixture.write("p/kernel.s", "// shipped\n")
		}},
	} {
		fixture := newRowFixture(t, map[string]string{"p/p.go": undoneValue, "p/rows.s": "// base\n"})
		editPlan(t, fixture, func(document *plan.Plan) {
			document.Items[0].Steps[0].Verify = change.check
		})
		fixture.git("add", "-A")
		fixture.git("commit", "-q", "-m", "the row's check")
		change.make(fixture)
		l := fixture.candidate()
		l.Log = &bytes.Buffer{}
		err := l.verify(t.Context())
		if undone := strings.Join(l.undone, "\n"); err != nil || !strings.Contains(undone, "with "+change.restored+" restored to ") || !strings.Contains(undone, change.check+" fails") {
			t.Errorf("%s ended as %v, its undo:\n%s\nprinting:\n%s", change.name, err, undone, printed(l))
		}
	}
}
