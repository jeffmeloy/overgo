package landing

import (
	"bytes"
	"strings"
	"testing"
)

// TestTheDryRunRunsTheTouchedPackagesTests holds a preflight to ending with the suites of the packages the change's
// files are in (clone-process/preflight-tests). A change that passes its step's check and breaks an older test of
// its package, one no step names, fails the preflight in that stage, naming the test: it had passed the preflight
// and failed the commit attempt's test stage, minutes later (2026-11-25, two older tests of internal/server). A file
// that is no Go source is its package's too, the nearest directory above it the build lists: a note a test reads is
// changed alone here, and the test that reads it fails the preflight. A change that breaks nothing passes, the stage
// saying which package it ran; a landing has no such stage, its test stage running every package. A suite the newest
// landing measured as longer than the preflight's stages before it is named and left to the commit, where its
// failure is found as soon.
func TestTheDryRunRunsTheTouchedPackagesTests(t *testing.T) {
	t.Parallel()
	const older = "package p\n\nimport (\n\t\"os\"\n\t\"strings\"\n\t\"testing\"\n)\n\n" +
		"func TestOlder(t *testing.T) {\n\tif a() != \"base\" && a() != \"shipped\" {\n\t\tt.Fatal(a())\n\t}\n}\n\n" +
		"func TestTheNoteIsKept(t *testing.T) {\n\tnote, err := os.ReadFile(\"notes/note.txt\")\n\tif err != nil || !strings.Contains(string(note), \"kept\") {\n\t\tt.Fatal(string(note), err)\n\t}\n}\n"
	stub := map[string]string{
		"internal/p/p.go":           "package p\n\nfunc a() string { return \"base\" }\n",
		"internal/p/p_test.go":      older,
		"internal/p/notes/note.txt": "kept\n",
	}
	message := []byte("Change the fixture\n\nCause: the fixture needs a change.\nPredicted effect: first-output holds.\n")
	preflight := func(fixture *sliceFixture) (string, error) {
		var said bytes.Buffer
		_, err := Run(t.Context(), Options{Repo: fixture.repo, Ref: "row/do", Message: message, Log: &said, Preflight: true})
		return said.String(), err
	}

	// The step's check passes and an older test of the package fails: the preflight fails in its last stage, naming it.
	broken := newCheckedFixture(t, stub, shippedCheck)
	broken.write("internal/p/p.go", "package p\n\nfunc a() string { return \"shipped, and wrong\" }\n")
	if said, err := preflight(broken); err == nil || !strings.Contains(err.Error(), "touched: ") || !strings.Contains(err.Error(), "TestOlder") {
		t.Fatalf("a preflight of a change that breaks an older test of its package ended with %v, want a failure of the touched stage naming TestOlder; it said\n%s", err, said)
	}

	// A file that is no Go source is its package's: the test that reads the note fails the preflight.
	noted := newCheckedFixture(t, stub, "grep -q shipped internal/p/notes/note.txt")
	noted.write("internal/p/notes/note.txt", "shipped\n")
	if said, err := preflight(noted); err == nil || !strings.Contains(err.Error(), "touched: ") || !strings.Contains(err.Error(), "TestTheNoteIsKept") {
		t.Fatalf("a preflight of a change to a note a test reads ended with %v, want a failure of the touched stage naming TestTheNoteIsKept; it said\n%s", err, said)
	}

	// A change that breaks nothing passes, and the stage says which package it ran.
	sound := newCheckedFixture(t, stub, shippedCheck)
	sound.write("internal/p/p.go", "package p\n\nfunc a() string { return \"shipped\" }\n")
	said, err := preflight(sound)
	if err != nil || !strings.Contains(said, "land: touched ok ") || !strings.Contains(said, "internal/p") {
		t.Fatalf("a preflight of a sound change ended with %v, want it passed with the touched stage naming internal/p; it said\n%s", err, said)
	}
	// A landing has no such stage.
	var landed bytes.Buffer
	if _, err := Run(t.Context(), Options{Repo: sound.repo, Ref: "row/do", Message: message, Log: &landed}); err != nil || strings.Contains(landed.String(), "touched") {
		t.Fatalf("a landing of the sound change ended with %v, want it landed with no touched stage; it said\n%s", err, landed.String())
	}

	// A suite the newest landing measured as longer than the preflight's stages before it is named and left to the
	// commit: the change that breaks the older test passes the preflight, which says what it left.
	slow := newCheckedFixture(t, stub, shippedCheck)
	slow.git("commit", "-q", "--allow-empty", "-m", "an earlier landing\n\n"+measuredLine+"format 1ms, test 2h30m0s (ran 1 packages: fixture/internal/p 9000s; slowest tests: fixture/internal/p TestOlder 9000s), lanes 0s")
	slow.write("internal/p/p.go", "package p\n\nfunc a() string { return \"shipped, and wrong\" }\n")
	if said, err := preflight(slow); err != nil || !strings.Contains(said, "left to the commit") || !strings.Contains(said, "internal/p, 2h30m0s when last measured") {
		t.Fatalf("a preflight of a change in a package whose suite the newest landing measured at two and a half hours ended with %v, want it passed and the suite named as left to the commit; it said\n%s", err, said)
	}
}
