package main

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/evaluation"
	"overgo/internal/gitauthority"
	"overgo/internal/jsonfile"
	"overgo/internal/processcontrol"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

func TestTreeRepairsReproduceAndRecover(t *testing.T) {
	t.Parallel()
	if runtime.GOROOT() == "" {
		testcheck.NoError(t, runWithTreeToolchain(t.Context(), []string{"-test.run=^" + t.Name() + "$"}))
		return
	}
	ctx, root := t.Context(), t.TempDir()
	git := func(args ...string) string {
		t.Helper()
		out := testcheck.Must(processcontrol.Output(ctx, processcontrol.Command{Path: "git", Dir: root, Env: gitauthority.ReaderEnvironment(),
			Args: append([]string{"-c", "user.name=fixture", "-c", "user.email=test@example.org", "-c", "commit.gpgSign=false"}, args...)}))(t)
		return strings.TrimSpace(string(out))
	}
	git("init", "-q")
	commit := func(message string) string {
		git("add", ".")
		git("commit", "-qm", message)
		return git("rev-parse", "HEAD")
	}
	testcheck.WriteTextFile(t, root, "go.mod", "module overgo\n\ngo 1.26\n")
	commit("prehistory")
	testcheck.WriteTextFile(t, root, "docs/plan.json", "private plan")
	const file = "internal/example/value.go"
	const before = "package example\nconst value = 1\n"
	testcheck.WriteTextFile(t, root, file, before)
	testcheck.WriteTextFile(t, root, "internal/example/other.go", "package example\n")
	testcheck.WriteTextFile(t, root, "internal/example/neighbor_test.go", `package example
import "testing"
func TestNeighbor(t *testing.T) { if value > 2 { t.Fatal("neighbor broken") } }
`)
	base := commit("boundary")
	const check = "go test -count=1 ./internal/example -run '^TestTwo$'"
	fix := func(value int, message string) string {
		parent := git("rev-parse", "HEAD")
		testcheck.WriteTextFile(t, root, file, fmt.Sprintf("package example\nconst value = %d\n", value))
		testcheck.WriteTextFile(t, root, "internal/example/value_test.go", `package example
import "testing"
func TestTwo(t *testing.T) { if value < 2 { t.Fatal(`+message+`) } }
`)
		return commit(fmt.Sprintf("change\n\nChecked by undoing:\n- with %s restored to %.12s, %s fails: FAILED on an assertion: caught\n\nLanded-Row: example/repair", file, parent, check))
	}
	good := fix(2, `"private regression"`)
	bad := fix(3, `"private regression again"`)
	unstable := fix(2, `t.TempDir()`)
	testcheck.WriteTextFile(t, root, file, "dirty checkout")
	for _, ids := range [][]string{{base}, {"HEAD"}, {good, good}, {good, bad}} {
		if _, err := treeCases(ctx, root, base, ids); err == nil {
			t.Fatalf("accepted unbound or duplicated repair %v", ids)
		}
	}
	for _, oracle := range []string{"X=1 " + check, check + " && " + check, check + " -tags=modeltest", strings.Replace(check, "TestTwo", "Test.*", 1)} {
		if _, _, err := treeCheck(oracle); err == nil {
			t.Fatalf("accepted %s", oracle)
		}
	}
	cases := testcheck.Must(treeCases(ctx, root, base, []string{good}))(t)
	tokens, n := treeAllowance([]presenceAttempt{
		{Base: "a", Outcome: "verified", Turns: []repairTurn{{OutputTokens: 3}, {OutputTokens: 4}}},
		{Base: "b", Outcome: "verified", Turns: []repairTurn{{OutputTokens: 5}}},
		{Base: "c", Outcome: "verified", Turns: []repairTurn{{OutputTokens: 13}}},
		{Base: "d", Outcome: "wall limit", Turns: []repairTurn{{OutputTokens: 15}}},
	}, solveAudit{Solves: []auditedSolve{{Base: "a"}, {Base: "b"}, {Base: "c", Broke: []string{"TestNeighbor"}}}})
	if tokens != 7 || n != 2 {
		t.Fatalf("%d tokens over %d audited solves", tokens, n)
	}
	set := treeSet{OutputTokens: tokens, Verified: n, Wall: time.Minute}
	set.Policy = testutil.ArtifactID(t, artifact.KindProfile, "policy")
	set.Audit = testutil.ArtifactID(t, artifact.KindEvidence, "audit")
	set.Reading = testutil.ArtifactID(t, artifact.KindEvidence, "reading")
	bench := repairJudge{tree: t.TempDir(), cache: t.TempDir(), modules: t.TempDir()}
	attempt := func() (context.Context, context.CancelFunc) { return context.WithCancel(ctx) }
	manifest, inputs, err := set.build(root, bench, cases, "development", attempt)
	testcheck.NoError(t, err)
	if len(inputs) != 1 || len(inputs[0].Files) != 2 || inputs[0].Files[file] != before || inputs[0].Failure != "TestTwo" || inputs[0].OutputTokens != tokens || inputs[0].Wall != set.Wall {
		t.Fatalf("wrong worker view: %+v", inputs)
	}
	raw := string(testcheck.Must(json.Marshal(inputs))(t))
	for _, secret := range []string{"private", good, base, "TestNeighbor", "_test.go", "value = 2"} {
		if strings.Contains(raw, secret) {
			t.Fatalf("worker saw %q in %s", secret, raw)
		}
	}
	proof := manifest.Set.Controls[0]
	if proof.Base != base || proof.Commit != good || proof.Assertion != artifact.SHA256Hex([]byte("private regression")) || !strings.Contains(proof.Neighbor, "TestNeighbor") || !slices.Equal(testcheck.Must(manifest.commits())(t), []string{good}) {
		t.Fatalf("wrong proof: %+v", proof)
	}
	manifest.Set.Controls[0].Split = "scoring"
	if _, err := manifest.commits(); err == nil {
		t.Fatal("accepted a reassigned family")
	}

	// The second commit claims the same regression. Its actual parent
	// already passes it, regardless of what the landing message says.
	alreadyFixed := testcheck.Must(treeCases(ctx, root, base, []string{bad}))(t)
	if _, _, err := set.build(root, bench, alreadyFixed, "development", attempt); err == nil || !strings.Contains(err.Error(), "missing reproduced assertion") {
		t.Fatalf("already passing parent: %v", err)
	}
	for solution, want := range map[string]string{bad: "protected neighbor failed", unstable: "unstable tree repair", base: "need an edited existing production file"} {
		cases[0].solution = solution
		if _, _, err := set.build(root, bench, cases, "development", attempt); err == nil || !strings.Contains(err.Error(), want) {
			t.Fatalf("control %s: want %s, got %v", solution, want, err)
		}
	}
	if got := string(testcheck.Must(os.ReadFile(filepath.Join(root, file)))(t)); got != "dirty checkout" {
		t.Fatal("mutated checkout", got)
	}
}

// The manifest ID pins the ordered commits and input hashes, including in
// source archives without Git history. tree-replay rechecks the objects,
// distinct row families and edits, and both trials before serving a split.
func TestTreeRepairManifestHoldsItsSplits(t *testing.T) {
	t.Parallel()
	var manifest treeManifest
	testcheck.NoError(t, jsonfile.DecodeStrict("repair_tree.json", &manifest))
	commits := testcheck.Must(manifest.commits())(t)
	set := manifest.Set
	run := testcheck.Must(heldSearch())(t).Run
	policy := testcheck.Must(artifact.JSONID(artifact.KindProfile, []string{treePolicy, judgePolicy, turnPolicy}))(t)
	if run == nil || set.Reading != run.Receipt || set.Audit != run.Audit || set.Policy != policy || set.Wall != run.Protocol.Wall || set.Wall != 3*time.Minute || set.OutputTokens != 9006 || set.Verified != 18 {
		t.Fatal("tree calibration changed")
	}
	// Measured on the pinned worker's host PromptReader in manifest order.
	// Each pair counts turn one with tools, sorted paths and the failing
	// name, first using repairRequest.excerpts, then path:1 and full files.
	tokens := [...][2]int{
		{14227, 54093}, {14772, 247630}, {4919, 4655}, {15749, 32786},
		{15359, 176355}, {15740, 227597}, {15910, 195945}, {13516, 19081},
		{15151, 265733}, {14439, 44014}, {16064, 115284}, {15882, 49489},
	}
	if manifest.ID.String() != "evidence:sha256:c28af54eec57e10cea4253083d8fdae76ebca2a4eda634ea2acb53c6fb9154ef" || len(commits) != len(tokens) || run.Protocol.Model != presenceModel || run.Protocol.Search.DigestHex() != freshWorker {
		t.Fatal("ordered tree tasks or worker changed, remeasure context fit")
	}
	limit := run.Protocol.inputLimit()
	type fit struct{ n, excerpts, full int }
	splits := map[string]*fit{"development": {}, "scoring": {}}
	seen := map[string]bool{}
	for i, c := range set.Controls {
		pkg, name, err := treeCheck(c.Check)
		testcheck.NoError(t, err)
		neighbor, other, err := treeCheck(c.Neighbor)
		testcheck.NoError(t, err)
		if pkg != c.Family || neighbor != pkg || name == other || c.Commit == c.Base || !gitauthority.ValidObjectID(c.Commit) || !gitauthority.ValidObjectID(c.Base) || !artifact.ValidHexDigest(c.Assertion) || c.Input.Kind() != artifact.KindEvidence {
			t.Fatalf("invalid tree control %d", i)
		}
		for _, key := range []string{pkg, name, c.Base, c.Commit, c.Input.String()} {
			if seen[key] {
				t.Fatalf("reused tree control at %d", i)
			}
			seen[key] = true
		}
		f := splits[c.Split]
		if f == nil || (c.Split == "scoring") != (artifact.SHA256Hex([]byte(pkg))[0] >= '8') {
			t.Fatalf("reassigned family at %d", i)
		}
		f.n++
		if tokens[i][0] <= limit {
			f.excerpts++
		}
		if tokens[i][1] <= limit {
			f.full++
		}
	}
	for _, split := range []string{"development", "scoring"} {
		f := splits[split]
		t.Logf("%s SignPower=%+v, %d input tokens: excerpts %d/%d, whole packages %d/%d", split, evaluation.SignPower(f.n), limit, f.excerpts, f.n, f.full, f.n)
		if f.n == 0 || f.excerpts != f.n {
			t.Errorf("%s opening prompt does not fit", split)
		}
	}
}
