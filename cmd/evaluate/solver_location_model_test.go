//go:build modeltest

package main

import (
	"fmt"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/inference"
	"overgo/internal/modelapi"
	"overgo/internal/modeltest"
	"overgo/internal/tokenizer"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/gitauthority"
	"overgo/internal/jsonfile"
	"overgo/internal/testcheck"
	"overgo/internal/verifycmd"
)

type locationTrial struct {
	Rank    int
	Failure string
	Pages   []string
	Hits    []bool
}

// Only the failing names and production Go files of the checked packages
// enter the prompts. Consult the historical diff after selecting pages.
// Keep every later repair outside the development packages, including
// those with no hit in the six pages. All are from the spent panel.
func locationPanel(t *testing.T) (dev, held []locationTrial) {
	ctx := t.Context()
	roots := testcheck.Must(dataroot.Resolve())(t)
	var e presenceExport
	testcheck.NoError(t, jsonfile.DecodeStrict(lessonPath(roots, "fixed"), &e))
	pin := testcheck.Must(heldLessons())(t)
	if e.Lessons == nil || testcheck.Must(artifact.JSONID(artifact.KindEvidence, *e.Lessons))(t) != pin.Document {
		t.Fatal("changed lesson export")
	}
	panel := testcheck.Must(frozenPanel())(t)
	t.Chdir(testcheck.Must(gitauthority.RepositoryRoot(ctx, "../.."))(t))
	seen := map[string]bool{}
	for _, l := range e.Lessons.Lessons {
		c := *panel.Repairs[l.Rank].Case
		c.solution = l.Commit
		dirs := []string{}
		for _, check := range c.Checks {
			for _, seg := range testcheck.Must(verifycmd.ParseVerify(check))(t).Segments {
				for _, pkg := range seg.Packages {
					dirs = append(dirs, filepath.Clean(pkg))
				}
			}
		}
		if l.Rank < 15 {
			for _, dir := range dirs {
				seen[dir] = true
			}
		} else if slices.ContainsFunc(dirs, func(dir string) bool { return seen[dir] }) {
			continue
		}
		q := repairRequest{failure: l.Invariant, inputBytes: 8192}
		raw := testcheck.Must(gitauthority.Query(ctx, ".", append([]string{"ls-tree", "-r", "--name-only", c.Base, "--"}, dirs...)...))(t)
		var names []string
		for path := range strings.SplitSeq(string(raw), "\n") {
			if strings.HasSuffix(path, ".go") && !strings.HasSuffix(path, "_test.go") && slices.Contains(dirs, filepath.Dir(path)) {
				q.paths = append(q.paths, path)
				names = append(names, c.Base+":"+path)
			}
		}
		data := testcheck.Must(gitauthority.Objects(ctx, ".", names))(t)
		files := map[string]string{}
		for _, path := range q.paths {
			files[path] = string(data[c.Base+":"+path])
		}
		pages := q.excerpts(files)
		row := locationTrial{Rank: l.Rank, Failure: l.Invariant, Pages: pages[:min(6, len(pages))]}
		marks := map[string][]bool{}
		for _, page := range row.Pages {
			head, body, _ := strings.Cut(page, "\n")
			var path string
			var start int
			_, err := fmt.Sscanf(head, "%s (line %d)", &path, &start)
			testcheck.NoError(t, err)
			if marks[path] == nil {
				marks[path] = testcheck.Must(repairLines(ctx, c, path, 1+strings.Count(files[path], "\n")))(t)
			}
			n := strings.Count(strings.TrimSuffix(body, "\n"), "\n") + 1
			row.Hits = append(row.Hits, slices.Contains(marks[path][start-1:start-1+n], true))
		}
		if l.Rank < 15 {
			dev = append(dev, row)
		} else {
			held = append(held, row)
		}

	}
	return dev, held
}

func locationPrompt(t *testing.T, r *inference.Runner, failure, page, hint string) []tokenizer.TokenID {
	return solverPrompt(t, r, "A Go regression fails "+failure+". Is this production excerpt a likely site of the repair? "+hint+"Reply Y or N only.\n"+page)
}

func TestSolverLocationEdit(t *testing.T) {
	start := time.Now()
	defer func() { t.Logf("whole study including load and rollback %v", time.Since(start)) }()
	path := modeltest.Directory(t, "Qwen3.5-4B")
	dev, held := locationPanel(t)
	if testcheck.Must(artifact.JSONID(artifact.KindEvidence, dev))(t).DigestHex() != "4230af6c6b1fd955c6f7cf713533612fb83d95b4e935395da9b170f9c2106324" ||
		testcheck.Must(artifact.JSONID(artifact.KindEvidence, held))(t).DigestHex() != "3dc764fd7f76a221ce91df7d264a51a26326f92ea62258c1a553ea4feb23d995" {
		t.Fatal("changed location panel")
	}
	r := openSolverFixture(t, path, solverBaseID)
	label := func(s string) tokenizer.TokenID {
		ids := testcheck.Must(r.TokenizeText(s, false, false))(t)
		if len(ids) != 1 {
			t.Fatalf("not one token: %s", s)
		}
		return ids[0]
	}
	yes, no := label("Y"), label("N")
	// Each repair supplies one unit contrast, even if several excerpts
	// overlap the repair. The output direction is common to all pages.
	var contrast, key, direction []float32
	var probe []tokenizer.TokenID
	for _, row := range dev {
		hits := 0
		for _, hit := range row.Hits {
			if hit {
				hits++
			}
		}
		misses := len(row.Hits) - hits
		if hits == 0 || misses == 0 {
			continue
		}
		var diff []float32
		for i, page := range row.Pages {
			prefix := locationPrompt(t, r, row.Failure, page, "")
			x, d, err := r.SolverRepairVectors(t.Context(), prefix, yes, no)
			testcheck.NoError(t, err)
			if contrast == nil {
				contrast = make([]float32, len(x))
				key, direction, probe = x, d, prefix
			}
			if diff == nil {
				diff = make([]float32, len(x))
			}
			weight := -1 / float64(misses)
			if row.Hits[i] {
				weight = 1 / float64(hits)
			}
			for j, v := range x {
				diff[j] += float32(weight * float64(v))
			}
		}
		norm := solverNorm(diff)
		for j, v := range diff {
			contrast[j] += float32(float64(v) / norm)
		}
	}
	m := testcheck.Must(solverModule(contrast, direction, solverBound))(t)
	withSolverModule(t, r, m, key, probe, yes, no, func() {
		for _, c := range solverAnchors {
			if solverAnswer(t, r, c, "base", "", nil).verdict != "correct" {
				t.Fatal("broken base anchor")
			}
			if solverAnswer(t, r, c, "edit", "", solverScale(0)).verdict != "correct" {
				t.Fatalf("lost protected anchor %s", c.family)
			}
		}
		arms := []struct {
			name, hint   string
			scale        []modelapi.LoRAScale
			hits, tokens int
			wall         time.Duration
		}{
			{name: "lexical"}, {name: "base"}, {name: "prompt", hint: "Trace the behavior implied by the test name. Prefer the code that implements it over a caller or a related type. "},
			{name: "random/1", scale: solverScale(1)}, {name: "random/2", scale: solverScale(2)}, {name: "edit", scale: solverScale(0)},
		}
		defer func() {
			for _, a := range arms {
				t.Logf("%s hits=%d input=%d incremental wall=%v", a.name, a.hits, a.tokens, a.wall)
			}
		}()
		// The frozen run stopped at the first regression, on rank 63.
		// Replaying it must not consume the remaining ten cases.
		for i, row := range held[:14] {
			var picks []int
			for j := range arms {
				a := &arms[j]
				began := time.Now()
				pick := 0
				if j != 0 {
					testcheck.NoError(t, r.SetLoRAScales(t.Context(), a.scale))
					var best float32
					for k, page := range row.Pages {
						prefix := locationPrompt(t, r, row.Failure, page, a.hint)
						logits := solverLogits(t, r, prefix, false)
						score := logits[yes] - logits[no]
						if k == 0 || score > best {
							pick, best = k, score
						}
						a.tokens += len(prefix)
					}
				}
				picks = append(picks, pick)
				if row.Hits[pick] {
					a.hits++
				}
				a.wall += time.Since(began)
			}
			t.Logf("rank %d hits=%v selections=%v", row.Rank, row.Hits, picks)
			if row.Hits[picks[1]] && !row.Hits[picks[len(picks)-1]] {
				var hits []int
				for _, a := range arms {
					hits = append(hits, a.hits)
				}
				if row.Rank != 63 || !slices.Equal(hits, []int{5, 5, 4, 5, 5, 4}) || !slices.Equal(picks, []int{0, 0, 3, 0, 0, 3}) {
					t.Fatalf("changed protected loss at rank %d with hits %v and selections %v", row.Rank, hits, picks)
				}
				t.Logf("stop after %d: lost base hit", i+1)
				return
			}
			remaining := 0
			for _, later := range held[i+1:] {
				if slices.Contains(later.Hits, true) {
					remaining++
				}
			}
			for _, control := range arms[:len(arms)-1] {
				if arms[len(arms)-1].hits+remaining <= control.hits {
					t.Fatalf("unexpected futility after %d: cannot beat %s", i+1, control.name)
				}
			}
		}
		t.Fatal("the original protected loss did not reproduce")
	})
}
