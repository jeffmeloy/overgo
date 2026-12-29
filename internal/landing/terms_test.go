package landing

import (
	"encoding/json"
	"io"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/overgodb"
	"overgo/internal/plan"
	"overgo/internal/scorecard/metric"
	"overgo/internal/testcheck"
)

// Sources of the fixture package a landing grows: nothing, one function, and
// a second beside it.
const (
	emptyPackage = "package p\n"
	oneFunction  = emptyPackage + "\nfunc a() string { return \"a\" }\n"
	twoFunctions = oneFunction + "\nfunc b() string { return a() + a() }\n"
)

// commitPlan commits document as the fixture's plan.
func (f *repoFixture) commitPlan(document plan.Plan) {
	f.t.Helper()
	if err := plan.Save(f.planPath(), document); err != nil {
		f.t.Fatal(err)
	}
	f.git("add", "-A")
	f.git("commit", "-q", "-m", "plan")
}

// rowPlan is a plan of one row, with the steps named, each checked by the command beside it.
func rowPlan(steps ...[2]string) plan.Plan {
	row := plan.Item{ID: "row", Title: "row"}
	for _, step := range steps {
		row.Steps = append(row.Steps, plan.Step{ID: step[0], Title: step[0], Verify: step[1], Files: []string{"a.txt", "b.txt", "docs", "internal", "p", "q"}})
	}
	return plan.Plan{Campaign: "fixture", Items: []plan.Item{row}}
}

// TestChangeIsJudgedByCarriedCheckAndWritesChangedCheck holds that an open step
// is judged by the check in the plan its landing carries (SQA-624), with the
// check's old and new text written in the landing commit's Changed-Check
// trailer, while the undo run still refuses a check that passes without the
// change.
func TestChangeIsJudgedByCarriedCheckAndWritesChangedCheck(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	fixture := newRowFixture(t, map[string]string{"internal/p/p.go": emptyPackage})
	fixture.commitPlan(rowPlan([2]string{"do", "false"}))
	edited := rowPlan([2]string{"do", "true"}, [2]string{"file", "true"})
	testcheck.NoError(t, plan.Save(fixture.planPath(), edited))
	fixture.write("internal/p/p.go", oneFunction)

	// A retyped check that passes without the change is judged as carried and refused by undo.
	weak := fixture.candidateOf("row/do")
	weak.Log = io.Discard
	if !slices.Equal(weak.verifiers, []string{"true"}) {
		t.Fatalf("a change that retypes its row's check is judged by %q, want the carried check", weak.verifiers)
	}
	if err := weak.verify(ctx); err == nil || !strings.Contains(err.Error(), "proves nothing") {
		t.Errorf("a retyped check that passes without the change ended as %v, want undo refusal", err)
	}
	if err := weak.rules(ctx); err != nil {
		t.Errorf("a feature's growth: %v, %q, want it admitted with no count refusal", err, weak.details["rules"])
	}
	added := fixture.candidateOf("row/file")
	added.Log = io.Discard
	if err := added.verify(ctx); err == nil || !strings.Contains(err.Error(), "proves nothing") {
		t.Errorf("a step added with a check that passes without the change: %v", err)
	}

	// A retyped check that fails without the change lands in the same commit and writes Changed-Check.
	const carriedCheck = "grep -q 'func a()' internal/p/p.go"
	testcheck.NoError(t, plan.Save(fixture.planPath(), rowPlan([2]string{"do", carriedCheck})))
	l := fixture.candidateOf("row/do")
	l.Log = io.Discard
	if !slices.Equal(l.verifiers, []string{carriedCheck}) {
		t.Fatalf("a change that retypes its row's check is judged by %q, want %q", l.verifiers, carriedCheck)
	}
	if err := l.verify(ctx); err != nil {
		t.Fatalf("the carried check failed: %v", err)
	}
	if _, err := l.commit(ctx); err != nil {
		t.Fatalf("commit with carried check: %v", err)
	}
	wantTrailer := `Changed-Check: row/do: "false" -> "` + carriedCheck + `"`
	if body := fixture.git("log", "-1", "--format=%B"); !strings.Contains(body, wantTrailer) {
		t.Fatalf("the landed commit does not record %q:\n%s", wantTrailer, body)
	}
}

// TestANewRowLandsWithItsWork: a row new in a change lands with it, judged by its own check and count, and its check, which
// fails on the commit the change builds on, passes with the change, so no row need be filed in a commit of its own.
// TestAnAddedStepIsProvedAsAnyStepIs holds a step a change adds to the proof every step has, the undo run's
// (undo-every-check/added): the added-check run ran an added step's check on the commit the change builds on, so a step
// filed a commit earlier escaped it, and what it alone proved was a change of tests alone failing its new check where
// the check's test did not yet exist. A change of tests alone that adds a step whose check passes on that commit lands,
// its undo run saying it touches no production Go.
func TestAnAddedStepIsProvedAsAnyStepIs(t *testing.T) {
	t.Parallel()
	held := "package p\n\nimport \"testing\"\n\nfunc TestHeld(t *testing.T) { t.Parallel() }\n"
	fixture := newRowFixture(t, map[string]string{"internal/p/p.go": emptyPackage, "internal/p/p_test.go": held})
	fixture.commitPlan(rowPlan([2]string{"do", "true"}))
	testcheck.NoError(t, plan.Save(fixture.planPath(), rowPlan([2]string{"do", "true"}, [2]string{"added", "go test ./internal/p -run '^TestHeld$' -count=1"})))
	fixture.write("internal/p/p_test.go", strings.Replace(held, "t.Parallel() }", "t.Parallel()\n}", 1))
	l := fixture.candidateOf("row/added")
	l.Log = io.Discard
	if err := l.verify(t.Context()); err != nil || !slices.Equal(l.undone, []string{"none run: the change touches no production Go"}) {
		t.Errorf("a change of tests alone adding a step whose check passes before it ended as %v, its undo %q", err, l.undone)
	}
}

func TestANewRowLandsWithItsWork(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	fixture := newRowFixture(t, map[string]string{"internal/p/p.go": emptyPackage})
	fixture.commitPlan(rowPlan([2]string{"later", "true"}))
	document := rowPlan([2]string{"later", "true"})
	document.Items = append(document.Items, plan.Item{
		ID: "new", Title: "new",
		Steps: []plan.Step{{ID: "do", Title: "new", Verify: "grep -q 'func a()' internal/p/p.go", Files: []string{"internal/p"}}},
	})
	testcheck.NoError(t, plan.Save(fixture.planPath(), document))
	fixture.write("internal/p/p.go", oneFunction)
	fixture.write("internal/p/marker", "here\n")
	l := fixture.candidateOf("new/do")
	l.Log = io.Discard
	if err := l.rules(ctx); err != nil {
		t.Fatalf("a new row's rules check failed: %v", err)
	}
	if err := l.verify(ctx); err != nil {
		t.Fatalf("a new row's check: %v", err)
	}
	if _, err := l.commit(ctx); err != nil {
		t.Fatal(err)
	}
	landed := testcheck.Must(plan.Load(fixture.planPath()))(t)
	if slices.ContainsFunc(landed.Items, func(item plan.Item) bool { return item.ID == "new" }) {
		t.Fatal("the new row stayed in the plan its landing published")
	}
}

// TestAFilingBesideTheFindingsRegisterIsAFiling holds a change to the plan and to the findings register a review left
// uncommitted to a filing: it lands a step the plan's edit adds, by the check that edit gives it, and its commit
// carries the register. The same edit with code beside it answers to a check that must fail without the change, as any added step does.
func TestAFilingBesideTheFindingsRegisterIsAFiling(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	fixture := newRowFixture(t, map[string]string{"internal/p/p.go": emptyPackage, findingsRegister: "{}\n"})
	fixture.commitPlan(rowPlan([2]string{"do", "false"}))
	testcheck.NoError(t, plan.Save(fixture.planPath(), rowPlan([2]string{"do", "false"}, [2]string{"file", "true"})))
	fixture.write(findingsRegister, "{\"findings\": [\"SQA-1\"]}\n")
	fixture.write("internal/p/p.go", oneFunction)
	carrying := fixture.candidateOf("row/file")
	carrying.Log = io.Discard
	if err := carrying.verify(ctx); err == nil || !strings.Contains(err.Error(), "proves nothing") {
		t.Errorf("a step that carries code, with a check that passes without it: %v", err)
	}

	fixture.write("internal/p/p.go", emptyPackage)
	filing := fixture.candidateOf("row/file")
	if !slices.Equal(filing.verifiers, []string{"true"}) {
		t.Fatalf("a filing beside the findings register is checked by %q, want the check its plan gives the step", filing.verifiers)
	}
	if _, err := filing.commit(ctx); err != nil {
		t.Fatal(err)
	}
	if held := fixture.git("show", "HEAD:"+findingsRegister); !strings.Contains(held, "SQA-1") {
		t.Errorf("the filing's commit holds the register as %q, want the review's findings", held)
	}
}

// TestAFindingIsAnsweredOnlyByARowNamingIt verifies that a landing commits the findings register as the reviewer wrote
// it, byte for byte, in the commit and in the working copy, stamping no answer onto it: a finding is answered by a plan
// row naming its id, and the register is the reviewer's alone, rewritten after each review (register-is-the-reviewers;
// SQA-567 had the landing stamp answer digests onto the lead's triage).
func TestAFindingIsAnsweredOnlyByARowNamingIt(t *testing.T) {
	t.Parallel()
	written := `{"findings": [{"id": "SQA-9", "actual": "a defect"}], "master_lead_triage": {"findings": {"SQA-9": {"action": "implemented"}}}}` + "\n"
	fixture := newRowFixture(t, map[string]string{"internal/p/p.go": emptyPackage, findingsRegister: `{"findings": []}` + "\n"})
	fixture.write(findingsRegister, written)
	if _, err := fixture.candidate().commit(t.Context()); err != nil {
		t.Fatal(err)
	}
	if committed, working := fixture.git("show", "HEAD:"+findingsRegister), fixture.read(findingsRegister); committed != strings.TrimSpace(written) || working != written {
		t.Fatalf("the landing left the register as\n%s\nin its commit and\n%s\nin the working copy, want it as written:\n%s", committed, working, written)
	}
}

// TestALandingRejectsUnauthorizedScopeChanges holds a landing under the command's switch (Options.HoldScope) to the scope
// of the trunk's plan. A row or step added, the campaign line or its gaps changed, a bound dropped and a value accepted in
// a target's place require the lead's explicit plan landing. A step landed, ordered, noted or split into parts of its check, a loss the
// scorecard files, an answer, and the retirement of a spent training attempt are a session's.
func TestALandingRejectsUnauthorizedScopeChanges(t *testing.T) {
	t.Parallel()
	const (
		both = "go test ./p -count=1 -run '^(TestA|TestB)$'"
		gap  = "go run ./cmd/validate -scorecard -gap "
		loss = "scorecard-regressed-dbb460b2b672d2ab"
	)
	accepted := rowPlan([2]string{"do", both}, [2]string{"loss", gap + loss + " -target 5"}, [2]string{"train", gap + "scorecard-train-abf3e440cf2c66e0"})
	accepted.CampaignGaps = []metric.GapKind{metric.Regressed}
	accepted.Obligations = []plan.CampaignObligation{{Test: "overgo/p.TestA", Since: strings.Repeat("a", 40), Why: "a fix holds"}}
	add := func(id, check string) func(*plan.Plan) {
		return func(d *plan.Plan) {
			d.Items[0].Steps = append(d.Items[0].Steps, plan.Step{ID: id, Title: id, Verify: check, Files: []string{"p"}})
		}
	}
	drop := func(at int, id string) func(*plan.Plan) {
		return func(d *plan.Plan) {
			d.Items[0].Steps = slices.Delete(d.Items[0].Steps, at, at+1)
			d.Retired = []plan.Retirement{{Row: "row/" + id, Reason: "it fell short"}}
		}
	}
	file := func(id string) func(*plan.Plan) {
		return func(d *plan.Plan) {
			d.Items = append(d.Items, plan.Item{ID: id, Title: id, Steps: []plan.Step{{ID: "do", Title: id, Verify: gap + id, Files: []string{plan.Path}}}})
		}
	}
	for name, change := range map[string]struct {
		edit    func(*plan.Plan)
		refused string
	}{
		"a step":                {add("more", "go test ./p -count=1 -run '^TestZ$'"), "adds row/more"},
		"a row for another gap": {file("scorecard-unscored-vqa"), "adds scorecard-unscored-vqa/do"},
		"the campaign line":     {func(d *plan.Plan) { d.Campaign = "test everything" }, "rewrites the campaign line"},
		"the campaign's gaps":   {func(d *plan.Plan) { d.CampaignGaps = nil }, "changes the campaign's gaps"},
		"an obligation dropped": {func(d *plan.Plan) { d.Obligations = nil }, "drops the obligation overgo/p.TestA"},
		"an open loss dropped":  {drop(1, "loss"), "drops row/loss"},
		"a value accepted": {func(d *plan.Plan) {
			d.Replacements = []plan.Replacement{{Key: loss, Pin: 5, Reason: "close", Decision: "asked"}}
		}, "accepts 5"},
		"another order":           {func(d *plan.Plan) { slices.Reverse(d.Items[0].Steps) }, ""},
		"a part of a step":        {add("part", "go test ./p -count=1 -run '^TestB$'"), ""},
		"a loss that was filed":   {file("scorecard-regressed-0123456789abcdef"), ""},
		"a spent training run":    {drop(2, "train"), ""},
		"a step retired with why": {drop(0, "do"), ""},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			fixture := newCheckedFixture(t, nil, both)
			fixture.commitPlan(accepted)
			editPlan(t, fixture, change.edit)
			l := &landing{home: trunkAt(t, fixture.repo), Options: Options{Repo: fixture.repo, Ref: PlanOnlyRef, Log: io.Discard, HoldScope: true}, scratch: t.TempDir(), details: map[string]string{}}
			testcheck.NoError(t, l.parents(t.Context()))
			err := l.shipSet(t.Context())
			if (err != nil) != (change.refused != "") || err != nil && !(strings.Contains(err.Error(), change.refused) && strings.Contains(err.Error(), "the lead agent edits")) {
				t.Errorf("the landing ended as %v; want it refused for %q, or taken where that is empty", err, change.refused)
			}
		})
	}
}

// checkPlanCandidate prepares the plan as the gate would, without executing the candidate's checks.
func checkPlanCandidate(t *testing.T, fixture *repoFixture, ref string) error {
	t.Helper()
	l := &landing{home: trunkAt(t, fixture.repo), Options: Options{Repo: fixture.repo, Ref: ref, Log: io.Discard, Message: []byte("row/do")}, scratch: t.TempDir(), details: map[string]string{}}
	testcheck.NoError(t, l.parents(t.Context()))
	return l.shipSet(t.Context())
}

// TestALandingValidatesNewAndChangedChecks exercises direct edits that bypass cmd/plan (SQA-866).
func TestALandingValidatesNewAndChangedChecks(t *testing.T) {
	t.Parallel()
	fixture := newRowFixture(t, nil)
	for _, tc := range []struct{ command, want string }{
		{"go test ./p -run '^TestBroken", "unbalanced"},
		{"false", "fails whatever"},
		{"go test ./p -count=2", "one run"},
		{"cat .overgo-runtime/lanes.log", "validate -passed-since"},
		{"go test ./p -run '^TestWebUIBrowserFirstRun$'", "browser test"},
		{"OVERGO_WEBUI_LANE=1 go test ./p && go test ./p -run '^TestWebUIBrowserFirstRun$'", "browser test"},
	} {
		for _, id := range []string{"do", "new"} {
			candidate := rowPlan([2]string{id, tc.command})
			if id == "new" {
				candidate.Items[0].Steps = append(candidate.Items[0].Steps, plan.Step{ID: "do", Verify: "true"})
			}
			fixture.write(plan.Path, string(testcheck.Must(json.Marshal(candidate))(t)))
			err := checkPlanCandidate(t, fixture, PlanOnlyRef)
			if err == nil || !strings.Contains(err.Error(), "row/"+id) || !strings.Contains(err.Error(), tc.want) {
				t.Errorf("row/%s accepted %q or failed for the wrong reason: %v", id, tc.command, err)
			}
		}
	}
	fixture.commitPlan(rowPlan([2]string{"do", "false"}))
	testcheck.NoError(t, plan.Save(fixture.planPath(), rowPlan([2]string{"do", "false"}, [2]string{"new", "OVERGO_WEBUI_LANE=1 go test ./p -run '^TestWebUIBrowserFirstRun$'"})))
	testcheck.NoError(t, checkPlanCandidate(t, fixture, PlanOnlyRef))
}

// TestChangedCheckPreservesAcceptedObligations exercises the same comparison on filings and code landings.
func TestChangedCheckPreservesAcceptedObligations(t *testing.T) {
	t.Parallel()
	const (
		moved = "go test ./q -count=1 -run '^TestA$'"
		one   = "go test ./p -count=1 -run '^TestA$'"
		two   = "go test ./p -count=1 -run '^(TestA|TestB)$'"
		both  = one + " && go test ./p -count=1 -run '^TestB$'"
		gap   = "go run ./cmd/validate -scorecard -gap scorecard-regressed-dbb460b2b672d2ab -target 171.412041"
	)
	for _, tc := range []struct {
		name, prior, next, refused string
	}{
		{"subset", two, one, "TestB"},
		{"broad check discarded", "go test ./strict", "true", "go test ./strict"},
		{"package moved", one, moved, ""},
		{"split across packages", two, moved + " && go test ./p -count=1 -run '^TestB$'", ""},
		{"move loses name", two, moved, "TestB"},
		{"move loses flag", one, strings.Replace(moved, "-count=1 ", "", 1), "-count=1"},
		{"move changes build", one, moved + " -tags=wholetree", "TestA"},
		{"move to wildcard", one, strings.Replace(moved, "./q", "./...", 1), "TestA"},
		{"two obligations collapsed", one + " && " + moved, moved + " && " + moved, "TestA"},
		{"multiple packages narrowed", strings.Replace(one, "./p", "./p ./q", 1), moved, "TestA"},
		{"different build", one, "OVERGO_CUDA_TEST=1 " + one, "TestA"},
		{"short", one, one + " -short", "TestA"},
		{"skip", two, two + " -skip TestB", "TestA"},
		{"test arguments", one, one + " -args -test.skip TestA", "TestA"},
		{"conditional", two, two + " || true", "row/do"},
		{"pattern", two, "go test ./p -count=1 -run Test", "TestA"},
		{"relaxed", gap, strings.Replace(gap, "171.412041", "172", 1), "scorecard-regressed"},
		{"other gap", gap, strings.Replace(gap, "dbb460b2b672d2ab", "4f4c71f5d82471cf", 1), "scorecard-regressed"},
		{"target gone", gap, strings.Split(gap, " -target")[0], "scorecard-regressed"},
		{"added", one, two, ""},
		{"split", two, both, ""},
		{"grouped", both, two, ""},
		{"more evidence", gap, gap + " && " + two, ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			fixture := newCheckedFixture(t, map[string]string{"a.txt": "before\n"}, tc.prior)
			editPlan(t, fixture, func(d *plan.Plan) { d.Items[0].Steps[0].Verify = tc.next })
			for _, ref := range []string{PlanOnlyRef, "row/do"} {
				if ref != PlanOnlyRef {
					fixture.write("a.txt", "after\n")
				}
				err := checkPlanCandidate(t, fixture, ref)
				if tc.refused == "" {
					testcheck.NoError(t, err)
				} else if err == nil || !strings.Contains(err.Error(), tc.refused) {
					t.Errorf("%s gave %v, want refusal naming %s", ref, err, tc.refused)
				}
			}
		})
	}

	t.Run("package move records both commands", func(t *testing.T) {
		t.Parallel()
		f := newCheckedFixture(t, map[string]string{"a.txt": "before\n"}, one)
		editPlan(t, f, func(d *plan.Plan) { d.Items[0].Steps[0].Verify = moved })
		want := "Changed-Check: row/do: \"" + one + "\" -> \"" + moved + "\""
		if got := f.candidateOf(PlanOnlyRef).changedTerms; !slices.Contains(got, want) {
			t.Errorf("want %q in %q", want, got)
		}
	})
	t.Run("a retirement earns no pass", func(t *testing.T) {
		t.Parallel()
		fixture := newCheckedFixture(t, nil, two)
		next := rowPlan([2]string{"carry", two})
		testcheck.NoError(t, plan.Save(fixture.planPath(), next))
		if err := checkPlanCandidate(t, fixture, PlanOnlyRef); err == nil || !strings.Contains(err.Error(), "row/do") {
			t.Fatalf("a mention concealed a deletion: %v", err)
		}
		next.Retired = []plan.Retirement{{Row: "row/do", Reason: "the carry step has both checks"}}
		testcheck.NoError(t, plan.Save(fixture.planPath(), next))
		testcheck.NoError(t, checkPlanCandidate(t, fixture, PlanOnlyRef))
	})
	t.Run("only the exact answer", func(t *testing.T) {
		t.Parallel()
		fixture := newCheckedFixture(t, nil, two)
		prior := rowPlan([2]string{"do", two})
		prior.Decisions = []plan.Decision{{ID: "choice", Question: "Which check?", Options: []string{two, one}, Recommendation: two, Asked: "2026-12-12", Blocks: []string{"row"}}}
		fixture.commitPlan(prior)
		next := testcheck.Must(plan.Answer(prior, "choice", one))(t)
		next.Items[0].Steps[0].Verify = "true"
		testcheck.NoError(t, plan.Save(fixture.planPath(), next))
		if err := checkPlanCandidate(t, fixture, PlanOnlyRef); err == nil || !strings.Contains(err.Error(), "TestA") {
			t.Fatalf("unrelated replacement: %v", err)
		}
		next.Items[0].Steps[0].Verify = one
		testcheck.NoError(t, plan.Save(fixture.planPath(), next))
		testcheck.NoError(t, checkPlanCandidate(t, fixture, PlanOnlyRef))
	})
}

// TestLastLandingArchivesVerificationAndEmptiesQueue exercises the published
// commit and the working copy, including a later campaign on the same trunk.
func TestLastLandingArchivesVerificationAndEmptiesQueue(t *testing.T) {
	t.Parallel()
	f := newRowFixture(t, map[string]string{"a.txt": "old"})
	d := rowPlan([2]string{"do", "true"})
	d.Lane = "master-lead"
	d.Baseline = &plan.CampaignSize{Production: 3}
	d.ClosingBaseline = &plan.ClosingBaseline{Name: "cycle.json", Commit: strings.Repeat("a", 40), Digest: strings.Repeat("b", 64)}
	d.Replacements = []plan.Replacement{{Key: "workflow", Pin: 5, Reason: "accepted time", Decision: "one"}}
	d.Obligations = []plan.CampaignObligation{{Test: "overgo/p.TestA", Since: d.ClosingBaseline.Commit, Why: "campaign only"}}
	d.PairedEvidence = []string{"docs/pair.json"}
	f.commitPlan(d)
	root := filepath.Join(f.repo, "overgodb-store")
	testcheck.NoError(t, testcheck.Must(overgodb.Create(root))(t).Close())
	f.write("a.txt", "new")
	l := f.candidate()
	commit := testcheck.Must(l.commit(t.Context()))(t)
	for _, raw := range []string{f.read(plan.Path), f.git("show", commit+":"+plan.Path)} {
		if strings.Join(strings.Fields(raw), "") != `{"items":[]}` {
			t.Fatalf("spent campaign in queue: %s", raw)
		}
	}
	loaded := testcheck.Must(plan.Load(f.planPath()))(t)
	if len(loaded.Obligations)+len(loaded.PairedEvidence) != 0 {
		t.Fatal("inherited spent obligations")
	}
	if baseline := testcheck.Must(plan.ReadClosingBaseline(f.planPath()))(t); baseline != *d.ClosingBaseline {
		t.Fatal("lost baseline", baseline)
	}
}
