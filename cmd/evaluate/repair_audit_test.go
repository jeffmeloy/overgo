package main

import (
	"encoding/json"
	"os"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/testcheck"
	"overgo/internal/verifycmd"
)

// TestAVerifiedPatchThatBreaksItsPackageLosesItsCredit holds the kept qualification to the audit of its verified
// patches, by its own reading of the table. Every verified patch of a stage was read once by the stage's audit, as a
// patch of a repair frozen for that stage, over the packages its checks run, with tests that pass on the known repair
// to hold it to. A patch the audit found to break one of them is withdrawn at its rank, and the verdict is the rule's
// over the patches that kept their credit.
//
// Stage one's rank 48 is the patch the audit was built on (SQA-984): it passes its check and its neighbor by swapping
// a rule the known repair kept, and it stands withdrawn by the test a review kept for that repair. A table that
// counts it has not been audited.
func TestAVerifiedPatchThatBreaksItsPackageLosesItsCredit(t *testing.T) {
	const swapped, review = 48, "TestAnUnprovenDataFileInAPackagesOwnDirectoryOwesThatPackage"
	var table struct {
		Runs []struct {
			Stage, Solved int
			Stages        struct{ Withdrawn []int }
			Audit         artifact.ID
			Audited       []struct {
				Base                              string
				Revision                          artifact.ID
				Packages, Reviews, Broke, Streams []string
				Held                              int
			}
		}
		Verdict string
	}
	testcheck.NoError(t, json.Unmarshal(testcheck.Must(os.ReadFile("repair_qualification.json"))(t), &table))
	frozen := testcheck.Must(frozenRepairs())(t)
	credited := 0
	for _, run := range table.Runs {
		if run.Solved > 0 && run.Audit == (artifact.ID{}) || len(run.Audited) != run.Solved {
			t.Fatalf("stage %d counts %d verified patches, and an audit read %d of them", run.Stage, run.Solved, len(run.Audited))
		}
		cases := frozen.stage(run.Stage)
		var withdrawn, read []int
		for _, solve := range run.Audited {
			at := slices.IndexFunc(cases, func(c freshControl) bool { return c.Case.Base == solve.Base })
			if at < 0 || slices.Contains(read, cases[at].Rank) {
				t.Fatalf("stage %d's audit read a patch of %s, which is no repair frozen for it or one it read twice", run.Stage, solve.Base)
			}
			rank := cases[at].Rank
			read = append(read, rank)
			for _, check := range cases[at].Case.Checks {
				for _, seg := range testcheck.Must(verifycmd.ParseVerify(check))(t).Segments {
					for _, pkg := range seg.Packages {
						if !slices.Contains(solve.Packages, pkg) {
							t.Fatalf("rank %d's audit left out %s, which its check runs", rank, pkg)
						}
					}
				}
			}
			// The known repair's readings, the patch verified again by its checks and its neighbor, and the patch's.
			if solve.Held == 0 || solve.Revision == (artifact.ID{}) || len(solve.Streams) < 6 {
				t.Fatalf("rank %d's audit held its patch to %d tests over %d runs", rank, solve.Held, len(solve.Streams))
			}
			if len(solve.Broke) > 0 {
				withdrawn = append(withdrawn, rank)
			}
			if rank == swapped && !slices.ContainsFunc(solve.Broke, func(test string) bool { return strings.HasSuffix(test, " "+review) }) {
				t.Fatalf("rank %d's patch keeps its credit: the audit ran the reviews %v and found broken %v", rank, solve.Reviews, solve.Broke)
			}
		}
		slices.Sort(withdrawn)
		if !slices.Equal(withdrawn, run.Stages.Withdrawn) {
			t.Fatalf("stage %d withdraws ranks %v, and its audit found broken patches at %v", run.Stage, run.Stages.Withdrawn, withdrawn)
		}
		credited += run.Solved - len(withdrawn)
	}
	if len(table.Runs) == 0 || !slices.Contains(table.Runs[0].Stages.Withdrawn, swapped) {
		t.Fatalf("stage one does not withdraw rank %d", swapped)
	}
	if (credited > 0) != (table.Verdict == "qualified") {
		t.Fatalf("the table says %q of %d patches that kept their credit", table.Verdict, credited)
	}
}

// TestAKeptReviewIsATestOfItsRepair holds each review the audit runs to what makes it one: a finding and its reason,
// a repair's base, and a test file that declares every test it names. The audit itself refuses one whose test does
// not pass on the known repair.
func TestAKeptReviewIsATestOfItsRepair(t *testing.T) {
	var reviews []struct {
		Base, Finding, Why, Path string
		Tests                    []string
		Source                   string
	}
	testcheck.NoError(t, json.Unmarshal(testcheck.Must(os.ReadFile("repair_reviews.json"))(t), &reviews))
	if len(reviews) == 0 {
		t.Fatal("no review is kept")
	}
	for _, review := range reviews {
		if len(review.Base) != 40 || review.Finding == "" || review.Why == "" || !strings.HasSuffix(review.Path, "_test.go") || len(review.Tests) == 0 {
			t.Fatalf("the review %q of %q is no finding against a repair with a test file", review.Finding, review.Base)
		}
		for _, test := range review.Tests {
			if !strings.Contains(review.Source, "\nfunc "+test+"(t *testing.T) {\n") {
				t.Fatalf("the review %s names %s, which its source does not declare", review.Finding, test)
			}
		}
	}
}
