//go:build modeltest

package main

import (
	"bytes"
	"encoding/json"
	"math"
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/evaluation"
	"overgo/internal/jsonfile"
	"overgo/internal/processcontrol"
	"overgo/internal/testcheck"
)

type packedComparison struct {
	Model                           string
	NativeCorrect, ReferenceCorrect int
	FamilyDelta, LogProduct         float64
	MeetsMargin                     bool
	Details                         []struct {
		ID                                 string
		Seed, Questions, Native, Reference int
	}
}

// Count every observation, including unread answers, in its family's denominator.
func (r packedComparison) recount(t *testing.T, dir, split string) int {
	t.Helper()
	exe := testcheck.Must(artifact.IdentifyFile(artifact.KindFile, filepath.Join(dir, "pilot")))(t)
	var means [2]float64
	var questions int
	for i, side := range []string{"native", "reference"} {
		var arm struct {
			Executable artifact.ID
			Answers    []evaluation.GeneratedAnswerObservation
		}
		name := r.Model + "-" + split + "-" + side + ".json"
		testcheck.NoError(t, jsonfile.Decode(filepath.Join(dir, name), &arm))
		at, total := 0, 0
		for j, f := range r.Details {
			if f.Questions <= 0 || f.Questions > len(arm.Answers)-at {
				t.Fatalf("%s incomplete family %d", name, j)
			}
			correct := 0
			for _, a := range arm.Answers[at : at+f.Questions] {
				if a.Accepted {
					correct++
				}
			}
			if correct != [2]int{f.Native, f.Reference}[i] {
				t.Fatalf("%s incorrect count in family %d", name, j)
			}
			at += f.Questions
			total += correct
			means[i] += float64(correct) / float64(f.Questions)
		}
		if arm.Executable != exe || at != len(arm.Answers) || total != [2]int{r.NativeCorrect, r.ReferenceCorrect}[i] {
			t.Fatalf("%s judge build or answer totals changed", name)
		}
		questions = at
	}
	n := float64(len(r.Details))
	if means[0]/n-means[1]/n != r.FamilyDelta {
		t.Fatal("wrong difference of family means")
	}
	return questions
}

// TestPackedHeldoutQuality replays the single fixed look on general TIFA.
// The exposed pilot sizes the two draws and earns no held-out or sealed credit.
func TestPackedHeldoutQuality(t *testing.T) {
	base := filepath.Join(replayRoots(t).RoleRoot(dataroot.RoleExperiments), "packed-http")
	open, held := filepath.Join(base, "paired"), filepath.Join(base, "heldout")
	paired := filepath.Join(held, "paired")
	checkStillFiles(t, open, "results.sha256", "4fdb13302cb36de079c5a1393e0644140c869d6f0923b94c5e4fecff43cd73b7")
	checkStillFiles(t, held, "build.sha256", "6ce5cbb5e8c615cad3cff3726874fb96a6b640fd0d1261b4493bd397e6d5dedd")
	var pilot []packedComparison
	testcheck.NoError(t, jsonfile.Decode(filepath.Join(open, "comparison.json"), &pilot))
	var panel struct{ IDs []string }
	testcheck.NoError(t, jsonfile.Decode(filepath.Join(held, "panel.json"), &panel))
	if len(pilot) != 2 || len(panel.IDs) != 183 {
		t.Fatal("changed pilot or frozen panel")
	}
	for i, draw := range []struct {
		model string
		n     int
		pin   string
	}{
		{"klein", 164, "02be5c8ccdbe71514ad5ad5016c40c798b083429c3530bf3fad763bdf22118aa"},
		{"z", 183, "301330fb725ebdbafd621610a55f3fa6c5a18eef06d426844a5e612bc3a5d74d"},
	} {
		t.Run(draw.model, func(t *testing.T) {
			const stake, margin, threshold = .75, .05, 40
			const b = 1 + stake*margin
			p := pilot[i]
			if p.Model != draw.model || len(p.Details) != heldoutTIFAFamilies || p.recount(t, open, "open") != heldoutTIFAQuestions {
				t.Fatal("wrong sizing pilot")
			}
			// At equality, conditional on the pilot second moment bounding
			// the population's, the miss probability is at most 40*q^n.
			var v float64
			for _, f := range p.Details {
				d := float64(f.Native-f.Reference) / float64(f.Questions)
				v += d * d / heldoutTIFAFamilies
			}
			q := 1/b + stake*stake*v/(b*b*(b-stake))
			miss := threshold * math.Pow(q, float64(draw.n))
			t.Logf("%d families, pilot second moment %g, conditional power at least %.4f", draw.n, v, 1-miss)
			power := evaluation.SignPower(draw.n).Power
			if !(miss <= 1-power && miss/q > 1-power) {
				t.Fatal("fixed size differs from the minimum for 80% power")
			}

			checkStillFiles(t, held, draw.model+".sha256", draw.pin)
			// The pinned verifier reconstructs the permuted questions, matches
			// requests, PNGs and judge environment, and rescores every raw
			// answer in order. Its verify branch returns before any device work.
			raw := testcheck.Must(processcontrol.Output(t.Context(), processcontrol.Command{
				Path: filepath.Join(paired, "pilot"), Dir: testcheck.RepoRoot(t), Args: []string{"verify", draw.model},
			}))(t)
			if !bytes.Equal(raw, testcheck.Must(artifact.ReadContentFile(filepath.Join(paired, draw.model+".json")))(t)) {
				t.Fatal("comparison differs from answer replay")
			}
			var reports []packedComparison
			testcheck.NoError(t, json.Unmarshal(raw, &reports))
			if len(reports) != 1 || reports[0].Model != draw.model || len(reports[0].Details) != draw.n {
				t.Fatal("wrong comparison or family count")
			}
			r := reports[0]
			questions := r.recount(t, paired, "held")
			var logProduct float64
			for j, f := range r.Details {
				if f.ID != panel.IDs[j] || f.Seed != 42 {
					t.Fatalf("changed family or seed at position %d", j)
				}
				d := float64(f.Native-f.Reference) / float64(f.Questions)
				logProduct += math.Log1p(stake * (d + margin))
			}
			t.Logf("native %d/%d, reference %d/%d, mean family delta %+.6f, log product %.6f", r.NativeCorrect, questions, r.ReferenceCorrect, questions, r.FamilyDelta, logProduct)
			if logProduct != r.LogProduct || r.MeetsMargin != (logProduct >= math.Log(threshold)) {
				t.Fatal("wrong family verdict")
			}
			if !r.MeetsMargin {
				t.Error("product below 40, noninferiority at 5 pp unestablished")
			}
		})
	}
}
