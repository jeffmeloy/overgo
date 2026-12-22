//go:build modeltest

package pilot

import (
	"crypto/ed25519"
	"encoding/hex"
	"encoding/json"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/evaluation"
	"overgo/internal/strictjson"
	"overgo/internal/testcheck"
)

// TestSmallDonorEncoderBridgeScreen rejudges the frozen open study, never
// serving, speed or held-out quality. Four fit and two tuning pairs precede
// the eight opposite-direction prompts. At CFG 1 empty is a separate draw.
func TestSmallDonorEncoderBridgeScreen(t *testing.T) {
	t.Parallel()
	roots := testcheck.Must(dataroot.Resolve())(t)
	path := filepath.Join(roots.RoleRoot(dataroot.RoleExperiments), "small-bridge", "receipt.json")
	contract := artifact.JSONContract(artifact.KindEvidence, "overgo/small-bridge/v1")
	id := testcheck.Must(artifact.ParseID("evidence:sha256:404880cdc3e509583ef938801d06b4b60432c8db6cab53947f8a80f6cd769c4b"))(t)
	key := testcheck.Must(hex.DecodeString("bb3a1f37d23befd3d802673bf0862bea1f92c8b3af416b3b8bee8c446256d02e"))(t)
	content := testcheck.Must(contract.ContentBytes(testcheck.Must(artifact.ReadContentFile(path))(t)))(t)
	doc := testcheck.Must(artifact.DecodeJSON[struct {
		Table     json.RawMessage
		Signature []byte
	}](contract, content, id))(t)
	if !ed25519.Verify(key, doc.Table, doc.Signature) {
		t.Fatal("changed study")
	}
	var study struct {
		Base, Tree string
		Files      map[string]string
		Panel      []evaluation.TIFAItem
		Answers    []struct{ Digest, Question, Answer string }
		Arms       [][]struct {
			Name string
			Pins []string
		}
	}
	testcheck.NoError(t, strictjson.DecodeBytes(doc.Table, &study))
	replies := map[[2]string]string{}
	for _, a := range study.Answers {
		// Generate returned the complete chat transcript. Remove only the
		// exact echoed question and the judge's empty reasoning template.
		completion, ok := strings.CutPrefix(a.Answer, "user\n"+a.Question+"\nassistant\n<think>\n\n</think>\n\n")
		if !ok {
			t.Fatal("unexpected transcript for", a.Digest)
		}
		replies[[2]string{a.Digest, a.Question}] = completion
	}
	type result struct {
		Photo, Spatial, Reversed, Both int
		correct                        [8][2]bool
	}
	panel := study.Panel[13:]
	score := func(pins []string) (r result) {
		for i, item := range panel {
			digest := pins[i%len(pins)]
			suite := testcheck.Must(evaluation.BuildTIFAQuestions([]evaluation.TIFAItem{item}, map[string]string{item.ID: digest}, "73dc8d6fd4500f7b9bb76b801e4de3c0e8df971c86163e3cd348e64e2bc74ea6"))(t)
			normalize := func(s string) string { return evaluation.NormalizeAnswer(s, suite.Transforms) }
			for j, c := range suite.Cases {
				_, _, question, ok := evaluation.ParseMediaPrompt(c.Prompt)
				reply, found := replies[[2]string{digest, question}]
				if !ok || !found {
					t.Fatalf("missing answer for %s %s", digest, question)
				}
				letter := normalize(reply)
				choice := slices.IndexFunc(c.Choices, func(s string) bool { return normalize(s) == letter })
				if choice < 0 {
					t.Fatalf("unreadable choice %q for %s", reply, digest)
				}
				if j == 1 && item.Questions[j].Choices[choice] == panel[i^1].Questions[j].Answer {
					r.Reversed++
				}
				if letter != normalize(c.Answers[0]) {
					continue
				}
				r.correct[i][j] = true
				if j == 0 {
					r.Photo++
				} else {
					r.Spatial++
					if i%2 == 1 && r.correct[i-1][j] {
						r.Both++
					}
				}
			}
		}
		return r
	}

	for _, arms := range study.Arms {
		native := score(arms[0].Pins[1:])
		if native.Photo == 0 || native.Spatial <= native.Reversed || native.Both == 0 {
			t.Fatal("native control does not discriminate", arms[0].Name)
		}
		for j, arm := range arms {
			p, e := score(arm.Pins[1:]), score(arm.Pins[:1])
			var lost [2]int
			for i, pair := range native.correct {
				for k, correct := range pair {
					if correct && !p.correct[i][k] {
						lost[k]++
					}
				}
			}
			t.Logf("%s photo %d spatial %d reversed %d of 8, both %d/4, lost photo/spatial %v, empty spatial %d", arm.Name, p.Photo, p.Spatial, p.Reversed, p.Both, lost, e.Spatial)
			// Losing even one native spatial answer disqualifies the fit,
			// irrespective of photo gains, cache savings or baseline timing.
			if j != 0 && lost[1] == 0 {
				t.Fatal("reassess audit eligibility", arm.Name)
			}
		}
	}
}
