//go:build modeltest

package main

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/evaluation"
	"overgo/internal/evaluation/researchtest"
	"overgo/internal/hfconvert"
	"overgo/internal/inference"
	"overgo/internal/modelapi"
	"overgo/internal/modelintake"
	"overgo/internal/testcheck"
)

// Count the requests the AMI corpus actually supports. Each
// transcript is one history, with its own page IDs and human queries.
// Joining independent meetings would change the questions and the unit.
func TestCompactionOnRealHistories(t *testing.T) {
	roots := testcheck.Must(dataroot.Resolve())(t)
	dir := filepath.Join(roots.RoleRoot(dataroot.RoleExperiments), "lpcompact", "models")
	base := filepath.Join(dir, "Qwen3.5-4B")
	raw := testcheck.Must(os.ReadFile(filepath.Join(dir, "latentport", "LPCompact-Qwen3.5-4B", "17cea72ba75116c4f4cd553a97fe99aa494c3048", "config.json")))(t)
	if artifact.SHA256Hex(raw) != "06f72f16ff9be95f23e3b5693e942ddd92e620444f0a1535cbe1ffd005cd86bc" {
		t.Fatal("changed selector")
	}
	var config struct {
		Minimum int   `json:"minimum_context"`
		Ratios  []int `json:"ratios"`
	}
	testcheck.NoError(t, json.Unmarshal(raw, &config))
	if config.Minimum != 65536 || !slices.Equal(config.Ratios, []int{4, 8}) {
		t.Fatal("changed selector eligibility", config)
	}
	reader := testcheck.Must(inference.OpenPromptReader(base, hfconvert.OpenDirectory))(t)
	defer func() { testcheck.NoError(t, reader.Close()) }()
	sets, unlinked := researchtest.LinkedMeetings(t, roots)
	seen := map[string]bool{}
	var questions, pages, longest, eligible int
	for _, s := range sets {
		if seen[s.Group] || len(s.Queries) == 0 || len(s.Queries) != len(s.Relevant) {
			t.Fatal("incomplete meeting", s.Group)
		}
		seen[s.Group] = true
		var history strings.Builder
		for _, doc := range s.Documents {
			fmt.Fprintln(&history, doc.Name, pageText(doc))
			pages++
		}
		length := 0
		for i, q := range s.Queries {
			if len(s.Relevant[i]) == 0 {
				t.Fatal("missing source", s.Group, i)
			}
			prompt := testcheck.Must(modelapi.FormatUserTurn(reader, history.String()+"Which page supports this summary? Return its ID.\n"+q, false))(t)
			ids := testcheck.Must(reader.GenerationTokens(prompt, true))(t)
			length = max(length, len(ids))
			questions++
		}
		if length >= config.Minimum {
			eligible++
		}
		longest = max(longest, length)
	}
	t.Logf("AMI unlinked=%d linked=%d pages=%d questions=%d longest=%d minimum=%d short=%d eligible=%d %s", unlinked, len(sets), pages, questions, longest, config.Minimum, len(sets)-eligible, eligible, evaluation.SignPower(eligible).WinDesign())
	if unlinked != 34 || len(sets) != 137 || questions != 1147 || pages != 8374 || eligible != 0 || longest != 13131 {
		t.Fatal("history supply changed, recheck before comparing caches")
	}
	for _, ratio := range config.Ratios {
		sel := testcheck.Must(modelintake.OpenCacheSelector(t.Context(), base, testcheck.Must(artifact.ParseID(solverBaseID))(t), ratio))(t)
		rows, reason, err := sel.SelectRows(t.Context(), uint32(longest), func(layer, start, count uint32) ([]float32, error) {
			return nil, fmt.Errorf("selector requested layer %d rows %d+%d for a short history", layer, start, count)
		})
		testcheck.NoError(t, err)
		if len(rows) != 0 || reason != fmt.Sprintf("%d cached positions below selector minimum %d", longest, config.Minimum) {
			t.Fatalf("ratio %d: %s", ratio, reason)
		}
		t.Logf("ratio=%d %s", ratio, reason)
	}
}
