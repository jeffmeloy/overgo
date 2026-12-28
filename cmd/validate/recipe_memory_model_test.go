//go:build modeltest

package main

import (
	"bytes"
	"crypto/ed25519"
	"encoding/hex"
	"encoding/json"
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"

	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
)

type signedBudgets struct {
	Table     json.RawMessage
	Signature []byte
}

type stackDraw struct {
	Phase, Name, RequestSHA256, OutputSHA256, TokensSHA256, ExpectedSHA256 string
	Recipe                                                                 artifact.ID
	ElapsedNS                                                              uint64
}

type stackRun struct {
	BudgetBytes, TotalBytes, DevicePeakBytes, HostPeakBytes, SetupNS, ReadyNS uint64
	Policy, Klein, Z                                                          artifact.ID
	Text                                                                      struct{ Recipe artifact.ID }
	Draws                                                                     []stackDraw
	Receipts                                                                  []runrecord.ServingObservation
	ReceiptIDs                                                                []artifact.ID
	FullSHA256                                                                string
	Differences                                                               []string
}

// Replay the six fresh processes, including the two superseded placements.
// The quality transfer applies only to these eight previously scored images
// and twelve text requests. No sealed evidence or new speed win is inferred.
func budgetTable(t *testing.T, roots dataroot.Roots) []byte {
	dir := filepath.Join(roots.RoleRoot(dataroot.RoleExperiments), "packed-http", "tiers")
	read := func(name string) []byte { return testcheck.Must(artifact.ReadContentFile(filepath.Join(dir, name)))(t) }
	type row struct {
		File, SHA256, BuildSHA256, CodeCommit, Verdict                           string
		BudgetBytes, DevicePeakBytes, HostPeakBytes, SetupNS, ReadyNS, ServingNS uint64
		RequestsNS                                                               map[string][]uint64
		ExactPNGs, ExactTextAndTokens, GoldenMatchesOf4, RestrictedMatchesOf8    int
	}
	var table struct {
		Scope, Protocol, SourceSHA256 string
		Text, Klein, Z, Policy        artifact.ID
		Rows                          []row
	}
	table.Scope = "Native fallback on one 48 GiB device under allocator caps. One text model and one image slot. ServingNS includes text startup and all requests. Fixture setup separate. First image per recipe cold. Restricted answers use one token. Local evidence signature."
	table.Protocol = string(read("protocol"))
	table.SourceSHA256 = artifact.SHA256Hex(read("measure.go"))
	var full stackRun
	for _, arm := range []struct {
		file string
		gib  uint64
	}{
		{"full.json", 0}, {"12.json", 12}, {"16.json", 16}, {"24.json", 24}, {"resident/16.json", 16}, {"resident/24.json", 24},
	} {
		raw := read(arm.file)
		var run stackRun
		testcheck.NoError(t, json.Unmarshal(raw, &run))
		if run.BudgetBytes != arm.gib<<30 || (arm.gib != 0 && run.TotalBytes != run.BudgetBytes) || run.DevicePeakBytes == 0 || run.DevicePeakBytes > run.TotalBytes || run.HostPeakBytes == 0 || run.ReadyNS == 0 || len(run.Draws) != 44 || len(run.Receipts) != 44 || len(run.ReceiptIDs) != 44 || len(run.Differences) > 0 {
			t.Fatalf("invalid stack or envelope %s", arm.file)
		}
		if arm.gib == 0 {
			full = run
			table.Text, table.Klein, table.Z, table.Policy = run.Text.Recipe, run.Klein, run.Z, run.Policy
		} else if run.FullSHA256 != table.Rows[0].SHA256 || run.Text != full.Text || run.Klein != full.Klein || run.Z != full.Z || run.Policy != full.Policy {
			t.Fatalf("different full control or recipe in %s", arm.file)
		}
		r := row{File: arm.file, SHA256: artifact.SHA256Hex(raw), BuildSHA256: artifact.SHA256Hex(read(filepath.Join(filepath.Dir(arm.file), "build.sha256"))), CodeCommit: run.Receipts[0].CodeCommit,
			BudgetBytes: run.BudgetBytes, DevicePeakBytes: run.DevicePeakBytes, HostPeakBytes: run.HostPeakBytes, SetupNS: run.SetupNS, ReadyNS: run.ReadyNS, ServingNS: run.ReadyNS, RequestsNS: make(map[string][]uint64)}
		for i, d := range run.Draws {
			o := testcheck.Must(runrecord.NewServingObservation(run.Receipts[i]))(t)
			if o.ID != run.ReceiptIDs[i] || o.Recipe != d.Recipe || o.CodeCommit != r.CodeCommit || o.Outcome != runrecord.OutcomeSucceeded || len(o.Lost) != 0 || o.MeasuredNS == 0 || d.ElapsedNS == 0 {
				t.Fatalf("%s missing serving observation %d", arm.file, i)
			}
			r.ServingNS += d.ElapsedNS
			r.RequestsNS[d.Phase] = append(r.RequestsNS[d.Phase], d.ElapsedNS)
			want := full.Draws[i]
			want.ElapsedNS = d.ElapsedNS
			if want != d {
				t.Fatalf("%s draw %d changed from full", arm.file, i)
			}
			if d.Recipe == table.Text {
				base := full.Draws[r.ExactTextAndTokens%12]
				if d.Name != base.Name || d.RequestSHA256 != base.RequestSHA256 || d.OutputSHA256 != base.OutputSHA256 || d.TokensSHA256 == "" || d.TokensSHA256 != base.TokensSHA256 {
					t.Fatal("text return changed", i)
				}
				r.ExactTextAndTokens++
				if i < 12 && d.OutputSHA256 == d.ExpectedSHA256 {
					if i < 4 {
						r.GoldenMatchesOf4++
					} else {
						r.RestrictedMatchesOf8++
					}
				}
			} else if (d.Recipe == table.Klein || d.Recipe == table.Z) && d.OutputSHA256 == d.ExpectedSHA256 && d.OutputSHA256 != "" {
				r.ExactPNGs++
			}
		}
		if r.ExactPNGs != 8 || r.ExactTextAndTokens != 36 {
			t.Fatal("incomplete retention panel")
		}
		r.Verdict = "full control"
		if arm.gib != 0 {
			r.Verdict = "fits, exact subset, no latency advantage established"
			if r.ServingNS > table.Rows[0].ServingNS {
				r.Verdict = "fits, exact subset, reject for speed on total cost"
			}
		}
		table.Rows = append(table.Rows, r)
	}
	return testcheck.Must(json.Marshal(table))(t)
}

func TestCompositeRecipeMemoryBudgets(t *testing.T) {
	t.Parallel()
	roots := testcheck.Must(dataroot.Resolve())(t)
	id := testcheck.Must(artifact.ParseID("evidence:sha256:5f75de3a283b32b011c303322ee8996afd92d5244c737d1edbac70416fef418c"))(t)
	key := testcheck.Must(hex.DecodeString("5c28de0dc5d886a756aef618347fae7896c5ba36e31d9dfa78d62f0e605cff77"))(t)
	// The exported document must have the identity read back from OvergoDB.
	path := filepath.Join(roots.RoleRoot(dataroot.RoleExperiments), "packed-http", "tiers", "summary.json")
	budgetContract := artifact.DocumentContract{Kind: artifact.KindEvidence, MediaType: artifact.JSONMediaType, Schema: "overgo/recipe-memory-budgets/v1"}
	content := testcheck.Must(budgetContract.ContentBytes(testcheck.Must(artifact.ReadContentFile(path))(t)))(t)
	doc := testcheck.Must(artifact.DecodeJSON[signedBudgets](budgetContract, content, id))(t)
	if !ed25519.Verify(key, doc.Table, doc.Signature) || !bytes.Equal(doc.Table, budgetTable(t, roots)) {
		t.Fatal("signed memory table differs from served stack")
	}
}
