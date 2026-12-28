package main

import (
	"cmp"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"math/big"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataset"
	"overgo/internal/jsonfile"
	"overgo/internal/recipecontract"
	"overgo/internal/testcheck"
	"overgo/internal/trainingdata"
	"overgo/internal/trainingworkflow"
)

// inversionCounts counts distinct permutations of a multiset by their
// inversions. Adding m equal largest values to n smaller ones multiplies
// the generating polynomial by the Gaussian binomial [n+m choose m].
// Each factor (1-q^(n+j))/(1-q^j) increases the degree by n.
func inversionCounts(values []int) []big.Int {
	sorted := slices.Sorted(slices.Values(values))
	p := []big.Int{*big.NewInt(1)}
	for n := 0; n < len(sorted); {
		end := n + 1
		for end < len(sorted) && sorted[end] == sorted[n] {
			end++
		}
		for j := 1; j <= end-n; j++ {
			next := make([]big.Int, len(p)+n)
			for i := range next {
				if i < len(p) {
					next[i].Set(&p[i])
				}
				if i >= n+j {
					next[i].Sub(&next[i], &p[i-n-j])
				}
				if i >= j {
					next[i].Add(&next[i], &next[i-j])
				}
			}
			p = next
		}
		n = end
	}
	return p
}

// With distinct gains, inversion count on the article counts in gain
// order is the number of discordant pairs. Tied counts contribute to
// neither side. Include both tails and equality with the observation.
func rankTail(counts []int) (int, *big.Int, *big.Int) {
	d := 0
	for i, x := range counts {
		for _, y := range counts[:i] {
			if y > x {
				d++
			}
		}
	}
	hist := inversionCounts(counts)
	total, tail := new(big.Int), new(big.Int)
	pairs := len(hist) - 1
	for k := range hist {
		total.Add(total, &hist[k])
		if min(k, pairs-k) <= min(d, pairs-d) {
			tail.Add(tail, &hist[k])
		}
	}
	return pairs - 2*d, tail, total
}

// The experiment store's corpus is aa99fadce714. For every change its
// verdict binds the session, checkpoint, objective, metric, scoring plan
// and held-out input identity. change_reads.json keeps only the 404 train
// article lengths (Qwen2.5-0.5B HF tokenizer, before EOS) by inventory
// index and each checkpoint's resume ID and step-128 stream. No held-out
// article is used to reconstruct the windows.
func TestSeededTrainingMembershipPermutation(t *testing.T) {
	t.Parallel()
	var fixture struct {
		Source         string
		Seed           uint64
		Dataset, Split artifact.ID
		Lengths        map[int]int
		Runs           []struct {
			Resume artifact.ID
			Stream trainingdata.StreamState
		}
	}
	testcheck.NoError(t, jsonfile.DecodeStrict("testdata/change_reads.json", &fixture))
	source := testcheck.Must(os.ReadFile(filepath.Join(testcheck.RepoRoot(t), "docs", "verification", "change-corpus-qwen25-05b.txt")))(t)
	digest := sha256.Sum256(source)
	if hex.EncodeToString(digest[:]) != fixture.Source {
		t.Fatal("the recorded sessions, checkpoints and verdicts must match the experiment export")
	}
	type reading struct {
		Order         uint64
		Base, Changed float64
		Articles      int `json:"-"`
	}
	var runs []reading
	for line := range strings.Lines(string(source)) {
		if !strings.HasPrefix(line, "{") {
			continue
		}
		var r reading
		testcheck.NoError(t, json.Unmarshal([]byte(line), &r))
		runs = append(runs, r)
	}
	if len(runs) != 24 || len(fixture.Runs) != len(runs) || len(fixture.Lengths) != 404 {
		t.Fatal("incomplete corpus")
	}
	records := make([]trainingdata.RawRecord, 0, len(fixture.Lengths))
	var members []dataset.Record
	lengths := map[string]int{}
	for i, n := range fixture.Lengths {
		id := dataset.RecordID(fixture.Dataset, dataset.InventoryAssetName, uint64(i))
		members = append(members, dataset.Record{ID: id, Group: id})
		lengths[id] = n
		records = append(records, trainingdata.RawRecord{ID: id, Data: []byte(id)})
	}
	membership := testcheck.Must(dataset.NewMembership(fixture.Dataset, fixture.Seed, "train", members))(t)
	if membership.ID != fixture.Split {
		t.Fatalf("article IDs give %s, want %s", membership.ID, fixture.Split)
	}
	processor := testcheck.Must(artifact.IdentifyBytes(artifact.KindProfile, []byte("overgo/training/text-utf8/v1")))(t)
	mods := []recipecontract.Modality{recipecontract.ModalityText}
	binding := trainingdata.ProcessorBinding{Artifact: processor, Modalities: mods, Process: trainingdata.Passthrough(trainingdata.RoleInput, recipecontract.ModalityText, "utf-8")}
	seen := map[artifact.ID]bool{}
	for i, run := range fixture.Runs {
		r := &runs[i]
		if r.Order != uint64(i+1) || r.Base != runs[0].Base || run.Resume.Kind() != artifact.KindCheckpoint || seen[run.Resume] {
			t.Fatalf("invalid run %d", i+1)
		}
		seen[run.Resume] = true
		a := trainingdata.Authority{Dataset: fixture.Dataset, Split: fixture.Split, Processors: []artifact.ID{processor}, Seed: r.Order, Shuffle: true, Signature: recipecontract.ModalitySignature{Inputs: mods, Outputs: mods}}
		data := testcheck.Must(trainingdata.MaterializeRecords(a, processor, records, binding))(t)
		ordered, err := trainingworkflow.ReadAll(t.Context(), data)
		testcheck.NoError(t, data.Close())
		testcheck.NoError(t, err)
		remaining := 128 * 512
		for _, doc := range ordered {
			if remaining <= 0 {
				break
			}
			remaining -= lengths[doc.ID] + 1
			r.Articles++
		}
		if remaining > 0 || data.Identity() != run.Stream.Identity || uint64(r.Articles) != run.Stream.Position {
			t.Fatalf("seed %d reached %d articles, checkpoint %s has %+v", r.Order, r.Articles, run.Resume, run.Stream)
		}
	}
	// One prespecified feature and one two-sided test at 5%. Shuffles
	// are negative controls only. No score-dependent choice of feature.
	slices.SortFunc(runs, func(a, b reading) int { return cmp.Compare(a.Changed, b.Changed) })
	counts := make([]int, len(runs))
	for i, r := range runs {
		if i > 0 && runs[i-1].Changed == r.Changed {
			t.Fatal("tied gains require a different permutation distribution")
		}
		counts[i] = r.Articles
	}
	score, tail, total := rankTail(counts)
	if score != 72 || tail.String() != "22155340455381248" || total.String() != "299213156700057600" {
		t.Fatalf("rank score %d, tail %s/%s", score, tail, total)
	}
	t.Logf("in gain order %v, two-sided p=%s", counts, new(big.Rat).SetFrac(tail, total).FloatString(8))
	// Exhaustive control with tied values has counts 1,1,2,1,1.
	if got := inversionCounts([]int{1, 1, 2, 2}); len(got) != 5 || got[0].Int64() != 1 || got[1].Int64() != 1 || got[2].Int64() != 2 || got[3].Int64() != 1 || got[4].Int64() != 1 {
		t.Fatal("incorrect tie distribution")
	}
	rng := rand.New(rand.NewPCG(128, 512))
	for _, want := range []int{-22, -60} {
		rng.Shuffle(len(counts), func(i, j int) { counts[i], counts[j] = counts[j], counts[i] })
		score, tail, n := rankTail(counts)
		if n.Cmp(total) != 0 || score != want {
			t.Fatalf("shuffled control got score %d over %s permutations", score, n)
		}
		t.Logf("shuffled control score %d, p=%s", score, new(big.Rat).SetFrac(tail, n).FloatString(8))
	}
}
