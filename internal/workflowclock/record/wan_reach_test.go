package record

import (
	"bytes"
	"os"
	"slices"
	"testing"

	"overgo/internal/strictjson"
	"overgo/internal/testcheck"
)

func TestWanSchedulePins(t *testing.T) {
	prefix := "header\n.visible .entry attention_sage_128_f32(\n)\n{\n"
	module := func(body string) []byte { return []byte(prefix + body + "\n}\nend\n") }
	base, head := module("synchronous"), module("overlap")
	selected := []WanClock{
		{Variant: "t2v-81f", Preset: "eight-bit-attention"},
		{Variant: "inp-published", Preset: "eight-bit-attention"},
	}
	for _, bad := range [][]byte{base, module("changed\n}\nother entry\n{"), bytes.Replace(head, []byte("128"), []byte("256"), 1)} {
		if _, err := wanPairs("a", "b", base, bad, selected); err == nil {
			t.Fatal("accepted the same entry or a change outside its body")
		}
	}
	clocks := testcheck.Must(wanPairs("a", "b", base, head, selected))(t)
	subset := testcheck.Must(wanPairs("a", "b", base, head, selected[1:]))(t)
	if len(clocks) != 10 || !slices.Equal(clocks[5:], subset) {
		t.Fatalf("changed order on resume: %+v", clocks)
	}
	want := []string{"a", "b", "b", "b", "a", "b", "a", "b", "a", "b"}
	seen := map[string]bool{}
	for i, c := range clocks {
		if seen[c.Name()] || c.Variant != selected[i/5].Variant || c.OpsSHA256 == "" ||
			c.OpsCommit != want[i] || (c.Mode == "wall") != (i%5 < 2) || (c.Preset == "") != (i%5 == 2) {
			t.Fatalf("duplicate or incorrect arm %d: %+v", i, c)
		}
		seen[c.Name()] = true
	}
	raw := testcheck.Must(os.ReadFile("../../scorecard/wan_workflow_time.jsonl"))(t)
	for line := range bytes.Lines(raw) {
		var sample Timing
		testcheck.NoError(t, strictjson.DecodeBytes(line, &sample))
		first := sample.Runs[0].Sections[0]
		c := clocks[0]
		if first.Section != c.Variant || first.Preset != c.Preset || len(first.Launches) != 0 || first.AllocatedBytes != 0 {
			continue
		}
		for _, run := range sample.Runs {
			run.Sections[0].OpsSHA256 = c.OpsSHA256
		}
		testcheck.NoError(t, c.Check(sample, sample.Commit, sample.Machine))
		sample.Runs[1].Sections[0].OpsSHA256 = clocks[1].OpsSHA256
		if c.Check(sample, sample.Commit, sample.Machine) == nil {
			t.Fatal("credited the other module on the warm repeat")
		}
		return
	}
	t.Fatal("missing reference wall sitting")
}
