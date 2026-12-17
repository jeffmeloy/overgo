package evaluation

import (
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/composition"
	"overgo/internal/jsonfile"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestPilotRequestsRespectFrozenRolesAndTokenBoundaries checks role admission before tokenization.
func TestPilotRequestsRespectFrozenRolesAndTokenBoundaries(t *testing.T) {
	t.Parallel()
	var in ControlSliceInputs
	testcheck.NoError(t, jsonfile.DecodeStrict("testdata/control_slice.json", &in))
	s := testcheck.Must(FreezeControlSlice(in))(t)
	baseline := testutil.ArtifactID(t, artifact.KindProfile, "frozen")
	seen := map[string]int{}
	makeSide := func(offset int) pilotEncoder {
		return func(prompt string) (string, []int, []int, error) {
			text := "[" + prompt + "]"
			seen[prompt]++
			var ids, ends []int
			for i := range len(text) {
				ids = append(ids, offset+int(text[i]))
				ends = append(ends, i+1)
			}
			return text, ids, ends, nil
		}
	}
	native, donor := makeSide(0), makeSide(256)
	requests := testcheck.Must(s.requests(baseline, native, donor))(t)
	if seen[""] != 2 || len(requests.Negative.Pairs) != 2 || slices.Contains(requests.Negative.Content, true) {
		t.Fatal("negative prompt became fit content")
	}
	for _, c := range s.Cases(composition.ComparisonView) {
		if seen[c.Prompt] != 0 {
			t.Fatal("tokenized a comparison prompt")
		}
	}
	for view, pairs := range map[composition.SearchView][]pilotPair{composition.FitView: requests.Fit, composition.DevelopmentView: requests.Development} {
		cases := s.Cases(view)
		if len(pairs) != len(cases) || len(pairs) == 0 {
			t.Fatal("lost open cases")
		}
		for i, c := range cases {
			p := pairs[i]
			if p.Case != testcheck.Must(artifact.JSONID(artifact.KindEvidence, c))(t) || len(p.Content) != len(c.Prompt)+2 || p.Native.IDs[0] == p.Donor.IDs[0] || len(p.Excluded) > 0 {
				t.Fatal("unbound token sequence")
			}
			for j, ok := range p.Content {
				if ok != (j > 0 && j < len(p.Content)-1) || p.Pairs[j] != [2]int{j, j} {
					t.Fatal("template counted as content or lost a byte boundary")
				}
			}
		}
	}
	for _, bad := range []pilotEncoder{
		func(p string) (string, []int, []int, error) { return donor(p + "!") },
		func(p string) (string, []int, []int, error) { return donor("") },
		func(p string) (string, []int, []int, error) {
			a, b, c, e := donor(p)
			return a, b[:len(b)-1], c[:len(c)-1], e
		},
		func(p string) (string, []int, []int, error) { a, b, c, e := donor(p); return a, b[1:], c[1:], e },
	} {
		if _, err := s.requests(baseline, native, bad); err == nil {
			t.Fatal("accepted changed text or unpaired tokens")
		}
	}
	cases := s.search[composition.FitView]
	cases[0] = s.Cases(composition.ComparisonView)[0]
	if _, err := s.requests(baseline, native, donor); err == nil || seen[cases[0].Prompt] != 0 {
		t.Fatal("foreign prompt reached a tokenizer")
	}
}
