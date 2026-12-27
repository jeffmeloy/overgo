package dataset

import (
	"maps"
	"reflect"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/testcheck"
)

func TestLossyServingPassagesPinAndIsolate(t *testing.T) {
	t.Parallel()
	a := testcheck.Must(LossyPassages())(t)
	b := testcheck.Must(LossyPassages())(t)
	if !reflect.DeepEqual(a, b) || a.Source.DigestHex() != "38b37094499b8442bc730161b67658f5746bdec61ac5091ce26ad83bb5c9bb5e" || a.Split.DigestHex() != "7a85360999954a9698b0901f43ed446e13069b4dfde3bbffddac22e534fe6d44" {
		t.Fatalf("frozen source or split changed: %s %s", a.Source, a.Split)
	}
	kinds := map[string]int{}
	for _, p := range a.Passages {
		if p.Digest != testcheck.Must(artifact.IdentifyBytes(artifact.KindDatasetShard, []byte(p.Text)))(t) || testcheck.Must(FamilyView(p.Digest.DigestHex()))(t) != SliceViewComparison {
			t.Fatalf("unbound or ineligible passage %s", p.Digest)
		}
		kinds[p.Kind]++
	}
	if !maps.Equal(kinds, map[string]int{"code": 2, "reasoning": 3, "math": 2}) {
		t.Fatalf("passages by kind = %v", kinds)
	}
}
