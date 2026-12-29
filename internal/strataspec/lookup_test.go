package strataspec

import (
	"testing"
	"time"
)

func TestLookupWindowsFromRunsAndCosts(t *testing.T) {
	t.Parallel()
	var p LookupProfile
	const normal = 6
	offer := []int32{17, 3, 8, 4, 1, 9, 6}
	// A long match continued for six tokens and then failed. The seventh
	// draft would cost more with no additional committed token.
	p.RecordRun(bucketLong, 6)
	p.RecordRun(bucketShort-1, 0)
	for w := LookupWindow; w >= 1; w-- {
		if got := p.Probe(LookupWindow); got != w {
			t.Fatalf("next window %d, want %d", got, w)
		}
		if got := p.Wide(offer, 17, bucketLong, normal); got != 0 {
			t.Fatalf("used incomplete costs: %+v", got)
		}
		p.RecordTime(w, time.Duration(1+w)*time.Millisecond)
	}
	frozen := p
	p.RecordTime(7, time.Second)
	if p.Wide(offer, 17, bucketLong, normal) != 0 {
		t.Fatal("ignored slow verification")
	}
	if got := frozen.Wide(offer, 17, bucketLong, normal); got != 7 {
		t.Fatalf("frozen choice %+v", got)
	}
	if frozen.Wide(offer, 17, bucketShort-1, normal) != 0 || frozen.Wide(offer, 17, bucketShort, normal) != 0 ||
		frozen.Wide(offer[:5], 17, bucketLong, normal) != 0 || frozen.Wide(offer, 9, bucketLong, normal) != 0 {
		t.Fatal("extended a rejected, unmeasured, short or MTP offer")
	}
}
