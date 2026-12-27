package dataset

import (
	"errors"

	"overgo/internal/artifact"
)

// These complete continuations are original Overgo research fixtures under
// the repository LICENSE. No loose exports, user prompts or training sources
// enter this pool. Assign each independent example before tokenization.
type comparisonText struct{ Kind, Text string }

var comparisonPool = []comparisonText{
	{"code", "func firstGap(sorted []int) int {\n\twant := 0\n\tfor _, n := range sorted {\n\t\tif n > want { break }\n\t\tif n == want { want++ }\n\t}\n\treturn want\n}"},
	{"code", "def samples_between(lo, hi, step):\n    if step <= 0:\n        raise ValueError('positive step required')\n    while lo < hi:\n        yield lo\n        lo += step\n"},
	{"code", "SELECT camera, COUNT(*) AS frames, MIN(taken) AS started\nFROM exposure\nWHERE discarded = 0\nGROUP BY camera\nHAVING COUNT(*) >= 12\nORDER BY started, camera;"},
	{"code", "func reversePairs(buf []byte) {\n\tfor i := 1; i < len(buf); i += 2 {\n\t\tbuf[i-1], buf[i] = buf[i], buf[i-1]\n\t}\n}"},
	{"reasoning", "The survey launch must return before the ferry docks. The ferry arrives before the quay opens to trucks. A truck waiting for the launch therefore gains nothing by arriving before the ferry."},
	{"reasoning", "Only one of the three switches powers the desk lamp. The lamp stayed on when Kira opened the first two switches together. With no other supply connected, the third switch must have been closed."},
	{"reasoning", "Two maps show the same trail. A bend missing from the smaller map could reflect its scale. If a walker takes the bend, the larger map predicts a stream crossing before the ridge, an observation that distinguishes the routes."},
	{"reasoning", "The red crate weighs more than the empty cart. The freight lift accepts the cart with the red crate inside. Removing the cart reduces the combined load, so the lift can also carry the red crate alone."},
	{"reasoning", "Each envelope bears exactly one of two stamps. Of the five brass envelopes, three have a tree. With no envelope missing a stamp, the other two must carry the star."},
	{"reasoning", "The gardener planted all the mint after the rain stopped. The first bus left before the last shower ended. The mint was therefore still waiting to be planted when that bus departed."},
	{"reasoning", "A parcel travels either by rail or by road. A rail parcel receives a blue tag at dispatch. The untagged parcel has already left the shed, so the dispatcher can rule out rail if no tag was lost."},
	{"math", "A 37 metre ribbon is cut into lengths of 4 and 7 metres. If x and y count the pieces, then 4x + 7y = 37. Modulo 4 this gives 3y = 1, so y = 3 and x = 4."},
	{"math", "Let f(t) = t^2 - 8t + 23. Completing the square gives f(t) = (t - 4)^2 + 7. The squared term is nonnegative for every real t, and the minimum occurs at t = 4."},
	{"math", "The tank holds 27 litres at noon. Water enters at 5 litres per minute and drains at 2. After 11 minutes the volume is 27 + 11(5 - 2) = 60 litres."},
	{"math", "The first tile has area 81. Each successor covers one third as much as the previous tile. The first four areas therefore sum to 81 + 27 + 9 + 3 = 120 square units."},
}

type LossyPassage struct {
	Kind   string
	Text   string `json:"-"`
	Digest artifact.ID
}

type LossySet struct {
	Source, Split artifact.ID
	Passages      []LossyPassage
}

// LossyPassages reserves the audit share for later independent use.
func LossyPassages() (LossySet, error) {
	source, err := artifact.JSONID(artifact.KindDataset, comparisonPool)
	if err != nil {
		return LossySet{}, err
	}
	set := LossySet{Source: source}
	var records []Record
	for _, c := range comparisonPool {
		digest, err := artifact.IdentifyBytes(artifact.KindDatasetShard, []byte(c.Text))
		if err != nil {
			return LossySet{}, err
		}
		view, err := FamilyView(digest.DigestHex())
		if err != nil {
			return LossySet{}, err
		}
		if view != SliceViewComparison {
			continue
		}
		records = append(records, Record{ID: digest.DigestHex(), Group: digest.DigestHex()})
		set.Passages = append(set.Passages, LossyPassage{c.Kind, c.Text, digest})
	}
	if len(records) == 0 {
		return LossySet{}, errors.New("dataset: empty comparison split")
	}
	membership, err := NewMembership(source, 0, SliceViewComparison, records)
	if err != nil {
		return LossySet{}, err
	}
	set.Split = membership.ID
	return set, nil
}
