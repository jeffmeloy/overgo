package evaluation

import (
	"maps"
	"math"
	"slices"

	"overgo/internal/tensorstats"
)

// falseGain is the false-positive rate threshold for significance tests.
const falseGain = 0.05

// ReadingRoom is what a reading against a reference could show at best, read from the reference's own answers
// before any arm is drawn (reading-power/do, the owner's direction of 2026-11-16): a preset can turn right only an
// answer the reference gives wrong, so the media holding one are the room a gain has, and a preset turning every wrong
// answer right and breaking none shows the best gain a reading of that reference can.
type ReadingRoom struct {
	// Media are the media the reference was asked about, and Room those it answers a question wrong about.
	Media int `json:"media"`
	Room  int `json:"room"`
	// BestTail is the grouped tail of a gain were a preset to turn every wrong answer right and break none, the
	// reading's statistic (presetVerdict), and PassMark the tail a gain must reach (falseGain).
	BestTail float64 `json:"best_tail"`
	PassMark float64 `json:"pass_mark"`
	// Needed is the fewest media a preset must turn an answer right in, breaking none, for a gain at the pass mark;
	// zero where the room holds too few.
	Needed int `json:"needed"`
}

// Possible says a gain could reach the pass mark against this reference.
func (room ReadingRoom) Possible() bool { return room.BestTail <= room.PassMark }

// ReadingRoomOf is the room a reading has against the reference whose outcomes (CaseOutcomes) answer every case its
// suite declares, each case's medium named by media (CaseMedia, DeclaredCases).
func ReadingRoomOf(outcomes map[string]bool, media map[string]string) (ReadingRoom, error) {
	cases, err := DeclaredCases(media, outcomes)
	if err != nil {
		return ReadingRoom{}, err
	}
	wrong, asked := map[string]int64{}, map[string]bool{}
	for _, name := range cases {
		asked[media[name]] = true
		if !outcomes[name] {
			wrong[media[name]]++
		}
	}
	room := ReadingRoom{Media: len(asked), Room: len(wrong), PassMark: falseGain,
		BestTail: tensorstats.GroupedSignTail(slices.Collect(maps.Values(wrong)))}
	return withNeeded(room), nil
}

// withNeeded is room with the fewest media, up to its room, a gain must be in to reach the pass mark: zero where the
// room holds too few.
func withNeeded(room ReadingRoom) ReadingRoom {
	for needed := 1; needed <= room.Room; needed++ {
		if tensorstats.GroupedSignTail(slices.Repeat([]int64{1}, needed)) <= falseGain {
			room.Needed = needed
			break
		}
	}
	return room
}

// UncertaintyRule is the rule a comparison on the slice is judged by, as its owner states it: the statistic, with
// families as its units, and the fewest families a view must hold for a gain to reach its pass mark.
type UncertaintyRule struct {
	Statistic      string `json:"statistic"`
	FewestFamilies int    `json:"fewest_families"`
}

// GroupedGainRule is the uncertainty rule a comparison of families is judged by (control-study/slice): the grouped
// sign tail with each family one unit, and the fewest families a view must hold for a gain to reach the pass mark,
// as a room with no bound on its media reads it.
func GroupedGainRule() UncertaintyRule {
	return UncertaintyRule{
		Statistic:      "tensorstats.GroupedSignTail, one family a unit, at evaluation's falseGain",
		FewestFamilies: withNeeded(ReadingRoom{Room: math.MaxInt}).Needed,
	}
}
