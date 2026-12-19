package evaluation

import (
	"errors"

	"overgo/internal/artifact"
)

// BridgeAudit freezes the donor, fallback, endpoint and attainable power before
// any new judgments. The spatial question alone decides the comparison.
type BridgeAudit struct {
	Encoder     artifact.ID     `json:"encoder"`
	Layer       int             `json:"pre_norm_mix"`
	Fallback    artifact.ID     `json:"fallback"`
	Slice       artifact.ID     `json:"slice"`
	Endpoint    string          `json:"endpoint"`
	Tie         string          `json:"tie"`
	Rule        UncertaintyRule `json:"rule"`
	Fresh       int             `json:"fresh_families"`
	Development ReadingRoom     `json:"development"`
}

// Qwen4BridgeAudit checks the encoder qualified against ordinary prefill and
// counts independent families without opening the sealed cases. The comparison
// families have already been read, so they count as used here.
func Qwen4BridgeAudit(encoder, native, slice artifact.ID, used, sealed []string, spatial map[string]bool, families map[string]string) (BridgeAudit, error) {
	var out BridgeAudit
	if encoder.String() != "recipe:sha256:5b211e325d7054858d3e05d3b3c362c9e479bc90aa939f29c2085f0370b4e7ec" || native.Kind() != artifact.KindRecipe || native == encoder || slice.Kind() != artifact.KindProfile {
		return out, errors.New("evaluation: unqualified encoder or missing native binding")
	}
	rule := GroupedGainRule()
	if len(sealed) < rule.FewestFamilies {
		return out, errors.New("evaluation: too few fresh families for a grouped gain")
	}
	seen := map[string]bool{}
	for i, group := range [][]string{used, sealed} {
		for _, f := range group {
			if f == "" || seen[f] {
				return out, errors.New("evaluation: missing or reused bridge family")
			}
			seen[f] = true
		}
		if i == 0 {
			for _, f := range families {
				if !seen[f] {
					return out, errors.New("evaluation: development outside the open families")
				}
			}
		}
	}
	room, err := ReadingRoomOf(spatial, families)
	if err != nil {
		return out, err
	}
	if room.Room == 0 || len(spatial) == 0 || !hasCorrectBridgeAnswer(spatial) {
		return out, errors.New("evaluation: native endpoint does not discriminate")
	}
	return BridgeAudit{Encoder: encoder, Layer: 40, Fallback: native, Slice: slice, Endpoint: "paired spatial gain with zero loss on spatial and protected cases", Tie: "keep native on a tie or uncertainty, no memory exception", Rule: rule, Fresh: len(sealed), Development: room}, nil
}

func hasCorrectBridgeAnswer(answers map[string]bool) bool {
	for _, v := range answers {
		if v {
			return true
		}
	}
	return false
}
