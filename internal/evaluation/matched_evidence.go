package evaluation

import (
	"fmt"

	"overgo/internal/artifact"
)

// MatchedDraw is one draw of an arm of a matched reading (forward-fit/measure-path): the request it asked with what its
// arm alone asks set aside (a preset, the negative prompt beside it), the key its render holds it by, and the
// environment it ran in.
type MatchedDraw struct {
	Request     string
	Key         string
	Environment artifact.ID
}

// MatchArms pairs a candidate arm's draws with its native arm's: the one rule by which a screen and every reading of a
// candidate against its native path match their evidence (forward-fit/measure-path). The arms are written in one
// format, every draw of both ran in one environment, and each request is drawn once by each arm and by neither alone.
// It gives, by each native draw's key, the key of the candidate's draw of the same request; any other evidence is
// refused, as is a draw that names no environment, its environment unknown.
func MatchArms(native, candidate PresetArm) (map[string]string, error) {
	if native.Format != candidate.Format {
		return nil, fmt.Errorf("evaluation: the native arm was written as %q and the candidate as %q; a matched reading compares one format", native.Format, candidate.Format)
	}
	var environment artifact.ID
	byRequest := func(arm PresetArm, side string) (map[string]string, error) {
		keys := map[string]string{}
		for _, draw := range arm.Draws {
			if draw.Environment.Kind() != artifact.KindEvidence {
				return nil, fmt.Errorf("evaluation: the %s arm's draw %s names no environment it ran in, so it matches no other draw: draw it again", side, draw.Key)
			}
			if !environment.Valid() {
				environment = draw.Environment
			}
			if draw.Environment != environment {
				return nil, fmt.Errorf("evaluation: the %s arm's draw %s ran in environment %s and the reading's others in %s; a matched reading runs in one", side, draw.Key, draw.Environment, environment)
			}
			if held, twice := keys[draw.Request]; twice {
				return nil, fmt.Errorf("evaluation: the %s arm drew %s twice, as %s and %s; a matched reading draws each request once", side, draw.Request, held, draw.Key)
			}
			keys[draw.Request] = draw.Key
		}
		return keys, nil
	}
	nativeKeys, err := byRequest(native, "native")
	if err != nil {
		return nil, err
	}
	candidateKeys, err := byRequest(candidate, "candidate")
	if err != nil {
		return nil, err
	}
	pairs := make(map[string]string, len(nativeKeys))
	for _, draw := range native.Draws {
		key, drawn := candidateKeys[draw.Request]
		if !drawn {
			return nil, fmt.Errorf("evaluation: the native arm drew %s, which the candidate did not draw", draw.Request)
		}
		pairs[draw.Key] = key
	}
	for _, draw := range candidate.Draws {
		if _, drawn := nativeKeys[draw.Request]; !drawn {
			return nil, fmt.Errorf("evaluation: the candidate drew %s, which the native arm did not draw", draw.Request)
		}
	}
	return pairs, nil
}
