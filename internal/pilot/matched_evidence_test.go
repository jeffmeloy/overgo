package pilot

import (
	"encoding/json"
	"maps"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/composition"
	"overgo/internal/evaluation"
	"overgo/internal/jsonfile"
	"overgo/internal/testcheck"
)

// TestMatchedMediaEvidenceRequiresIdenticalNativeInputs holds the one matched evidence path (forward-fit/measure-path,
// MatchArms) on the control slice fixture, with no model: a native arm and a candidate arm that drew each development
// case of the slice at its native input (the case's own digest) and seed, in one environment and one format, are read,
// and the candidate's verdict is what its cases say; evidence that is not matched is refused before any verdict: a draw
// at another native input or seed on either arm, a missing or repeated case, a case of another view, a draw in another
// environment or naming none (one drawn before draws named theirs), and another format. The arms are given as JSON,
// the form a render's records carry them in.
func TestMatchedMediaEvidenceRequiresIdenticalNativeInputs(t *testing.T) {
	t.Parallel()
	var inputs ControlSliceInputs
	testcheck.NoError(t, jsonfile.DecodeStrict("testdata/control_slice.json", &inputs))
	slice := testcheck.Must(FreezeControlSlice(inputs))(t)
	development := slice.Cases(composition.DevelopmentView)
	if len(development) < 2 {
		t.Fatalf("the fixture's development view holds %d cases; the property needs several", len(development))
	}
	type draw struct {
		Request, Key string
		Environment  artifact.ID `json:",omitzero"`
	}
	type arm struct {
		Preset   string
		Settings map[string]float64
		Format   string
		Draws    []draw
	}
	environment := testcheck.Must(artifact.JSONID(artifact.KindEvidence, "environment"))(t)
	asked := func(item SliceCase) string {
		return string(testcheck.Must(json.Marshal(struct {
			Input artifact.ID
			Seed  uint64
		}{testcheck.Must(artifact.JSONID(artifact.KindEvidence, item))(t), item.Seed}))(t))
	}
	person := map[string]float64{"steps": 8}
	drawn := func(preset string) arm {
		drawn := arm{Preset: preset, Settings: person, Format: "png"}
		for _, item := range development {
			drawn.Draws = append(drawn.Draws, draw{Request: asked(item), Key: preset + "/" + item.Name, Environment: environment})
		}
		return drawn
	}
	read := func(given arm) evaluation.PresetArm {
		var decoded evaluation.PresetArm
		testcheck.NoError(t, json.Unmarshal(testcheck.Must(json.Marshal(given))(t), &decoded))
		return decoded
	}
	right, media := map[string]bool{}, map[string]string{}
	for _, item := range development {
		right[item.Name], media[item.Name] = true, item.Name
	}
	wrong := maps.Clone(right)
	wrong[development[0].Name] = false
	native := drawn("")
	verdict, err := evaluation.AdmitPreset(person, read(native), read(drawn("candidate")), right, wrong, media)
	if err != nil || verdict.Losses != 1 || verdict.Ties != uint64(len(development)-1) || verdict.Wins != 0 {
		t.Errorf("the matched arms read %+v, %v; the candidate lost one case and tied the rest", verdict, err)
	}

	other := slice.Cases(composition.ComparisonView)[0]
	otherEnvironment := testcheck.Must(artifact.JSONID(artifact.KindEvidence, "another environment"))(t)
	for name, mismatch := range map[string]func(native, candidate *arm){
		"another native input": func(_, candidate *arm) {
			candidate.Draws[0].Request = asked(SliceCase{Name: development[0].Name, Prompt: "another", Seed: development[0].Seed})
		},
		"another seed": func(_, candidate *arm) {
			moved := development[0]
			moved.Seed++
			candidate.Draws[0].Request = asked(moved)
		},
		"the native arm's input": func(native, _ *arm) {
			native.Draws[0].Request = asked(SliceCase{Name: development[0].Name, Prompt: "another", Seed: development[0].Seed})
		},
		"a missing case":         func(_, candidate *arm) { candidate.Draws = candidate.Draws[1:] },
		"a repeated case":        func(_, candidate *arm) { candidate.Draws[1].Request = candidate.Draws[0].Request },
		"a case of another view": func(_, candidate *arm) { candidate.Draws[0].Request = asked(other) },
		"another environment":    func(_, candidate *arm) { candidate.Draws[0].Environment = otherEnvironment },
		"no environment":         func(native, _ *arm) { native.Draws[0].Environment = artifact.ID{} },
		"another format":         func(_, candidate *arm) { candidate.Format = "jpeg" },
	} {
		left, rightArm := drawn(""), drawn("candidate")
		left.Draws, rightArm.Draws = slices.Clone(left.Draws), slices.Clone(rightArm.Draws)
		mismatch(&left, &rightArm)
		if _, err := evaluation.AdmitPreset(person, read(left), read(rightArm), right, right, media); err == nil {
			t.Errorf("evidence with %s was read", name)
		}
	}
}
