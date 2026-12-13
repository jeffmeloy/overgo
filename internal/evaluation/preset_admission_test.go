package evaluation

import (
	"fmt"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// TestAPresetIsAdmittedOnlyAtAPersonsSize holds a preset's admission to a suite drawn at the size a person asks for
// (judge-calibration/user-size): a reading whose either arm was drawn smaller than the person's request (the Wan student
// was first read at 17 frames and 416 x 240 against a person's 81 at 832 x 480) or in another format is refused as its
// evidence; at the person's size a preset that loses no case beyond chance is admitted, and one that loses many is not.
func TestAPresetIsAdmittedOnlyAtAPersonsSize(t *testing.T) {
	t.Parallel()
	person := map[string]float64{"frames": 81, "width": 832, "height": 480, "steps": 50}
	smaller := map[string]float64{"frames": 17, "width": 416, "height": 240, "steps": 20}
	reference := drawnOnce(t, PresetArm{Settings: person, Format: "mp4"})
	candidate := drawnOnce(t, PresetArm{Preset: "cfg-zero-star", Settings: person, Format: "mp4"})
	outcomes := func(right int) map[string]bool {
		cases := map[string]bool{}
		for at := range 40 {
			cases[fmt.Sprintf("case-%02d", at)] = at < right
		}
		return cases
	}
	held := testcheck.Must(AdmitPreset(person, reference, candidate, outcomes(30), outcomes(30), alone(outcomes(30))))(t)
	if !held.Admitted {
		t.Errorf("a preset that loses no case was refused: %+v", held)
	}
	worse := testcheck.Must(AdmitPreset(person, reference, candidate, outcomes(30), outcomes(10), alone(outcomes(30))))(t)
	if worse.Admitted || worse.Losses != 20 {
		t.Errorf("a preset that loses 20 cases of 40 was admitted, or its losses miscounted: %+v", worse)
	}
	for name, arms := range map[string][2]PresetArm{
		"a reference drawn smaller": {drawnOnce(t, PresetArm{Settings: smaller, Format: "mp4"}), candidate},
		"a preset drawn smaller":    {reference, drawnOnce(t, PresetArm{Preset: "cfg-zero-star", Settings: smaller, Format: "mp4"})},
		"arms in two formats":       {reference, drawnOnce(t, PresetArm{Preset: "cfg-zero-star", Settings: person, Format: "gif"})},
		"a reference with a preset": {drawnOnce(t, PresetArm{Preset: "guidance-interval", Settings: person, Format: "mp4"}), candidate},
	} {
		if _, err := AdmitPreset(person, arms[0], arms[1], outcomes(30), outcomes(30), alone(outcomes(30))); err == nil {
			t.Errorf("%s was taken as a preset's evidence", name)
		}
	}
	if _, err := AdmitPreset(person, reference, candidate, outcomes(30), map[string]bool{"case-00": true}, alone(outcomes(30))); err == nil || !strings.Contains(err.Error(), "case") {
		t.Errorf("arms of different cases were paired: %v", err)
	}
}

// TestPresetAdmissionRequiresTheDeclaredCases holds a preset's reading to every case its suite declares
// (preset-evidence/do): with 0 and then 1 of a suite's 2 cases answered, alike in both arms, AdmitPreset admitted the
// reading, a case both arms left unanswered read as though the suite never asked it. Each reading of judged cases
// (AdmitPreset, ReadPairwise, ReadingRoomOf) refuses such a shared omission, an omission in one arm, an answer to a case
// the suite does not declare and a suite that declares none; a preset's reading refuses arms that drew nothing and an
// arm holding two draws under one key, whose second draw a matched reading would read in place of its first. The suite
// answered whole is read: two ties over two media, admitted on no loss beyond chance.
func TestPresetAdmissionRequiresTheDeclaredCases(t *testing.T) {
	t.Parallel()
	person := map[string]float64{"width": 1024, "height": 1024, "steps": 30}
	reference := drawnOnce(t, PresetArm{Settings: person, Format: "png"})
	candidate := drawnOnce(t, PresetArm{Preset: "eight-bit-attention", Settings: person, Format: "png"})
	media := map[string]string{"case-a": "picture-a", "case-b": "picture-b"}
	whole := map[string]bool{"case-a": true, "case-b": false}
	if verdict, err := AdmitPreset(person, reference, candidate, whole, whole, media); err != nil || !verdict.Admitted || verdict.Ties != 2 || verdict.Media != 2 {
		t.Fatalf("the suite answered whole in both arms read %+v, %v; want two ties over two media, admitted", verdict, err)
	}
	for name, answers := range map[string][2]map[string]bool{
		"0 of 2 cases in both arms":    {{}, {}},
		"1 of 2 cases in both arms":    {{"case-a": true}, {"case-a": true}},
		"1 of 2 cases in the preset's": {whole, {"case-a": true}},
		"an undeclared case":           {{"case-a": true, "case-b": false, "case-c": true}, {"case-a": true, "case-b": false, "case-c": true}},
	} {
		if verdict, err := AdmitPreset(person, reference, candidate, answers[0], answers[1], media); err == nil {
			t.Errorf("a reading of %s was judged: %+v", name, verdict)
		}
	}
	if verdict, err := AdmitPreset(person, reference, candidate, map[string]bool{}, map[string]bool{}, map[string]string{}); err == nil {
		t.Errorf("a suite that declares no case was judged: %+v", verdict)
	}
	if room, err := ReadingRoomOf(map[string]bool{"case-a": false}, media); err == nil {
		t.Errorf("a reference that left a declared case unanswered gave the room %+v", room)
	}
	sides := map[string]string{"pair-a/A": "picture-a", "pair-a/B": "picture-a", "pair-b/A": "picture-b", "pair-b/B": "picture-b"}
	if verdict, err := ReadPairwise(candidate.Preset, map[string]bool{"pair-a/A": true, "pair-a/B": true}, sides); err == nil {
		t.Errorf("a pairwise reading answered of one of its two media was judged: %+v", verdict)
	}

	undrawn := []PresetArm{{Settings: person, Format: "png"}, {Preset: candidate.Preset, Settings: person, Format: "png"}}
	if verdict, err := AdmitPreset(person, undrawn[0], undrawn[1], whole, whole, media); err == nil {
		t.Errorf("arms that drew nothing were judged: %+v", verdict)
	}
	// drew is an arm, the preset's where preset names it, holding the fox and the hare under keys.
	environment := reference.Draws[0].Environment
	drew := func(preset, fox, hare string) PresetArm {
		return PresetArm{Preset: preset, Settings: person, Format: "png", Draws: []MatchedDraw{
			{Request: "a fox", Key: fox, Environment: environment}, {Request: "a hare", Key: hare, Environment: environment},
		}}
	}
	if verdict, err := AdmitPreset(person, drew("", "fox", "hare"), drew(candidate.Preset, "fox", "hare"), whole, whole, media); err != nil || !verdict.Admitted {
		t.Errorf("arms holding each draw under a key of its own read %+v, %v; want admitted", verdict, err)
	}
	for name, arms := range map[string][2]PresetArm{
		"a reference": {drew("", "drawn", "drawn"), drew(candidate.Preset, "fox", "hare")},
		"a preset":    {drew("", "fox", "hare"), drew(candidate.Preset, "drawn", "drawn")},
	} {
		if verdict, err := AdmitPreset(person, arms[0], arms[1], whole, whole, media); err == nil {
			t.Errorf("%s holding two draws under one key was judged: %+v", name, verdict)
		}
	}
}
