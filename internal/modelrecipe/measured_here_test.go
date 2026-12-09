package modelrecipe

import (
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestATrainedModelIsMeasuredOnceOnEachMachine holds SQA-696's second part: a measured mark names the machine its
// measurement was taken on, and this machine reads only its own, so a trained model measured on Windows in the store a
// dual boot shares, or measured before marks named their machine, is measured again here. The mark had named none, and
// a Linux cycle skipped for good the two trained models measured on Windows alone.
func TestATrainedModelIsMeasuredOnceOnEachMachine(t *testing.T) {
	t.Parallel()
	model := testutil.ArtifactID(t, artifact.KindModel, "trained-elsewhere")
	here := testcheck.Must(runrecord.ThisMachine())(t)
	measured := testcheck.Must(MeasuredHere())(t)
	for name, mine := range map[string]bool{
		measuredOn(here) + "inference." + model.String():                                                        true,
		measuredOn(runrecord.Machine{Host: "AI", OS: "windows", Arch: "amd64"}) + "inference." + model.String(): false,
		measuredAliasPrefix + "inference." + model.String():                                                     false,
		trainedAliasPrefix + "inference." + model.String():                                                      false,
	} {
		if read, marked := measured(name); marked != mine || mine && read != model {
			t.Errorf("the mark %s reads as this machine's measurement %t (of %s); want %t", name, marked, read, mine)
		}
		// Any machine's measured mark, and one from before marks named their machine, stands for a training proof.
		if read, marked := MeasuredAnywhere(name); marked != (name != trainedAliasPrefix+"inference."+model.String()) || marked && read != model {
			t.Errorf("the mark %s reads as a measurement on some machine %t (of %s)", name, marked, read)
		}
	}
	if dotted := measuredOn(runrecord.Machine{Host: "build.example", OS: "linux", Arch: "amd64"}); dotted != measuredAliasPrefix+"on-build-example-linux-amd64." {
		t.Errorf("a dotted host names its marks %q; want its dots as dashes, so the task follows the first dot after the machine", dotted)
	}
}
