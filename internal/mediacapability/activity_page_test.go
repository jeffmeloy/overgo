package mediacapability

import (
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/modelrecipe"
	"overgo/internal/recipecontract"
	"overgo/internal/speechactivity"
	"overgo/internal/testcheck"
)

// TestAnActivityModelIsARequestAPageCanMake holds the catalog to listing a model that hears speech as one a page can
// run (page-voice/hears-stop). Its request carries a recording's bytes and the bounds it runs within, which no page
// types, so it was listed with the reason a page could not run it. Its page request is one control, a stored
// recording, and the control says the sound the detector reads, from its reviewed frontend: 16 kHz in one channel,
// within the bounds a page's request is given, so a page records what it asks at that rate. Its output, the spans of
// speech, is published as its stage stored it, the same artifact.
func TestAnActivityModelIsARequestAPageCanMake(t *testing.T) {
	t.Parallel()
	// A model's directory is named, as a listing names it; the sound is the reviewed frontend's, whatever it holds.
	controls, refusal := Controls(modelrecipe.ModuleDetectActivity, t.TempDir())
	if refusal != "" || len(controls) != 1 {
		t.Fatalf("the detector's controls are %+v with the refusal %q, want one control and none", controls, refusal)
	}
	recording := controls[0]
	if recording.Name != "recording" || recording.Type != ControlArtifact || recording.Media != "audio" || recording.Label != "recording" || !recording.Required {
		t.Fatalf("the detector's control is %+v, want a required stored recording", recording)
	}
	rate, channels, encoding, samples, size := recording.Sounded()
	if rate != 16000 || channels != 1 || encoding != "pcm-f32le" || samples != speechactivity.PageSamples || size != speechactivity.PageMemoryBytes {
		t.Fatalf("the recording's sound is %d Hz, %d channels of %s, at most %d samples in %d bytes; want 16 kHz in one channel within the page's bounds", rate, channels, encoding, samples, size)
	}
	if rate, _, _, _, _ := (Control{Name: "picture", Type: ControlArtifact, Media: "image"}).Sounded(); rate != 0 {
		t.Fatalf("a control that declares no sound reports a rate of %d", rate)
	}
	heard := []recipecontract.ActivitySegment{{Span: recipecontract.SampleSpan{Start: 4320, End: 16000}, Confidence: 0.5}}
	content, stored := testcheck.Must(OutputContent(heard))(t), testcheck.Must(speechactivity.SegmentsContent(heard))(t)
	if string(content.Data) != `[{"span":{"start":4320,"end":16000},"confidence":0.5}]` || content.Descriptor != stored.Descriptor || content.Descriptor.MediaType != artifact.JSONMediaType {
		t.Fatalf("the spans are published as %q under %+v, want their JSON under what the stage stored, %+v", content.Data, content.Descriptor, stored.Descriptor)
	}
}
