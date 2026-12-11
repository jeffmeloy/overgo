package projector

import (
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/testcheck"
)

func (p AudioProjectionProfile) Content() (artifact.Content, error) {
	return audioProjectionProfileCodec().Content(p)
}

func TestAudioProjectionProfileRoundTrip(t *testing.T) {
	profile, err := NewAudioProjectionProfile(10000)
	testcheck.NoError(t, err)
	content, err := profile.Content()
	testcheck.NoError(t, err)
	parsed, err := audioProjectionProfileCodec().Parse(content.Data)
	if err != nil || parsed != profile {
		t.Fatalf("audio projection profile = (%+v, %v)", parsed, err)
	}
	if _, err := NewAudioProjectionProfile(0); err == nil {
		t.Fatal("zero audio RoPE base accepted")
	}
}
