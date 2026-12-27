package bookstudio

import (
	"encoding/json"
	"errors"
	"image"
	"strconv"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/media"
	"overgo/internal/testcheck"
)

func TestSoundCuesFollowTheEditedMix(t *testing.T) {
	t.Parallel()
	m := newServed(t)
	ctx := t.Context()
	const rate = 48000
	wav := func(impulse int) artifact.ID {
		samples := make([]float32, 2*rate)
		samples[impulse] = .75
		return m.keep(testcheck.Must(media.EncodeWAVPCM16(samples, rate))(t), media.WAVMediaType)
	}
	mix, guide := wav(rate), wav(rate/4)
	id := m.create(Film{Script: Script{Title: "Click"}, Production: Production{
		Mode: followAudio, Recording: mix, Stem: []AudioSource{{Parts: []artifact.ID{guide}}},
	}}).ID
	view := func() *State { return testcheck.Must(m.State(ctx, id))(t) }
	const shot = "recording/0"
	sequence := func(change string) error {
		return m.edit(id, []string{"sequence", shot}, strconv.Itoa(view().Revision), change)
	}
	testcheck.NoError(t, sequence(`{"action":"trim","from":24000,"to":96000}`))
	s := view()
	req := cueRequest{Revision: s.Revision, Shot: shot}
	hits := testcheck.Must(m.soundCues(ctx, s, req))(t)
	if len(hits) != 1 || hits[0] != (soundCue{rate / 2, 3 * rate / 4, 75}) {
		t.Fatalf("wrong mix or wrong offset: %+v", hits)
	}
	still := m.keep(testcheck.Must(pngPicture(image.NewRGBA(image.Rect(0, 0, 16, 16))))(t), media.PNGMediaType)
	cut := PictureCut{Shot: shot, From: hits[0].From, To: hits[0].To, Intensity: 50, Picture: still, Locked: true}
	save := func(revision int, cuts ...PictureCut) error {
		_, err := m.Edit(ctx, Edit{Film: id, Revision: revision, At: []string{"production", "cuts"},
			Was: testcheck.Must(json.Marshal(view().Production.Cuts))(t), To: testcheck.Must(json.Marshal(cuts))(t)})
		return err
	}
	testcheck.NoError(t, save(s.Revision, cut))
	if _, err := m.soundCues(ctx, view(), req); !errors.Is(err, ErrChanged) || !errors.Is(save(req.Revision), ErrChanged) {
		t.Fatal("allowed a stale suggestion or edit")
	}
	for _, err := range []error{save(view().Revision), sequence(`{"action":"split","from":30000}`)} {
		if err == nil || !strings.Contains(err.Error(), "unlock") {
			t.Fatalf("changed a locked cue: %v", err)
		}
	}
	cut.Locked = false
	testcheck.NoError(t, save(view().Revision, cut))
	testcheck.NoError(t, save(view().Revision))
	testcheck.Must(m.history(ctx, askHistory{Film: id}))(t)
	if s := view(); len(s.Screens[0].Pictures) != 1 || s.Screens[0].Pictures[0] != cut || len(s.Recorded) != 0 || s.Screens[0].Sound != mix {
		t.Fatalf("undo lost a cue or changed the mix: %+v", s.Screens)
	}
}
