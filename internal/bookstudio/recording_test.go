package bookstudio

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/media"
	"overgo/internal/testcheck"
)

// A chaptered book arrives in two attachment-sized pieces, then another
// recording starts. A selection can straddle that file boundary.
func TestRecordedBookChaptersAndNativeSelection(t *testing.T) {
	// Serial: newServed locates FFmpeg relative to its own data root.
	m := newServed(t)
	dir := t.TempDir()
	const metadata = ";FFMETADATA1\n[CHAPTER]\nTIMEBASE=1/44100\nSTART=0\nEND=22050\ntitle=First\n[CHAPTER]\nTIMEBASE=1/44100\nSTART=22050\nEND=44100\ntitle=Second\n"
	testcheck.NoError(t, os.WriteFile(filepath.Join(dir, "titles"), []byte(metadata), 0600))
	testcheck.Must(ffmpeg(t.Context(), dir, "-f", "lavfi", "-i", "sine=d=1:r=44100", "-i", "titles", "-map_metadata", "1", "-map_chapters", "1", "-c:a", "alac", "-f", "mp4", "book.m4b"))(t)
	book := testcheck.Must(os.ReadFile(filepath.Join(dir, "book.m4b")))(t)
	a, b := m.keep(book[:len(book)/2], "audio/mp4"), m.keep(book[len(book)/2:], "audio/mp4")
	end := m.keep(testcheck.Must(media.EncodeWAVPCM16([]float32{0.5, -0.5, 0}, 44100))(t), media.WAVMediaType)
	asked := fmt.Sprintf(`{"title":"River","production":{"mode":"avatar-audio","presenters":[{"id":"reader","layout":"full","framing":"headshot"}],"presenter":"reader","recording":%q,"sources":[{"title":"Book","parts":[%q,%q]},{"title":"End","parts":[%q]}],"preview":{"from":0.99995,"to":1.00005}}}`, a, a, b, end)
	testcheck.Must(m.do("create", json.RawMessage(asked)))(t)
	var track struct {
		Samples  int
		Chapters []struct {
			At    int
			Title string
		}
		Mix []struct{ File artifact.ID }
	}
	testcheck.NoError(t, json.Unmarshal([]byte(testcheck.Must(m.do("film", askPart{Film: "river", At: []string{"soundtrack"}}))(t)), &track))
	if track.Samples != 44103 || len(track.Chapters) != 3 || track.Chapters[0].Title != "First" || track.Chapters[1].At != 22050 || track.Chapters[1].Title != "Second" || track.Chapters[2].At != 44100 || len(track.Mix) != 2 {
		t.Fatalf("chapter clock: %+v", track)
	}
	for _, wrong := range []string{`[{"from":0,"to":44104}]`, `[{"from":4,"to":4}]`, `[{"from":0,"to":4},{"from":3,"to":7}]`, `[{"from":2,"to":3,"speaker":"missing"}]`} {
		if err := m.edit("river", []string{"production", "ranges"}, "null", wrong); err == nil {
			t.Fatalf("accepted %s", wrong)
		}
	}
	if err := m.edit("river", []string{"production", "stem"}, "null", fmt.Sprintf(`[{"title":"short","parts":[%q]}]`, end)); err == nil {
		t.Fatal("accepted a stem shorter than the original mix")
	}
	decode := func(id artifact.ID) []float32 {
		data, _, err := m.file(t.Context(), id)
		testcheck.NoError(t, err)
		audio, _, err := media.DecodeAudio(t.Context(), data, artifact.MaxContentBytes)
		testcheck.NoError(t, err)
		return audio.Samples
	}
	testcheck.Must(m.do("make", askMake{Film: "river", Preview: m.film("river").Revision, Until: Reading}))(t)
	progress := Progress{Running: true}
	for progress.Running {
		progress = testcheck.Must(m.Progress(t.Context(), "river", progress.Lines))(t)
	}
	if progress.Left != "" {
		t.Fatal(progress.Left)
	}
	state := testcheck.Must(m.State(t.Context(), "river"))(t)
	if !slices.Equal(decode(state.Preview.Audio), append(decode(track.Mix[0].File)[44098:], 0.5, -0.5)) {
		t.Fatal("selection did not cross the files on the source sample clock")
	}
}
