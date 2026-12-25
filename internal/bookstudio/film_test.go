package bookstudio

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	"image/color"
	"image/jpeg"
	"image/png"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"sync"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/media"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
)

// served is an Overgo server whose models are written here. What it makes is as long as it was asked for, and is written by
// a process of its own, as the model swapper's children are.
type served struct {
	*Studio
	child  *Studio
	t      *testing.T
	asked  []string // the paths and what was asked of them
	filmed []shotRequest
	heard  string                       // what the speech recogniser writes down
	looked func(question string) string // the answer about a take
	refuse func(path, body string) bool
	during func() // called while a clip is drawn
}

func newServed(t *testing.T) *served {
	roots, store := overgodbtest.DataRoot(t)
	t.Setenv(dataroot.Env, filepath.Dir(roots.Store)) // where FFmpeg is looked up
	m := &served{t: t, heard: "nobody is coming back", looked: func(string) string { return `{"faults":[]}` }}
	server := httptest.NewServer(m)
	m.Studio = &Studio{Store: store, Client: server.Client(), Server: server.URL, Folder: t.TempDir()}
	other := testcheck.Must(overgodb.Open(roots.Store))(t)
	t.Cleanup(func() {
		m.Close()
		server.Close()
		testcheck.NoError(t, other.Close())
	})
	m.child = &Studio{Store: other}
	return m
}

func (m *served) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	body := string(testcheck.Must(io.ReadAll(r.Body))(m.t))
	m.asked = append(m.asked, r.URL.Path+" "+body)
	if m.refuse != nil && m.refuse(r.URL.Path, body) {
		http.Error(w, "out of memory", http.StatusInternalServerError)
		return
	}
	var request struct {
		Prompt string `json:"prompt"`
		Text   string `json:"text"`
		Seed   int64  `json:"seed"`
	}
	if strings.HasPrefix(body, "{") {
		testcheck.NoError(m.t, json.Unmarshal([]byte(body), &request))
	}
	made := func(data []byte, mediaType string) {
		id := m.keep(data, mediaType)
		testcheck.Must(fmt.Fprintf(w, `{"data":[{"url":"/artifacts/content?id=%s"}]}`, id))(m.t)
	}
	switch r.URL.Path {
	case "/v1/images/generations":
		picture := image.NewGray(image.Rect(0, 0, 16, 9))
		picture.SetGray(int(request.Seed%16), 4, color.Gray{Y: 200})
		var data bytes.Buffer
		testcheck.NoError(m.t, png.Encode(&data, picture))
		made(data.Bytes(), "image/png")
	case "/v1/audio/speech":
		w.Header().Set("Content-Type", "audio/wav")
		testcheck.Must(w.Write(testcheck.Must(media.EncodeWAVPCM16(tone(float64(len(strings.Fields(request.Text)))/4), 44100))(m.t)))(m.t)
	case "/v1/videos/generations":
		var shot shotRequest
		testcheck.NoError(m.t, json.Unmarshal([]byte(body), &shot))
		m.filmed = append(m.filmed, shot)
		if m.during != nil {
			m.during()
		}
		made(clip(m.t, shot.Frames, int(shot.Seed%100), 0), "video/mp4")
	case "/v1/audio/transcriptions":
		testcheck.NoError(m.t, json.NewEncoder(w).Encode(map[string]string{"text": m.heard}))
	case "/v1/chat/completions":
		testcheck.NoError(m.t, json.NewEncoder(w).Encode(map[string]any{"choices": []any{map[string]any{"message": map[string]string{"content": m.looked(body)}}}}))
	default:
		http.NotFound(w, r)
	}
}

// count is how often a path was asked since the last count.
func (m *served) count(path string) int {
	n := 0
	for _, asked := range m.asked {
		if strings.HasPrefix(asked, path) {
			n++
		}
	}
	return n
}

// tone is a sound of some seconds at 44100 samples a second.
func tone(seconds float64) []float32 {
	sound := make([]float32, int(seconds*44100))
	for i := range sound {
		if i/50%2 == 0 {
			sound[i] = 0.2
		} else {
			sound[i] = -0.2
		}
	}
	return sound
}

// clip is grey and loud from a frame on, and black and silent before it, with a grain that moves all the time.
func clip(t *testing.T, frames, shade, from int) []byte {
	folder := t.TempDir()
	testcheck.Must(ffmpeg(context.Background(), folder,
		"-f", "lavfi", "-i", fmt.Sprintf("color=c=black:s=224x128:r=24,drawbox=c=gray@0.%02d:t=fill:enable='gte(n,%d)',noise=alls=12:allf=t", 40+shade%60, from),
		"-f", "lavfi", "-i", fmt.Sprintf("sine=f=500:r=48000,volume=0:enable='lt(t,%d/24)'", from),
		"-frames:v", fmt.Sprint(frames), "-t", fmt.Sprint(float64(frames)/24), "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac", "clip.mp4"))(t)
	return testcheck.Must(os.ReadFile(filepath.Join(folder, "clip.mp4")))(t)
}

// river is a film of three short shots in two chapters: one with a spoken line, one with a loudspeaker, one without words.
func river() Film {
	s := crossing()
	for i := range s.Voices {
		s.Voices[i].Sample = "I have crossed this river before."
	}
	shots := s.Scenes[0].Shots
	shots[0].Seconds, shots[1].Seconds, shots[2].Seconds = 1, 1, 1
	shots[1].Opens, shots[2].Opens = ByDissolve, ByFade
	shots[1].Readable = []string{"The last ferry leaves at nine: 100% sure"}
	s.Chapters = []string{"The bell", "The river"}
	s.Scenes = []Scene{{ID: "sc1", Chapter: 1, Place: "jetty", Shots: shots[:2:2]}, {ID: "sc2", Chapter: 2, Place: "jetty", Shots: shots[2:]}}
	return Film{Script: *s, Models: Models{Draw: "krea", Speak: "drama", Film: "h3"}}
}

func (m *served) create(film Film) *Film {
	return testcheck.Must(m.Create(context.Background(), film, ""))(m.t)
}

func (m *served) keep(data []byte, mediaType string) artifact.ID {
	return testcheck.Must(m.child.keepFile(context.Background(), data, mediaType))(m.t)
}

func (m *served) film(id string) *Film {
	return testcheck.Must(m.Film(context.Background(), id))(m.t)
}

func (m *served) run(id, until string) error {
	m.asked, m.filmed = nil, nil
	return m.Run(context.Background(), id, "", until, func(string) {})
}

func TestAFilmLosesNoChange(t *testing.T) {
	m := newServed(t)
	ctx := context.Background()
	first, second := m.create(river()), m.create(river())
	if first.ID != "crossing" || second.ID != "crossing-2" || !slices.Equal(testcheck.Must(m.Films(ctx))(t), []string{"crossing", "crossing-2"}) {
		t.Errorf("the films are %q and %q", first.ID, second.ID)
	}
	var callers sync.WaitGroup
	const each = 8
	for range each {
		callers.Go(func() {
			testcheck.Must(m.Change(ctx, first.ID, func(f *Film) error { f.Again["a"]++; return nil }))(t)
		})
	}
	callers.Wait()
	if film := m.film(first.ID); film.Again["a"] != each || film.Revision != 1+each {
		t.Errorf("%d changes at once became %d, in revision %d", each, film.Again["a"], film.Revision)
	}
	testcheck.Must(m.Undo(ctx, first.ID))(t)
	testcheck.Must(m.Change(ctx, first.ID, func(f *Film) error { f.Again["a"]++; return nil }))(t)
	if film := m.film(first.ID); film.Again["a"] != each {
		t.Errorf("a change taken back and made again is %d", film.Again["a"])
	}
	refused := errors.New("no")
	if _, err := m.Change(ctx, first.ID, func(f *Film) error { f.Titles = true; return refused }); !errors.Is(err, refused) || m.film(first.ID).Titles {
		t.Errorf("a refused change: %v", err)
	}
	if _, err := m.Undo(ctx, second.ID); err == nil {
		t.Error("a film without a change was taken back")
	}
	for name, film := range map[string]Film{"without a title": {}, "of nothing": {Script: Script{Title: "Empty"}}} {
		if _, err := m.Create(ctx, film, ""); err == nil {
			t.Errorf("a film %s was made", name)
		}
	}
}

func TestAFilmIsMadeOfWhatItNeeds(t *testing.T) {
	m := newServed(t)
	id := m.create(river()).ID
	// A person looks at the pictures before anything is drawn from them, and gives one of their own.
	testcheck.NoError(t, m.run(id, Drawing))
	if pictures := m.count("/v1/images/"); pictures != 4 || len(m.asked) != pictures {
		t.Errorf("%d pictures are drawn for two people, a place and a thing, and %d questions asked", pictures, len(m.asked))
	}
	given := m.keep([]byte("a photograph"), "image/png")
	testcheck.Must(m.Change(context.Background(), id, func(f *Film) error { f.Made["picture/jetty"] = Made{File: given}; return nil }))(t)
	testcheck.NoError(t, m.run(id, ""))
	if m.count("/v1/images/") != 0 || m.count("/v1/audio/speech") != 3 || len(m.filmed) != 3 {
		t.Errorf("made: %v", m.asked)
	}
	film := m.film(id)
	if film.Made["picture/jetty"].File != given || film.Cut == nil {
		t.Errorf("the person's picture is %v, the film %v", film.Made["picture/jetty"], film.Cut)
	}
	spoken := m.filmed[0]
	if len(spoken.Voices) != 1 || spoken.Pictures[2].SHA256 != given.DigestHex() || spoken.Frames != 73 {
		t.Errorf("the spoken shot is asked as %+v", spoken)
	}
	voice, _, err := m.file(context.Background(), testcheck.Must(artifact.ParseID("file:sha256:"+spoken.Voices[0].SHA256))(t))
	testcheck.NoError(t, err)
	if channels, rate := binary.LittleEndian.Uint16(voice[22:]), binary.LittleEndian.Uint32(voice[24:]); channels != 1 || rate != 32000 {
		t.Errorf("H3 is sent a voice of %d channels at %d", channels, rate)
	}
	// A run that finds everything made asks for nothing.
	testcheck.NoError(t, m.run(id, ""))
	if len(m.asked) > 0 || m.film(id).Revision != film.Revision {
		t.Errorf("a finished film was made again: %v", m.asked)
	}
	// Another line in one shot has only its recording made again, and the shot, which now runs longer.
	testcheck.Must(m.Change(context.Background(), id, func(f *Film) error {
		f.Script.Scenes[0].Shots[1].Beats[1].Line = "The last ferry of this winter leaves at nine, and it does not come back."
		return nil
	}))(t)
	testcheck.NoError(t, m.run(id, ""))
	if m.count("/v1/audio/speech") != 1 || len(m.filmed) != 1 || len(m.filmed[0].Voices) != 0 || strings.Contains(m.filmed[0].Prompt, "winter") {
		t.Errorf("after another line: %v", m.asked)
	}
	if now := m.film(id); len(now.Takes["b"]) != 2 || now.Cut.Seconds <= film.Cut.Seconds {
		t.Errorf("the film is as long as before: %v, takes: %v", now.Cut, now.Takes["b"])
	}
}

// A run used to save the film as it was when the run began, over what a person had changed since.
func TestAChangeDuringARunIsKept(t *testing.T) {
	m := newServed(t)
	id := m.create(river()).ID
	m.during = func() {
		m.during = nil
		testcheck.Must(m.Change(context.Background(), id, func(f *Film) error {
			f.Script.Scenes[0].Shots[0].Action = "Ines lifts the lantern over the water."
			return nil
		}))(t)
	}
	testcheck.NoError(t, m.run(id, Filming))
	film := m.film(id)
	takes := film.Takes["a"]
	if len(takes) != 2 || !strings.Contains(takes[1].Prompt, "over the water") || strings.Contains(takes[0].Prompt, "over the water") {
		t.Fatalf("the shot that was changed while it was drawn has %d takes", len(takes))
	}
	if shown := testcheck.Must(film.placed(&film.Script.Scenes[0], 0))(t); shown.clip != takes[1].Clip {
		t.Error("the film shows the shot as it was before the change")
	}
}

func TestWhatCannotBeMadeIsLeftAndNamed(t *testing.T) {
	m := newServed(t)
	film := river()
	film.Script.Scenes[0].Shots[0].Cast[1].Outfit = "gown"
	id := m.create(film).ID
	m.refuse = func(path, body string) bool {
		return path == "/v1/audio/speech" && strings.Contains(body, "leaves at nine")
	}
	var said []string
	err := m.Run(context.Background(), id, "", "", func(line string) { said = append(said, line) })
	if !slices.ContainsFunc(said, func(line string) bool {
		return strings.HasPrefix(line, "lines: ") && strings.Contains(line, " failed: ")
	}) {
		t.Errorf("the run does not say at once what failed: %q", said)
	}
	for _, want := range []string{`Ines has no outfit "gown"`, "out of memory", `shots: b: it waits for the recording of`, "film: Crossing: it waits for its shots"} {
		if err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("the run does not say %q: %v", want, err)
		}
	}
	if len(m.filmed) != 1 || m.count("/v1/audio/speech") != 2 {
		t.Errorf("%d shots are drawn; asked: %v", len(m.filmed), m.asked)
	}
	if err := m.Run(context.Background(), id, "", "music", func(string) {}); err == nil {
		t.Error("a stage that is none was run")
	}
}

// A review that could not be made used to count as one that found nothing.
func TestTakesWithFaultsAreDrawnAgain(t *testing.T) {
	m := newServed(t)
	film := river()
	film.Models.Look, film.Models.Listen, film.Retakes = "eyes", "ears", 2
	id := m.create(film).ID
	faulty := map[string]bool{}
	m.looked = func(question string) string {
		// The first take of the spoken shot has a fault, the second has none.
		if strings.Contains(question, "Ines looks at the river") && !faulty[question] && len(faulty) == 0 {
			faulty[question] = true
			return `{"faults":[{"kind":"doubled","frame":2,"what":"two boys."}]}`
		}
		return `{"faults":[]}`
	}
	testcheck.NoError(t, m.run(id, Checking))
	now := m.film(id)
	takes := now.Takes["a"]
	if len(takes) != 2 || len(takes[0].Found) != 1 || takes[0].Found[0].Code != "look_doubled" || !strings.HasPrefix(takes[0].Found[0].Detail, "At 1.5 seconds: two boys") || len(takes[1].Found) != 0 {
		t.Fatalf("found: %+v", takes)
	}
	if now.take(&now.Script.Scenes[0].Shots[0], takes[0].Asked).Clip != takes[1].Clip || takes[1].Seed != takes[0].Seed+1 || !slices.Equal(takes[0].Checked, []string{"frames", "look", "listen"}) {
		t.Errorf("the film shows %+v", now.take(&now.Script.Scenes[0].Shots[0], takes[0].Asked))
	}
	// A person asks for another take while nobody can look at it: it is not taken for a better one.
	testcheck.Must(m.Change(context.Background(), id, func(f *Film) error { f.Again["a"]++; return nil }))(t)
	m.refuse = func(path, _ string) bool { return path == "/v1/chat/completions" }
	if err := m.run(id, Checking); err == nil || !strings.Contains(err.Error(), "a: what is seen in it: /v1/chat/completions answered 500") {
		t.Errorf("the check that failed is not named: %v", err)
	}
	now = m.film(id)
	if takes = now.Takes["a"]; len(takes) != 3 || slices.Contains(takes[2].Checked, "look") || now.take(&now.Script.Scenes[0].Shots[0], takes[0].Asked).Clip != takes[1].Clip {
		t.Errorf("a take nobody looked at is shown: %+v", takes)
	}
	// Words that are not heard are a fault, and every take that is allowed is drawn.
	m.refuse, m.heard = nil, "nobody"
	testcheck.Must(m.Change(context.Background(), id, func(f *Film) error { f.Script.Scenes[0].Shots[0].Light = "dusk"; return nil }))(t)
	testcheck.NoError(t, m.run(id, Checking))
	if takes = m.film(id).Takes["a"]; len(takes) != 6 || !strings.Contains(takes[5].Found[0].Detail, "only 25% is heard") {
		t.Errorf("%d takes: %+v", len(takes), takes[len(takes)-1])
	}
}

// FFmpeg used to choose the frames, and left out the end of a take, where most of its faults are.
func TestALookSeesATakeToItsEnd(t *testing.T) {
	m := newServed(t)
	film := river()
	film.fill()
	film.Models.Look = "eyes"
	scene := &film.Script.Scenes[0]
	brief := testcheck.Must(film.Script.Brief(scene, 0))(t)
	for i, picture := range brief.Pictures {
		film.Made[picture.key()] = Made{File: m.keep(clip(t, 1, i, 0), "video/mp4")}
	}
	const frames = 241
	take := m.keep(clip(t, frames, 0, frames-1), "video/mp4") // only its last frame is bright
	film.Takes["a"] = []Take{{Clip: take, Frames: frames}}
	var bright []bool
	pictures, tall := 0, limitsNow().LookedHeight.count()
	m.looked = func(question string) string {
		for _, after := range strings.Split(question, "data:image/jpeg;base64,")[1:] {
			data, _, _ := strings.Cut(after, `"`)
			shown := testcheck.Must(jpeg.Decode(base64.NewDecoder(base64.StdEncoding, strings.NewReader(data))))(t)
			for y := tall / 2; y < shown.Bounds().Dy(); y += tall {
				bright = append(bright, color.GrayModel.Convert(shown.At(shown.Bounds().Dx()/2, y)).(color.Gray).Y > 30)
			}
			pictures++
		}
		return `{"faults":[{"kind":"doubled","frame":8,"what":"two boys"}]}`
	}
	found := testcheck.Must(checkLook(t.Context(), m.Studio, &film, scene, 0, take))(t)
	if of := bright[len(brief.Pictures):]; !slices.Equal(of, []bool{false, false, false, false, false, false, false, true}) || !strings.HasPrefix(found[0].Detail, "At 10.0 seconds") {
		t.Errorf("the frames that are bright: %v; found %v", of, found)
	}
	if pictures > limitsNow().AskedPictures.count() {
		t.Errorf("%d pictures are sent, and Overgo takes 8", pictures)
	}
}

// Undo used to take back what a run had made, step by step, before it came to what the person had changed.
func TestUndoTakesBackWhatAPersonChanged(t *testing.T) {
	m := newServed(t)
	ctx := context.Background()
	id := m.create(river()).ID
	testcheck.NoError(t, m.run(id, Filming))
	if _, err := m.Undo(ctx, id); err == nil {
		t.Error("what a run made was taken back")
	}
	drawn := m.film(id)
	change := func(change func(f *Film)) {
		t.Helper()
		testcheck.Must(m.Change(ctx, id, func(f *Film) error { change(f); return nil }))(t)
	}
	shows := func() string {
		film := m.film(id)
		return testcheck.Must(film.shows(&film.Script.Scenes[0], 0))(t).Clip.String()
	}
	first := shows()
	for name, changed := range map[string]struct {
		change func(f *Film)
		takes  int // of the first shot after a run
	}{
		"the light":         {func(f *Film) { f.Script.Scenes[0].Shots[0].Light = "dusk" }, 2},
		"the look":          {func(f *Film) { f.Script.Look.Medium = "oil painting" }, 2},
		"a picture":         {func(f *Film) { f.Again["picture/jetty"]++ }, 2},
		"another take":      {func(f *Film) { f.Again["a"]++ }, 2},
		"the kept take":     {func(f *Film) { f.Keep["a"], f.Takes["a"][0].From = first, 7 }, 1},
		"a shot taken away": {func(f *Film) { f.Script.Scenes[0].Shots = f.Script.Scenes[0].Shots[:1] }, 1},
	} {
		before := m.film(id)
		change(changed.change)
		testcheck.NoError(t, m.run(id, Filming))
		if takes := len(m.film(id).Takes["a"]) - len(before.Takes["a"]) + 1; takes != changed.takes {
			t.Errorf("%s: a run draws %d takes, want %d", name, takes-1, changed.takes-1)
		}
		testcheck.Must(m.Undo(ctx, id))(t)
		film := m.film(id)
		if shows() != first || !reflect.DeepEqual(film.Script, drawn.Script) || !reflect.DeepEqual(film.Made, drawn.Made) || film.Takes["a"][0].From != 0 || len(film.Keep) != 0 {
			t.Errorf("%s, taken back after a run: %+v", name, film)
		}
		if len(film.Takes["a"]) != len(before.Takes["a"])+changed.takes-1 {
			t.Errorf("%s, taken back, takes away what was drawn: %d takes, %d before", name, len(film.Takes["a"]), len(before.Takes["a"]))
		}
		testcheck.NoError(t, m.run(id, Filming))
		if len(m.asked) > 0 {
			t.Errorf("%s, taken back, is made again: %v", name, m.asked)
		}
	}
	// A take that was taken back is there at once when it is asked for again, and changes are taken back one after another.
	change(func(f *Film) { f.Again["a"]++ })
	change(func(f *Film) { f.Retakes = 3 })
	testcheck.NoError(t, m.run(id, Filming))
	if len(m.asked) > 0 || shows() == first {
		t.Errorf("another take is drawn twice: %v", m.asked)
	}
	testcheck.Must(m.Undo(ctx, id))(t)
	if film := m.film(id); film.Retakes != 0 || film.Again["a"] != 1 {
		t.Errorf("of two changes the last is not the one that was taken back: %d retakes, %v", film.Retakes, film.Again)
	}
	testcheck.Must(m.Undo(ctx, id))(t)
	if _, err := m.Undo(ctx, id); shows() != first || err == nil {
		t.Errorf("after every change was taken back: %v", err)
	}
}

func TestAPersonChoosesATake(t *testing.T) {
	m := newServed(t)
	id := m.create(river()).ID
	testcheck.NoError(t, m.run(id, Filming))
	film := testcheck.Must(m.Change(context.Background(), id, func(f *Film) error {
		take := &f.Takes["b"][0]
		take.From, take.To = 5, 65
		f.Keep["b"] = take.Clip.String()
		f.Script.Scenes[0].Shots[1].Action = "Another action."
		return nil
	}))(t)
	m.asked = nil
	testcheck.NoError(t, m.Run(context.Background(), id, "b", "", func(string) {}))
	if len(m.asked) > 0 {
		t.Errorf("a shot whose take was chosen is drawn again: %v", m.asked)
	}
	// The part that is cut away is cut away once: used to be twice, in the clip and in the timeline.
	if shown := testcheck.Must(film.placed(&film.Script.Scenes[0], 1))(t); shown.from != 5 || shown.runs != 60 {
		t.Errorf("shown from %d for %d frames", shown.from, shown.runs)
	}
	// The film shows it whatever the shot becomes, with the words that are heard in it, and says what no longer fits. Nobody
	// draws the pictures that it could be compared with.
	testcheck.Must(m.Change(context.Background(), id, func(f *Film) error {
		f.Keep["a"], f.Models.Look, f.Script.Look.Medium = f.Takes["a"][0].Clip.String(), "eyes", "oil painting"
		f.Script.Scenes[0].Shots[0].Beats[0].Line = "The boat has gone without us."
		f.Script.Scenes[0].Shots[1].Beats[1].Line = "The last ferry of this winter leaves at nine, and it does not come back."
		return nil
	}))(t)
	for shot, want := range map[string][]string{"a": {"chosen_take_is_older"}, "b": {"chosen_take_is_older", "lines_outlast_the_take"}, "c": nil} {
		testcheck.NoError(t, m.Run(context.Background(), id, shot, "", func(string) {}))
		var got []string
		for _, finding := range testcheck.Must(m.State(context.Background(), id))(t).Found {
			if finding.Shot == shot && finding.Code != "shorter_than_a_clip" {
				got = append(got, finding.Code)
			}
		}
		if !slices.Equal(got, want) {
			t.Errorf("%s: found %q, want %q", shot, got, want)
		}
	}
	if shown := subtitles(cues(testcheck.Must(m.film(id).timeline())(t))); !strings.Contains(shown, "Nobody is coming back.") || strings.Contains(shown, "without us") {
		t.Errorf("the subtitles are not what is heard:\n%s", shown)
	}
}

func TestAFilmIsPlannedFromItsBook(t *testing.T) {
	m := newServed(t)
	planner := ferryModel(t)
	planner.answers[opening(clipRules)] = slices.Repeat([]string{written}, 40)
	m.looked = func(body string) string {
		var asked struct {
			Messages []struct {
				Content string `json:"content"`
			} `json:"messages"`
			Format struct {
				JSON struct {
					Schema map[string]any `json:"schema"`
				} `json:"json_schema"`
			} `json:"response_format"`
		}
		testcheck.NoError(t, json.Unmarshal([]byte(body), &asked))
		return testcheck.Must(planner.ask(context.Background(), asked.Messages[0].Content, asked.Messages[1].Content, asked.Format.JSON.Schema))(t)
	}
	film := testcheck.Must(m.Create(context.Background(), Film{Script: Script{Title: "Ferry", Look: Look{Medium: "ink drawing"}}}, ferry))(t)
	if err := m.run(film.ID, Writing); err == nil || !strings.Contains(err.Error(), "script: Ferry: no model is chosen that writes") {
		t.Errorf("without a model: %v", err)
	}
	testcheck.Must(m.Change(context.Background(), film.ID, func(f *Film) error { f.Models.Write = "qwen"; return nil }))(t)
	testcheck.NoError(t, m.run(film.ID, Writing))
	film = m.film(film.ID)
	shots := 0
	for _, scene := range film.Script.Scenes {
		for n, shot := range scene.Shots {
			shots++
			if shot.Action == "" || scene.continues(n) {
				t.Errorf("%s is not written, or continues a take: %+v", shot.ID, shot)
			}
		}
	}
	if shots != 6 || film.Script.Title != "Ferry" || film.Script.Look.Medium != "ink drawing" {
		t.Errorf("%d shots of %q", shots, film.Script.Title)
	}
	if undone := testcheck.Must(m.Undo(context.Background(), film.ID))(t); undone.Models.Write != "" || !reflect.DeepEqual(undone.Script, film.Script) {
		t.Errorf("with the model that wrote it the script was taken back: %+v", undone.Script)
	}
}

func TestWhatIsAskedOfEachModel(t *testing.T) {
	t.Parallel()
	film := river()
	film.fill()
	film.Models.Redraw, film.Models.Directed = "kontext", true
	film.Script.Look.Light = "lamplight"
	coat := Picture{Of: "ines", Outfit: "coat"}
	if _, err := film.pictureRequest(coat); err == nil || !strings.Contains(err.Error(), "it waits for the picture of Ines, night") {
		t.Errorf("another outfit before the first is drawn: %v", err)
	}
	first := testcheck.Must(artifact.IdentifyBytes(artifact.KindFile, []byte("first")))(t)
	film.Made["picture/ines/night"] = Made{File: first}
	redrawn := testcheck.Must(film.pictureRequest(coat))(t)
	if redrawn.Model != "kontext" || redrawn.From[0].SHA256 != first.DigestHex() || !strings.Contains(redrawn.Prompt, "a woman in a green coat") {
		t.Errorf("another outfit is asked as %+v", redrawn)
	}
	if strings.Contains(redrawn.Prompt, "lamplight") {
		t.Errorf("a person alone is drawn in the light of a place: %s", redrawn.Prompt)
	}
	film.Script.Places[0].Landmarks = []Landmark{{ID: "ferry_post", Place: "at the end"}}
	if place := testcheck.Must(film.pictureRequest(Picture{Of: "jetty"}))(t); place.Model != "krea" || !strings.HasSuffix(place.Prompt, ": a jetty in fog. ferry post: at the end.") || !strings.Contains(place.Prompt, "lamplight") {
		t.Errorf("a place is asked as %+v", place)
	}
	scene := &film.Script.Scenes[0]
	film.Script.Voices[2].Tone = "cold"
	film.Made["voice/speaker"] = Made{File: first, Seconds: 1}
	line := testcheck.Must(film.narration(&scene.Shots[1]))(t)[0]
	if asked := testcheck.Must(film.lineRequest(line))(t); asked.Text != "[cold] The last ferry leaves at nine." || asked.As != first {
		t.Errorf("a line is asked as %+v", asked)
	}
	film.Models.Directed, film.Script.Voices[2].Preset, line.voice.Preset = false, "javert", "javert"
	if asked := testcheck.Must(film.lineRequest(line))(t); asked.Text != "The last ferry leaves at nine." || asked.Voice != "" || asked.As != first {
		t.Errorf("a line in a voice whose recording a person gave is asked as %+v", asked)
	}
	film.Made["voice/speaker"] = Made{File: first, Asked: "a request", Seconds: 1}
	if asked := testcheck.Must(film.lineRequest(line))(t); asked.Voice != "javert" || asked.As.Valid() {
		t.Errorf("a line in one of the model's own voices is asked as %+v", asked)
	}
	alike := func() (found []string) {
		for _, f := range film.Review() {
			if f.Code == "voices_sound_alike" {
				found = append(found, f.Detail)
			}
		}
		return found
	}
	if found := alike(); len(found) != 1 || !strings.HasPrefix(found[0], film.Script.Voices[0].Name+" and "+film.Script.Voices[1].Name+" are") {
		t.Errorf("two voices without a voice of their own: %q", found)
	}
	film.Models.Directed = true
	if found := alike(); found != nil {
		t.Errorf("a model that makes voices from their descriptions: %q", found)
	}
	for seconds, want := range map[float64]string{4: "", 15: "it runs 16.0 seconds with its recorded lines, and H3 draws 15.1 at most"} {
		film.Made["line/b/2"] = Made{File: first, Seconds: seconds}
		if frames, err := film.clipFrames(&scene.Shots[1]); want == "" && (err != nil || frames != 124) || want != "" && (err == nil || !strings.Contains(err.Error(), want)) {
			t.Errorf("a line of %.0f seconds: %d frames, %v", seconds, frames, err)
		}
	}
	scene.Shots[1].Opens = InTake
	if _, err := film.shotRequest(scene, 1); err == nil || !strings.Contains(err.Error(), "open it with a cut") {
		t.Errorf("a shot that continues a take: %v", err)
	}
}
