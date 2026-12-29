package bookstudio

import (
	"archive/zip"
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
	"overgo/internal/latentvideo"
	"overgo/internal/media"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipecontract"
	"overgo/internal/speechactivity"
	"overgo/internal/speechsynth"
	"overgo/internal/strictjson"
	"overgo/internal/testcheck"
)

// served is an Overgo server whose models are written here. What it makes is as long as it was asked for, and is written by
// a process of its own, as the model swapper's children are.
type served struct {
	*Studio
	child   *Studio
	t       *testing.T
	asked   []string // the paths and what was asked of them
	filmed  []shotRequest
	heard   string                       // what the speech recogniser writes down
	looked  func(question string) string // the answer about a take
	refuse  func(path, body string) bool
	garbled string // the path that answers words that are no JSON
	during  func() // called while a clip is drawn
}

func newServed(t *testing.T) *served {
	roots, store := overgodbtest.DataRoot(t)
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

const clipWidth, clipHeight = 224, 128

// Keep the original limits for the production settings check. The fake
// server always emits the same small clips. Set its canvas once before
// any tests run, with one isolated FFmpeg lookup and separate film stores.
var productionLimits = limitsNow()

func TestMain(m *testing.M) {
	screen := productionLimits
	screen.FirstWidth.Value, screen.FirstHeight.Value = 160, 96
	screen.Width.Value, screen.Height.Value = clipWidth, clipHeight
	screen.LookedWidth.Value, screen.LookedHeight.Value = clipWidth, clipHeight
	limitsNow = func() limits { return screen }
	os.Exit(overgodbtest.MainDataRoot(m))
}

func (m *served) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	body := string(testcheck.Must(io.ReadAll(r.Body))(m.t))
	m.asked = append(m.asked, r.URL.Path+" "+body)
	if m.refuse != nil && m.refuse(r.URL.Path, body) {
		http.Error(w, "out of memory", http.StatusInternalServerError)
		return
	}
	if r.URL.Path == m.garbled {
		testcheck.Must(io.WriteString(w, "The model is loading."))(m.t)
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
	made := func(data []byte, mediaType string, more ...string) {
		id := m.keep(data, mediaType)
		testcheck.Must(fmt.Fprintf(w, `{"data":[{"url":"/artifacts/content?id=%s"%s}]}`, id, strings.Join(more, "")))(m.t)
	}
	switch r.URL.Path {
	case "/v1/images/generations":
		picture := image.NewGray(image.Rect(0, 0, 16, 9))
		picture.SetGray(int(request.Seed%16), 4, color.Gray{Y: 200})
		var data bytes.Buffer
		testcheck.NoError(m.t, png.Encode(&data, picture))
		made(data.Bytes(), "image/png")
	case "/v1/audio/speech":
		if err := m.speakable(body); err != nil {
			http.Error(w, err.Error(), http.StatusInternalServerError)
			return
		}
		w.Header().Set("Content-Type", "audio/wav")
		testcheck.Must(w.Write(testcheck.Must(media.EncodeWAVPCM16(tone(float64(len(strings.Fields(request.Text)))/4), 44100))(m.t)))(m.t)
	case "/v1/videos/generations":
		var shot shotRequest
		testcheck.NoError(m.t, json.Unmarshal([]byte(body), &shot))
		m.filmed = append(m.filmed, shot)
		// The model holds a shot to its own rules, and the server a continuation to its mode.
		var rules latentvideo.Ref2VAShot
		if shot.DrivingAudio.Valid() {
			rules.Picture1 = testcheck.Must(artifact.ParseID("file:sha256:" + shot.Pictures[0].SHA256))(m.t)
			data, _, err := m.file(m.t.Context(), shot.DrivingAudio)
			testcheck.NoError(m.t, err)
			wave, _, err := media.DecodeAudio(m.t.Context(), data, artifact.MaxContentBytes)
			testcheck.NoError(m.t, err)
			rate := int(wave.Format.SampleRate)
			shot.Frames = (len(wave.Samples)/int(wave.Format.Channels)*shot.FPS + rate - 1) / rate
		}
		if err := errors.Join(json.Unmarshal([]byte(body), &rules), rules.Validate()); err != nil || shot.Mode == "continue" != rules.Continuation.Valid() {
			http.Error(w, fmt.Sprintf("a shot of mode %s: %v", shot.Mode, err), http.StatusBadRequest)
			return
		}
		if m.during != nil {
			m.during()
		}
		// Another prompt, seed or location reference is another clip. After the clip comes a box that readers of MP4 skip,
		// its length in four bytes before its name. Two takes of one seed and length were one file, as were those of the seeds
		// 11 and 12 of a hundred, whose greys FFmpeg draws alike, and no test could tell which of them a film showed.
		told := fmt.Sprint("free", shot.Seed, shot.Prompt, shot.LocationReference.String())
		drawn := binary.BigEndian.AppendUint32(clip(m.t, shot.Frames, int(shot.Seed%100), 0), uint32(4+len(told)))
		var more []string
		if shot.SaveTail {
			more = append(more, fmt.Sprintf(`,"tail_latent_id":"%s"`, m.keep([]byte("the end of "+told), "application/octet-stream")))
			if shot.Mode != "continue" {
				more = append(more, fmt.Sprintf(`,"drift_stats":%s`, testcheck.Must(json.Marshal(drift(shot.Seed)))(m.t)))
			}
		}
		made(append(drawn, told...), "video/mp4", more...)
	case "/v1/audio/transcriptions":
		testcheck.NoError(m.t, json.NewEncoder(w).Encode(map[string]string{"text": m.heard}))
	case "/v1/chat/completions":
		testcheck.NoError(m.t, json.NewEncoder(w).Encode(map[string]any{"choices": []any{map[string]any{"message": map[string]string{"content": m.looked(body)}}}}))
	default:
		http.NotFound(w, r)
	}
}

// drift is what a take's first shot of a seed measures: the mean and the deviation of each of 24 channels.
func drift(seed int64) [][]float64 {
	return [][]float64{slices.Repeat([]float64{float64(seed % 100)}, 24), slices.Repeat([]float64{0.7}, 24)}
}

// speakable is why the server's speech model refuses a request, by the rules that the model itself holds requests to. It
// took anything once, and every narrated line of a film was refused where a real model spoke.
func (m *served) speakable(body string) error {
	var asked struct {
		Model string `json:"model"`
		speechsynth.SynthesisRequest
	}
	if err := strictjson.DecodeBytes([]byte(body), &asked); err != nil {
		return err
	}
	if asked.Voice == "" && !asked.ReferenceAudio.Valid() {
		asked.Voice = "the model's default voice" // which the server names before the model is asked
	}
	if err := speechsynth.ValidateSynthesisRequest(asked.SynthesisRequest); err != nil || !asked.ReferenceAudio.Valid() {
		return err
	}
	data, _, err := m.file(context.Background(), asked.ReferenceAudio)
	if err != nil {
		return err
	}
	voice, _, err := media.DecodeAudio(context.Background(), data, artifact.MaxContentBytes)
	const longest = 27.3 // seconds, measured on the served PocketTTS
	if err == nil && (voice.Format.Channels != 1 || float64(len(voice.Samples)) > longest*float64(voice.Format.SampleRate)) {
		err = fmt.Errorf("a voice of %d channels and %d samples", voice.Format.Channels, len(voice.Samples))
	}
	return err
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

var clipFixtures sync.Map // [frames, shade, from] to the MP4 before a take adds its own box

// clip is grey and loud from a frame on, and black and silent before it, with a grain that moves all the time.
func clip(t *testing.T, frames, shade, from int) []byte {
	shade = 40 + shade%60
	key := [3]int{frames, shade, from}
	if data, ok := clipFixtures.Load(key); ok {
		return bytes.Clone(data.([]byte))
	}
	folder := t.TempDir()
	testcheck.Must(ffmpeg(context.Background(), folder,
		"-f", "lavfi", "-i", fmt.Sprintf("color=c=black:s=%dx%d:r=24,drawbox=c=gray@0.%02d:t=fill:enable='gte(n,%d)',noise=alls=12:allf=t", clipWidth, clipHeight, shade, from),
		"-f", "lavfi", "-i", fmt.Sprintf("sine=f=500:r=48000,volume=0:enable='lt(t,%d/24)'", from),
		// End the test sources independently. A video frame limit must
		// never stop the audio encoder before the last fade samples.
		"-vf", fmt.Sprintf("trim=end_frame=%d", frames), "-af", fmt.Sprintf("atrim=end_sample=%d", frames*48000/24), "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac", "clip.mp4"))(t)
	data := testcheck.Must(os.ReadFile(filepath.Join(folder, "clip.mp4")))(t)
	clipFixtures.Store(key, bytes.Clone(data))
	return data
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

func TestClipExportReuse(t *testing.T) {
	t.Parallel()
	m := newServed(t)
	ctx := t.Context()
	data := clip(t, 6, 1, 0)
	source := m.keep(data, media.MP4MediaType)
	ask := media.ClipEnhancement{Source: source, From: 1, To: 4, Denoise: 1}
	if _, err := m.finishClip(ctx, ask); err == nil {
		t.Fatal("accepted a finish without a runtime")
	}
	var renders int
	runtime := source
	changed := false
	m.FinishClip = func(_ context.Context, e media.ClipEnhancement, fps int) (media.Encoding, func([]byte) ([]byte, media.Encoding, error), error) {
		enc := media.Encoding{Tool: source, Finish: &media.Finish{Scale: 1, Runtime: []artifact.ID{runtime}}}
		return enc, func(input []byte) ([]byte, media.Encoding, error) {
			if fps != 24 || !bytes.Equal(input, data) {
				t.Fatal("wrong take or frame rate")
			}
			renders++
			out := enc
			if changed {
				out.Tool = runtime
			}
			return clip(t, e.To-e.From, renders+1, 0), out, nil
		}, nil
	}
	first := testcheck.Must(m.finishClip(ctx, ask))(t)
	if testcheck.Must(m.alreadyFinished(ctx, source))(t) || !testcheck.Must(m.alreadyFinished(ctx, first.Clip))(t) {
		t.Fatal("finish receipt did not distinguish the original from its derivative")
	}
	again := testcheck.Must(m.finishClip(ctx, ask))(t)
	if !reflect.DeepEqual(again, first) || first.Frames != 3 || first.Clip == source || renders != 1 {
		t.Fatalf("first %+v again %+v after %d renders", first, again, renders)
	}
	ask.From++
	testcheck.Must(m.finishClip(ctx, ask))(t)
	ask.Denoise++
	testcheck.Must(m.finishClip(ctx, ask))(t)
	runtime = first.Clip
	testcheck.Must(m.finishClip(ctx, ask))(t)
	if renders != 4 {
		t.Fatal("reused a different range, effect or runtime")
	}
	changed = true
	ask.To++
	if _, err := m.finishClip(ctx, ask); err == nil {
		t.Fatal("published a different encoder")
	}
	changed = false
	testcheck.Must(m.finishClip(ctx, ask))(t)
	if renders != 6 {
		t.Fatal("reused a refused export")
	}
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
	t.Parallel()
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
	testcheck.Must(m.history(ctx, askHistory{Film: first.ID}))(t)
	testcheck.Must(m.Change(ctx, first.ID, func(f *Film) error { f.Again["a"]++; return nil }))(t)
	if film := m.film(first.ID); film.Again["a"] != each {
		t.Errorf("a change taken back and made again is %d", film.Again["a"])
	}
	refused := errors.New("no")
	if _, err := m.Change(ctx, first.ID, func(f *Film) error { f.Titles = true; return refused }); !errors.Is(err, refused) || m.film(first.ID).Titles {
		t.Errorf("a refused change: %v", err)
	}
	if _, err := m.history(ctx, askHistory{Film: second.ID}); err == nil {
		t.Error("a film without a change was taken back")
	}
	for name, film := range map[string]Film{"without a title": {}, "of nothing": {Script: Script{Title: "Empty"}}} {
		if _, err := m.Create(ctx, film, ""); err == nil {
			t.Errorf("a film %s was made", name)
		}
	}
}

func TestAFilmIsMadeOfWhatItNeeds(t *testing.T) {
	t.Parallel()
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
	// A longer line changes its recording, the shot it lengthens and the return to the jetty drawn from it.
	testcheck.Must(m.Change(context.Background(), id, func(f *Film) error {
		f.Script.Scenes[0].Shots[1].Beats[1].Line = "The last ferry of this winter leaves at nine, and it does not come back."
		return nil
	}))(t)
	testcheck.NoError(t, m.run(id, ""))
	now := m.film(id)
	if m.count("/v1/audio/speech") != 1 || len(m.filmed) != 2 || len(m.filmed[0].Voices) != 0 || strings.Contains(m.filmed[0].Prompt, "winter") ||
		len(now.Takes["b"]) != 2 || m.filmed[1].LocationReference != now.Takes["b"][1].Clip {
		t.Errorf("after another line: %v", m.asked)
	}
	if now.Cut.Seconds <= film.Cut.Seconds {
		t.Errorf("the film is as long as before: %v, takes: %v", now.Cut, now.Takes["b"])
	}
}

// A model speaks after half a minute of one channel, and refuses more of either. A person may give a longer recording, of
// two channels. One that the model made fits, and is sent as it is.
func TestAModelTakesTheVoiceItIsSent(t *testing.T) {
	t.Parallel()
	m := newServed(t)
	id := m.create(river()).ID
	testcheck.NoError(t, m.run(id, Reading))
	made := m.film(id).Made["voice/speaker"].File
	if asked := m.asked[len(m.asked)-1]; !strings.Contains(asked, made.String()) {
		t.Errorf("the voice %s was not sent as it is: %s", made, asked)
	}
	// The samples of a minute and a half, taken by turns for the left and the right.
	stereo := testcheck.Must(media.EncodeWAVPCM16(tone(90), 44100))(t)
	binary.LittleEndian.PutUint16(stereo[22:], 2)
	binary.LittleEndian.PutUint32(stereo[28:], 2*binary.LittleEndian.Uint32(stereo[28:]))
	binary.LittleEndian.PutUint16(stereo[32:], 2*binary.LittleEndian.Uint16(stereo[32:]))
	given := m.keep(stereo, "audio/wav")
	testcheck.Must(m.Change(t.Context(), id, func(f *Film) error { f.Made["voice/speaker"] = Made{File: given}; return nil }))(t)
	spoken := m.film(id).Made["line/b/2"]
	testcheck.NoError(t, m.run(id, Reading))
	film := m.film(id)
	if voice, line := film.Made["voice/speaker"], film.Made["line/b/2"]; voice.File != given || line.Asked == spoken.Asked {
		t.Errorf("the voice is %+v, the line %+v", voice, line)
	}
	m.asked = nil
	testcheck.NoError(t, m.run(id, Reading))
	if len(m.asked) != 0 {
		t.Errorf("a line that is recorded was recorded again: %v", m.asked)
	}
}

// A run used to save the film as it was when the run began, over what a person had changed since.
func TestAChangeDuringARunIsKept(t *testing.T) {
	t.Parallel()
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
	if takes[0].Clip == takes[1].Clip {
		t.Fatal("both takes are one clip, so nothing tells which of them the film shows")
	}
	if shown := testcheck.Must(film.placed(&film.Script.Scenes[0], 0))(t); shown.clip != takes[1].Clip {
		t.Error("the film shows the shot as it was before the change")
	}
}

func TestWhatCannotBeMadeIsLeftAndNamed(t *testing.T) {
	t.Parallel()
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

func TestARunAfterOneThatFailedMakesWhatIsMissing(t *testing.T) {
	t.Parallel()
	m := newServed(t)
	id := m.create(river()).ID
	m.refuse = func(path, body string) bool {
		return path == "/v1/videos/generations" && strings.Contains(body, "turns. No one speaks.")
	}
	err := m.run(id, "")
	for _, want := range []string{"shots: b: /v1/videos/generations answered 500 Internal Server Error: out of memory", "film: Crossing: it waits for its shots"} {
		if err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("the run does not say %q: %v", want, err)
		}
	}
	// The return is drawn without a location reference while the final shot is missing.
	first := m.film(id).Takes["a"]
	if m.count("/v1/images/") != 4 || m.count("/v1/audio/speech") != 3 || m.count("/v1/videos/") != 3 || len(m.filmed) != 2 ||
		len(first) != 1 || m.filmed[1].LocationReference.Valid() {
		t.Errorf("%d shots are drawn; asked: %v", len(m.filmed), m.asked)
	}
	m.refuse = nil
	testcheck.NoError(t, m.run(id, ""))
	film := m.film(id)
	if left := testcheck.Must(film.Steps(""))(t); len(left) > 0 || film.Cut == nil || len(film.Takes["a"]) != 1 || len(film.Takes["b"]) != 1 || len(film.Takes["c"]) != 2 {
		t.Fatalf("the film is not finished: it needs %+v, its takes are %v, the film %v", left, film.Takes, film.Cut)
	}
	if len(m.asked) != 2 || len(m.filmed) != 2 || !strings.Contains(m.filmed[0].Prompt, "turns. No one speaks.") ||
		m.filmed[1].LocationReference != film.Takes["b"][0].Clip {
		t.Errorf("expected the missing shot and the return drawn from it: %v", m.asked)
	}
}

// A review that could not be made used to count as one that found nothing.
func TestTakesWithFaultsAreDrawnAgain(t *testing.T) {
	t.Parallel()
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
	if now.take(&now.Script.Scenes[0].Shots[0], takes[0].Asked).Clip != takes[1].Clip || takes[1].Seed != takes[0].Seed+1 || !slices.Equal(takes[0].Checked, []string{"frames", "look", "listen", "sound"}) {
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
	// A recogniser that refuses, or answers what is no JSON, has heard nothing: its take is neither one without a fault
	// nor one in which no word was heard.
	testcheck.Must(m.Change(context.Background(), id, func(f *Film) error { f.Again["a"]++; return nil }))(t)
	const listening = "/v1/audio/transcriptions"
	for want, answer := range map[string]func(){
		listening + " answered 500":             func() { m.refuse = func(path, _ string) bool { return path == listening } },
		"the answer of ears: invalid character": func() { m.refuse, m.garbled = nil, listening },
	} {
		answer()
		if err := m.run(id, Checking); err == nil || !strings.Contains(err.Error(), "a: what is said in it: "+want) {
			t.Errorf("the check that failed is not named with %q: %v", want, err)
		}
		if takes = m.film(id).Takes["a"]; len(takes) != 7 || !slices.Equal(takes[6].Checked, []string{"frames", "look"}) || len(takes[6].Found) > 0 {
			t.Errorf("after %q the shot has %d takes, the last checked for %q, with %v found", want, len(takes), takes[len(takes)-1].Checked, takes[len(takes)-1].Found)
		}
	}
}

func TestGivenPortraitNeedsNoDrawing(t *testing.T) {
	t.Parallel()
	f := Film{Script: *crossing(), Made: map[string]Made{}}
	p := Picture{Of: "tomas"}
	file := testcheck.Must(artifact.IdentifyBytes(artifact.KindFile, []byte("portrait")))(t)
	for _, look := range []string{"", "carrying the lantern"} {
		f.Script.character(p.Of).Look = look
		f.Made[p.key()] = Made{File: file}
		if got, err := f.picture(p); err != nil || got.File != file {
			t.Errorf("given portrait with %q: %v %v", look, got, err)
		}
		for _, m := range []Made{{}, {File: file, Asked: "older request"}} {
			f.Made[p.key()] = m
			if _, err := f.picture(p); err == nil || !strings.Contains(err.Error(), "without a story prop") {
				t.Errorf("generated portrait with %q: %v", look, err)
			}
		}
	}
	// The supplied coat portrait is usable even without the first outfit.
	f.Models.Redraw = "edit"
	coat := Picture{Of: "ines", Outfit: "coat"}
	f.Made[coat.key()] = Made{File: file}
	if got, err := f.picture(coat); err != nil || got.File != file {
		t.Errorf("supplied outfit: %v %v", got, err)
	}
	for _, bad := range []Picture{{Of: "unknown"}, {Of: p.Of, Outfit: "unknown"}} {
		f.Made[bad.key()] = Made{File: file}
		if _, err := f.picture(bad); err == nil {
			t.Errorf("accepted %v", bad)
		}
	}
}

// Only the deliberately substituted reference changes in each request.
func TestLookExchangeChangesOnePicture(t *testing.T) {
	t.Parallel()
	m := newServed(t)
	film := river()
	film.Models.Look = "eyes"
	scene := Scene{Place: "jetty", Shots: []Shot{{ID: "take", Cast: []Cast{{Who: "ines", Outfit: "coat"}}, Action: "Ines waits."}}}
	coat, night := Picture{Of: "ines", Outfit: "coat"}, Picture{Of: "ines", Outfit: "night"}
	jetty, quay := Picture{Of: "jetty"}, Picture{Of: "quay"}
	cards := map[Picture][]byte{}
	for i, p := range []Picture{coat, night, jetty, quay} {
		var b bytes.Buffer
		testcheck.NoError(t, png.Encode(&b, &image.Gray{Pix: bytes.Repeat([]byte{byte(i * 60)}, 64), Stride: 8, Rect: image.Rect(0, 0, 8, 8)}))
		cards[p] = b.Bytes()
	}
	var baseline []string
	m.looked = func(body string) string {
		parts := strings.Split(body, "data:image/jpeg;base64,")
		if baseline == nil {
			baseline = parts
			return `{"faults":[]}`
		}
		var changed []int
		for i, part := range parts {
			if part != baseline[i] {
				changed = append(changed, i)
			}
		}
		if len(changed) != 1 || changed[0] < 1 || changed[0] > 2 {
			t.Errorf("changed parts %v", changed)
			return `{"faults":[]}`
		}
		return fmt.Sprintf(`{"faults":[{"kind":"%s","frame":1,"what":"wrong reference"}]}`, []string{"clothes", "place"}[changed[0]-1])
	}
	got := m.compareLookReferences(t, film, scene, clip(t, 8, 0, 1), cards, [2][2]Picture{{coat, night}, {jetty, quay}})
	if len(got[0]) != 0 || len(got[1]) != 1 || got[1][0].Code != "look_clothes" || len(got[2]) != 1 || got[2][0].Code != "look_place" {
		t.Fatal(got)
	}
}

// compareLookReferences runs only the normal look check, never the retake
// loop. The input film and the reference substitutions are local to this read.
// The script, picture names and clip stay fixed across the three readings.
func (st *Studio) compareLookReferences(t *testing.T, film Film, scene Scene, clip []byte, cards map[Picture][]byte, changes [2][2]Picture) [3][]Finding {
	t.Helper()
	ctx := t.Context()
	shot := scene.Shots[0]
	id := testcheck.Must(st.keepFile(ctx, clip, media.MP4MediaType))(t)
	grid := testcheck.Must(media.MP4FrameGrid(clip))(t)
	if grid.FPS != limitsNow().FramesPerSecond.count() {
		t.Fatal("unexpected clip clock", grid)
	}
	film.Takes = map[string][]Take{shot.ID: {{Clip: id, Frames: grid.Frames}}}
	film.Made = map[string]Made{}
	brief := testcheck.Must(film.Script.Brief(&scene, 0))(t)
	keep := func(p Picture) Made {
		if len(cards[p]) == 0 {
			t.Fatal("missing picture", p)
		}
		return Made{File: testcheck.Must(st.keepFile(ctx, cards[p], media.PNGMediaType))(t)}
	}
	for _, p := range brief.Pictures {
		film.Made[p.key()] = keep(p)
	}
	var result [3][]Finding
	result[0] = testcheck.Must(checkLook(ctx, st, &film, &scene, 0, id))(t)
	for i, change := range changes {
		key := change[0].key()
		original, ok := film.Made[key]
		replacement := keep(change[1])
		if !ok || original.File == replacement.File {
			t.Fatal("invalid reference exchange", change)
		}
		film.Made[key] = replacement
		result[i+1] = testcheck.Must(checkLook(ctx, st, &film, &scene, 0, id))(t)
		film.Made[key] = original
	}
	return result
}

// FFmpeg used to choose the frames, and left out the end of a take, where most of its faults are.
func TestALookSeesATakeToItsEnd(t *testing.T) {
	t.Parallel()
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
	t.Parallel()
	m := newServed(t)
	ctx := context.Background()
	id := m.create(river()).ID
	testcheck.NoError(t, m.run(id, Filming))
	if _, err := m.history(ctx, askHistory{Film: id}); err == nil {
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
		testcheck.Must(m.history(ctx, askHistory{Film: id}))(t)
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
	testcheck.Must(m.history(ctx, askHistory{Film: id}))(t)
	if film := m.film(id); film.Retakes != 0 || film.Again["a"] != 1 {
		t.Errorf("of two changes the last is not the one that was taken back: %d retakes, %v", film.Retakes, film.Again)
	}
	testcheck.Must(m.history(ctx, askHistory{Film: id}))(t)
	if _, err := m.history(ctx, askHistory{Film: id}); shows() != first || err == nil {
		t.Errorf("after every change was taken back: %v", err)
	}
}

func TestAPersonChoosesATake(t *testing.T) {
	t.Parallel()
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
	// A take is shown only where its clip has frames. A cut to frame 200 of a take of 73 used to be taken: the timeline counted
	// 200 frames of it, and its chapter was put together with 74 frames of picture and 260 of sound, without the picture of
	// the next shot. The same holds of a later take of a later shot, which is the one a film with retakes shows: c was drawn
	// again when the look changed.
	if err := m.whole(id, "c", 1, func(take *Take) { take.To = take.Frames + 1 }); err == nil || !strings.Contains(err.Error(), "c: a take of 39 frames") {
		t.Errorf("the second take of c, of 39 frames, is shown to frame 40: %v", err)
	}
	for name, cut := range map[string][2]int{"past its end": {0, 200}, "before its start": {-1, 0}, "after its end": {73, 0}, "of nothing": {20, 20}, "backwards": {30, 20}} {
		before := m.film(id)
		err := m.whole(id, "a", 0, func(take *Take) { take.From, take.To = cut[0], cut[1] })
		now := m.film(id)
		if shown := testcheck.Must(now.placed(&now.Script.Scenes[0], 0))(t); err == nil || !strings.Contains(err.Error(), "a: a take of 73 frames") || now.Revision != before.Revision {
			t.Errorf("a cut %s, from %d to %d of %d frames: %v; the timeline shows %d frames from %d", name, cut[0], cut[1], before.Takes["a"][0].Frames, err, shown.runs, shown.from)
		}
	}
	// A clip is as long as it was measured, whatever an edit says: an edit that says c's clip has 500 frames does not show it to
	// frame 500, and b, of 107 frames and shown from 5 to 65, does not take c's clip of 39.
	if err := m.whole(id, "c", 0, func(take *Take) { take.Frames, take.To = 500, 500 }); err == nil || !strings.Contains(err.Error(), "c: a take of 39 frames") {
		t.Errorf("a take of 39 frames is said to have 500 and shown to frame 500: %v", err)
	}
	short := m.film(id).Takes["c"][0].Clip
	if err := m.whole(id, "b", 0, func(take *Take) { take.Clip = short }); err == nil || !strings.Contains(err.Error(), "b: a take of 39 frames") {
		t.Errorf("a take shown from 5 to 65 is given a clip of 39 frames: %v", err)
	}
	// Both ends of what a take shows go in one edit, as the tab sends them: a take shown from 10 to 40 comes to show 45 to 58.
	// An edit of one end is refused first, since from 45 to 40 a clip shows nothing.
	testcheck.NoError(t, m.whole(id, "a", 0, func(take *Take) { take.From, take.To = 10, 40 }))
	testcheck.NoError(t, m.whole(id, "a", 0, func(take *Take) { take.From, take.To = 45, 58 }))
	if now := m.film(id).Takes["a"][0]; now.From != 45 || now.To != 58 {
		t.Errorf("a take shown from 10 to 40 and then from 45 to 58 is shown from %d to %d", now.From, now.To)
	}
	// A record of before cuts were held to their clips can show a take from 80 to 200 of its 73 frames. It is read as showing
	// the whole take, so that a cut of another shot is taken.
	testcheck.Must(m.Change(context.Background(), id, func(f *Film) error { f.Takes["a"][0].From, f.Takes["a"][0].To = 80, 200; return nil }))(t)
	film = m.film(id)
	if shown := testcheck.Must(film.placed(&film.Script.Scenes[0], 0))(t); shown.from != 0 || shown.runs != 73 {
		t.Errorf("a take of 73 frames that a record shows from 80 to 200 is shown from %d for %d frames", shown.from, shown.runs)
	}
	if err := m.whole(id, "b", 0, func(take *Take) { take.From = 4 }); err != nil {
		t.Errorf("a cut of b is refused for the take of a: %v", err)
	}
	// One that a record gives no frames is measured by the next edit.
	testcheck.Must(m.Change(context.Background(), id, func(f *Film) error { f.Takes["a"][0].Frames = 0; return nil }))(t)
	if err := m.whole(id, "b", 0, func(take *Take) { take.From = 6 }); err != nil || m.film(id).Takes["a"][0].Frames != 73 {
		t.Errorf("a cut of b, with a take of a that has no frames in the record: %v; it has %d frames", err, m.film(id).Takes["a"][0].Frames)
	}
}

func TestAFilmIsPlannedFromItsBook(t *testing.T) {
	t.Parallel()
	m := newServed(t)
	planner := ferryModel(t)
	planner.answers[opening(clipRules)] = slices.Repeat([]string{written}, 40)
	// Both division and staging must describe exactly the shots in
	// each scene. Check the actual schema received over HTTP.
	var sizes [][2]int
	m.looked = func(body string) string {
		var asked struct {
			Temperature *float64
			Penalty     *float64 `json:"presence_penalty"`
			Template    struct {
				Thinking *bool `json:"enable_thinking"`
			} `json:"chat_template_kwargs"`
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
		switch asked.Messages[0].Content {
		case talkRules:
			if asked.Temperature == nil || *asked.Temperature != 0 || asked.Penalty == nil || *asked.Penalty != 0 ||
				asked.Template.Thinking == nil || *asked.Template.Thinking {
				t.Error("speaker labels must allow repetition without sampling")
			}
		case shotRules, stageRules:
			props := asked.Format.JSON.Schema["properties"].(map[string]any)
			shots := props["shots"].(map[string]any)
			low, _ := shots["minItems"].(float64)
			high, _ := shots["maxItems"].(float64)
			sizes = append(sizes, [2]int{int(low), int(high)})
			if asked.Messages[0].Content == shotRules {
				fields := shots["items"].(map[string]any)["properties"].(map[string]any)
				if fields["events"].(map[string]any)["maxItems"] != float64(4) {
					t.Error("a clip has time for four events")
				}
			}
		}
		return testcheck.Must(planner.ask(context.Background(), asked.Messages[0].Content, asked.Messages[1].Content, asked.Format.JSON.Schema))(t)
	}
	film := testcheck.Must(m.Create(context.Background(), Film{Shots: 6, Script: Script{Title: "Ferry", Look: Look{Medium: "ink drawing"}}}, ferry))(t)
	if err := m.run(film.ID, Writing); err == nil || !strings.Contains(err.Error(), "script: Ferry: no model is chosen that writes") {
		t.Errorf("without a model: %v", err)
	}
	write := func(model string) {
		testcheck.Must(m.Change(context.Background(), film.ID, func(f *Film) error { f.Models.Write = model; return nil }))(t)
	}
	write("qwen")
	// Lose the server after attribution. Reopen the saved script and
	// resume layout without consuming a second set of cast or line replies.
	m.refuse = func(_, body string) bool { return strings.Contains(body, opening(shotRules)) }
	if err := m.run(film.ID, Planning); err == nil || !strings.Contains(err.Error(), "layout") {
		t.Fatalf("expected an interrupted layout, got %v", err)
	}
	m.refuse = nil
	raw := m.film(film.ID).Script
	var paragraphs []Paragraph
	var turns []Talk
	for _, sc := range raw.Raw {
		for _, p := range sc.Paragraphs {
			paragraphs = append(paragraphs, Paragraph{p.Number, p.Source})
			turns = append(turns, p.Talk...)
		}
	}
	book := testcheck.Must(ReadBook(ferry))(t)
	if len(raw.Scenes) != 0 || !slices.Equal(paragraphs, slices.Concat(book.Chapters[0].Paragraphs, book.Chapters[1].Paragraphs)) ||
		len(turns) != 3 || turns[0].Who != "tomas" || turns[0].Line != "The bell, it is ringing by itself." {
		t.Fatalf("lost source or changed dialogue before layout: %v, %v", paragraphs, turns)
	}
	// Between the plan and the writing a person takes a shot away. Undo brings it back, and the others stay written.
	testcheck.NoError(t, m.run(film.ID, Planning))
	if !slices.Equal(sizes, [][2]int{{1, 1}, {1, 1}, {3, 3}, {3, 3}, {2, 2}, {2, 2}}) {
		t.Fatalf("shot count limits over HTTP: %v", sizes)
	}
	planned := m.film(film.ID).Script.Scenes[1].Shots
	testcheck.Must(m.Change(context.Background(), film.ID, func(f *Film) error {
		f.Script.Scenes[1].Shots = f.Script.Scenes[1].Shots[:len(planned)-1]
		return nil
	}))(t)
	testcheck.NoError(t, m.run(film.ID, Writing))
	for n, shot := range testcheck.Must(m.history(context.Background(), askHistory{Film: film.ID}))(t).Script.Scenes[1].Shots {
		if shot.ID != planned[n].ID || (shot.Action == "") != (n == len(planned)-1) {
			t.Errorf("with the last of %d shots back, shot %d is %s, and says %q", len(planned), n+1, shot.ID, shot.Action)
		}
	}
	testcheck.NoError(t, m.run(film.ID, Writing))
	film = m.film(film.ID)
	if !reflect.DeepEqual(raw.Raw, film.Script.Raw) {
		t.Error("writing changed the original passage or its speakers")
	}
	shots := 0
	for _, scene := range film.Script.Scenes {
		for n, shot := range scene.Shots {
			shots++
			if shot.Action == "" {
				t.Errorf("shot %d of %s is not written: %+v", n+1, scene.ID, shot)
			}
		}
	}
	write("gemma")
	if shots != 6 || film.Script.Title != "Ferry" || film.Script.Look.Medium != "ink drawing" {
		t.Errorf("%d shots of %q", shots, film.Script.Title)
	}
	if undone := testcheck.Must(m.history(context.Background(), askHistory{Film: film.ID}))(t); undone.Models.Write != "qwen" || !reflect.DeepEqual(undone.Script, film.Script) {
		t.Errorf("with the model that writes it the script was taken back: %+v", undone.Script)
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
		if frames, err := film.clipFrames(scene, 1); want == "" && (err != nil || frames != 124) || want != "" && (err == nil || !strings.Contains(err.Error(), want)) {
			t.Errorf("a line of %.0f seconds: %d frames, %v", seconds, frames, err)
		}
	}
	film.Script.Voices[2].Preset = ""
	made := testcheck.Must(film.voiceRequest(line.voice))(t)
	film.Made["voice/speaker"] = Made{File: first, Asked: testcheck.Must(digest(made))(t), Seconds: 1}
	if asked := testcheck.Must(film.lineRequest(line))(t); asked.As != first || asked.Said != "I have crossed this river before." {
		t.Errorf("a line after a recording that was made for it is asked as %+v", asked)
	}
}

// A drawn take of 100 shots was listed in 2.3 seconds at every step, and the last of 200 that wait named the 199 before it.
func TestALongTakeIsListedShotByShot(t *testing.T) {
	// Serial: AllocsPerRun measures process-wide allocations and changes GOMAXPROCS.
	file := testcheck.Must(artifact.ParseID("file:sha256:" + strings.Repeat("a", 64)))(t)
	long := func(shots int) *Film {
		film := &Film{Script: *crossing(), Made: map[string]Made{}, Takes: map[string][]Take{}, Models: Models{Film: "h3", Draw: "krea", Speak: "drama"}}
		scene := &film.Script.Scenes[0]
		next := scene.Shots[1]
		next.Beats, next.Points, scene.Shots = next.Beats[:1], nil, nil
		for n := range shots {
			next.ID, next.Opens = fmt.Sprintf("s%03d", n), InTake
			if n == 0 {
				next.Opens = ByCut
			}
			scene.Shots = append(scene.Shots, next)
		}
		return film
	}
	waits := testcheck.Must(long(40).Steps(""))(t)
	at := slices.IndexFunc(waits, func(s Step) bool { return s.Name == "s039" })
	if first := waits[slices.IndexFunc(waits, func(s Step) bool { return s.Name == "s000" })]; at < 0 || waits[at].Waits != "it goes on from s000: "+first.Waits {
		t.Fatalf("the last of 40 shots: %+v, and the first %+v", waits[max(at, 0)], first)
	}
	// Counted in allocations, which are the same on every machine.
	cost := func(shots int) float64 {
		film := long(shots)
		scene := &film.Script.Scenes[0]
		for n := range scene.Shots {
			brief := testcheck.Must(film.Script.Brief(scene, n))(t)
			for _, picture := range brief.Pictures {
				film.Made[picture.key()] = Made{File: file}
			}
			for _, voice := range brief.Voices {
				film.Made[voiceKey(voice)] = Made{File: file}
			}
			film.Takes[scene.Shots[n].ID] = []Take{{Clip: file, Asked: testcheck.Must(film.asked(scene, n))(t), Frames: 200, Tail: file, Drift: drift(1)}}
		}
		return testing.AllocsPerRun(1, func() {
			testcheck.Must(film.Steps(""))(t)
			testcheck.Must(film.timeline())(t)
		})
	}
	if few, many := cost(20), cost(40); many > 2.2*few {
		t.Errorf("20 drawn shots of a take are listed with %.0f allocations, and 40 with %.0f", few, many)
	}
}

func TestAReturnToAPlaceUsesItsLastShownClip(t *testing.T) {
	t.Parallel()
	file := func(name string) artifact.ID {
		return testcheck.Must(artifact.IdentifyBytes(artifact.KindFile, []byte(name)))(t)
	}
	f := Film{Script: Script{
		Places: []Place{{ID: "room"}, {ID: "hall"}, {}},
		Scenes: []Scene{
			{ID: "first", Place: "room", Shots: []Shot{{ID: "a"}, {ID: "b"}}},
			{ID: "away", Place: "hall", Shots: []Shot{{ID: "c"}}},
			{ID: "return", Place: "room", Shots: []Shot{{ID: "d"}, {ID: "e", Opens: InTake}, {ID: "f", Opens: ByCut}}},
			{ID: "again", Place: "room", Shots: []Shot{{ID: "g"}}},
			{ID: "unknown", Shots: []Shot{{ID: "h"}}},
			{ID: "unnamed", Shots: []Shot{{ID: "i"}}},
		},
	}}
	f.fill()
	for _, p := range f.Script.Places {
		f.Made[pictureKey+p.ID] = Made{File: file("picture " + p.ID)}
	}
	draw := func(id string, clip artifact.ID) {
		t.Helper()
		sc, n, err := f.Script.Shot(id)
		testcheck.NoError(t, err)
		take := Take{Clip: clip, Asked: testcheck.Must(f.asked(sc, n))(t), Frames: 100, Tail: file(id + " tail"), Drift: drift(1)}
		f.Takes[id] = append(f.Takes[id], take)
	}
	check := func(id string, want artifact.ID) {
		t.Helper()
		sc, n, err := f.Script.Shot(id)
		testcheck.NoError(t, err)
		request := testcheck.Must(f.shotRequest(sc, n))(t)
		data := testcheck.Must(json.Marshal(request))(t)
		var fields map[string]json.RawMessage
		testcheck.NoError(t, json.Unmarshal(data, &fields))
		got, sent := fields["location_reference"]
		if sent != want.Valid() || sent && string(got) != fmt.Sprintf("%q", want) {
			t.Fatalf("shot %s sent location_reference %s, want %s", id, got, want)
		}
	}
	none := artifact.ID{}
	check("d", none)
	draw("a", file("a"))
	draw("b", file("chosen"))
	draw("b", file("newer"))
	f.Keep["b"] = file("chosen").String()
	draw("c", file("c"))
	check("a", none)
	check("c", none)
	check("d", file("chosen"))
	draw("d", file("d"))
	check("e", none)
	check("f", none)
	draw("e", file("e"))
	check("g", none)
	draw("f", none)
	check("g", none)
	delete(f.Takes, "f")
	draw("f", file("f"))
	check("g", file("f"))
	draw("h", file("h"))
	check("i", none)

	delete(f.Keep, "b")
	check("d", file("newer"))
	if _, err := f.shows(&f.Script.Scenes[2], 0); err == nil {
		t.Fatal("the return still shows a take made from the replaced clip")
	}
	f.Script.Scenes[2].Shots[2].Action = "The door closes."
	check("g", none)
}

// A take of three shots: each is drawn from the end of the one before it, and all are held to the colours of the first.
func TestAShotGoesOnFromTheTakeBeforeIt(t *testing.T) {
	t.Parallel()
	m := newServed(t)
	film := river()
	shots := slices.Concat(film.Script.Scenes[0].Shots, film.Script.Scenes[1].Shots)
	shots[1].Opens, shots[2].Opens = InTake, InTake
	film.Script.Scenes = []Scene{{ID: "sc1", Chapter: 1, Place: "jetty", Shots: shots}}
	id := m.create(film).ID
	for again, held := int64(0), limitsNow().HeldFrames.count(); again < 2; again++ {
		// Another take of the first shot has both that go on from it drawn again.
		testcheck.Must(m.Change(t.Context(), id, func(f *Film) error { f.Again[shots[0].ID] = again; return nil }))(t)
		testcheck.NoError(t, m.run(id, Cutting))
		now := m.film(id)
		if len(m.filmed) != len(shots) {
			t.Fatalf("time %d: %d shots were drawn", again, len(m.filmed))
		}
		var before *Take
		for n, asked := range m.filmed {
			takes := now.Takes[shots[n].ID]
			take, parts := &takes[len(takes)-1], testcheck.Must(now.timeline())(t)
			placed := parts[0].shots[n]
			// Only the second shot has a recorded line, six words with quiet on both sides.
			minimum := shots[n].Seconds
			if n == 1 {
				l := limitsNow()
				minimum = max(minimum, 6/l.NarratedWordsPerSecond.Value+l.SecondsBeforeLine.Value+l.SecondsAfterLines.Value)
			}
			if !asked.PlatosKey || asked.SaveTail != (n+1 < len(shots)) || take.Tail.Valid() != asked.SaveTail || asked.SaveTail && !slices.Contains(now.files(), take.Tail) || !reflect.DeepEqual(take.Drift, drift(m.filmed[0].Seed)) && asked.SaveTail {
				t.Errorf("shot %d is asked as %+v, and its take keeps %+v", n+1, asked, take)
			}
			switch {
			case before == nil:
				if asked.Mode != "t2v" || placed.from != 0 {
					t.Errorf("the first shot is asked as %+v, and shown from frame %d", asked, placed.from)
				}
			case asked.Mode != "continue" || asked.Tail != before.Tail || asked.Overlap != held || !reflect.DeepEqual(asked.Drift, before.Drift):
				t.Errorf("shot %d is asked as %+v after %+v", n+1, asked, before)
			case placed.clip != take.Clip || placed.from != held || placed.runs != asked.Frames-held || float64(placed.runs) < minimum*limitsNow().FramesPerSecond.Value:
				t.Errorf("shot %d of %d frames is shown from %d for %d", n+1, asked.Frames, placed.from, placed.runs)
			}
			before = take
		}
	}
	// Where a fault has a shot drawn again, that is settled before the next goes on from it: none is drawn for nothing.
	film.Models.Look, film.Retakes = "eyes", 1
	answers := []string{`{"faults":[{"kind":"doubled","frame":2,"what":"two boys."}]}`}
	m.looked = func(string) string {
		answer := `{"faults":[]}`
		if len(answers) > 0 {
			answer, answers = answers[0], answers[1:]
		}
		return answer
	}
	again := m.create(film).ID
	if testcheck.NoError(t, m.run(again, Checking)); len(m.filmed) != len(shots)+1 || len(m.film(again).Takes[shots[0].ID]) != 2 {
		t.Errorf("with one fault in the first of %d shots, %d were drawn", len(shots), len(m.filmed))
	}
	// A clip that a person gave keeps no end: the shot that goes on from it says so.
	own := m.keep(clip(t, 30, 5, 0), "video/mp4")
	testcheck.Must(m.Change(t.Context(), id, func(f *Film) error {
		f.Takes[shots[0].ID] = append(f.Takes[shots[0].ID], Take{Clip: own, Frames: 30})
		f.Keep[shots[0].ID] = own.String()
		return nil
	}))(t)
	if err := m.run(id, Filming); err == nil || !strings.Contains(err.Error(), "it goes on from "+shots[0].ID+": the take that was chosen of it kept no end") || len(m.filmed) != 0 {
		t.Errorf("after a person's own clip %d shots were drawn: %v", len(m.filmed), err)
	}
}

// A book run used to skip a failed writing step and spend the rest of
// its time making pictures and recordings for an unfinished script.
func TestBookScriptBeforeMedia(t *testing.T) {
	t.Parallel()
	text := testcheck.Must(bookText.ContentBytes([]byte(ferry)))(t)
	f := Film{Book: text.Descriptor.ID, Script: *crossing(), Models: Models{Film: "h3", Draw: "krea", Speak: "drama"}}
	last := &f.Script.Scenes[0].Shots[2]
	last.Action = ""
	check := func(stage string) {
		t.Helper()
		steps := testcheck.Must(f.Steps(""))(t)
		if len(steps) != 1 || steps[0].Stage != stage || steps[0].Name != last.ID || steps[0].Waits == "" {
			t.Fatalf("expected only %s for %s, got %d steps: %+v", stage, last.ID, len(steps), steps[:min(2, len(steps))])
		}
	}
	check(Writing)
	f.Models.Write = "qwen"
	if steps := testcheck.Must(f.Steps(""))(t); len(steps) != 1 || steps[0].Stage != Writing || steps[0].Waits != "" {
		t.Fatal("writing cannot resume on its own")
	}
	last.Action = "Tomas stands up."
	last.Beats[0].Who = "absent"
	check(Writing)
	last.Beats[0].Who = "tomas"
	if steps := testcheck.Must(f.Steps(""))(t); len(steps) == 0 || steps[0].Stage != Drawing {
		t.Fatal("a corrected script cannot proceed to pictures")
	}
}

// A choice changes only the requests that actually consume the new take.
// Check the preview against the real planner, including its saved alternatives.
func TestStudioTakeDependencyScope(t *testing.T) {
	t.Parallel()
	m := newServed(t)
	f := river()
	shots := slices.Concat(f.Script.Scenes[0].Shots, f.Script.Scenes[1].Shots)
	shots[1].Opens, shots[2].Opens = InTake, InTake
	cut := shots[2]
	cut.ID, cut.Opens = "d", ByCut
	f.Script.Scenes = []Scene{{ID: "first", Chapter: 1, Place: "jetty", Shots: shots}, {ID: "return", Chapter: 2, Place: "jetty", Shots: []Shot{cut}}}
	id := m.create(f).ID
	testcheck.NoError(t, m.run(id, Filming))
	now := m.film(id)
	// Export settings alone must never ask for a replacement shot.
	testcheck.NoError(t, m.edit(id, []string{"titles"}, "null", "true"))
	testcheck.NoError(t, m.run(id, Filming))
	if len(m.asked) != 0 {
		t.Fatalf("title-only edit ran %v", m.asked)
	}
	original := now.Takes["b"][0]
	alt := original
	alt.Clip = m.keep([]byte("another clip"), media.MP4MediaType)
	alt.Tail = m.keep([]byte("another tail"), "application/octet-stream")
	alt.Seed++
	now = testcheck.Must(m.Change(t.Context(), id, func(f *Film) error {
		f.Takes["b"] = append(f.Takes["b"], alt)
		return nil
	}))(t)
	m.asked = nil
	preview := func(f *Film, clip artifact.ID) string {
		t.Helper()
		return testcheck.Must(m.do("film", map[string]any{"film": id, "choice": map[string]any{"revision": f.Revision, "shot": "b", "clip": clip}}))(t)
	}
	change := preview(now, alt.Clip)
	if !strings.Contains(change, `"redraw":["c","d"]`) || !strings.Contains(change, "location") || !strings.Contains(change, "continuation") || !strings.Contains(change, `"joins":["a → b","b → c","c → d"]`) {
		t.Fatal(change)
	}
	if m.film(id).Revision != now.Revision || len(m.asked) != 0 {
		t.Fatal("preview changed the film or called a model")
	}
	now.Keep["b"] = alt.Clip.String()
	var redraw []string
	for _, step := range testcheck.Must(now.Steps(""))(t) {
		if step.Stage == Filming {
			redraw = append(redraw, step.Name)
		}
	}
	if !slices.Equal(redraw, []string{"c", "d"}) {
		t.Fatalf("planner disagrees: %v", redraw)
	}
	// An independent ending breaks the chain. Only a join changes there.
	now = testcheck.Must(m.Change(t.Context(), id, func(f *Film) error {
		f.Script.Scenes[0].Shots = append(f.Script.Scenes[0].Shots, cut)
		f.Script.Scenes = f.Script.Scenes[:1]
		return nil
	}))(t)
	if impact := preview(now, alt.Clip); !strings.Contains(impact, `"redraw":["c"]`) {
		t.Fatal(impact)
	}
	now = testcheck.Must(m.Change(t.Context(), id, func(f *Film) error {
		f.Keep["b"] = alt.Clip.String()
		return nil
	}))(t)
	if restored := preview(now, original.Clip); strings.Contains(restored, `"redraw"`) || !strings.Contains(restored, `"reuse":["b","c"]`) || len(m.asked) != 0 {
		t.Fatal(restored)
	}
}

func TestStudioSelectiveRefinement(t *testing.T) {
	t.Parallel()
	m := newServed(t)
	ctx := t.Context()
	f := river()
	f.Script.Scenes = f.Script.Scenes[1:]
	id := m.create(f).ID
	r := videoRequest("h3")
	r.Preset, r.Seed, r.Prompt, r.Frames = "draft", 19, "The ferry crosses.", limitsNow().ShortestClipFrames.count()
	draft := Take{Inputs: &r, Seed: r.Seed, Frames: r.Frames, Prompt: r.Prompt, From: 2, To: r.Frames - 1,
		Clip: m.keep(clip(t, r.Frames, 5, 0), media.MP4MediaType)}
	const shot = "c"
	testcheck.Must(m.Change(ctx, id, func(f *Film) error {
		f.Takes[shot] = []Take{draft}
		f.Keep[shot] = draft.Clip.String()
		return nil
	}))(t)
	refine := func() string {
		t.Helper()
		branch := map[string]any{"refine": true, "take": 1, "revision": m.film(id).Revision}
		testcheck.Must(m.do("make", map[string]any{"film": id, "shot": shot, "branch": branch}))(t)
		m.making.Wait()
		p, _ := m.progress(id, 0)
		return p.Left
	}
	m.refuse = func(path, body string) bool { return path == "/v1/videos/generations" }
	if refine() == "" || len(m.film(id).Takes[shot]) != 1 || m.film(id).kept(shot).Clip != draft.Clip {
		t.Fatal("a failed final replaced the selected draft")
	}
	m.refuse = nil
	if failed := refine(); failed != "" {
		t.Fatal(failed)
	}
	now := m.film(id)
	takes := now.Takes[shot]
	if len(takes) != 2 || now.kept(shot).Clip != draft.Clip || !reflect.DeepEqual(takes[0], draft) {
		t.Fatalf("lost the draft: %+v", takes)
	}
	final := takes[1]
	want := r
	want.Preset, want.SaveTail = "final", true
	if !reflect.DeepEqual(*final.Inputs, want) || final.Parent != draft.Clip || final.From != draft.From || final.To != draft.To || !final.Tail.Valid() || final.Clip == draft.Clip {
		t.Fatalf("refinement changed prepared inputs or lost the cut: %+v %+v", final, final.Inputs)
	}
	now = testcheck.Must(m.Change(ctx, id, func(f *Film) error {
		f.Keep[shot] = final.Clip.String()
		f.Script.Scenes[0].Shots[0].Readable = []string{"Last ferry"}
		return nil
	}))(t)
	m.asked = nil
	if failed := refine(); failed != "" || len(m.asked) != 0 || len(m.film(id).Takes[shot]) != 2 {
		t.Fatalf("reopened final after caption edit ran %v: %s", m.asked, failed)
	}
	parts := testcheck.Must(now.timeline())(t)
	if parts[0].runs != draft.To-draft.From || parts[0].shots[0].from != draft.From || parts[0].shots[0].clip != final.Clip {
		t.Fatal("the timeline moved the selected take")
	}
	export := func() []byte {
		t.Helper()
		cut := testcheck.Must(m.cut(ctx, now, parts))(t)
		return testcheck.Must(os.ReadFile(filepath.Join(m.Folder, id, cut.Film)))(t)
	}
	first := export()
	if !bytes.Equal(first, export()) || testcheck.Must(media.DecodeMP4Shape(first))(t).Frames != draft.To-draft.From {
		t.Fatal("resuming the export changed the movie or its duration")
	}
}

func TestTakeFindingsByShot(t *testing.T) {
	t.Parallel()
	s := crossing()
	s.Scenes[0].Shots[0].Opening.Size = "wide"
	s.Scenes[0].Shots[0].Closing.Size = "close"
	f := Film{Script: *s, asks: map[string]ask{"a": {digest: "first"}, "b": {digest: "second"}}, Takes: map[string][]Take{
		"a": {{Asked: "first", Checked: []string{"look"}, Found: []Finding{{Code: "look_person"}, {Code: "look_person"}}, Inputs: &shotRequest{Pictures: []reference{{Role: "place"}}}},
			{Asked: "first", Checked: []string{"look"}}, {Asked: "first", Checked: []string{"frames"}}, {Asked: "old"}},
		"b":       {{Asked: "second", Checked: []string{"look"}, Found: []Finding{{Code: "look_place"}}}},
		"removed": {{Checked: []string{"listen"}, Found: []Finding{{Code: "words"}}}},
	}}
	for shot, takes := range f.Takes {
		for i := range takes {
			takes[i].Clip = testcheck.Must(artifact.IdentifyBytes(artifact.KindFile, []byte(fmt.Sprintf("%s/%d", shot, i))))(t)
		}
	}
	before := testcheck.Must(json.Marshal(f))(t)
	report := f.takeReport()
	cuts := report.Groups["transition"]["cut"]
	if len(report.Takes) != 6 || cuts == nil || cuts.Takes != 3 || cuts.Codes["look_person"] != (faultCount{Findings: 2, Affected: 1, Checked: 2}) || cuts.Codes["look_clothes"] != (faultCount{Checked: 2}) {
		t.Fatalf("wrong checked or affected counts: %+v", cuts)
	}
	if report.Groups["size"]["close"].Codes["look_place"].Affected != 1 || report.Groups["transition"]["continuation"].Takes != 1 || report.Groups["size"]["unknown"].Takes != 2 || report.Groups["picture_count"]["1"].Takes != 1 || !bytes.Equal(before, testcheck.Must(json.Marshal(f))(t)) {
		t.Fatal("lost source grouping, attributed a stale take or changed the film")
	}
	m := newServed(t)
	saved := m.create(river())
	op := testcheck.Must(OperationNamed("film"))(t)
	got := testcheck.Must(op.Do(t.Context(), m.Studio, []byte(fmt.Sprintf(`{"film":%q,"faults":true}`, saved.ID))))(t)
	if !op.Reads || got.(TakeReport).Film != saved.ID || m.film(saved.ID).Revision != saved.Revision {
		t.Fatal("faults must only read the saved film")
	}
}

type filmTransfer interface {
	ExportBundle(context.Context, string, io.Writer) error
	ImportBundle(context.Context, *zip.Reader) (Saved, error)
}

func portableStudio(t *testing.T) (*Studio, filmTransfer) {
	t.Helper()
	roots, db := overgodbtest.DataRoot(t)
	st := &Studio{Store: db, Folder: roots.Films()}
	transfer, ok := any(st).(filmTransfer)
	if !ok {
		t.Fatal("BookStudio cannot move a film between stores")
	}
	return st, transfer
}

func TestFilmBundleRestoresHistoryAndAnalysis(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	source, out := portableStudio(t)
	target, in := portableStudio(t)
	voice := testcheck.Must(source.keepFile(ctx, []byte("voice"), media.WAVMediaType))(t)
	old := testcheck.Must(source.keepFile(ctx, []byte("earlier"), media.MP4MediaType))(t)
	clip := testcheck.Must(source.keepFile(ctx, []byte("chosen"), media.MP4MediaType))(t)
	other := testcheck.Must(source.keepFile(ctx, []byte("another project"), media.MP4MediaType))(t)
	profile := testcheck.Must(artifact.IdentifyBytes(artifact.KindProfile, []byte("wav")))(t)
	turns := recipecontract.SpeechTurns{Source: recipecontract.AudioReference{Audio: voice, Profile: profile},
		Turns: []recipecontract.SpeechTurn{{Speaker: "A", Span: recipecontract.SampleSpan{End: 8}, Confidence: 1}}}
	child := testcheck.Must(artifact.JSONContent(speechactivity.SpeechTurnsContract(), turns))(t)
	activity := recipecontract.ActivitySegments{Source: turns.Source, Segments: []recipecontract.ActivitySegment{{Span: recipecontract.SampleSpan{Start: 1, End: 6}, Confidence: .75}}}
	detection := testcheck.Must(artifact.JSONContent(artifact.DocumentContract{Kind: artifact.KindOutput, MediaType: artifact.JSONMediaType, Schema: "overgo/audio-activity/v1"}, activity))(t)
	testcheck.Must(artifact.Publish(ctx, source.Store, artifact.Batch{Key: "turns", Contents: []artifact.Content{child, detection},
		Lineage: append(artifact.DependencyLineage(child.Descriptor.ID, voice), artifact.DependencyLineage(detection.Descriptor.ID, voice)...)}))(t)

	f := river()
	f.Made = map[string]Made{"old": {File: old}}
	id := testcheck.Must(source.Create(ctx, f, "the book"))(t).ID
	// A run before the first edit is unreachable through the undo links.
	_, first, err := source.read(ctx, id)
	testcheck.NoError(t, err)
	testcheck.NoError(t, source.record(ctx, id, func(f *Film) error {
		delete(f.Made, "old")
		f.Takes["a"] = []Take{{Clip: clip, Asked: "original", Frames: 12, Inputs: &shotRequest{Voices: []reference{{SHA256: voice.DigestHex()}}}}}
		return nil
	}))
	testcheck.Must(source.Change(ctx, id, func(f *Film) error {
		f.Keep["a"] = clip.String()
		return nil
	}))(t)
	testcheck.Must(source.Change(ctx, id, func(f *Film) error {
		f.Retakes++
		return nil
	}))(t)
	testcheck.Must(source.history(ctx, askHistory{Film: id}))(t)
	home := filepath.Join(source.Folder, id)
	testcheck.NoError(t, os.MkdirAll(home, folderMode))
	for name, data := range map[string]string{"picture.mp4": "the film", "words.srt": "the words"} {
		testcheck.NoError(t, os.WriteFile(filepath.Join(home, name), []byte(data), 0600))
	}
	testcheck.NoError(t, source.record(ctx, id, func(f *Film) error {
		f.Cut = &Cut{Film: "picture.mp4", Subtitles: "words.srt", Bytes: int64(len("the film"))}
		return nil
	}))
	want, head, err := source.read(ctx, id)
	testcheck.NoError(t, err)
	var buf bytes.Buffer
	testcheck.NoError(t, out.ExportBundle(ctx, id, &buf))
	open := func(raw []byte) *zip.Reader {
		return testcheck.Must(zip.NewReader(bytes.NewReader(raw), int64(len(raw))))(t)
	}
	archive := open(buf.Bytes())
	members := map[string]int{}
	for _, file := range archive.File {
		r := testcheck.Must(file.Open())(t)
		members[string(testcheck.Must(io.ReadAll(r))(t))]++
		testcheck.NoError(t, r.Close())
	}
	if members["voice"] != 1 || members["chosen"] != 1 || members["earlier"] != 1 || members["another project"] != 0 {
		t.Fatal("media missing, duplicated or unrelated")
	}
	for _, fault := range []string{"missing", "corrupt", "duplicate", "escape", "analysis", "cut", "unlisted"} {
		t.Run(fault, func(t *testing.T) {
			var bad bytes.Buffer
			z := zip.NewWriter(&bad)
			testcheck.NoError(t, z.SetComment(archive.Comment))
			for _, file := range archive.File {
				r := testcheck.Must(file.Open())(t)
				data := testcheck.Must(io.ReadAll(r))(t)
				testcheck.NoError(t, r.Close())
				name := file.Name
				if fault == "analysis" && bytes.Equal(data, child.Data) || fault == "cut" && string(data) == "the words" {
					continue
				}
				// Even a self-consistent new index cannot drop a file
				// named only by a saved take's reference digest.
				if fault == "unlisted" && strings.HasSuffix(archive.Comment, "/"+name) {
					var index map[string]json.RawMessage
					testcheck.NoError(t, json.Unmarshal(data, &index))
					var files []artifact.Descriptor
					testcheck.NoError(t, json.Unmarshal(index["files"], &files))
					index["files"] = testcheck.Must(json.Marshal(slices.DeleteFunc(files, func(d artifact.Descriptor) bool { return d.ID == voice })))(t)
					data = testcheck.Must(json.Marshal(index))(t)
					name = testcheck.Must(artifact.IdentifyBytes(artifact.KindCheckpoint, data))(t).DigestHex()
					testcheck.NoError(t, z.SetComment(strings.TrimSuffix(archive.Comment, file.Name)+name))
				}
				if string(data) == "voice" {
					switch fault {
					case "missing", "unlisted":
						continue
					case "corrupt":
						data[0]++
					case "duplicate":
						testcheck.NoError(t, z.Copy(file))
					case "escape":
						name = "../voice"
					}
				}
				w := testcheck.Must(z.CreateHeader(&zip.FileHeader{Name: name, Method: file.Method}))(t)
				testcheck.Must(w.Write(data))(t)
			}
			testcheck.NoError(t, z.Close())
			if _, err := in.ImportBundle(ctx, open(bad.Bytes())); err == nil {
				t.Fatal("accepted damaged archive")
			}
			if _, seq := target.Store.Head(); seq != 0 || testcheck.Must(target.Store.HasContent(ctx, old))(t) {
				t.Fatal("failed import published part of the film")
			}
		})
	}
	for range 2 {
		got := testcheck.Must(in.ImportBundle(ctx, archive))(t)
		if _, seq := target.Store.Head(); seq != 1 || got != (Saved{Film: id, Revision: want.Revision}) {
			t.Fatalf("import %+v, store sequence %d", got, seq)
		}
	}
	got, at, err := target.read(ctx, id)
	testcheck.NoError(t, err)
	if at != head || !reflect.DeepEqual(got, want) || got.kept("a") == nil || got.kept("a").Asked != "original" {
		t.Fatal("approval, inputs or revision changed")
	}
	for _, file := range []artifact.ID{first, old, clip, voice, want.Book} {
		testcheck.Must(artifact.RequireTypedContent(ctx, target.Store, file))(t)
	}
	if testcheck.Must(target.Store.HasContent(ctx, other))(t) {
		t.Fatal("copied unrelated file")
	}
	runs, spans, err := speechactivity.SavedAnalysis(ctx, target.Store, voice, 8)
	testcheck.NoError(t, err)
	if len(runs) != 1 || !slices.Equal(runs[0], turns.Turns) || !slices.Equal(spans, activity.Segments) {
		t.Fatal("lost saved turns or activity")
	}
	for part, data := range map[string]string{"film": "the film", "subtitles": "the words"} {
		var restored string
		testcheck.NoError(t, target.Give(ctx, id, part, nil, func(path string) { restored = string(testcheck.Must(os.ReadFile(path))(t)) }))
		if restored != data {
			t.Fatalf("%s restored as %q", part, restored)
		}
	}
	var copy bytes.Buffer
	testcheck.NoError(t, in.ExportBundle(ctx, id, &copy))
	if !bytes.Equal(buf.Bytes(), copy.Bytes()) {
		t.Fatal("re-export changed a document, its history or output")
	}
	redone := testcheck.Must(target.history(ctx, askHistory{Film: id, Redo: true}))(t)
	if redone.Retakes != 1 || redone.kept("a") == nil {
		t.Fatal("redo changed the approval")
	}
	if _, err := in.ImportBundle(ctx, archive); err == nil {
		t.Fatal("replaced a local edit")
	}
	testcheck.Must(target.history(ctx, askHistory{Film: id}))(t)
	if before := testcheck.Must(target.history(ctx, askHistory{Film: id}))(t); before.kept("a") != nil {
		t.Fatal("undo left the approval on another revision")
	}
}
