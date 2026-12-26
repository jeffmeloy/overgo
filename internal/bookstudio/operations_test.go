package bookstudio

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"

	"overgo/internal/media"
	"overgo/internal/testcheck"
)

// do asks for an operation as the server does, and gives its answer as JSON.
func (m *served) do(name string, asked any) (string, error) {
	operation := testcheck.Must(OperationNamed(name))(m.t)
	answer, err := operation.Do(context.Background(), m.Studio, testcheck.Must(json.Marshal(asked))(m.t))
	return string(testcheck.Must(json.Marshal(answer))(m.t)), err
}

// edit changes a part of a film from what a caller believes it is.
func (m *served) edit(film string, at []string, was, to string) error {
	_, err := m.do("edit", Edit{Film: film, At: at, Was: json.RawMessage(was), To: json.RawMessage(to)})
	return err
}

// whole changes one of a shot's takes in one edit, from what the film holds of it.
func (m *served) whole(film, shot string, n int, change func(*Take)) error {
	was := m.film(film).Takes[shot][n]
	to := was
	change(&to)
	return m.edit(film, []string{"takes", shot, was.Clip.String()}, string(testcheck.Must(json.Marshal(was))(m.t)), string(testcheck.Must(json.Marshal(to))(m.t)))
}

func TestAChangeIsMadeFromWhatThePartWas(t *testing.T) {
	t.Parallel()
	m := newServed(t)
	id := m.create(river()).ID
	action := []string{"script", "scenes", "sc1", "shots", "a", "action"}
	was := testcheck.Must(m.do("film", askPart{Film: id, At: action}))(t)
	testcheck.NoError(t, m.edit(id, action, was, `"Ines puts the lantern down."`))
	if err := m.edit(id, action, was, `"Ines lifts the lantern."`); !errors.Is(err, ErrChanged) {
		t.Errorf("a change was made over another: %v", err)
	}
	// Something else in the same shot is still what it was, and so is what a record leaves out.
	testcheck.NoError(t, m.edit(id, []string{"script", "scenes", "sc1", "shots", "a", "source"}, `null`, `"2-3"`))
	testcheck.NoError(t, m.edit(id, []string{"script", "scenes", "sc1", "shots", "a", "beats", "0", "tone"}, `""`, `"hoarse"`))
	testcheck.NoError(t, m.edit(id, []string{"keep", "a"}, `null`, `"chosen"`))
	testcheck.NoError(t, m.edit(id, []string{"keep", "a"}, `"chosen"`, `null`))
	film := m.film(id)
	if shot := film.Script.Scenes[0].Shots[0]; shot.Action != "Ines puts the lantern down." || shot.Source != "2-3" || shot.Beats[0].Tone != "hoarse" || len(film.Keep) != 0 {
		t.Errorf("after the changes: %+v, kept %v", shot, film.Keep)
	}
	shot := testcheck.Must(m.do("film", askPart{Film: id, At: []string{"script", "scenes", "sc1", "shots", "b"}}))(t)
	for name, wrong := range map[string]Edit{
		"no part":        {At: nil, Was: []byte(`null`), To: []byte(`1`)},
		"made at one of": {At: []string{"revision"}, Was: []byte(`1`), To: []byte(`9`)},
		`no "x"`:         {At: []string{"script", "scenes", "x", "title"}, Was: []byte(`null`), To: []byte(`"X"`)},
		"unknown field":  {At: []string{"script", "weather"}, Was: []byte(`null`), To: []byte(`"rain"`)},
		`two of the ID`:  {At: []string{"script", "scenes", "sc1", "shots", "a"}, Was: []byte(testcheck.Must(m.do("film", askPart{Film: id, At: action[:5]}))(t)), To: []byte(shot)},
		"cannot be the":  {At: []string{"script", "scenes", "sc1", "shots", "a", "id"}, Was: []byte(`"a"`), To: []byte(`"../a"`)},
	} {
		wrong.Film = id
		if _, err := m.do("edit", wrong); err == nil || name != "no part" && !strings.Contains(err.Error(), name) {
			t.Errorf("%s: %v", name, err)
		}
	}
	if now := m.film(id); now.Revision != film.Revision {
		t.Error("a refused change was kept")
	}
	testcheck.Must(m.do("undo", askHistory{Film: id}))(t)
	if now := m.film(id); now.Keep["a"] != "chosen" {
		t.Errorf("with the last change taken back the film keeps %v of a, want the one chosen before it", now.Keep)
	}
	testcheck.Must(m.do("undo", askHistory{Film: id}))(t)
	if now := m.film(id); now.Script.Scenes[0].Shots[0].Beats[0].Tone != "hoarse" || len(now.Keep) != 0 {
		t.Errorf("after two changes were taken back: %+v", now.Script.Scenes[0].Shots[0].Beats[0])
	}
	for _, want := range []string{"chosen", ""} {
		testcheck.Must(m.do("undo", askHistory{Film: id, Revision: m.film(id).Revision, Redo: true}))(t)
		if got := m.film(id).Keep["a"]; got != want {
			t.Fatalf("redo kept %q, want %q", got, want)
		}
	}
	testcheck.Must(m.history(t.Context(), askHistory{Film: id}))(t)
	testcheck.NoError(t, m.edit(id, []string{"keep", "a"}, `"chosen"`, `"another"`))
	if _, err := m.do("undo", askHistory{Film: id, Redo: true}); err == nil || m.film(id).Keep["a"] != "another" {
		t.Fatal("redo crossed a new choice")
	}
}

func TestAPersonGivesTheirOwnFiles(t *testing.T) {
	t.Parallel()
	m := newServed(t)
	id := m.create(river()).ID
	given := func(data []byte, mediaType string) string {
		return `{"file":"` + m.keep(data, mediaType).String() + `"}`
	}
	recording := given(testcheck.Must(media.EncodeWAVPCM16(tone(1.5), 44100))(t), "audio/wav")
	testcheck.NoError(t, m.edit(id, []string{"made", "line/b/2"}, `null`, recording))
	if made := m.film(id).Made["line/b/2"]; !made.given() || made.Seconds != 1.5 {
		t.Errorf("the line is %+v", made)
	}
	// It runs as long as it does, whatever is said beside it.
	made := testcheck.Must(json.Marshal(m.film(id).Made["line/b/2"]))(t)
	testcheck.NoError(t, m.edit(id, []string{"made", "line/b/2"}, string(made), strings.Replace(recording, "}", `,"seconds":1e300}`, 1)))
	testcheck.NoError(t, m.edit(id, []string{"made", "line/b/2", "seconds"}, `1.5`, `4`))
	if made := m.film(id).Made["line/b/2"]; made.Seconds != 1.5 {
		t.Errorf("a recording of 1.5 seconds that is said to run longer is %+v", made)
	}
	for at, file := range map[string]string{"picture/jetty": recording, "voice/ines": given([]byte("a photograph"), "image/png")} {
		if err := m.edit(id, []string{"made", at}, `null`, file); err == nil {
			t.Errorf("%s was given another kind of file", at)
		}
	}
	// A clip of their own is as long as its picture at the film's rate, and has a sound for the film to mix, also where its own
	// ends before the picture does.
	folder := t.TempDir()
	clip := func(sound ...string) string {
		args := slices.Concat([]string{"-f", "lavfi", "-i", "testsrc=s=64x36:r=12:d=2.5"}, sound, []string{"-pix_fmt", "yuv420p", "own.mp4"})
		testcheck.Must(ffmpeg(t.Context(), folder, args...))(t)
		return m.keep(testcheck.Must(os.ReadFile(filepath.Join(folder, "own.mp4")))(t), "video/mp4").String()
	}
	short := clip("-f", "lavfi", "-i", "sine=r=48000:d=1", "-c:a", "aac")
	testcheck.NoError(t, m.edit(id, []string{"takes", "b"}, `null`, `[{"clip":"`+short+`"}]`))
	if frames := m.film(id).Takes["b"][0].Frames; frames != 60 {
		t.Errorf("a clip of 60 frames whose sound ends after 24 is taken in with %d", frames)
	}
	testcheck.NoError(t, m.edit(id, []string{"takes", "b"}, string(testcheck.Must(json.Marshal(m.film(id).Takes["b"]))(t)), `null`))
	own := clip("-an")
	if err := m.edit(id, []string{"takes", "c"}, `null`, "["+strings.Replace(recording, "file", "clip", 1)+"]"); err == nil {
		t.Error("a recording was taken for a clip")
	}
	// Where a clip may be cut is known once it is measured: it is given unmeasured.
	if err := m.edit(id, []string{"takes", "c"}, `null`, `[{"clip":"`+own+`","to":61}]`); err == nil || !strings.Contains(err.Error(), "c: a take of 60 frames") {
		t.Errorf("a clip of 60 frames is given as shown to frame 61: %v", err)
	}
	testcheck.NoError(t, m.edit(id, []string{"takes", "c"}, `null`, `[{"clip":"`+own+`"}]`))
	take := m.film(id).Takes["c"][0]
	// Given again without its length, it is as long as it was measured.
	if err := m.edit(id, []string{"takes", "c"}, string(testcheck.Must(json.Marshal([]Take{take}))(t)), `[{"clip":"`+take.Clip.String()+`"}]`); err != nil || m.film(id).Takes["c"][0].Frames != 60 {
		t.Errorf("a clip of 60 frames that the shot has is given again by its ID alone: %v; it has %d frames", err, m.film(id).Takes["c"][0].Frames)
	}
	testcheck.NoError(t, m.edit(id, []string{"takes", "c", take.Clip.String(), "from"}, `null`, `4`))
	testcheck.NoError(t, m.edit(id, []string{"keep", "c"}, `null`, `"`+take.Clip.String()+`"`))
	testcheck.NoError(t, m.run(id, ""))
	if film := m.film(id); film.Cut == nil || take.Frames != 60 || film.Takes["c"][0].Clip != take.Clip || film.Takes["c"][0].From != 4 || len(film.Takes["c"]) != 1 {
		t.Errorf("their clip is %+v, in the film %+v", take, film.Takes["c"])
	}
}

// breaks is a way to the models that breaks where it is taken, as a fault of this program would.
type breaks struct{}

func (breaks) RoundTrip(*http.Request) (*http.Response, error) {
	var shots []Shot
	return nil, errors.New(shots[len(shots)].ID)
}

// A panic in a run used to end the server, with every request it held.
func TestARunThatBreaksEndsWithItsReason(t *testing.T) {
	t.Parallel()
	m := newServed(t)
	id, client := m.create(river()).ID, m.Client
	m.Client = &http.Client{Transport: breaks{}}
	ended := func() Progress {
		testcheck.Must(m.do("make", askMake{Film: id, Shot: "a", Until: Filming}))(t)
		now := Progress{Running: true}
		for now.Running {
			now = testcheck.Must(m.Progress(context.Background(), id, now.Lines))(t)
		}
		return now
	}
	if now := ended(); now.Lines != 1 || !strings.Contains(now.Left, "it broke, which is a fault of BookStudio: runtime error: index out of range") {
		t.Errorf("the run said %d lines and left %q", now.Lines, now.Left)
	}
	// Nothing of it is left running or held: the film can be changed, and the next run makes it.
	testcheck.Must(m.Change(context.Background(), id, func(f *Film) error { f.Script.Scenes[0].Shots[0].Light = "dusk"; return nil }))(t)
	m.Client = client
	if now := ended(); now.Left != "" || len(m.film(id).Takes["a"]) != 1 {
		t.Errorf("the next run left %q, and a has %d takes", now.Left, len(m.film(id).Takes["a"]))
	}
}

// Undo takes back what a change did to a list, entry by entry, and what came into the list since then stays.
func TestAListIsTakenBackByItsEntries(t *testing.T) {
	t.Parallel()
	for name, list := range map[string][4]string{
		"one taken away":      {`[{"id":"a"},{"id":"b"}]`, `[{"id":"a"}]`, `[{"id":"a","action":"waits"}]`, `[{"id":"a","action":"waits"},{"id":"b"}]`},
		"one added":           {`[{"id":"a"}]`, `[{"id":"b"},{"id":"a"}]`, `[{"id":"b","action":"nods"},{"id":"a","action":"waits"}]`, `[{"id":"a","action":"waits"}]`},
		"the first one":       {`null`, `[{"id":"a"}]`, `[{"id":"a"},{"id":"c"}]`, `[{"id":"c"}]`},
		"another order":       {`[{"id":"a"},{"id":"b"}]`, `[{"id":"b"},{"id":"a"}]`, `[{"id":"b","action":"nods"},{"id":"a"}]`, `[{"id":"a"},{"id":"b","action":"nods"}]`},
		"one that came since": {`[{"id":"a","light":"dim"}]`, `[{"id":"a","light":"dusk"}]`, `[{"id":"a","light":"dusk"},{"id":"c"}]`, `[{"id":"a","light":"dim"},{"id":"c"}]`},
		"one gone since":      {`[{"id":"a","light":"dim"},{"id":"b"}]`, `[{"id":"a","light":"dusk"},{"id":"b"}]`, `[{"id":"a","light":"dusk"}]`, `[{"id":"a","light":"dim"}]`},
		"words":               {`["Ines waits"]`, `["Ines waits","Tomas nods"]`, `["Ines waits","Tomas nods"]`, `["Ines waits"]`},
		"two of one name":     {`[{"who":"a"},{"who":"a"}]`, `[{"who":"a"}]`, `[{"who":"a","does":"nods"}]`, `[{"who":"a"},{"who":"a"}]`},
	} {
		var parts [4]any
		for i, part := range list {
			testcheck.NoError(t, json.Unmarshal([]byte(part), &parts[i]))
		}
		if got := restored(parts[0], parts[1], parts[2]); !reflect.DeepEqual(got, parts[3]) {
			t.Errorf("%s: the list is %v, want %v", name, got, parts[3])
		}
	}
}

func TestAFilmIsMadeInTheBackground(t *testing.T) {
	t.Parallel()
	m := newServed(t)
	news := make(chan struct{}, 1000)
	m.Changed = func() { news <- struct{}{} }
	id := m.create(river()).ID
	drawing := make(chan struct{})
	m.during = func() { drawing <- struct{}{}; <-drawing }
	testcheck.Must(m.do("make", askMake{Film: id, Shot: "a", Until: Filming}))(t)
	<-drawing
	if _, err := m.do("make", askMake{Film: id}); err == nil || !strings.Contains(err.Error(), "being made already") {
		t.Errorf("a film is made twice at once: %v", err)
	}
	drawing <- struct{}{}
	var now Progress
	var said []string
	for now.Running = true; now.Running; {
		testcheck.NoError(t, json.Unmarshal([]byte(testcheck.Must(m.do("progress", askProgress{Film: id, After: len(said)}))(t)), &now))
		said = append(said, now.Said...)
	}
	if now.Left != "" || len(said) != now.Lines || said[len(said)-1] != "shots: a" || len(news) <= len(said) {
		t.Errorf("the run said %q and left %q, and %d changes were told", said, now.Left, len(news))
	}
	state := testcheck.Must(m.State(context.Background(), id))(t)
	if state.Shown["a"].Clip != state.Takes["a"][0].Clip || state.Shown["b"].Clip.Valid() || !strings.Contains(state.Shown["b"].Prompt, "<Picture 1>") ||
		!slices.Contains(state.Shown["a"].Pictures, "picture/ines/coat") || state.Run.Said[0] != "shots: a" || len(state.Needs) == 0 {
		t.Errorf("shot a is shown as %+v, needing %d things, after %v", state.Shown["a"], len(state.Needs), state.Run)
	}

	// Closing the server ends a run, and what was made before stays.
	testcheck.Must(m.do("make", askMake{Film: id}))(t)
	<-drawing
	job, _ := m.progress(id, 0)
	testcheck.NoError(t, m.Studio.Stop(id, job.Job))
	drawing <- struct{}{}
	m.Studio.Close()
	if now := testcheck.Must(m.Progress(context.Background(), id, 0))(t); now.Running || now.Left != "it was stopped" {
		t.Errorf("a stopped run: %+v", now)
	}
	if _, err := m.do("make", askMake{Film: id}); err == nil {
		t.Error("a run began while the server stops")
	}
	for name, wrong := range map[string]askMake{"no film": {Film: "sea"}, "no shot": {Film: id, Shot: "z"}, "no stage": {Film: id, Until: "music"}} {
		if _, err := m.do("make", wrong); err == nil {
			t.Errorf("a run of %s began", name)
		}
	}
	if listing := testcheck.Must(m.do("films", askNothing{}))(t); !strings.HasPrefix(listing, `{"films":[{"id":"crossing","title":"Crossing","shots":3}],"looks":[`) {
		t.Errorf("the films are %s", listing)
	}
}

func TestAgentsCallTheOperationsAsTools(t *testing.T) {
	t.Parallel()
	m := newServed(t)
	id := m.create(river()).ID
	say := func(message string) string {
		return string(testcheck.Must(json.Marshal(m.RPC(context.Background(), []byte(message))))(t))
	}
	for message, want := range map[string]string{
		`{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18"}}`:                   `"protocolVersion":"2025-06-18"`,
		`{"jsonrpc":"2.0","method":"notifications/initialized"}`:                                                     `null`,
		`{"jsonrpc":"2.0","id":"a","method":"ping"}`:                                                                 `{"jsonrpc":"2.0","id":"a","result":{}}`,
		`{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"films"}}`:                                   `\"id\":\"crossing\"`,
		`{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"undo","arguments":{"film":"` + id + `"}}}`:  `no change to take back"}],"isError":true`,
		`{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"undo","arguments":{"movie":"` + id + `"}}}`: `"isError":true`,
		`{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"paint"}}`:                                   `BookStudio does one of: films, film, create`,
		`{"jsonrpc":"2.0","id":6,"method":"resources/list"}`:                                                         `"code":-32601`,
		`{`: `"code":-32700`,
	} {
		if answer := say(message); !strings.Contains(answer, want) {
			t.Errorf("%s is answered %s", message, answer)
		}
	}
	var listed struct {
		Result struct {
			Tools []struct {
				Name   string `json:"name"`
				Schema struct {
					Required   []string                  `json:"required"`
					Properties map[string]map[string]any `json:"properties"`
				} `json:"inputSchema"`
			} `json:"tools"`
		} `json:"result"`
	}
	testcheck.NoError(t, json.Unmarshal([]byte(say(`{"jsonrpc":"2.0","id":7,"method":"tools/list"}`)), &listed))
	tools := listed.Result.Tools
	if len(tools) != len(Operations()) {
		t.Errorf("%d tools are listed", len(tools))
	}
	for i := range tools {
		if tools[i].Name != "make" {
			continue
		}
		if schema := tools[i].Schema; !slices.Equal(schema.Required, []string{"film"}) || len(schema.Properties["until"]["enum"].([]any)) != len(stages) {
			t.Errorf("make asks for %+v", schema)
		}
	}
}
