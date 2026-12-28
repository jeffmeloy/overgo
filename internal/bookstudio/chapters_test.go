package bookstudio

import (
	"encoding/xml"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strconv"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/media"
	"overgo/internal/testcheck"
)

func TestShotBoundariesAndChapterMarkers(t *testing.T) {
	t.Parallel()
	m := newServed(t)
	ctx := t.Context()
	id := filmed(m).ID
	const second = "Rivers #2; dawn=blue"
	testcheck.Must(m.Change(ctx, id, func(f *Film) error { f.Script.Chapters[1] = second; return nil }))(t)
	view := testcheck.Must(m.State(ctx, id))(t)
	step := frameSamples()
	state := func() *State { return testcheck.Must(m.State(ctx, id))(t) }
	edit := func(command string) error {
		return m.edit(id, []string{"sequence", "c"}, strconv.Itoa(state().Revision), command)
	}
	read := func(revision int, shot string) (string, error) {
		return m.do("film", map[string]any{"film": id, "boundaries": cueRequest{Revision: revision, Shot: shot}})
	}
	expect := func(shot, want string) {
		t.Helper()
		rev := state().Revision
		got, err := read(rev, shot)
		if err != nil || got != want || state().Revision != rev {
			t.Fatalf("boundary review %s, want %s without an edit: %v", got, want, err)
		}
	}
	expect("c", `[{"at":24000,"kind":"Cut"}]`)
	// A real twelve-frame fade from black followed by an abrupt cut back.
	dir := t.TempDir()
	testcheck.Must(ffmpeg(ctx, dir, "-f", "lavfi", "-i", "color=white:s=224x128:r=24:d=2.5,fade=t=in:s=8:n=12,drawbox=c=black:t=fill:enable='gte(n,31)'", "-c:v", "libx264", "fade.mp4"))(t)
	fade := m.keep(testcheck.Must(os.ReadFile(filepath.Join(dir, "fade.mp4")))(t), media.MP4MediaType)
	// A still and the last frame of a short video hold through a split.
	for _, insert := range []struct {
		file   artifact.ID
		offset int
		want   string
	}{
		{fade, 0, `[{"at":28000,"kind":"Possible dissolve"},{"at":62000,"kind":"Cut"}]`},
		{dialogueCast(m)[0].Portrait, 12 * step, "[]"},
		{m.keep(clip(t, 6, 55, 3), media.MP4MediaType), 12 * step, "[]"},
	} {
		testcheck.Must(m.Change(ctx, id, func(f *Film) error {
			f.Production.Cuts = []PictureCut{{Shot: "c", To: 60 * step, Offset: insert.offset, Picture: insert.file}}
			return nil
		}))(t)
		expect("c", insert.want)
		testcheck.Must(m.history(ctx, askHistory{Film: id}))(t)
	}
	testcheck.NoError(t, edit(`{"action":"split","from":24000}`))
	split := state()
	if len(split.Screens) != 4 || split.Screens[3].Offset != 12*step || split.Screens[3].Samples != 48*step || split.Output.Samples != view.Output.Samples {
		t.Fatalf("split lost frames %+v", split.Screens)
	}
	expect(split.Screens[3].Shot, "[]")
	if _, err := read(view.Revision, "c"); err != ErrChanged {
		t.Fatal("stale revision accepted")
	}
	testcheck.NoError(t, edit(`{"action":"merge"}`))
	merged := state()
	if len(merged.Screens) != 3 || merged.Screens[2].Samples != 60*step || !reflect.DeepEqual(merged.Takes, view.Takes) || !reflect.DeepEqual(merged.Keep, view.Keep) {
		t.Fatal("merge changed the original take")
	}
	testcheck.Must(m.history(ctx, askHistory{Film: id}))(t)
	if len(state().Screens) != 4 {
		t.Fatal("undo failed to restore split")
	}
	testcheck.Must(m.history(ctx, askHistory{Film: id}))(t)
	view = state()
	if len(view.Screens) != 3 {
		t.Fatal("undo failed to restore source")
	}

	// The 13-frame dissolve is shared by the first two sixty-frame shots.
	const join = 60 + 60 - 13
	want := []AudioChapter{{0, "The bell"}, {join * step, second}}
	if !slices.Equal(view.Output.Chapters, want) {
		t.Fatalf("wrong full markers %+v", view.Output.Chapters)
	}
	_, files := m.editArchive(id)
	var list struct {
		Markers []struct {
			Name string `xml:"name"`
			In   int    `xml:"in"`
			Out  int    `xml:"out"`
		} `xml:"sequence>marker"`
	}
	testcheck.NoError(t, xml.Unmarshal([]byte(files["timeline.xml"]), &list))
	if len(list.Markers) != 2 || list.Markers[0].Name != "The bell" || list.Markers[0].In != 0 || list.Markers[1].Name != second || list.Markers[1].In != join || list.Markers[1].Out != -1 {
		t.Fatalf("archive markers %+v", list.Markers)
	}
	from, to := (join-12)*step, (join+18)*step
	r := testcheck.Must(view.rendition(OutputRequest{Revision: view.Revision, Scope: "selection", Quality: "draft", Height: limitsNow().FirstHeight.count(), From: from, To: to, Captions: true}))(t)
	want[1].At = 12 * step
	testcheck.NoError(t, m.render(ctx, view, r, func(string) {}))
	movie := testcheck.Must(os.ReadFile(filepath.Join(m.Folder, id, m.film(id).Cut.Film)))(t)
	in := recordingInput{dir: filepath.Join(t.TempDir(), "readback")}
	source := AudioSource{Parts: []artifact.ID{m.keep(movie, media.MP4MediaType)}}
	testcheck.NoError(t, source.prepare(ctx, m.Studio, &in))
	if len(in.Chapters) != len(want) || int(math.Round(in.Streams[0].Duration*mixRate)) != to-from {
		t.Fatalf("chapter clock %+v %+v", in.Chapters, in.Streams)
	}
	for i, c := range in.Chapters {
		if c.Tags.Title != want[i].Title || int(math.Round(c.Start*mixRate)) != want[i].At {
			t.Fatalf("chapter %d read back %+v want %+v", i, c, want[i])
		}
	}
}
