//go:build modeltest

package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/latentvideo"
	"overgo/internal/media"
	"overgo/internal/overgodbtest"
	"overgo/internal/processcontrol"
	"overgo/internal/testcheck"
)

// Exercise the public replay command with a real, short movie. The first
// retained frame is on the half-second boundary after overlap and trim.
func bookStudioFixture(t *testing.T) (string, func(string, string) string) {
	t.Helper()
	dir := t.TempDir()
	tool := testcheck.Must(media.FFmpeg())(t)
	var fixtures []string
	add := func(id, path, extra string) {
		data := testcheck.Must(os.ReadFile(filepath.Join(dir, path)))(t)
		stage, _, _ := strings.Cut(id, ":")
		fixtures = append(fixtures, fmt.Sprintf(`{"id":%q,"stage":%q,"rel_path":%q,"size_bytes":%d,"sha256":%q%s}`, id, stage, path, len(data), artifact.SHA256Hex(data), extra))
	}
	testcheck.WriteTextFile(t, dir, "project.json", `{"id":"p","config":{"fps":24,"refine_width":96,"refine_height":64,"video_engine":"h3","video_model":"model"},
 "chapters":[{"id":"ch2","scenes":[{"id":"scene","shots":[
 {"id":"shot","mode":"continue","transition_in":"continuous_latent","selected_attempt_id":"second","nle":{"trim_in_frames":7},
 "attempts":[{"id":"first","seed":1},{"id":"second","seed":2,"engine":"h3","prompt":"move","video_path":"take.mp4","guide_overlap_frames":5}]}
 ]}]}]}`)
	testcheck.WriteTextFile(t, dir, "audit.json", `{"project_id":"p","clips":[{
 "shot_id":"shot","scene_id":"scene","video_path":"take.mp4","width":96,"height":64,"mode":"continue","transition_in":"continuous_latent",
 "audio_sample_hz":32000,"start_frame":12,"frames":96}]}`)
	for _, rate := range []string{"32000", "48000"} {
		name := "take.mp4"
		if rate == "48000" {
			name = "master.mp4"
		}
		testcheck.Must(processcontrol.Output(t.Context(), processcontrol.Command{Path: tool, Args: []string{
			"-nostdin", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=96x64:rate=24:duration=4",
			"-f", "lavfi", "-i", "sine=sample_rate=" + rate + ":duration=4", "-ac", "2", "-c:a", "aac", "-c:v", "libx264", "-threads", "1", filepath.Join(dir, name),
		}}))(t)
	}
	add("video:shot", "take.mp4", `,"seed":2,"engine":"h3","model":"model"`)
	count := len(fixtures)
	return dir, func(path, clock string) string {
		fixtures = fixtures[:count]
		add("screenplay:project", "project.json", "")
		add("review:audit_report.json", "audit.json", "")
		if _, err := os.Stat(filepath.Join(dir, "master.srt")); err == nil {
			add("composite:master_srt", "master.srt", `,"model":"srt"`)
		}
		add("composite:master_mp4", path, clock)
		manifest := fmt.Sprintf(`{"schema":"bookstudio.golden_release.v1","release_id":"r","project_id":"p","provenance":"local","fixtures":[%s]}`, strings.Join(fixtures, ","))
		testcheck.WriteTextFile(t, dir, "manifest.json", manifest)
		return artifact.SHA256Hex([]byte(manifest))
	}
}

func TestBookStudioSubtitleReplay(t *testing.T) {
	dir, master := bookStudioFixture(t)
	project := string(testcheck.Must(os.ReadFile(filepath.Join(dir, "project.json")))(t))
	project = strings.Replace(project, `"config":`, `"characters":[{"id":"a","name":"Ann"},{"id":"b","name":"Ben"}],"config":`, 1)
	project = strings.Replace(project, `"attempts":`, `"dialogue_turns":[{"speaker_id":"a","line":"Go!"},{"speaker_id":"b","line":"Wait for me."}],"attempts":`, 1)
	testcheck.WriteTextFile(t, dir, "project.json", project)
	// 84 retained frames. The opening and act cards consume 5.8 seconds.
	// One and three words divide the three seconds inside the margins.
	const srt = "1\n00:00:06,050 --> 00:00:06,680\nAnn: Go!\n\n2\n00:00:06,800 --> 00:00:08,930\nBen: Wait for me.\n\n"
	for _, text := range []string{srt, strings.Replace(srt, "680", "681", 1), strings.Replace(srt, "Ann", "Ben", 1)} {
		testcheck.WriteTextFile(t, dir, "master.srt", text)
		pin := master("master.mp4", `,"model":"libx264+aac48k"`)
		replay := testcheck.Must(replayBookStudio(t.Context(), dir, pin))(t)
		var report struct {
			Subtitles []struct {
				Cards, Match bool
				Cues         int
				SHA256       string
			}
		}
		testcheck.NoError(t, json.Unmarshal(testcheck.Must(json.Marshal(replay))(t), &report))
		s := report.Subtitles
		if len(s) != 2 || s[0].Cards || s[0].Match || !s[1].Cards || s[1].Cues != 2 || s[1].Match != (text == srt) || s[1].SHA256 != artifact.SHA256Hex([]byte(srt)) {
			t.Fatalf("wrong subtitle comparison %+v", s)
		}
	}
}

func TestBookStudioFullSpanFrameHashes(t *testing.T) {
	tool := testcheck.Must(media.FFmpeg())(t)
	dir, master := bookStudioFixture(t)
	pin := master("master.mp4", `,"model":"libx264+aac48k"`)
	run := func() error {
		return runEvaluationCommand("-replay-bookstudio", pin, "-reference-render", dir)
	}
	out := testcheck.Must(os.CreateTemp(t.TempDir(), "replay"))(t)
	stdout := os.Stdout
	os.Stdout = out
	err := run()
	os.Stdout = stdout
	testcheck.NoError(t, out.Close())
	testcheck.NoError(t, err)
	var report struct {
		Clips []struct {
			Take, FrameSHA256, SplicePCMSHA256          string
			StartFrame, StartSample, Frames, SampleRate int
			Video2FPS                                   []string
			PCMDiscontinuities                          []struct{ PTS, Delta int }
			VideoHolds                                  []struct {
				Frame, PTS, Duration, NextSample int
				FrameSHA256                      string
			}
		}
	}
	testcheck.NoError(t, json.Unmarshal(testcheck.Must(os.ReadFile(out.Name()))(t), &report))
	if len(report.Clips) != 2 || report.Clips[1].SampleRate != 48000 || len(report.Clips[1].Video2FPS) != 8 || len(report.Clips[1].PCMDiscontinuities) != 0 {
		t.Fatal("incomplete cinema master")
	}
	c := report.Clips[0]
	if c.Take != "second" || c.Frames != 96 || c.StartFrame != 12 || c.StartSample != 16000 || !artifact.ValidHexDigest(c.SplicePCMSHA256) || len(c.Video2FPS) != 8 || c.Video2FPS[1] != c.FrameSHA256 || c.FrameSHA256 == c.Video2FPS[0] {
		t.Fatalf("wrong selected frame, sample or cadence: %+v", c)
	}
	// Chapter 1 starts 135 ticks after audio, then holds a frame across
	// a cut for 360 extra ticks. Rounding the timestamps to 24 Hz loses both.
	testcheck.Must(processcontrol.Output(t.Context(), processcontrol.Command{Path: tool, Args: []string{
		"-nostdin", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=96x64:rate=24:duration=4",
		"-f", "lavfi", "-i", "sine=sample_rate=96000:duration=4", "-ac", "2", "-c:a", "aac", "-c:v", "libx264", "-threads", "1",
		// A gap and overlap cancel inside one half-second hash window.
		"-af", "asetpts=PTS+128*eq(N\\,98304)",
		"-vf", "settb=1/12288,setpts=PTS+135+360*gte(N\\,12)", "-fps_mode", "passthrough", "-enc_time_base:v", "filter",
		"-video_track_timescale", "12288", "-movie_timescale", "12288", "-bf", "0", filepath.Join(dir, "chapter.mp4"),
	}}))(t)
	clock := `,"model":"libx264+aac96k","video_timescale":12288,"video_start_pts":135`
	pin = master("chapter.mp4", clock)
	chapter := testcheck.Must(replayBookStudio(t.Context(), dir, pin))(t)
	m := chapter.Clips[1]
	testcheck.NoError(t, json.Unmarshal(testcheck.Must(json.Marshal(chapter))(t), &report))
	events := report.Clips[1].PCMDiscontinuities
	holds := report.Clips[1].VideoHolds
	// The 12th frame holds until tick 6639 (51867.1875 samples).
	if len(holds) != 1 || holds[0].Frame != 11 || holds[0].PTS != 5767 || holds[0].Duration != 872 || holds[0].NextSample != 51867 || holds[0].FrameSHA256 != m.Video2FPS[1] || len(report.Clips[0].VideoHolds) != 0 {
		t.Fatalf("wrong display hold: %+v", holds)
	}
	if m.Samples != 384000 || len(events) != 2 || events[0].PTS != 98432 || events[0].Delta != 128 || events[1].PTS != 99328 || events[1].Delta != -128 {
		t.Fatalf("lost PCM clock changes across %d samples: %+v", m.Samples, events)
	}
	if m.SampleRate != 96000 || m.StartSample != 1055 || m.VideoTicks != 96*512+360 || m.Frames != 96 || len(m.Video2FPS) != 9 {
		t.Fatalf("lost fractional cut or PCM start: %+v", m)
	}
	pin = master("chapter.mp4", strings.Replace(clock, "135", "134", 1))
	if _, err := replayBookStudio(t.Context(), dir, pin); err == nil || !strings.Contains(err.Error(), "non-contiguous video") {
		t.Fatalf("misaligned master accepted: %v", err)
	}
	// Check the outgoing cut against a separate incoming cut at the
	// same frame. At 32 kHz frame 83 starts on a fractional sample.
	project := string(testcheck.Must(os.ReadFile(filepath.Join(dir, "project.json")))(t))
	audit := string(testcheck.Must(os.ReadFile(filepath.Join(dir, "audit.json")))(t))
	cut := func(in, out int) (*bookReplay, error) {
		testcheck.WriteTextFile(t, dir, "project.json", strings.Replace(project, `"trim_in_frames":7`, fmt.Sprintf(`"trim_in_frames":%d,"trim_out_frames":%d`, in, out), 1))
		testcheck.WriteTextFile(t, dir, "audit.json", strings.Replace(audit, `"start_frame":12`, fmt.Sprintf(`"start_frame":%d`, in+5), 1))
		pin = master("master.mp4", `,"model":"libx264+aac48k"`)
		return replayBookStudio(t.Context(), dir, pin)
	}
	trimmed := testcheck.Must(cut(7, 12))(t)
	incoming := testcheck.Must(cut(78, 0))(t).Clips[0]
	var edit struct {
		Tail struct {
			Frame, Sample          int
			FrameSHA256, PCMSHA256 string
		}
	}
	testcheck.NoError(t, json.Unmarshal(testcheck.Must(json.Marshal(trimmed.Clips[0]))(t), &edit))
	if edit.Tail.Frame != 83 || edit.Tail.Sample != 110667 || edit.Tail.FrameSHA256 != incoming.FrameSHA256 || edit.Tail.PCMSHA256 != incoming.SplicePCMSHA256 || trimmed.Clips[0].VideoSHA256 != incoming.VideoSHA256 {
		t.Fatalf("wrong last retained frame or samples: %+v", edit.Tail)
	}
	if _, err := cut(7, 73); err == nil || !strings.Contains(err.Error(), "trim") {
		t.Fatalf("credited a cut leaving only eleven frames: %v", err)
	}
	testcheck.WriteTextFile(t, dir, "audit.json", "changed")
	if err := run(); err == nil || !strings.Contains(err.Error(), "review:audit_report.json: size or digest differs") {
		t.Fatalf("changed fixture accepted: %v", err)
	}
}

func TestBookStudioPreRenderGatesAnd2FPSAuditContract(t *testing.T) {
	roots, _ := overgodbtest.DataRoot(t)
	t.Setenv(dataroot.Env, filepath.Dir(roots.Store))
	dir, master := bookStudioFixture(t)
	pin := master("master.mp4", `,"model":"libx264+aac48k"`)
	testcheck.NoError(t, runEvaluationCommand("-check-bookstudio", filepath.Join(dir, "project.json")))
	testcheck.WriteTextFile(t, dir, "bad.json", `{"chapters":[{"scenes":[{"id":"scene","shots":[{"id":"silent","soundscape":"AI voice"}]}]}]}`)
	if err := runEvaluationCommand("-check-bookstudio", filepath.Join(dir, "bad.json")); err == nil || !strings.Contains(err.Error(), "pre-render") {
		t.Fatalf("silent voice leak: %v", err)
	}
	out := testcheck.Must(os.CreateTemp(t.TempDir(), "record"))(t)
	stdout := os.Stdout
	os.Stdout = out
	err := runEvaluationCommand("-replay-bookstudio", pin, "-reference-render", dir, "-record-bookstudio")
	os.Stdout = stdout
	testcheck.NoError(t, out.Close())
	testcheck.NoError(t, err)
	var recorded struct{ Replay artifact.ID }
	testcheck.NoError(t, json.Unmarshal(testcheck.Must(os.ReadFile(out.Name()))(t), &recorded))
	reader := overgodbtest.OpenReadOnly(t, roots.Store)
	replay := testcheck.Must(artifact.RequireTypedContent(t.Context(), reader, recorded.Replay))(t)
	var report bookReplay
	testcheck.NoError(t, json.Unmarshal(replay.Data, &report))
	if report.ManifestSHA256 != pin || len(report.Clips) != 2 {
		t.Fatal("record lost the selected take or the master")
	}
	for _, clip := range report.Clips {
		if len(clip.Video2FPS) != 8 || len(clip.PCMHalfSeconds) < 8 || !artifact.ValidHexDigest(clip.SplicePCMSHA256) {
			t.Fatalf("incomplete four second audit for %s", clip.Fixture)
		}
	}
	seen := map[artifact.ID]bool{}
	counts := map[string]int{}
	var visit func(artifact.ID)
	visit = func(id artifact.ID) {
		if seen[id] {
			return
		}
		seen[id] = true
		content := testcheck.Must(artifact.RequireTypedContent(t.Context(), reader, id))(t)
		counts[content.Descriptor.Schema]++
		for _, edge := range testcheck.Must(reader.Parents(t.Context(), id))(t) {
			visit(edge.Parent)
		}
	}
	visit(recorded.Replay)
	// Once recorded, both the audit and the screenplay are usable
	// independently of the original release directory.
	testcheck.NoError(t, os.RemoveAll(dir))
	testcheck.NoError(t, runEvaluationCommand("-check-bookstudio", recorded.Replay.String()))
	saved := testcheck.Must(os.CreateTemp(t.TempDir(), "audit"))(t)
	os.Stdout = saved
	err = runEvaluationCommand("-replay-bookstudio", recorded.Replay.String())
	os.Stdout = stdout
	testcheck.NoError(t, saved.Close())
	testcheck.NoError(t, err)
	if !bytes.Equal(bytes.TrimSpace(testcheck.Must(os.ReadFile(saved.Name()))(t)), replay.Data) {
		t.Fatal("stored replay changed")
	}
	if err := runEvaluationCommand("-replay-bookstudio", recorded.Replay.String(), "-record-bookstudio"); err == nil {
		t.Fatal("republished an archived replay")
	}
	report.ManifestSHA256 = artifact.SHA256Hex([]byte("different release"))
	other := testcheck.Must(artifact.JSONContent(artifact.JSONContract(artifact.KindEvidence, "bookstudio.replay.v1"), report))(t)
	parents := testcheck.Must(reader.Parents(t.Context(), recorded.Replay))(t)
	store := overgodbtest.Open(t, roots.Store)
	testcheck.Must(store.Commit(t.Context(), artifact.Batch{Key: "test-mismatch", Contents: []artifact.Content{other}, Lineage: artifact.DependencyLineage(other.Descriptor.ID, parents[0].Parent)}))(t)
	testcheck.NoError(t, store.Close())
	if err := runEvaluationCommand("-check-bookstudio", other.Descriptor.ID.String()); err == nil {
		t.Fatal("checked the wrong project")
	}
	for _, stage := range []string{"replay", "golden_release", "project_snapshot", "scene_state", "screenplay_version", "book_source", "shot_spec", "take"} {
		want := 1
		if stage == "take" {
			want = 2
		}
		if got := counts["bookstudio."+stage+".v1"]; got != want {
			t.Errorf("%s parents %d, want %d", stage, got, want)
		}
	}
	if _, found, err := reader.ResolveAlias(t.Context(), "bookstudio/project/p"); err != nil || found {
		t.Fatalf("unexpected published project %v, %v", found, err)
	}
}

func TestBookStudioRangeSplice(t *testing.T) {
	dir := t.TempDir()
	tool := testcheck.Must(media.FFmpeg())(t)
	run := func(args ...string) []byte {
		t.Helper()
		return testcheck.Must(processcontrol.Output(t.Context(), processcontrol.Command{Path: tool, Args: append([]string{"-nostdin", "-v", "error"}, args...)}))(t)
	}
	makeTake := func(name, filter string, fps, count int) string {
		file := filepath.Join(dir, name+".mp4")
		run("-f", "lavfi", "-i", fmt.Sprintf("testsrc2=size=96x64:rate=%d%s", fps, filter), "-f", "lavfi", "-i", "sine=sample_rate=32000:duration=3.75", "-ac", "2", "-c:a", "aac", "-c:v", "libx264", "-threads", "1", "-colorspace", "bt709", "-color_range", "tv", "-frames:v", fmt.Sprint(count), file)
		return file
	}
	source := makeTake("source", "", 24, 90)
	decode := func(path string) []byte {
		return run("-i", path, "-map", "0:v", "-pix_fmt", "rgb24", "-f", "rawvideo", "-")
	}
	audio := func(path string) []byte { return run("-i", path, "-map", "0:a", "-f", "s16le", "-") }
	before := decode(source)
	sound := audio(source)
	splice := func(patch, span, out string) error {
		return runEvaluationCommand("-splice-bookstudio", span, "-reference-render", source, "-media", patch, "-media-out", out)
	}
	const frame = 96 * 64 * 3
	for _, count := range []int{90, 46, 56} {
		var patch string
		end := 68
		if count == 56 {
			end = 22 + count
			// Use the same silent MP4 writer as native FL2VA. Its
			// fragmented stream starts at the H.264 reorder delay.
			video := testcheck.Must(latentvideo.WriteClip(t.Context(), "mp4", latentvideo.ClipFinish{}, 24, latentvideo.UnitPixels, func(sink latentvideo.VideoFrameSink) error {
				pixels := make([]float32, frame)
				for i := range count {
					for j := range pixels {
						pixels[j] = float32(i) / float32(count)
					}
					if err := sink(i, pixels, 64, 96); err != nil {
						return err
					}
				}
				return nil
			}))(t)
			patch = filepath.Join(dir, "native.mp4")
			testcheck.NoError(t, os.WriteFile(patch, video.Data, 0600))
		} else {
			patch = makeTake(fmt.Sprint(count), ",negate", 24, count)
		}
		out := patch + ".edited.mp4"
		testcheck.NoError(t, splice(patch, fmt.Sprintf("22:%d", end), out))
		after, edit := decode(out), decode(patch)
		if count == 90 {
			edit = edit[22*frame : end*frame]
		}
		if len(after) != 90*frame || !bytes.Equal(after[:22*frame], before[:22*frame]) || !bytes.Equal(after[end*frame:], before[end*frame:]) ||
			!bytes.Equal(after[22*frame:end*frame], edit) || bytes.Equal(after, before) || len(sound) == 0 || !bytes.Equal(sound, audio(out)) {
			t.Fatalf("changed retained frames or audio, or misplaced the %d-frame edit", count)
		}
		if err := splice(patch, "22:68", source); err == nil {
			t.Fatal("overwrote the source")
		}
	}
	other := makeTake("other", ",negate", 25, 46)
	if err := splice(other, "22:68", other+".edited.mp4"); err == nil {
		t.Fatal("accepted different frame clocks")
	}
}
