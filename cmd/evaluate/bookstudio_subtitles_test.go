package main

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/testcheck"
)

func bookStudioDocuments(t *testing.T, dir string) (string, func(string, string) string) {
	t.Helper()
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

func bookStudioDialogue(t *testing.T, dir string) string {
	t.Helper()
	project := string(testcheck.Must(os.ReadFile(filepath.Join(dir, "project.json")))(t))
	project = strings.Replace(project, `"config":`, `"characters":[{"id":"a","name":"Ann"},{"id":"b","name":"Ben"}],"config":`, 1)
	project = strings.Replace(project, `"attempts":`, `"dialogue_turns":[{"speaker_id":"a","line":"Go!"},{"speaker_id":"b","line":"Wait for me."}],"attempts":`, 1)
	testcheck.WriteTextFile(t, dir, "project.json", project)
	// 84 retained frames. The opening and act cards consume 5.8 seconds.
	// One and three words divide the three seconds inside the margins.
	const srt = "1\n00:00:06,050 --> 00:00:06,680\nAnn: Go!\n\n2\n00:00:06,800 --> 00:00:08,930\nBen: Wait for me.\n\n"

	return srt
}

func TestBookStudioSubtitleDelivery(t *testing.T) {
	dir := t.TempDir()
	for _, name := range []string{"take.mp4", "master.mp4"} {
		testcheck.WriteTextFile(t, dir, name, "unavailable")
	}
	_, master := bookStudioDocuments(t, dir)
	srt := bookStudioDialogue(t, dir)
	for _, text := range []string{srt, strings.Replace(srt, "680", "681", 1), strings.Replace(srt, "Ann", "Ben", 1)} {
		testcheck.WriteTextFile(t, dir, "master.srt", text)
		pin := master("master.mp4", `,"model":"libx264+aac48k"`)

		// Serve from the two documents alone, without copying the SRT
		// or decoding any original media.
		input := t.TempDir()
		for _, name := range []string{"manifest.json", "project.json", "audit.json"} {
			testcheck.NoError(t, os.Link(filepath.Join(dir, name), filepath.Join(input, name)))
		}
		out := testcheck.Must(os.CreateTemp(t.TempDir(), "srt"))(t)
		stdout := os.Stdout
		os.Stdout = out
		err := runEvaluationCommand("-subtitle-bookstudio", pin, "-reference-render", input)
		os.Stdout = stdout
		testcheck.NoError(t, out.Close())
		got := string(testcheck.Must(os.ReadFile(out.Name()))(t))
		if text == srt {
			if err != nil || got != srt {
				t.Fatalf("cinema subtitles %q, %v", got, err)
			}
		} else if err == nil || !strings.Contains(err.Error(), "no subtitle layout") || got != "" {
			t.Fatalf("published mismatched subtitles %q, %v", got, err)
		}
	}
}
