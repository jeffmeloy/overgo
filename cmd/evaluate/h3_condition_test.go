package main

import (
	"encoding/json"
	"errors"
	"flag"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/latentvideo"
	"overgo/internal/media"
	"overgo/internal/overgodbtest"
	"overgo/internal/processcontrol"
	"overgo/internal/testcheck"
)

func TestRef2VAConditionRequest(t *testing.T) {
	roots, _ := overgodbtest.DataRoot(t)
	t.Setenv(dataroot.Env, filepath.Dir(roots.Store))
	root := roots.References("bookstudio")
	out := filepath.Join(t.TempDir(), "out")
	runCondition := func(settings string) error {
		return runEvaluationCommand("-condition-ref2va", "A bell rings.", "-media-out", out, "-model-path", root, "-render-set", settings)
	}
	for _, settings := range []string{"audio=4", "audio=-1", "audio=1.5", "width=976"} {
		if err := runCondition(settings); err == nil {
			t.Fatalf("accepted %s", settings)
		}
		if _, err := os.Stat(out); !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("%s started output: %v", settings, err)
		}
	}
	// With just the 32B file present, audio labels should reach the tokenizer
	// without demanding any still denoiser, VAE, or waveform.
	testcheck.WriteTextFile(t, root, "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "fixture")
	err := runCondition("audio=3")
	var missing *os.PathError
	if !errors.As(err, &missing) || filepath.Dir(missing.Path) != filepath.Join(root, "tokenizers", "qwen25_tokenizer") {
		t.Fatalf("expected tokenizer read: %v", err)
	}
}

func TestRef2VAVideoRequest(t *testing.T) {
	roots, _ := overgodbtest.DataRoot(t)
	t.Setenv(dataroot.Env, filepath.Dir(roots.Store))
	root, dir := roots.References("bookstudio"), t.TempDir()
	tool := testcheck.Must(media.FFmpeg())(t)
	video := func(count string) string {
		path := filepath.Join(dir, count+".mp4")
		testcheck.Must(processcontrol.Output(t.Context(), processcontrol.Command{Path: tool, Args: []string{
			"-nostdin", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=96x64:rate=12",
			"-frames:v", count, "-c:v", "mpeg4", "-threads", "1", path,
		}}))(t)
		return path
	}
	wave := func(name string, rate, count int, first float32) string {
		path := filepath.Join(dir, name+".wav")
		samples := make([]float32, count)
		samples[0] = first
		testcheck.NoError(t, os.WriteFile(path, testcheck.Must(media.EncodeWAVPCM16(samples, rate))(t), 0600))
		return path
	}
	short, one, two := video("2"), video("3"), video("4")
	paired, solo := wave("paired", 32000, 8000, 0.5), wave("solo", 32000, 8000, -0.5)
	driving := wave("driving", 48000, 8000, 0.25)
	next := wave("next", 48000, 46000, 0.25) // 22 repeated frames and one new frame
	args := []string{"-condition-ref2va", "Repeat <Video 2>.", "-ref-video", one, "-ref-video", two,
		"-ref-audio", solo, "-ref-video-audio", paired}
	flags := flag.NewFlagSet("evaluate", flag.ContinueOnError)
	tools := (&evaluationOptions{}).toolFlags(flags)
	testcheck.NoError(t, flags.Parse(args))
	r := testcheck.Must(tools.h3Request(t.Context(), nil, nil, len(tools.refAudio), 0))(t)
	// Three and four frames at 12 fps become six and eight at the model's 24 fps.
	if len(r.Videos) != 2 || len(r.Videos[0].Frames) != 6 || len(r.Videos[1].Frames) != 8 ||
		r.Videos[0].Sound != nil || r.Videos[1].Sound == nil || r.Videos[1].Sound.Samples[0] != 0.5 ||
		r.Labels != 1 || len(r.Sounds) != 1 || r.Sounds[0].Samples[0] != -0.5 {
		t.Fatal("reference video clock, sound pairing or standalone labels changed")
	}
	id := func(path string) artifact.ID {
		return testcheck.Must(artifact.IdentifyFile(artifact.KindFile, path))(t)
	}
	receipt := map[string]any{}
	r.bind(receipt)
	var got struct {
		References []artifact.ID
		Videos     []videoReferenceID `json:"video_references"`
	}
	testcheck.NoError(t, json.Unmarshal(testcheck.Must(json.Marshal(receipt))(t), &got))
	if !slices.Equal(got.References, []artifact.ID{id(solo)}) || !slices.Equal(got.Videos, []videoReferenceID{{Video: id(one)}, {Video: id(two), Audio: id(paired)}}) {
		t.Fatalf("receipt lost the original sources or their pairing: %+v", got)
	}
	out := filepath.Join(dir, "out")
	run := func(mode string, options ...string) error {
		return runEvaluationCommand(append([]string{mode, "Repeat.", "-model-path", root, "-media-out", out}, options...)...)
	}
	for _, bad := range [][]string{
		{"-render-h3", "-ref-video", one},
		{"-condition-ref2va", "-ref-video-audio", paired, "-ref-video", one},
		{"-condition-ref2va", "-ref-video", one, "-ref-video-audio", paired, "-ref-video-audio", solo},
		{"-condition-ref2va", "-ref-video", one, "-ref-video", two, "-ref-video", one, "-ref-video", two},
		{"-condition-ref2va", "-ref-video", one, "-text-encoder", "platos-key-4b"},
		{"-condition-ref2va", "-ref-video", short},
		{"-condition-ref2va", "-ref-video", one, "-ref-video-audio", ""},
		{"-condition-ref2va", "-ref-video", one, "-ref-audio", solo, "-ref-video-audio", paired, "-render-set", "audio=2"},
		{"-render-ref2va", "-ref-video", one, "-seed", "42", "-render-set", "width=64,height=64,frames=6,refine_width=96,refine_height=96"},
		{"-condition-ref2va", "-ref-video", one, "-ref-video-audio", driving},
		{"-condition-ref2va", "-ref-video", one, "-driving-audio", driving},
	} {
		if err := run(bad[0], bad[1:]...); err == nil {
			t.Fatalf("accepted %v", bad)
		}
		if _, err := os.Stat(out); !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("%v started output: %v", bad, err)
		}
	}
	const grid = "width=64,height=64,frames=39,refine_width=96,refine_height=96"
	continued := func(audio, shape, tail, drift string, extra ...string) error {
		return run("-render-ref2va", append([]string{"-seed", "43", "-render-set", shape, "-driving-audio", audio,
			"-continue-tail", tail, "-drift", drift}, extra...)...)
	}
	for i, err := range []error{
		continued(driving, "width=64,height=64,frames=5,refine_width=96,refine_height=96", "tail", "stats"),
		continued(next, grid, "tail", "stats", "-save-tail"),
		continued(next, "width=64,height=64,frames=56,refine_width=96,refine_height=96", "tail", "stats"),
		continued(next, grid, "", "stats"),
		continued(next, grid, "tail", ""),
	} {
		if err == nil {
			t.Fatalf("accepted invalid continuation %d", i)
		}
	}
	if _, err := os.Stat(out); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("invalid continuation started output: %v", err)
	}
	// Reach fileset identification under both verbs without running either model.
	for _, name := range []string{"text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "tokenizers/qwen25_tokenizer/merges.txt", "tokenizers/qwen25_tokenizer/vocab.json", "tokenizers/qwen25_tokenizer/tokenizer_config.json"} {
		testcheck.WriteTextFile(t, root, name, "fixture")
	}
	var missing *os.PathError
	err := run("-condition-ref2va", "-ref-video", one, "-ref-video-audio", paired)
	if !errors.As(err, &missing) || missing.Path != latentvideo.FL2VAVideoPath(root) {
		t.Fatalf("expected the video VAE: %v", err)
	}
	testcheck.WriteTextFile(t, root, "vae/minimax_h3_video_vae_fp16.safetensors", "fixture")
	out = filepath.Join(dir, "condition")
	err = run("-condition-ref2va", "-ref-video", one, "-ref-video-audio", paired)
	if !errors.As(err, &missing) || missing.Path != latentvideo.FL2VAAudioPath(root) {
		t.Fatalf("expected the paired audio VAE: %v", err)
	}
	out = filepath.Join(dir, "shot")
	err = run("-render-ref2va", "-seed", "42", "-render-set", "width=64,height=64,frames=5,refine_width=96,refine_height=96",
		"-ref-video", two, "-ref-video-audio", paired, "-ref-audio", solo, "-driving-audio", driving)
	files, _ := latentvideo.Ref2VAFiles(root)
	if !errors.As(err, &missing) || missing.Path != files.Transformer {
		t.Fatalf("expected the shot transformer: %v", err)
	}
	out = filepath.Join(dir, "continued")
	err = continued(next, grid, "tail", "stats")
	if !errors.As(err, &missing) || missing.Path != files.Transformer {
		t.Fatalf("expected the continued shot transformer: %v", err)
	}
}
