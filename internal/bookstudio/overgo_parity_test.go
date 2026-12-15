package bookstudio

import (
	"encoding/base64"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/bookstudio/h3"
)

func TestOvergoNativeMediaRequestsZeroComfyUI(t *testing.T) {
	pngBytes := []byte{0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d}
	mp4Bytes := []byte{0x00, 0x00, 0x00, 0x18, 'f', 't', 'y', 'p', 'i', 's', 'o', 'm', 0x00, 0x00, 0x02, 0x00}

	var gotImgReq OvergoImageGenerationRequest
	var gotVidReqs []OvergoVideoGenerationRequest

	mux := http.NewServeMux()
	mux.HandleFunc("GET /v1/models", func(w http.ResponseWriter, r *http.Request) {
		writeJSON(w, http.StatusOK, map[string]any{"data": []any{}})
	})
	mux.HandleFunc("POST /v1/images/generations", func(w http.ResponseWriter, r *http.Request) {
		if err := json.NewDecoder(r.Body).Decode(&gotImgReq); err != nil {
			t.Errorf("decode image req: %v", err)
		}
		writeJSON(w, http.StatusOK, map[string]any{
			"data": []map[string]any{{"b64_json": base64.StdEncoding.EncodeToString(pngBytes)}},
		})
	})
	mux.HandleFunc("POST /v1/videos/generations", func(w http.ResponseWriter, r *http.Request) {
		var req OvergoVideoGenerationRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			t.Errorf("decode video req: %v", err)
		}
		gotVidReqs = append(gotVidReqs, req)
		w.Header().Set("Content-Type", "video/mp4")
		_, _ = w.Write(mp4Bytes)
	})
	ts := httptest.NewServer(mux)
	defer ts.Close()

	store, err := NewStore(t.TempDir())
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	cfg := DefaultConfig()
	cfg.DryRun = false
	cfg.HybridFallback = false
	cfg.OvergoURL = ts.URL
	cfg.ComfyURL = "" // Strictly Overgo-native: zero ComfyUI!
	cfg.VideoEngine = EngineMiniMaxH3Ref2VA
	cfg.ImageModel = "flux-krea-dev"
	cfg.Width = 1344
	cfg.Height = 768
	cfg.FPS = 24
	cfg.RefineWidth = 1344
	cfg.RefineHeight = 768

	p := &Project{
		ID:       "overgo-native-test",
		Title:    "Overgo Native Cut",
		Config:   cfg,
		VRAMPlan: DeriveVRAMPlan(cfg),
		Characters: []CharacterCard{{
			ID:                  "char-herbert",
			Name:                "Herbert White",
			TurnaroundSheetPath: "assets/herbert_card.png",
			FaceImagePath:       "assets/herbert_face.png",
		}},
		Locations: []AssetCard{{
			ID:            "loc-parlour",
			Name:          "Parlour",
			GridSheetPath: "assets/parlour_card.png",
		}},
		Chapters: []Chapter{{
			ID: "ch1",
			Scenes: []Scene{{
				ID:         "sc1",
				LocationID: "loc-parlour",
				Shots: []Shot{
					{
						ID:            "sh01",
						Mode:          "continue",
						CharacterIDs:  []string{"char-herbert"},
						DialogText:    "Checkmate, Father.",
						AudioPath:     "audio/sh01.wav",
						TargetSeconds: 6.0,
						Seed:          101,
					},
					{
						ID:            "sh02",
						Mode:          "continue",
						CharacterIDs:  []string{"char-herbert"},
						DialogText:    "",
						AudioPath:     "audio/sh01.wav", // must be suppressed because shot is silent!
						TargetSeconds: 6.0,
						Seed:          102,
					},
				},
			}},
		}},
	}
	if err := store.Save(p); err != nil {
		t.Fatalf("store.Save: %v", err)
	}
	for _, rel := range []string{"assets/herbert_card.png", "assets/herbert_face.png", "assets/parlour_card.png", "video/sh00_last.png", "audio/sh01.wav"} {
		abs, _, _ := store.ArtifactPath(p.ID, rel)
		_ = os.MkdirAll(filepath.Dir(abs), 0o755)
		_ = os.WriteFile(abs, pngBytes, 0o644)
	}
	tailAbs, tailRel, _ := store.ArtifactPath(p.ID, "video/sh00_tail.json")
	if err := h3.SaveTailState(tailAbs, h3.AVTailState{
		ShotID:           "sh00",
		Width:            1344,
		Height:           768,
		FPS:              24,
		LastFramePNGPath: "video/sh00_last.png",
	}, nil); err != nil {
		t.Fatalf("SaveTailState: %v", err)
	}

	be := NewOvergoHTTPBackend(store)

	// 1. Reference-guided image generation routes to Overgo /v1/images/generations with reference_images + SHA-256.
	if _, err := be.GenerateRefGuidedImage(t.Context(), p, "Full body Herbert", "assets/herbert_face.png", "assets/herbert_body.png", 768, 1024); err != nil {
		t.Fatalf("GenerateRefGuidedImage: %v", err)
	}
	if gotImgReq.Width != 768 || gotImgReq.Height != 1024 || len(gotImgReq.ReferenceImages) != 1 || len(gotImgReq.ReferenceImages[0].SHA256) != 64 {
		t.Fatalf("unexpected Overgo image request: %+v", gotImgReq)
	}

	// 2. Speaking continue shot routes to Overgo /v1/videos/generations with 17k+5 frames, refs, guide_video, and guide_audio.
	res1, err := be.RenderShotVideo(t.Context(), p, p.Chapters[0].Scenes[0].Shots[0], "att-1", "<Subject 1> says: <d>[English] Checkmate, Father.</d>", nil, tailRel)
	if err != nil {
		t.Fatalf("RenderShotVideo speaking: %v", err)
	}
	p.Chapters[0].Scenes[0].Shots[0].SelectedAttemptID = "att-1"
	p.Chapters[0].Scenes[0].Shots[0].Attempts = []ShotAttempt{{ID: "att-1", VideoPath: res1.VideoRelPath}}

	// 3. Silent continue shot routes to Overgo with silent_shot=true, guide_audio=nil, and <Audio 1> stripped.
	if _, err := be.RenderShotVideo(t.Context(), p, p.Chapters[0].Scenes[0].Shots[1], "att-1", "<Subject 1> using <Audio 1> speaking in this scene. Quiet doorway.", nil, tailRel); err != nil {
		t.Fatalf("RenderShotVideo silent: %v", err)
	}

	// 4. FaceRefine routes to Overgo /v1/videos/generations in face_refine mode with zero ComfyUI.
	if _, err := be.RenderFaceRefineOvergo(t.Context(), p, p.Chapters[0].Scenes[0].Shots[0], "Herbert White", "assets/herbert_face.png", h3.FaceRefineNormal, true); err != nil {
		t.Fatalf("RenderFaceRefineOvergo: %v", err)
	}

	if len(gotVidReqs) != 3 {
		t.Fatalf("expected 3 Overgo video requests, got %d", len(gotVidReqs))
	}
	speakReq := gotVidReqs[0]
	if speakReq.SilentShot || len(speakReq.ReferenceImages) != 2 || speakReq.GuideVideo == nil || speakReq.GuideAudio == nil {
		t.Fatalf("unexpected speaking Overgo video req: %+v", speakReq)
	}
	if (speakReq.Frames-5)%17 != 0 {
		t.Fatalf("expected H3 17k+5 frame count, got %d", speakReq.Frames)
	}

	silentReq := gotVidReqs[1]
	if !silentReq.SilentShot || silentReq.GuideAudio != nil || strings.Contains(silentReq.Prompt, "<Audio 1>") {
		t.Fatalf("expected silent shot audio suppression on Overgo video req, got %+v", silentReq)
	}

	frReq := gotVidReqs[2]
	if frReq.Mode != "face_refine" || frReq.FaceRefine == nil || frReq.FaceRefine.FaceImage == nil || !frReq.FaceRefine.UsePlus {
		t.Fatalf("unexpected Overgo face_refine req: %+v", frReq)
	}
}

func TestVerifyOvergoStageParityAgainstGoldenManifest(t *testing.T) {
	store, err := NewStore(t.TempDir())
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	cfg := DefaultConfig()
	cfg.ComfyURL = ""
	p := &Project{
		ID:            "parity-cand",
		Title:         "Parity Film",
		Config:        cfg,
		CompositePath: "output/master.mp4",
		Characters: []CharacterCard{{
			ID:                  "char-mr-white",
			Name:                "Mr. White",
			TurnaroundSheetPath: "assets/mr_white.png",
		}},
		Chapters: []Chapter{{
			ID: "ch1",
			Scenes: []Scene{{
				ID: "sc1",
				Shots: []Shot{{
					ID:                "sh01",
					Mode:              "t2v",
					CharacterIDs:      []string{"char-mr-white"},
					SpeakerID:         "char-mr-white",
					DialogText:        "Hark at the wind.",
					AudioTranscript:   "Hark at the wind.",
					VisualPrompt:      "Candlelit parlour with chess board.",
					TargetSeconds:     6.0,
					MeasuredAudioSec:  6.0,
					SelectedAttemptID: "att-1",
					Attempts:          []ShotAttempt{{ID: "att-1", VideoPath: "video/sh01.mp4"}},
				}},
			}},
		}},
	}
	if err := store.Save(p); err != nil {
		t.Fatalf("store.Save: %v", err)
	}
	pngBytes := []byte{0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a, 0x01, 0x02, 0x03}
	mp4Bytes := []byte{0x00, 0x00, 0x00, 0x18, 'f', 't', 'y', 'p', 'i', 's', 'o', 'm'}
	for rel, data := range map[string][]byte{
		"assets/mr_white.png": pngBytes,
		"video/sh01.mp4":      mp4Bytes,
		"output/master.mp4":   mp4Bytes,
	} {
		abs, _, _ := store.ArtifactPath(p.ID, rel)
		_ = os.MkdirAll(filepath.Dir(abs), 0o755)
		_ = os.WriteFile(abs, data, 0o644)
	}

	projRoot := store.ProjectDir(p.ID)
	manifest, err := BuildGoldenManifest("golden-v1", p.ID, projRoot, "rtx-4090d", map[string]string{"video": "overgo-h3"}, []GoldenFixtureInput{
		{ID: "screenplay:project", Stage: GoldenStageScreenplay, RelPath: "project.json", Deterministic: true},
		{ID: "assets:mr_white", Stage: GoldenStageAssets, RelPath: "assets/mr_white.png"},
		{ID: "video:sh01", Stage: GoldenStageVideo, RelPath: "video/sh01.mp4"},
		{ID: "composite:master", Stage: GoldenStageComposite, RelPath: "output/master.mp4", Deterministic: true},
	})
	if err != nil {
		t.Fatalf("BuildGoldenManifest: %v", err)
	}
	manifestPath := filepath.Join(t.TempDir(), "golden_manifest.json")
	if err := SaveGoldenManifest(manifest, manifestPath); err != nil {
		t.Fatalf("SaveGoldenManifest: %v", err)
	}
	reader, err := OpenGoldenReleaseWithRoot(manifestPath, projRoot)
	if err != nil {
		t.Fatalf("OpenGoldenReleaseWithRoot: %v", err)
	}

	rep, err := VerifyOvergoStageParity(t.Context(), reader, store, p, ParityOptions{SkipFFmpegProbe: true})
	if err != nil {
		t.Fatalf("VerifyOvergoStageParity: %v", err)
	}
	if !rep.Pass || !rep.OvergoOnly || !rep.ReadyForOvergoOnly {
		t.Fatalf("expected full Overgo-only parity pass, got %+v", rep)
	}

	// Corrupt candidate transcript -> speech stage must fail loud.
	p.Chapters[0].Scenes[0].Shots[0].AudioTranscript = "completely wrong words"
	badRep, err := VerifyOvergoStageParity(t.Context(), reader, store, p, ParityOptions{SkipFFmpegProbe: true})
	if err != nil {
		t.Fatalf("VerifyOvergoStageParity bad transcript: %v", err)
	}
	if badRep.Pass || badRep.ReadyForOvergoOnly {
		t.Fatalf("expected parity fail on dropped transcript, got %+v", badRep)
	}
}
