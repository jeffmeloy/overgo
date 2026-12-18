package main

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"image"
	"image/png"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/composition"
	"overgo/internal/dataroot"
	"overgo/internal/latentimage"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
)

// TestWeightInputsRequireFrozenPackage rejects an unfrozen choice or a
// second operation before reading a model or opening a panel.
func TestWeightInputsRequireFrozenPackage(t *testing.T) {
	roots, _ := overgodbtest.DataRoot(t)
	t.Setenv(dataroot.Env, filepath.Dir(roots.Store))
	args := []string{"-qualify-release", "missing", "-bind-pilots", "handoff", "-model-path", "native", "-pilot-baseline", "base", "-check-weight-inputs", "teacher"}
	if err := runEvaluationCommand(args...); err == nil || !strings.Contains(err.Error(), "frozen weight package") {
		t.Fatalf("weight readiness needs a frozen package, got %v", err)
	}
	for _, flag := range []string{"-package-pilots", "-draw-pilots", "-weight-panel", "-judge", "-pilot-donor"} {
		if err := runEvaluationCommand(append(args, flag, "extra")...); err == nil || !strings.Contains(err.Error(), "usage:") {
			t.Fatalf("combined weight input check with %s: %v", flag, err)
		}
	}
}

// TestPilotExportReloadsBF16AtTheOriginalSite verifies rounding, input
// preservation and deterministic output including the safetensors header.
func TestPilotExportReloadsBF16AtTheOriginalSite(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	m := composition.ThinMap{Left: [][]float64{{1, 1.001}}, Right: [][]float64{{-2.001, 3}}}
	data, loaded, err := exportPair(root, "attention", m)
	testcheck.NoError(t, err)
	again, _, err := exportPair(root, "attention", m)
	testcheck.NoError(t, err)
	if len(data) == 0 || string(data) != string(again) || m.Left[0][1] != 1.001 || len(testcheck.Must(os.ReadDir(root))(t)) != 0 {
		t.Fatal("nonreproducible or destructive export")
	}
	got := testcheck.Must(loaded.Predict([]float64{2, 1}, 0))(t)
	if got[0] != -6 || got[1] != 9 {
		t.Fatal("unexpected reloaded BF16 product", got)
	}
}

// TestWeightDrawsUseCheckedControlInputs refuses an unbound trial before
// touching the model, and checks the ordinary prompt path is available.
func TestWeightDrawsUseCheckedControlInputs(t *testing.T) {
	roots, _ := overgodbtest.DataRoot(t)
	t.Setenv(dataroot.Env, filepath.Dir(roots.Store))
	args := []string{"-qualify-release", "missing", "-bind-pilots", "handoff", "-model-path", "native", "-pilot-baseline", "base", "-check-weight-inputs", "evidence:sha256:" + strings.Repeat("a", 64), "-draw-weights", "bad"}
	if err := runEvaluationCommand(args...); err == nil || !strings.Contains(err.Error(), "frozen weight panel") {
		t.Fatalf("weight draw requires a frozen panel, got %v", err)
	}
	for _, extra := range []string{"-draw-pilots", "-pilot-donor", "-judge", "-weight-panel"} {
		if err := runEvaluationCommand(append(args, extra, "extra")...); err == nil || !strings.Contains(err.Error(), "usage:") {
			t.Fatalf("combined render with %s: %v", extra, err)
		}
	}
	type native interface {
		DrawNative(context.Context) (latentimage.EncodedImage, error)
	}
	g, ok := any(&latentimage.Generator{}).(native)
	if !ok {
		t.Fatal("no native prompt entry for the loaded generator")
	}
	if _, err := g.DrawNative(t.Context()); err == nil {
		t.Fatal("accepted a generator without weights")
	}
}

// TestWeightPreviewReadsTheServedDepthMap uses a known grayscale map for
// the estimator so the ordinary preview path can run without the card.
func TestWeightPreviewReadsTheServedDepthMap(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	store := overgodbtest.Open(t, t.TempDir())
	root := t.TempDir()
	testcheck.NoError(t, os.WriteFile(filepath.Join(root, "model_index.json"), []byte(`{"_class_name":"MOSSImagePipeline"}`), 0600))
	frame := image.NewGray(image.Rect(0, 0, 2, 2))
	copy(frame.Pix, []byte{0, 255, 255, 0})
	var body bytes.Buffer
	testcheck.NoError(t, png.Encode(&body, frame))
	original := testcheck.Must((artifact.DocumentContract{Kind: artifact.KindOutput, Schema: "fixture/preview", MediaType: "image/png"}).ContentBytes(body.Bytes()))(t)
	testcheck.Must(artifact.Publish(ctx, store, artifact.Batch{Key: "source", Contents: []artifact.Content{original}}))(t)
	type previewer interface {
		weightPreview(context.Context, artifact.Reader, []byte, func(string, latentimage.Request) (latentimage.EncodedImage, error)) (artifact.Content, error)
	}
	draw, ok := any(pilotOptions{model: root}).(previewer)
	if !ok {
		t.Fatal("the weight judge does not use the served depth preview")
	}
	request := latentimage.Request{Width: 2, Height: 2, Control: &latentimage.DepthControl{Picture: original.Descriptor.ID.String()}}
	raw := testcheck.Must(json.Marshal(request))(t)
	content := testcheck.Must(draw.weightPreview(ctx, store, raw, func(model string, r latentimage.Request) (latentimage.EncodedImage, error) {
		if model != root || r.Control.Picture != base64.StdEncoding.EncodeToString(body.Bytes()) || r.Control.Map != "" {
			t.Fatal("lost the supplied picture")
		}
		r.Control.Map, r.Control.Picture = r.Control.Picture, ""
		return latentimage.DepthPreview(model, r)
	}))(t)
	received := testcheck.Must(png.Decode(bytes.NewReader(content.Data)))(t)
	gray, ok := received.(*image.Gray)
	if !ok || !bytes.Equal(gray.Pix, frame.Pix) {
		t.Fatal("changed served preview levels")
	}
	request.Control.Map, request.Control.Picture = request.Control.Picture, ""
	if _, err := draw.weightPreview(ctx, store, testcheck.Must(json.Marshal(request))(t), latentimage.DepthPreview); err == nil {
		t.Fatal("accepted a supplied map instead of the original picture")
	}
}
