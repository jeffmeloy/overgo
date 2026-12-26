package latentvideo

import (
	"context"
	"errors"
	"image"
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/media"
	"overgo/internal/testcheck"
)

// A hit needs no weights beyond their identities. Changing one input drops exactly the tensors that read it.
func TestRef2VAReusesOnlyMatchingReferences(t *testing.T) {
	root := t.TempDir()
	files, _ := Ref2VAFiles(root)
	for _, path := range []string{files.TextEncoder, files.VAE, FL2VAAudioPath(root), filepath.Join(files.Tokenizer, "merges.txt"), filepath.Join(files.Tokenizer, "vocab.json"), filepath.Join(files.Tokenizer, "tokenizer_config.json")} {
		testcheck.NoError(t, os.MkdirAll(filepath.Dir(path), 0755))
		testcheck.NoError(t, os.WriteFile(path, []byte(path), 0600))
	}
	var session Ref2VASession
	t.Cleanup(func() { testcheck.NoError(t, session.Close()) })
	id := func(s string) artifact.ID {
		return testcheck.Must(artifact.IdentifyBytes(artifact.KindFile, []byte(s)))(t)
	}
	testcheck.NoError(t, session.bind(root, id("policy")))
	refs := ref2vaSources{pictures: []artifact.ID{id("a"), id("b")}, sounds: []artifact.ID{id("voice")}, last: &session.last}
	p := Ref2VAPrompt{Prompt: "line", Pictures: make([]image.Image, 2), Sounds: make([]media.DecodedAudio, 1), Labels: 1}
	canvases := []image.Point{{X: 320, Y: 384}, {X: 480, Y: 576}}
	cold := testcheck.Must(p.reuse(root, canvases, refs))(t)
	cold.sounds[0].latent = []float32{9}
	for i, canvas := range canvases {
		c := cold.conditions[canvas]
		c.hidden = []float32{float32(i + 1)}
		for j := range c.pictures {
			c.pictures[j].Latent = []float32{float32(2*i + j + 1)}
		}
	}
	session.last = cold
	testcheck.NoError(t, session.bind(root, id("policy")))
	warm := testcheck.Must(p.pack(t.Context(), root, canvases, refs))(t)
	for i, canvas := range canvases {
		c := warm.conditions[canvas]
		if c.hidden[0] != float32(i+1) || c.pictures[0].Latent[0] != float32(2*i+1) || warm.sounds[0].latent[0] != 9 {
			t.Fatal("reused a different canvas or voice")
		}
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err := p.pack(ctx, root, canvases, refs); !errors.Is(err, context.Canceled) {
		t.Fatalf("cancelled hit returned %v", err)
	}
	line := p
	line.Prompt = "changed"
	reworded := testcheck.Must(line.reuse(root, canvases, refs))(t)
	c := reworded.conditions[canvases[0]]
	if c.hidden != nil || c.pictures[0].Latent == nil || reworded.sounds[0].latent == nil {
		t.Fatal("a new line must keep picture and voice only")
	}
	voice := refs
	voice.sounds = []artifact.ID{id("new voice")}
	revoiced := testcheck.Must(p.reuse(root, canvases, voice))(t)
	if c := revoiced.conditions[canvases[0]]; c.hidden == nil || c.pictures[0].Latent == nil || revoiced.sounds[0].latent != nil {
		t.Fatal("changing only the reference sound should keep the labeled text and picture")
	}
	other := refs
	other.pictures = []artifact.ID{id("b"), id("c")}
	other.sounds = []artifact.ID{id("new voice")}
	replaced := testcheck.Must(p.reuse(root, canvases, other))(t)
	c = replaced.conditions[canvases[0]]
	if c.hidden != nil || c.pictures[0].Latent[0] != 2 || c.pictures[1].Latent != nil || replaced.sounds[0].latent != nil {
		t.Fatal("a moved card should follow its digest, changed inputs should miss")
	}
	resized := testcheck.Must(p.reuse(root, []image.Point{{X: 640, Y: 768}}, refs))(t)
	for _, c := range resized.conditions {
		if c.hidden != nil || c.pictures[0].Latent != nil || resized.sounds[0].latent == nil {
			t.Fatal("a new canvas should keep only the voice")
		}
	}
	testcheck.NoError(t, session.bind(root, id("changed policy")))
	if session.last.conditions != nil || session.last.sounds != nil {
		t.Fatal("a changed selection kept the old pack")
	}
	session.last = cold
	// Close must evict even a completely matching pack and let every held file go.
	testcheck.NoError(t, session.Close())
	empty := testcheck.Must(p.reuse(root, canvases, refs))(t)
	if c := empty.conditions[canvases[0]]; c.hidden != nil || c.pictures[0].Latent != nil || empty.sounds[0].latent != nil {
		t.Fatal("a closed session kept references")
	}
	session.last = cold
	for _, path := range []string{files.VAE, FL2VAAudioPath(root), files.TextEncoder, filepath.Join(files.Tokenizer, "merges.txt")} {
		testcheck.NoError(t, os.WriteFile(path, []byte("changed"), 0600))
		changed := testcheck.Must(p.reuse(root, canvases, refs))(t)
		c := changed.conditions[canvases[0]]
		if (c.hidden == nil) != (path == files.TextEncoder || path == filepath.Join(files.Tokenizer, "merges.txt")) || (c.pictures[0].Latent == nil) != (path == files.VAE) || (changed.sounds[0].latent == nil) != (path == FL2VAAudioPath(root)) {
			t.Fatalf("wrong tensors invalidated after changing %s", path)
		}
		testcheck.NoError(t, os.WriteFile(path, []byte(path), 0600))
	}
}
