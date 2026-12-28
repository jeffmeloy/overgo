package agenttool_test

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"image"
	"image/color"
	"image/gif"
	"image/png"
	"strings"
	"testing"

	"overgo/internal/agenttool"
	"overgo/internal/artifact"
	"overgo/internal/curation"
	"overgo/internal/dataset"
	"overgo/internal/media"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipecontract"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

func TestResearchToolsReturnBoundedResults(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	store := overgodbtest.Open(t, t.TempDir())
	var animation gif.GIF
	for _, c := range []color.Color{color.Black, color.White, color.RGBA{R: 255, A: 255}, color.White} {
		animation.Image = append(animation.Image, image.NewPaletted(image.Rect(0, 0, 2, 2), color.Palette{c, color.Black}))
		animation.Delay = append(animation.Delay, 25)
	}
	var encoded bytes.Buffer
	testcheck.NoError(t, gif.EncodeAll(&encoded, &animation))
	clip := testcheck.Must(artifact.DocumentContract{Kind: artifact.KindFile, MediaType: media.GIFMediaType, Schema: "test/clip/v1"}.ContentBytes(encoded.Bytes()))(t)
	testcheck.Must(artifact.CommitBatch(ctx, store, artifact.Batch{Key: "clip", Contents: []artifact.Content{clip}}))(t)
	data := testcheck.Must(media.EncodeWAVPCM16(make([]float32, 100), 16000))(t)
	recording := testcheck.Must(artifact.DocumentContract{Kind: artifact.KindFile, MediaType: "audio/wav", Schema: "test/audio/v1"}.ContentBytes(data))(t)
	testcheck.Must(artifact.CommitBatch(ctx, store, artifact.Batch{Key: "recording", Contents: []artifact.Content{recording}}))(t)
	audio, run := recording.Descriptor.ID, testutil.ArtifactID(t, artifact.KindRun, "recognition")
	testutil.PublishArtifact(t, store, run)
	heard := func(_ context.Context, _ artifact.Reader, id, file artifact.ID, samples uint64) ([]recipecontract.AttributedWord, error) {
		if id != run || file != audio || samples != 100 {
			return nil, fmt.Errorf("wrong recording grant %s %s %d", id, file, samples)
		}
		return []recipecontract.AttributedWord{
			{Word: recipecontract.AlignedText{Text: "early", Span: recipecontract.SampleSpan{Start: 15, End: 40}}, Speakers: []string{"private-a"}},
			{Word: recipecontract.AlignedText{Text: "budget", Span: recipecontract.SampleSpan{Start: 40, End: 65}}, Speakers: []string{"private-b"}},
			{Word: recipecontract.AlignedText{Text: "late", Span: recipecontract.SampleSpan{Start: 70, End: 85}}, Speakers: []string{"private-b"}},
		}, nil
	}
	documents := []dataset.SearchDocument{
		{Name: "film", Title: "Slides", Media: clip.Descriptor.ID, Passages: []dataset.Passage{
			{Label: "intro", Text: "A chart", Page: 1}, {Label: "detail", Text: "Revenue grew", Page: 2}, {Label: "long", Text: strings.Repeat("<", 500), Page: 3}}},
		{Name: "talk", Title: "Meeting", Media: audio, Samples: 100, Passages: []dataset.Passage{{Label: "topic", Text: "Projected spending", Start: 10, End: 90}}},
	}
	report := testcheck.Must(curation.SearchDocuments(ctx, store, curation.SearchRequest{Documents: documents, Queries: []string{"Revenue", "spending"}}))(t)
	film, talk := "local://"+report.Sources["film"][0].Revision.DigestHex(), "local://"+report.Sources["talk"][0].Revision.DigestHex()
	p := agenttool.ResearchProtocol{Corpus: report.Corpus, Index: report.Index, Context: 1024, Prompt: 256, Answer: 256, Calls: 30, View: true, Listen: map[artifact.ID]artifact.ID{audio: run}}
	open := func(t *testing.T, protocol agenttool.ResearchProtocol) (*agenttool.Executor, map[string]agenttool.Manual) {
		t.Helper()
		e, manuals, err := agenttool.NewResearchTools(ctx, store, protocol, 40, heard)
		testcheck.NoError(t, err)
		byName := map[string]agenttool.Manual{}
		for _, m := range manuals {
			if m.Effect != agenttool.EffectInspection || m.Transport.Kind != agenttool.TransportBuiltin {
				t.Fatal(m)
			}
			byName[m.Name] = m
		}
		return e, byName
	}
	head, _ := store.Head()
	t.Cleanup(func() {
		if after, _ := store.Head(); head != after {
			t.Fatal("research mutated the corpus store")
		}
	})
	e, m := open(t, p)
	call := func(t *testing.T, name, args string, ok bool) string {
		t.Helper()
		result, err := e.Invoke(ctx, m[name], json.RawMessage(args))
		if (err == nil) != ok || ok && (!json.Valid(result) || len(result) > p.Context-p.Prompt-p.Answer) || !ok && result != nil {
			t.Fatalf("%s %s = %s, %v", name, args, result, err)
		}
		return string(result)
	}
	t.Run("trained calls", func(t *testing.T) {
		t.Parallel()
		got := call(t, "search", `{"query":"revenue"}`, true)
		if !strings.Contains(got, film) || strings.Contains(got, talk) {
			t.Fatal(got)
		}
		for _, filter := range []string{"rg -n -i 'REVENUE|net'", "grep 'grew'", "sed -n '2,2p'"} {
			line := call(t, "webterminal", fmt.Sprintf(`{"command":"browse %s | %s"}`, film, filter), true)
			if !strings.Contains(line, "Revenue grew") || !strings.Contains(line, `"page":2`) || strings.Contains(line, "A chart") {
				t.Fatal(line)
			}
		}
		line := call(t, "webterminal", fmt.Sprintf(`{"command":"browse %s"}`, film), true)
		if !strings.Contains(line, "Revenue grew") || strings.Contains(line, "long") {
			t.Fatal(line)
		}
		call(t, "webterminal", fmt.Sprintf(`{"command":"browse %s | sed -n '3,3p'"}`, film), false)
		for _, cmd := range []string{"browse https://example.org", "browse file:///tmp", "browse " + film + " | cat /etc/passwd", "browse " + film + "; echo x", "browse " + film + "\nls", "browse local://stale"} {
			call(t, "webterminal", fmt.Sprintf(`{"command":%q}`, cmd), false)
		}
	})
	t.Run("sampled pixels", func(t *testing.T) {
		t.Parallel()
		view := func(index int, ok bool) string {
			return call(t, "view", fmt.Sprintf(`{"url":%q,"frame":%d}`, film, index), ok)
		}
		var result struct {
			Frame, FPS int
			PNG        []byte
		}
		testcheck.NoError(t, json.Unmarshal([]byte(view(1, true)), &result))
		frame := testcheck.Must(png.Decode(bytes.NewReader(result.PNG)))(t)
		r, g, b, _ := frame.At(0, 0).RGBA()
		if result.Frame != 1 || result.FPS != 2 || r != 65535 || g != 0 || b != 0 {
			t.Fatalf("half-second frame %d at %d fps: %d %d %d", result.Frame, result.FPS, r, g, b)
		}
		view(2, false)
		view(-1, false)
	})
	t.Run("timing and permissions", func(t *testing.T) {
		t.Parallel()
		listen := func(start, end int, ok bool) string {
			return call(t, "listen", fmt.Sprintf(`{"url":%q,"start_sample":%d,"end_sample":%d}`, talk, start, end), ok)
		}
		got := listen(40, 80, true)
		if !strings.Contains(got, `"start":40,"end":65`) || !strings.Contains(got, `"speakers":[2]`) || strings.Contains(got, "private") || strings.Contains(got, "early") || strings.Contains(got, "late") {
			t.Fatal(got)
		}
		if earlier := listen(10, 50, true); !strings.Contains(earlier, `"speakers":[1]`) || !strings.Contains(earlier, "early") || strings.Contains(earlier, "budget") {
			t.Fatal(earlier)
		}
		listen(40, 81, false)
		listen(0, 40, false)
		listen(70, 91, false)
		listen(40, 40, false)

	})
	t.Run("session", func(t *testing.T) {
		t.Parallel()
		disabled := p
		disabled.Calls, disabled.Listen, disabled.View = 1, nil, false
		limited, tools := open(t, disabled)
		if len(tools) != 2 {
			t.Fatal(tools)
		}
		if _, err := limited.Invoke(ctx, m["view"], json.RawMessage(fmt.Sprintf(`{"url":%q,"frame":0}`, film))); err == nil {
			t.Fatal("ungranted visual exposed")
		}
		if _, err := limited.Invoke(ctx, m["search"], json.RawMessage(`{"query":"revenue"}`)); err == nil {
			t.Fatal("stale manual accepted")
		}
		testcheck.Must(limited.Invoke(ctx, tools["search"], json.RawMessage(`{"query":"revenue"}`)))(t)
		if _, err := limited.Invoke(ctx, tools["webterminal"], json.RawMessage(fmt.Sprintf(`{"command":"browse %s"}`, film))); err == nil {
			t.Fatal("shared call bound exceeded")
		}
		disabled.Context = disabled.Prompt + disabled.Answer
		if _, _, err := agenttool.NewResearchTools(ctx, store, disabled, 0, nil); err == nil {
			t.Fatal("empty context admitted")
		}
		disabled.Context = p.Context
		disabled.Corpus = testutil.ArtifactID(t, artifact.KindDataset, "moved")
		if _, _, err := agenttool.NewResearchTools(ctx, store, disabled, 0, nil); err == nil {
			t.Fatal("stale corpus admitted")
		}
	})
}
