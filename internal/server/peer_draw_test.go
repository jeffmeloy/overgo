package server

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"image"
	"image/png"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/bookstudio"
	"overgo/internal/operation"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
)

func TestPeerDrawSurvivesDisconnect(t *testing.T) {
	t.Parallel()
	h, w, _, _ := nativeMediaProtocolFixture(t)
	ctx := t.Context()
	cap := &w.capabilities[0]
	for _, name := range []string{"width", "height", "seed"} {
		cap.Controls = append(cap.Controls, workflowControl{Name: name, Type: workflowControlInteger})
	}
	cap.Controls = append(cap.Controls, workflowControl{Name: "reference_1", Type: workflowControlArtifact, Media: "image"})
	local := overgodbtest.Open(t, t.TempDir())
	studio := &bookstudio.Studio{Store: local, Folder: t.TempDir()}
	portrait := testcheck.Must(artifact.DocumentContract{Kind: artifact.KindFile, MediaType: "image/png", Schema: "overgo/attachment/v1"}.ContentBytes(tinyPNG(t).Data))(t)
	testcheck.Must(artifact.Publish(ctx, local, artifact.Batch{Key: "portrait", Contents: []artifact.Content{portrait}}))(t)
	model := cap.Recipe.String()
	movie := bookstudio.Film{Script: bookstudio.Script{Title: "Harbour", Characters: []bookstudio.Character{{ID: "finn", Name: "Finn", Outfits: []bookstudio.Outfit{{Name: "coat", Look: "black coat"}, {Name: "suit", Look: "navy suit"}}}}},
		Models: bookstudio.Models{Draw: model, Redraw: model}, Made: map[string]bookstudio.Made{"picture/finn/coat": {File: portrait.Descriptor.ID}}}
	film := testcheck.Must(studio.Create(ctx, movie, "private book"))(t)
	pic := bookstudio.Picture{Of: "finn", Outfit: "suit"}
	var calls, fetches, draws atomic.Int32
	var edit atomic.Bool
	server := httptest.NewServer(http.HandlerFunc(func(out http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		if r.Header.Get("Authorization") != "Bearer peer-only" {
			t.Error("wrong peer key")
		}
		if r.URL.Path == "/artifacts/content" {
			switch fetches.Add(1) {
			case 1:
				out.Header().Set("Content-Length", "100")
				_, _ = out.Write([]byte("truncated"))
				return
			case 2:
				_, _ = out.Write([]byte("corrupt"))
				return
			}
			if edit.Load() {
				_, err := studio.Change(ctx, film.ID, func(f *bookstudio.Film) error { f.Script.Title = "Edited"; return nil })
				if err != nil {
					t.Error(err)
				}
			}
		}
		h.ServeHTTP(out, r)
	}))
	defer server.Close()
	peer := bookstudio.DrawPeer{Name: "colab", Server: server.URL, Recipe: cap.Recipe, Key: "peer-only"}
	draw := func(c context.Context, approval string) (bookstudio.PeerDraw, error) {
		return studio.DrawOnPeer(c, peer, "colab", film.ID, pic, approval)
	}
	if _, err := studio.DrawOnPeer(ctx, peer, "other", film.ID, pic, ""); err == nil {
		t.Fatal("undeclared peer")
	}
	plan := testcheck.Must(draw(ctx, ""))(t)
	preview := mustJSON(t, plan)
	if strings.Contains(preview, "peer-only") || strings.Contains(preview, "private book") || !strings.Contains(preview, portrait.Descriptor.ID.DigestHex()) || !strings.Contains(preview, "navy suit") {
		t.Fatal(preview)
	}
	if _, err := draw(ctx, "other"); !errors.Is(err, bookstudio.ErrChanged) || calls.Load() != 0 {
		t.Fatal("unapproved upload", err, calls.Load())
	}
	var buf bytes.Buffer
	testcheck.NoError(t, png.Encode(&buf, image.NewGray(image.Rect(0, 0, plan.Input.Width, plan.Input.Height))))
	content := testcheck.Must(artifact.DocumentContract{Kind: artifact.KindOutput, MediaType: "image/png", Schema: "overgo/test-picture/v1"}.ContentBytes(buf.Bytes()))(t)
	testcheck.Must(artifact.Publish(ctx, h.config.Repository, artifact.Batch{Key: "peer-output", Contents: []artifact.Content{content}}))(t)
	interrupted, cancel := context.WithCancel(ctx)
	defer cancel()
	release := make(chan struct{})
	unblock := sync.OnceFunc(func() { close(release) })
	defer unblock()
	w.answer = func(_ WorkflowCapability, input json.RawMessage) (operation.Completion, bool) {
		if !bytes.Contains(input, []byte(portrait.Descriptor.ID.String())) || bytes.Contains(input, []byte("private book")) {
			t.Error(string(input))
		}
		if draws.Add(1) == 1 {
			cancel()
			<-release
		}
		result := w.completion[recipe.TaskImageGen]
		result.Outputs = []artifact.ID{content.Descriptor.ID}
		return result, true
	}
	if _, err := draw(interrupted, plan.Approval); !errors.Is(err, context.Canceled) {
		t.Fatalf("lost in flight: %v", err)
	}
	unblock()
	if _, err := draw(ctx, plan.Approval); err == nil || fetches.Load() != 1 {
		t.Fatalf("lost after completion: %v", err)
	}
	if _, err := draw(ctx, plan.Approval); err == nil || !strings.Contains(err.Error(), "digest") {
		t.Fatalf("corrupt response: %v", err)
	}
	if got := testcheck.Must(studio.Film(ctx, film.ID))(t); got.Revision != film.Revision {
		t.Fatal("premature attachment")
	}
	done := testcheck.Must(draw(ctx, plan.Approval))(t)
	saved := testcheck.Must(studio.Film(ctx, film.ID))(t)
	if draws.Load() != 1 || saved.Revision != film.Revision+1 || saved.Made["picture/finn/suit"].File != done.File || done.File.Digest() != content.Descriptor.ID.Digest() {
		t.Fatal(draws.Load(), saved.Made)
	}
	if _, err := draw(ctx, plan.Approval); err == nil {
		t.Fatal("overwrote attached output")
	}
	film = testcheck.Must(studio.Create(ctx, movie, "second book"))(t)
	next := testcheck.Must(draw(ctx, ""))(t)
	edit.Store(true)
	if _, err := draw(ctx, next.Approval); !errors.Is(err, bookstudio.ErrChanged) {
		t.Fatalf("stale draw: %v", err)
	}
	before := calls.Load()
	if _, err := draw(ctx, next.Approval); !errors.Is(err, bookstudio.ErrChanged) || calls.Load() != before {
		t.Fatal("stale approval sent", err)
	}
	if current := testcheck.Must(studio.Film(ctx, film.ID))(t); current.Script.Title != "Edited" || current.Made["picture/finn/suit"].File.Valid() {
		t.Fatal(current.Made)
	}
}
