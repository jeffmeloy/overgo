package bookstudio

import (
	"archive/zip"
	"bytes"
	"encoding/json"
	"errors"
	"strings"
	"testing"

	"overgo/internal/media"
	"overgo/internal/testcheck"
)

func TestCastPackIsASnapshot(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	m := newServed(t)
	src := river()
	portrait := m.keep([]byte("coat"), media.PNGMediaType)
	sample := m.keep(testcheck.Must(media.EncodeWAVPCM16(tone(1), 44100))(t), media.WAVMediaType)
	src.Script.Characters[0].Description = "Ferry captain"
	src.Script.Voices[0].Preset = "alto"
	src.Made = map[string]Made{"picture/ines/coat": {File: portrait}}
	p := Presenter{ID: "Mae", Framing: "bust", Layout: "full", Description: "Blue glasses", Portrait: portrait, LikenessConsent: true, Sample: sample, VoiceConsent: true, Transcript: "On the river."}
	src.Production.Presenters = []Presenter{p}
	source := m.create(src)
	project := func(name string) *Film {
		return m.create(Film{Script: Script{Title: name}, Production: Production{Mode: readScript, Reading: "A reading."}})
	}
	change := func(f *Film, action, id, version, value string) error {
		_, err := m.do("edit", Edit{Film: f.ID, Revision: f.Revision, At: []string{"cast", action, id}, Was: json.RawMessage(version), To: json.RawMessage(value)})
		return err
	}
	save := func(f *Film, id, version, value string) error { return change(f, "save", id, version, value) }
	copyPack := func(f *Film, id, version string) error { return change(f, "copy", id, version, "null") }
	const approved = `{"character":"ines","consent":true,"scope":"transfer"}`
	for _, bad := range []string{`{"character":"ines","scope":"transfer"}`, `{"character":"ines","consent":true}`, `{"presenter":"other","consent":true,"scope":"local"}`} {
		if err := save(source, "captain", "0", bad); err == nil {
			t.Fatalf("accepted %s", bad)
		}
	}
	testcheck.NoError(t, save(source, "captain", "0", approved))
	dest := project("Next")
	testcheck.NoError(t, copyPack(dest, "captain", "1"))
	if err := copyPack(dest, "captain", "1"); !errors.Is(err, ErrChanged) {
		t.Fatalf("stale project: %v", err)
	}
	copied := m.film(dest.ID)
	if c := copied.Script.character("ines"); c == nil || c.Description != "Ferry captain" || len(c.Outfits) != 2 || c.Outfits[1].Garments[0] != "green coat" || copied.Script.voiceOf("ines").Preset != "alto" || copied.Made["picture/ines/coat"].File != portrait {
		t.Fatalf("missing cast material: %+v", copied)
	}
	// Check the public snapshot, including its saved style, on a second store handle.
	before := testcheck.Must(m.do("film", askPart{Film: dest.ID, At: []string{"cast_packs"}}))(t)
	if !strings.Contains(before, `"id":"captain"`) || !strings.Contains(before, `"version":1`) || !strings.Contains(before, `"medium":"ink drawing"`) {
		t.Fatalf("missing source: %s", before)
	}
	source = testcheck.Must(m.Change(ctx, source.ID, func(f *Film) error {
		f.Script.Characters[0].Outfits[1].Garments[0] = "red coat"
		f.Script.Look.Medium = "oil"
		return nil
	}))(t)
	testcheck.NoError(t, save(source, "captain", "1", approved))
	if err := save(source, "captain", "1", approved); !errors.Is(err, ErrChanged) {
		t.Fatalf("stale save: %v", err)
	}
	if err := copyPack(project("Another"), "captain", "1"); !errors.Is(err, ErrChanged) {
		t.Fatalf("stale pack: %v", err)
	}
	if got := testcheck.Must(m.child.Film(ctx, dest.ID))(t); got.Revision != copied.Revision || got.Script.Characters[0].Outfits[1].Garments[0] != "green coat" || before != testcheck.Must(m.do("film", askPart{Film: dest.ID, At: []string{"cast_packs"}}))(t) {
		t.Fatal("library edit rewrote previous copy")
	}
	var out bytes.Buffer
	testcheck.NoError(t, m.ExportBundle(ctx, dest.ID, &out))
	target, in := portableStudio(t)
	testcheck.Must(in.ImportBundle(ctx, testcheck.Must(zip.NewReader(bytes.NewReader(out.Bytes()), int64(out.Len())))(t)))(t)
	if f := testcheck.Must(target.Film(ctx, dest.ID))(t); f.Made["picture/ines/coat"].File != portrait || f.Script.Characters[0].Outfits[1].Garments[0] != "green coat" {
		t.Fatal("approved snapshot did not travel")
	}

	testcheck.NoError(t, save(source, "reader", "0", `{"presenter":"Mae","consent":true,"scope":"local"}`))
	reader := project("Private")
	// A permitted revision large enough to flush the ZIP writer would
	// leak if the export started writing before checking the later ones.
	reader = testcheck.Must(m.Change(ctx, reader.ID, func(f *Film) error {
		f.Script.Notes = strings.Repeat("Opening notes. ", 1024)
		return nil
	}))(t)
	testcheck.NoError(t, copyPack(reader, "reader", "1"))
	reader = m.film(reader.ID)
	if got := reader.Production.PresenterFor(""); got == nil || *got != p {
		t.Fatalf("presenter copy: %+v", got)
	}
	blocked := func(id string, historyOnly bool) {
		t.Helper()
		out.Reset()
		refused := func(err error) {
			t.Helper()
			if err == nil || !strings.Contains(err.Error(), "transfer") || out.Len() != 0 {
				t.Fatalf("%s: transfer wrote %d bytes, err %v", id, out.Len(), err)
			}
		}
		refused(m.ExportBundle(ctx, id, &out))
		if !historyOnly {
			before := len(m.asked)
			_, err := m.DrawOnPeer(ctx, DrawPeer{Name: "lab", Server: m.Server}, "lab", id, Picture{Of: "ines"}, "old")
			refused(err)
			if len(m.asked) != before {
				t.Fatal("restricted project contacted a peer")
			}
			refused(m.Export(ctx, id, &out, nil))
			refused(m.Give(ctx, id, "film", nil, func(string) { t.Fatal("gave restricted film") }))
		}
	}
	blocked(reader.ID, false)
	if err := save(reader, "wider", "0", `{"presenter":"Mae","consent":true,"scope":"transfer"}`); err == nil {
		t.Fatal("re-saving a local copy widened its consent")
	}
	if err := save(source, "reader", "1", `{"presenter":"Mae","consent":true,"scope":"project"}`); err == nil {
		t.Fatal("project restriction locked another project out of its cast")
	}
	if err := m.edit(reader.ID, []string{"cast_packs", "reader", "scope"}, `"local"`, `"transfer"`); err == nil {
		t.Fatal("edited the snapshot's consent")
	}
	reader = testcheck.Must(m.history(ctx, askHistory{Film: reader.ID}))(t)
	if len(reader.Production.Presenters) != 0 {
		t.Fatal("undo left a presenter")
	}
	blocked(reader.ID, true)
	// Move the alias to a different voice and likeness. Neither new name
	// nor new version grants permission to transfer the older material.
	source = testcheck.Must(m.Change(ctx, source.ID, func(f *Film) error {
		f.Production.Presenters[0] = Presenter{ID: "Mae", Framing: "bust", Layout: "full", Description: "Red hat", Preset: "soprano"}
		return nil
	}))(t)
	testcheck.NoError(t, save(source, "reader", "1", `{"presenter":"Mae","consent":true,"scope":"local"}`))
	blocked(reader.ID, true)
	// The portrait is also the picture on the earlier character card,
	// saved before the library knew about the restriction.
	blocked(dest.ID, false)
	for _, each := range []Presenter{
		{ID: "New", Framing: "bust", Layout: "full", Sample: sample, VoiceConsent: true},
		{ID: "Other", Framing: "headshot", Layout: "pip", Description: p.Description},
		{ID: "Third", Framing: "bust", Layout: "full", Preset: "soprano"},
	} {
		f := project("Alias")
		testcheck.NoError(t, m.edit(f.ID, []string{"production", "presenters"}, "null", string(testcheck.Must(json.Marshal([]Presenter{each}))(t))))
		blocked(f.ID, false)
		if err := m.child.Export(ctx, f.ID, &out, nil); err == nil || !strings.Contains(err.Error(), "transfer") {
			t.Fatalf("second store handle missed consent: %v", err)
		}
	}
	testcheck.NoError(t, save(source, "only-here", "0", `{"character":"tomas","scope":"project","consent":true}`))
	if err := copyPack(reader, "only-here", "1"); err == nil || !strings.Contains(err.Error(), "project") {
		t.Fatalf("project consent: %v", err)
	}
	if err := m.edit(reader.ID, []string{"script", "characters"}, "null", string(testcheck.Must(json.Marshal(source.Script.Characters[1:]))(t))); err == nil || !strings.Contains(err.Error(), "project") {
		t.Fatalf("copied project-only cast: %v", err)
	}
}
