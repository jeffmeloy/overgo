package bookstudio

import (
	"context"
	"errors"
	"fmt"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/overgodb"
	"overgo/internal/strictjson"
)

const (
	castAlias      = "bookstudio/cast/"
	castIndexAlias = "bookstudio/cast-index"
)

func castRecord() artifact.DocumentContract {
	return artifact.DocumentContract{Kind: artifact.KindCheckpoint, MediaType: artifact.JSONMediaType, Schema: "overgo/bookstudio-cast/v1"}
}

// The film keeps the reviewed version and scope outside the editable script
// and production. Its working cards and files are ordinary project inputs.
type CastSource struct {
	ID      string `json:"id"`
	Version int    `json:"version"`
	Film    string `json:"film"`
	Scope   string `json:"scope"`
	Look    Look   `json:"look"`
}

type castPack struct {
	CastSource
	Character *Character      `json:"character,omitzero"`
	Voice     *Voice          `json:"voice,omitzero"`
	Presenter *Presenter      `json:"presenter,omitzero"`
	Made      map[string]Made `json:"made,omitzero"`
}

type castSelection struct {
	Character string `json:"character"`
	Presenter string `json:"presenter"`
	Scope     string `json:"scope"`
	Consent   bool   `json:"consent"`
}

func (f *Film) pack(id string, version int, pick castSelection) (castPack, error) {
	pack := castPack{CastSource: CastSource{ID: id, Version: version, Film: f.ID, Scope: pick.Scope, Look: f.Script.Look}, Made: map[string]Made{}}
	if !pick.Consent || pick.Scope != "project" && pick.Scope != "local" && pick.Scope != "transfer" {
		return pack, errors.New("confirm permission to save and use the likeness and voice within the selected scope")
	}
	if (pick.Character == "") == (pick.Presenter == "") {
		return pack, errors.New("choose one character or presenter")
	}
	if pick.Presenter != "" {
		saved := f.Production.presenter(pick.Presenter)
		if saved == nil {
			return pack, errors.New("choose a saved presenter")
		}
		p := *saved
		pack.Presenter = &p
		pick.Character = p.Character
		if p.Character == "" && !p.Portrait.Valid() {
			portrait, _, _, err := f.presenterPicture(&p)
			if err != nil {
				return pack, err
			}
			p.Portrait, p.LikenessConsent = portrait, portrait.Valid()
		}
	}
	if pick.Character != "" {
		c := f.Script.character(pick.Character)
		if c == nil {
			return pack, errors.New("choose a saved character")
		}
		pack.Character = c
		if v := f.Script.voiceOf(c.ID); v != nil {
			pack.Voice = v
			if f.Made[voiceKey(v.ID)].File.Valid() {
				m, err := f.voice(v)
				if err != nil {
					return pack, err
				}
				pack.Made[voiceKey(v.ID)] = Made{File: m.File, Seconds: m.Seconds}
			}
		}
		// A missing attachment is optional. A stale one cannot silently
		// disappear from a reviewed snapshot.
		pictures := []Picture{{Of: c.ID}}
		for _, o := range c.Outfits {
			pictures = append(pictures, Picture{Of: c.ID, Outfit: o.Name})
		}
		for _, p := range pictures {
			if !f.Made[p.key()].File.Valid() {
				continue
			}
			m, err := f.picture(p)
			if err != nil {
				return pack, err
			}
			pack.Made[p.key()] = Made{File: m.File}
		}
	}
	return pack, nil
}

func (p castPack) apply(f *Film) error {
	if p.Scope == "project" && f.ID != p.Film {
		return errors.New("this cast pack is only approved for its source project")
	}
	if find(f.CastPacks, func(saved *CastSource) bool { return saved.ID == p.ID }) != nil {
		return errors.New("this project already has a copy of that pack")
	}
	if p.Character != nil {
		f.Script.Characters = append(f.Script.Characters, *p.Character)
	}
	if p.Voice != nil {
		f.Script.Voices = append(f.Script.Voices, *p.Voice)
	}
	if p.Presenter != nil {
		f.Production.Presenters = append(f.Production.Presenters, *p.Presenter)
		if f.Production.Presenter == "" {
			f.Production.Presenter = p.Presenter.ID
		}
	}
	for key, m := range p.Made {
		if f.Made[key].File.Valid() {
			return fmt.Errorf("the project already has %s", key)
		}
		f.Made[key] = m
	}
	f.CastPacks = append(f.CastPacks, p.CastSource)
	return nil
}

// A save advances only the library alias. A copy is a single undoable
// project edit. Both require the version the editor actually displayed.
func (st *Studio) editCast(ctx context.Context, edit Edit) (*Film, error) {
	action, id := edit.At[1], edit.At[2]
	if id == "" || slug(id) != id {
		return nil, errors.New("use small letters, digits and hyphens for a cast pack ID")
	}
	var version int
	if err := strictjson.DecodeBytes(edit.Was, &version); err != nil {
		return nil, err
	}
	return st.Change(ctx, edit.Film, func(f *Film) error {
		if f.Revision != edit.Revision {
			return ErrChanged
		}
		at, found, err := st.Store.ResolveAlias(ctx, castAlias+id)
		if err != nil {
			return err
		}
		var pack castPack
		if found {
			pack, err = artifact.RequireJSON[castPack](ctx, st.Store, castRecord(), at)
			if err != nil {
				return err
			}
		}
		if pack.Version != version {
			return ErrChanged
		}
		switch action {
		case "copy":
			if !found {
				return errors.New("choose a saved cast pack")
			}
			before := f.Production
			if err := pack.apply(f); err != nil {
				return err
			}
			return st.checkProduction(ctx, f, before)
		case "save":
			var pick castSelection
			if err := strictjson.DecodeBytes(edit.To, &pick); err != nil {
				return err
			}
			pack, err = f.pack(id, version+1, pick)
			if err != nil {
				return err
			}
			return st.savePack(ctx, pack, at)
		default:
			return errors.New("choose save or copy for a cast pack")
		}
	})
}

func (st *Studio) savePack(ctx context.Context, pack castPack, previous artifact.ID) error {
	inputs := Film{ID: pack.Film, Made: map[string]Made{}}
	if err := pack.apply(&inputs); err != nil {
		return err
	}
	if err := st.checkPresenters(ctx, inputs.Production, Production{}); err != nil {
		return err
	}
	files := inputs.files()
	reader := st.Store.ReadAtHead()
	index, err := st.castIndex(ctx, reader)
	if err != nil {
		return err
	}
	if err := index.check(&inputs, files); err != nil {
		return err
	}
	if limit := inputs.limit; limit != nil && (pack.Scope == "transfer" || limit.Scope == "project" && pack.Scope != "project") {
		return errors.New("this cast pack would widen the approved use or transfer scope")
	}
	// A new project-only grant must not lock the owner out of another
	// existing film that already uses the same material.
	if pack.Scope == "project" {
		proposed := castIndex{limits: make(map[string]*CastSource)}
		for _, key := range inputs.castKeys(files) {
			proposed.limits[key] = &pack.CastSource
		}
		active := overgodb.DocumentQuery{Contracts: []artifact.DocumentContract{filmRecord}, AliasPrefixes: []string{filmAlias}, Order: overgodb.DocumentOldestFirst}
		_, err := reader.VisitDocuments(ctx, active, func(v overgodb.DocumentView) error {
			f, err := artifact.DecodeJSON[Film](filmRecord, v.Content, v.Content.Descriptor.ID)
			if err != nil {
				return err
			}
			if err := proposed.check(&f, nil); err != nil {
				return fmt.Errorf("cannot restrict this cast to one project because %q already uses it", f.ID)
			}
			return nil
		})
		if err != nil {
			return err
		}
	}
	record, err := artifact.JSONContent(castRecord(), pack)
	if err != nil {
		return err
	}
	id := record.Descriptor.ID
	if previous.Valid() {
		files = append(files, previous)
	}
	aliases := []artifact.AliasBinding{
		artifact.AliasMove(castAlias+pack.ID, id, previous),
		artifact.AliasMove(castIndexAlias, id, index.head),
	}
	batch, err := artifact.NewDocumentBatch(castAlias+pack.ID+"/"+id.DigestHex(), []artifact.Content{record},
		artifact.UniqueDependencyLineage(id, files...), aliases)
	if err != nil {
		return err
	}
	if _, err = artifact.Publish(ctx, st.Store, batch); err == nil {
		st.changed()
	}
	return err
}

// A renamed presenter, a copied voice or a portrait used on another track
// still carries its consent. Look at every saved version, including those
// superseded in the library. Match bytes across file and output kinds.
func (f *Film) castKeys(files []artifact.ID) []string {
	var keys []string
	for _, file := range files {
		keys = append(keys, file.DigestHex())
	}
	add := func(kind, value string) {
		if value = strings.TrimSpace(value); value != "" {
			keys = append(keys, kind+"/"+value)
		}
	}
	for _, p := range f.Production.Presenters {
		add("portrait", p.Description)
		add("preset", p.Preset)
	}
	for _, c := range f.Script.Characters {
		add("portrait", c.Description)
		add("portrait", c.Look)
		for _, o := range c.Outfits {
			add("portrait", o.Look)
		}
	}
	for _, v := range f.Script.Voices {
		add("voice", v.Profile)
		add("preset", v.Preset)
	}
	return keys
}

// The two aliases move together. A film read needs one alias lookup,
// regardless of how many times a pack has been revised. A different store
// handle can update the library without leaving this process's index stale.
type castIndex struct {
	head    artifact.ID
	limits  map[string]*CastSource
	library []CastSource
}

func (st *Studio) castIndex(ctx context.Context, reader *overgodb.HeadRead) (*castIndex, error) {
	head, found, err := reader.ResolveAlias(ctx, castIndexAlias)
	if err != nil {
		return nil, err
	}
	if index := st.cast.Load(); index != nil && index.head == head {
		return index, nil
	}
	index := &castIndex{head: head, limits: make(map[string]*CastSource)}
	if !found {
		st.cast.Store(index)
		return index, nil
	}
	_, err = reader.VisitDocuments(ctx, overgodb.DocumentQuery{Contracts: []artifact.DocumentContract{castRecord()}, Order: overgodb.DocumentNewestFirst}, func(v overgodb.DocumentView) error {
		pack, err := artifact.DecodeJSON[castPack](castRecord(), v.Content, v.Content.Descriptor.ID)
		if err != nil {
			return err
		}
		current, _, err := reader.ResolveAlias(ctx, castAlias+pack.ID)
		if err != nil {
			return err
		}
		if current == v.Content.Descriptor.ID {
			index.library = append(index.library, pack.CastSource)
		}
		if pack.Scope == "transfer" {
			return nil
		}
		inputs := Film{ID: pack.Film, Made: map[string]Made{}}
		if err := pack.apply(&inputs); err != nil {
			return err
		}
		source := pack.CastSource
		for _, key := range inputs.castKeys(inputs.files()) {
			if prev := index.limits[key]; prev == nil || prev.Scope != "project" && pack.Scope == "project" {
				index.limits[key] = &source
			}
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	st.cast.Store(index)
	return index, nil
}

func (st *Studio) checkCast(ctx context.Context, f *Film, files []artifact.ID) error {
	index, err := st.castIndex(ctx, st.Store.ReadAtHead())
	if err != nil {
		return err
	}
	return index.check(f, files)
}

func (index *castIndex) check(f *Film, files []artifact.ID) error {
	f.limit = nil
	if len(index.limits) == 0 {
		return nil
	}
	if files == nil {
		files = f.files()
	}
	for _, key := range f.castKeys(files) {
		if limit := index.limits[key]; limit != nil {
			if limit.Scope == "project" && limit.Film != f.ID {
				return fmt.Errorf("cast pack %q is only approved for its source project", limit.ID)
			}
			if f.limit == nil || limit.Scope == "project" {
				f.limit = limit
			}
		}
	}
	return nil
}

func (f *Film) allowTransfer() error {
	limit := f.limit
	if limit == nil {
		limit = find(f.CastPacks, func(c *CastSource) bool { return c.Scope != "transfer" })
	}
	if limit != nil {
		return fmt.Errorf("cast pack %q version %d has no permission for transfer", limit.ID, limit.Version)
	}
	return nil
}
