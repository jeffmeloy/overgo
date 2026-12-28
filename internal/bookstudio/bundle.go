package bookstudio

import (
	"archive/zip"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/capabilityruntime"
	"overgo/internal/overgodb"
	"overgo/internal/recipe"
	"overgo/internal/recipecontract"
	"overgo/internal/runrecord"
	"overgo/internal/speechactivity"
	"overgo/internal/strictjson"
)

const activitySchema = "overgo/audio-activity/v1"

var bundleRecord = artifact.DocumentContract{Kind: artifact.KindCheckpoint, MediaType: artifact.JSONMediaType, Schema: "overgo/bookstudio-bundle/v1"}

// The index names immutable documents. No file paths, aliases, store locations
// or arbitrary lineage supplied by the sender are applied to the destination.
type filmBundle struct {
	Film       string                   `json:"film"`
	Head       artifact.ID              `json:"head"`
	History    []artifact.Descriptor    `json:"history"`
	Files      []artifact.Descriptor    `json:"files"`
	Analysis   []artifact.Descriptor    `json:"analysis"`
	Detections []pageAnalysis           `json:"detections,omitzero"`
	Output     map[string][]artifact.ID `json:"output,omitzero"`
}

// History includes background writes that Before, Changed and After skip.
// Reconstruct file and undo edges from the actual revisions on both sides.
type bundleHistory struct {
	limits     *castIndex
	revisions  map[artifact.ID]bool
	files      map[artifact.ID]bool
	recordings map[artifact.ID]bool
	latest     Film
	lineage    []artifact.Lineage
}

func (h *bundleHistory) add(id string, content artifact.Content) error {
	at := content.Descriptor.ID
	f, err := artifact.DecodeJSON[Film](filmRecord, content, at)
	if err != nil {
		return err
	}
	if f.ID != id || id == "" || slug(id) != id || f.Revision != len(h.revisions)+1 {
		return fmt.Errorf("invalid or incomplete history for %q at revision %d", id, f.Revision)
	}
	if err := f.Script.named(); err != nil {
		return err
	}
	// These two references are strings in a film. ID fields were checked
	// by the decoder, but files() would silently skip malformed strings.
	for key, choice := range f.Keep {
		if _, err := artifact.ParseID(choice); err != nil {
			return fmt.Errorf("invalid approval for %q: %w", key, err)
		}
	}
	for _, takes := range f.Takes {
		for _, take := range takes {
			if r := take.Inputs; r != nil {
				for _, refs := range [][]reference{r.Pictures, r.Voices} {
					for _, ref := range refs {
						if !artifact.ValidHexDigest(ref.SHA256) {
							return fmt.Errorf("invalid reference on take %s", take.Clip)
						}
					}
				}
			}
		}
	}
	if f.Cut != nil {
		for suffix, name := range map[string]string{".mp4": f.Cut.Film, ".srt": f.Cut.Subtitles} {
			if name == "" && suffix == ".srt" {
				continue
			}
			base, ok := strings.CutSuffix(name, suffix)
			if !ok || base == "" || base != slug(base) {
				return fmt.Errorf("unsafe cut name %q", name)
			}
		}
	}
	for _, parent := range []artifact.ID{f.Before, f.Changed, f.After} {
		if parent.Valid() && !h.revisions[parent] {
			return fmt.Errorf("missing earlier film revision %s", parent)
		}
	}
	if h.revisions == nil {
		h.revisions = make(map[artifact.ID]bool)
		h.files = make(map[artifact.ID]bool)
		h.recordings = make(map[artifact.ID]bool)
	}
	if f.Soundtrack != nil {
		for _, piece := range f.Soundtrack.Mix {
			h.recordings[piece.File] = true
			if piece.Native.Valid() {
				h.recordings[piece.Native] = true
			}
		}
	}
	files := f.files()
	if err := h.limits.check(&f, files); err != nil {
		return err
	}
	if err := f.allowTransfer(); err != nil {
		return err
	}
	edges := artifact.UniqueDependencyLineage(at, files...)
	for _, edge := range edges {
		if !h.revisions[edge.Parent] {
			switch edge.Parent.Kind() {
			case artifact.KindFile, artifact.KindOutput, artifact.KindRecipe:
				h.files[edge.Parent] = true
			default:
				return fmt.Errorf("unexpected film dependency %s", edge.Parent)
			}
		}
	}
	h.lineage = append(h.lineage, edges...)
	h.revisions[at], h.latest = true, f
	return nil
}

func (h *bundleHistory) analysis(c artifact.Content, parent artifact.ID) error {
	d := c.Descriptor
	var source artifact.ID
	switch d.Schema {
	case speechactivity.SpeechTurnsContract().Schema:
		result, err := artifact.DecodeCanonicalJSON[recipecontract.SpeechTurns](speechactivity.SpeechTurnsContract(), c)
		if err != nil {
			return err
		}
		source = result.Source.Audio
	case activitySchema:
		result, err := artifact.DecodeCanonicalJSON[recipecontract.ActivitySegments](artifact.DocumentContract{Kind: artifact.KindOutput, MediaType: artifact.JSONMediaType, Schema: d.Schema}, c)
		if err != nil {
			return err
		}
		source = result.Source.Audio
	default:
		return fmt.Errorf("unknown film analysis %q", d.Schema)
	}
	if !h.files[source] || parent.Valid() && parent != source {
		return fmt.Errorf("analysis for unrelated recording %s", source)
	}
	h.lineage = append(h.lineage, artifact.DependencyLineage(d.ID, source)...)
	return nil
}

// The page detector binds its spans through the exact request carrying the
// audio. A run can also cite other inputs, which must never receive the spans.
type pageAnalysis struct {
	Audio artifact.ID         `json:"audio"`
	Run   artifact.Descriptor `json:"run"`
	Spans artifact.Descriptor `json:"spans"`
}

func pageRequest(audio []byte) (artifact.Content, error) {
	request := speechactivity.DetectionRequest{
		Audio: audio, MaximumSamples: speechactivity.PageSamples, MemoryBytes: speechactivity.PageMemoryBytes,
	}
	if err := speechactivity.ValidateDetectionRequest(request); err != nil {
		return artifact.Content{}, err
	}
	return capabilityruntime.RequestContent(string(recipe.TaskActivityDetection), request)
}

func orderChildren(children []artifact.Lineage) {
	slices.SortFunc(children, func(a, b artifact.Lineage) int { return artifact.CompareID(a.Child, b.Child) })
}

func (b *filmBundle) pageAnalysis(ctx context.Context, reader artifact.Reader, audio artifact.Content, write func(artifact.Content) error) error {
	req, err := pageRequest(audio.Data)
	if err != nil {
		return err
	}
	children, err := reader.Children(ctx, req.Descriptor.ID)
	if err != nil {
		return err
	}
	orderChildren(children)
	for _, edge := range children {
		if edge.Child.Kind() != artifact.KindRun || edge.Relation != artifact.RelationDependsOn {
			continue
		}
		run, err := runrecord.RequireExactRun(ctx, reader, edge.Child)
		if err != nil {
			return err
		}
		if run.Request != req.Descriptor.ID || run.Outcome != runrecord.OutcomeSucceeded {
			continue
		}
		for _, id := range run.Outputs {
			d, _, err := reader.Artifact(ctx, id)
			if err != nil {
				return err
			}
			if d.Schema != "overgo/activity-segments/v1" {
				continue
			}
			record, err := run.Content()
			if err != nil {
				return err
			}
			spans, err := artifact.RequireTypedContent(ctx, reader, id)
			if err != nil {
				return err
			}
			b.Detections = append(b.Detections, pageAnalysis{audio.Descriptor.ID, record.Descriptor, d})
			if err := write(record); err != nil {
				return err
			}
			if err := write(spans); err != nil {
				return err
			}
		}
	}
	return nil
}

// Rebuild the request from the recording so the bundle carries its audio
// once. Keep only the detector's dependencies and outputs by identity.
func (p pageAnalysis) restore(audio []byte, read func(artifact.Descriptor) (artifact.Content, error), batch *artifact.Batch, held map[artifact.ID]bool) error {
	request, err := pageRequest(audio)
	if err != nil {
		return err
	}
	record, err := read(p.Run)
	if err != nil {
		return err
	}
	run, err := runrecord.ParseRun(record.Data)
	if err != nil {
		return err
	}
	canonical, err := run.Content()
	if err != nil {
		return err
	}
	if canonical.Descriptor != p.Run || run.Request != request.Descriptor.ID || run.Outcome != runrecord.OutcomeSucceeded || !slices.Contains(run.Outputs, p.Spans.ID) {
		return errors.New("activity run does not bind this recording and result")
	}
	spans, err := read(p.Spans)
	if err != nil {
		return err
	}
	var segments []recipecontract.ActivitySegment
	if err := strictjson.DecodeBytes(spans.Data, &segments); err != nil {
		return err
	}
	for _, segment := range segments {
		if err := segment.Span.Validate(); err != nil {
			return err
		}
	}
	result, err := speechactivity.SegmentsContent(segments)
	if err != nil {
		return err
	}
	if result.Descriptor != p.Spans {
		return errors.New("invalid activity result")
	}
	for _, c := range []artifact.Content{request, record, spans} {
		if !held[c.Descriptor.ID] {
			batch.Contents = append(batch.Contents, c)
			held[c.Descriptor.ID] = true
		}
	}
	batch.Lineage = append(batch.Lineage, run.Lineage()...)
	return nil
}

// ExportBundle writes one snapshot of a project. A document's kind is part
// of its identity, but the archive needs its bytes only once per digest.
func (st *Studio) ExportBundle(ctx context.Context, id string, to io.Writer) error {
	st.changing.Lock()
	defer st.changing.Unlock()
	if err := st.Store.Refresh(ctx); err != nil {
		return err
	}
	reader := st.Store.ReadAtHead()
	head, found, err := reader.ResolveAlias(ctx, filmAlias+id)
	if err != nil {
		return err
	}
	if !found {
		return fmt.Errorf("there is no film %q", id)
	}
	b := filmBundle{Film: id, Head: head}
	archive := zip.NewWriter(to)
	written := map[string]bool{}
	write := func(c artifact.Content) error {
		name := c.Descriptor.ID.DigestHex()
		if written[name] {
			return nil
		}
		written[name] = true
		w, err := archive.CreateHeader(&zip.FileHeader{Name: name, Method: zip.Store})
		if err != nil {
			return err
		}
		_, err = w.Write(c.Data)
		return err
	}
	var h bundleHistory
	h.limits, err = st.castIndex(ctx, reader)
	if err != nil {
		return err
	}
	// A restored history can be introduced by a single commit in digest
	// order. Revision numbers, not store insertion order, define its order.
	revisions := map[int]artifact.ID{}
	_, err = reader.VisitDocuments(ctx, overgodb.DocumentQuery{Contracts: []artifact.DocumentContract{filmRecord}, Order: overgodb.DocumentOldestFirst}, func(v overgodb.DocumentView) error {
		var key struct {
			ID       string
			Revision int
		}
		if err := json.Unmarshal(v.Content.Data, &key); err != nil {
			return err
		}
		if key.ID == id {
			if revisions[key.Revision].Valid() {
				return fmt.Errorf("ambiguous revision %d of %s", key.Revision, id)
			}
			revisions[key.Revision] = v.Content.Descriptor.ID
		}
		return nil
	})
	if err != nil {
		return err
	}
	if revisions[len(revisions)] != head {
		return errors.New("film history does not reach its head")
	}
	for i := 1; i <= len(revisions); i++ {
		c, err := artifact.RequireTypedContent(ctx, reader, revisions[i])
		if err != nil {
			return err
		}
		if err := h.add(id, c); err != nil {
			return err
		}
		b.History = append(b.History, c.Descriptor)
	}
	// No revision may leave until all have passed the transfer check.
	// Read again at the pinned head instead of buffering a project's history.
	for _, d := range b.History {
		c, err := artifact.RequireTypedContent(ctx, reader, d.ID)
		if err != nil {
			return err
		}
		if err := write(c); err != nil {
			return err
		}
	}
	for _, file := range slices.SortedFunc(maps.Keys(h.files), artifact.CompareID) {
		c, err := artifact.RequireTypedContent(ctx, reader, file)
		if err != nil {
			return err
		}
		b.Files = append(b.Files, c.Descriptor)
		if err := write(c); err != nil {
			return err
		}
		if h.recordings[file] {
			if err := b.pageAnalysis(ctx, reader, c, write); err != nil {
				return err
			}
		}
		children, err := reader.Children(ctx, file)
		if err != nil {
			return err
		}
		orderChildren(children)
		for _, edge := range children {
			if edge.Child.Kind() != artifact.KindOutput || edge.Relation != artifact.RelationDependsOn {
				continue
			}
			d, _, err := reader.Artifact(ctx, edge.Child)
			if err != nil {
				return err
			}
			if d.Schema != speechactivity.SpeechTurnsContract().Schema && d.Schema != activitySchema {
				continue
			}
			child, err := artifact.RequireTypedContent(ctx, reader, edge.Child)
			if err != nil {
				return err
			}
			if err := h.analysis(child, file); err != nil {
				return err
			}
			b.Analysis = append(b.Analysis, d)
			if err := write(child); err != nil {
				return err
			}
		}
	}
	if h.latest.Cut != nil {
		b.Output, err = st.bundleCut(ctx, &h.latest, func(c artifact.Content) error {
			id := c.Descriptor.ID
			if h.files[id] {
				return nil
			}
			h.files[id] = true
			b.Files = append(b.Files, c.Descriptor)
			return write(c)
		})
		if err != nil {
			return err
		}
	}
	index, err := artifact.JSONContent(bundleRecord, b)
	if err != nil {
		return err
	}
	if err := write(index); err != nil {
		return err
	}
	if err := archive.SetComment(bundleRecord.Schema + "/" + index.Descriptor.ID.DigestHex()); err != nil {
		return err
	}
	return archive.Close()
}

// A local output may exceed the single-document limit. A previously imported
// output already has ordered pieces and can be copied without a temporary file.
func (st *Studio) bundleCut(ctx context.Context, film *Film, add func(artifact.Content) error) (map[string][]artifact.ID, error) {
	held, found, err := st.savedOutput(ctx, film)
	if err != nil {
		return nil, err
	}
	if found {
		b, err := artifact.RequireJSON[filmBundle](ctx, st.Store, bundleRecord, held)
		if err != nil {
			return nil, err
		}
		for _, name := range []string{film.Cut.Film, film.Cut.Subtitles} {
			for _, part := range b.Output[name] {
				c, err := artifact.RequireTypedContent(ctx, st.Store, part)
				if err != nil {
					return nil, err
				}
				if err := add(c); err != nil {
					return nil, err
				}
			}
		}
		return b.Output, nil
	}
	root, err := os.OpenRoot(st.Folder)
	if err != nil {
		return nil, err
	}
	defer root.Close()
	home, err := root.OpenRoot(film.ID)
	if err != nil {
		return nil, err
	}
	defer home.Close()
	output := map[string][]artifact.ID{}
	for _, name := range []string{film.Cut.Film, film.Cut.Subtitles} {
		if name == "" {
			continue
		}
		f, err := home.Open(name)
		if err != nil {
			return nil, err
		}
		defer f.Close()
		info, err := f.Stat()
		if err != nil {
			return nil, err
		}
		if !info.Mode().IsRegular() || name == film.Cut.Film && (info.Size() == 0 || film.Cut.Bytes != 0 && info.Size() != film.Cut.Bytes) {
			return nil, fmt.Errorf("invalid film output %q", name)
		}
		output[name] = nil
		for left := info.Size(); left > 0; {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			data := make([]byte, min(left, artifact.MaxContentBytes))
			if _, err := io.ReadFull(f, data); err != nil {
				return nil, err
			}
			c, err := st.attachment(ctx, data, "application/octet-stream")
			if err != nil {
				return nil, err
			}
			if err := add(c); err != nil {
				return nil, err
			}
			output[name] = append(output[name], c.Descriptor.ID)
			left -= int64(len(data))
		}
	}
	return output, nil
}

// ImportBundle admits exactly the members the history, analyses and current
// cut require. Nothing is extracted. Even the finished cut is published in
// the same transaction, in pieces small enough for individual store reads.
func (st *Studio) ImportBundle(ctx context.Context, archive *zip.Reader) (Saved, error) {
	members := map[string]*zip.File{}
	for _, f := range archive.File {
		if !artifact.ValidHexDigest(f.Name) || members[f.Name] != nil || !f.Mode().IsRegular() ||
			f.Method != zip.Store || f.UncompressedSize64 != f.CompressedSize64 || f.UncompressedSize64 > artifact.MaxContentBytes {
			return Saved{}, fmt.Errorf("invalid film bundle member %q", f.Name)
		}
		members[f.Name] = f
	}
	raw := make(map[string][]byte)
	read := func(d artifact.Descriptor) (artifact.Content, error) {
		if err := ctx.Err(); err != nil {
			return artifact.Content{}, err
		}
		name := d.ID.DigestHex()
		if data, ok := raw[name]; ok {
			c := artifact.Content{Descriptor: d, Data: data}
			return c, c.Validate()
		}
		f := members[name]
		if f == nil || f.UncompressedSize64 != d.Size {
			return artifact.Content{}, fmt.Errorf("missing or truncated film member %s", d.ID)
		}
		stream, err := f.Open()
		if err != nil {
			return artifact.Content{}, err
		}
		defer stream.Close()
		c, err := artifact.ReadContentFrom(d, stream)
		if err == nil {
			raw[name] = c.Data
			delete(members, name)
		}
		return c, err
	}
	key, ok := strings.CutPrefix(archive.Comment, bundleRecord.Schema+"/")
	if !ok || members[key] == nil {
		return Saved{}, errors.New("missing film bundle index")
	}
	indexID, err := artifact.ParseID("checkpoint:sha256:" + key)
	if err != nil {
		return Saved{}, err
	}
	desc, err := bundleRecord.Descriptor(indexID, members[key].UncompressedSize64)
	if err != nil {
		return Saved{}, err
	}
	index, err := read(desc)
	if err != nil {
		return Saved{}, err
	}
	b, err := artifact.DecodeJSON[filmBundle](bundleRecord, index, indexID)
	if err != nil {
		return Saved{}, err
	}
	if len(b.History) == 0 || b.History[len(b.History)-1].ID != b.Head {
		return Saved{}, errors.New("missing film head")
	}
	batch := artifact.Batch{Key: "bookstudio/bundle/" + key}
	var h bundleHistory
	if err := st.Store.Refresh(ctx); err != nil {
		return Saved{}, err
	}
	h.limits, err = st.castIndex(ctx, st.Store.ReadAtHead())
	if err != nil {
		return Saved{}, err
	}
	for _, d := range b.History {
		c, err := read(d)
		if err != nil {
			return Saved{}, err
		}
		if err := h.add(b.Film, c); err != nil {
			return Saved{}, err
		}
		batch.Contents = append(batch.Contents, c)
	}
	for _, d := range b.Analysis {
		c, err := read(d)
		if err != nil {
			return Saved{}, err
		}
		if err := h.analysis(c, artifact.ID{}); err != nil {
			return Saved{}, err
		}
		batch.Contents = append(batch.Contents, c)
	}
	if cut := h.latest.Cut; cut != nil {
		if len(b.Output[cut.Film]) == 0 {
			return Saved{}, errors.New("missing film output")
		}
		if _, ok := b.Output[cut.Subtitles]; cut.Subtitles != "" && !ok {
			return Saved{}, errors.New("missing subtitles")
		}
		var parts []artifact.ID
		for name, chunks := range b.Output {
			if name == "" || name != cut.Film && name != cut.Subtitles {
				return Saved{}, errors.New("unexpected film output")
			}
			for _, file := range chunks {
				if file.Kind() != artifact.KindFile {
					return Saved{}, errors.New("invalid film output part")
				}
				h.files[file] = true
				parts = append(parts, file)
			}
		}
		alias, err := h.latest.outputAlias()
		if err != nil {
			return Saved{}, err
		}
		batch.Contents = append(batch.Contents, index)
		batch.Aliases = append(batch.Aliases, artifact.AliasMove(alias, indexID, artifact.ID{}))
		h.lineage = append(h.lineage, artifact.UniqueDependencyLineage(indexID, append(parts, b.Head)...)...)
	} else if len(b.Output) != 0 {
		return Saved{}, errors.New("unexpected film output")
	}
	for _, d := range b.Files {
		if !h.files[d.ID] || d.Schema == "" || d.MediaType == "" || d.Schema == filmRecord.Schema {
			return Saved{}, fmt.Errorf("unexpected film file %s", d.ID)
		}
		delete(h.files, d.ID)
		c, err := read(d)
		if err != nil {
			return Saved{}, err
		}
		batch.Contents = append(batch.Contents, c)
	}
	batch.Lineage = h.lineage
	if cut := h.latest.Cut; cut != nil && cut.Bytes != 0 {
		var total int64
		for _, part := range b.Output[cut.Film] {
			total += int64(len(raw[part.DigestHex()]))
		}
		if total != cut.Bytes {
			return Saved{}, errors.New("incomplete film output")
		}
	}
	if len(b.Detections) > 0 {
		held := make(map[artifact.ID]bool)
		for _, c := range batch.Contents {
			held[c.Descriptor.ID] = true
		}
		for _, detection := range b.Detections {
			if !h.recordings[detection.Audio] {
				return Saved{}, errors.New("unrelated activity recording")
			}
			if err := detection.restore(raw[detection.Audio.DigestHex()], read, &batch, held); err != nil {
				return Saved{}, err
			}
		}
		for _, edge := range batch.Lineage[len(h.lineage):] {
			for _, id := range []artifact.ID{edge.Parent, edge.Child} {
				if !held[id] {
					batch.Artifacts = append(batch.Artifacts, artifact.Descriptor{ID: id})
					held[id] = true
				}
			}
		}
	}
	if len(h.files) != 0 || len(members) != 0 {
		return Saved{}, errors.New("film bundle contents disagree with its history")
	}
	st.changing.Lock()
	defer st.changing.Unlock()
	if err := st.Store.Refresh(ctx); err != nil {
		return Saved{}, err
	}
	if index, _, err := st.Store.ResolveAlias(ctx, castIndexAlias); err != nil {
		return Saved{}, err
	} else if index != h.limits.head {
		return Saved{}, ErrChanged
	}
	alias := filmAlias + b.Film
	current, found, err := st.Store.ResolveAlias(ctx, alias)
	if err != nil {
		return Saved{}, err
	}
	if found && current != b.Head {
		return Saved{}, fmt.Errorf("film %q already has a different revision", b.Film)
	}
	batch.Aliases = append(batch.Aliases, artifact.AliasMove(alias, b.Head, artifact.ID{}))
	if _, err := artifact.Publish(ctx, st.Store, batch); err != nil {
		return Saved{}, err
	}
	if !found {
		st.changed()
	}
	return Saved{Film: b.Film, Revision: h.latest.Revision}, nil
}

func (f *Film) outputAlias() (string, error) {
	key, err := digest(f.ID, f.Cut)
	return "bookstudio/output/" + key, err
}

func (st *Studio) savedOutput(ctx context.Context, f *Film) (artifact.ID, bool, error) {
	alias, err := f.outputAlias()
	if err != nil {
		return artifact.ID{}, false, err
	}
	return st.Store.ResolveAlias(ctx, alias)
}

func (st *Studio) withCut(ctx context.Context, film *Film, name string, use func(string) error) error {
	id, found, err := st.savedOutput(ctx, film)
	if err != nil {
		return err
	}
	if !found {
		return use(filepath.Join(st.Folder, film.ID, name))
	}
	b, err := artifact.RequireJSON[filmBundle](ctx, st.Store, bundleRecord, id)
	if err != nil {
		return err
	}
	return st.stored(ctx, nil, func(dir string) error {
		f, err := os.Create(filepath.Join(dir, name))
		if err != nil {
			return err
		}
		for _, part := range b.Output[name] {
			c, err := artifact.RequireTypedContent(ctx, st.Store, part)
			if err == nil {
				_, err = f.Write(c.Data)
			}
			if err != nil {
				return errors.Join(err, f.Close())
			}
		}
		if err := f.Close(); err != nil {
			return err
		}
		return use(f.Name())
	})
}
