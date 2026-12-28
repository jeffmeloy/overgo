package dataset

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"
	"unicode/utf8"

	"overgo/internal/artifact"
)

var searchDocument = artifact.DocumentContract{Kind: artifact.KindDatasetShard, MediaType: artifact.JSONMediaType, Schema: "overgo/search-document/v1"}

// Each asset of a search corpus names a whole document revision, including
// the labels and coordinates supplied with its text. Media is an existing
// file identity. Import never follows a path or derives text from media.
type SearchDocument struct {
	Name     string      `json:"name"`
	Title    string      `json:"title"`
	Media    artifact.ID `json:"media,omitzero"`
	Samples  uint64      `json:"samples,omitempty"`
	Passages []Passage   `json:"passages"`
}

// Passage locates a labelled snippet on a one-based page or in an
// absolute half-open interval of the recording's samples.
type Passage struct {
	Label string `json:"label"`
	Text  string `json:"text"`
	Page  uint64 `json:"page,omitempty"`
	Start uint64 `json:"start_sample,omitempty"`
	End   uint64 `json:"end_sample,omitempty"`
}

func (d SearchDocument) Validate() error {
	if !utf8.ValidString(d.Name) || !ValidName(d.Name) || !utf8.ValidString(d.Title) || !ValidName(d.Title) || len(d.Passages) == 0 ||
		d.Media.Valid() && d.Media.Kind() != artifact.KindFile || d.Samples > 0 && !d.Media.Valid() {
		return fmt.Errorf("dataset: invalid search document %q", d.Name)
	}
	for i, p := range d.Passages {
		page := d.Samples == 0 && p.Page > 0 && p.Start == 0 && p.End == 0
		span := p.Page == 0 && p.Start < p.End && p.End <= d.Samples
		if !utf8.ValidString(p.Label) || !ValidName(p.Label) || !utf8.ValidString(p.Text) || strings.TrimSpace(p.Text) == "" || !page && !span {
			return fmt.Errorf("dataset: invalid passage %d in %q", i, d.Name)
		}
	}
	return nil
}

// PublishSearchCorpus commits all revisions and their canonical membership
// together. An edit to a locator alone changes both identities.
func PublishSearchCorpus(ctx context.Context, store artifact.Repository, docs []SearchDocument) (artifact.ID, error) {
	var assets []Asset
	var batch artifact.Batch
	for _, d := range docs {
		if err := d.Validate(); err != nil {
			return artifact.ID{}, err
		}
		content, err := artifact.JSONContent(searchDocument, d)
		if err != nil {
			return artifact.ID{}, err
		}
		id := content.Descriptor.ID
		assets = append(assets, Asset{Name: d.Name, Artifact: id, Records: uint64(len(d.Passages))})
		batch.Contents = append(batch.Contents, content)
		if d.Media.Valid() {
			batch.Lineage = append(batch.Lineage, artifact.DependencyLineage(id, d.Media)...)
		}
	}
	corpus, err := NewVersion(assets)
	if err != nil {
		return artifact.ID{}, err
	}
	content, err := corpus.Content()
	if err != nil {
		return artifact.ID{}, err
	}
	batch.Key = "dataset/search/" + corpus.ID.String()
	batch.Contents = append(batch.Contents, content)
	batch.Lineage = append(batch.Lineage, corpus.Lineage()...)
	_, err = artifact.Publish(ctx, store, batch)
	return corpus.ID, err
}

// PassageLocator identifies one occurrence, even when a page contains
// several identical labels. Number is one-based within this revision.
type PassageLocator struct {
	Document string      `json:"document"`
	Revision artifact.ID `json:"revision"`
	Number   int         `json:"number"`
	Page     uint64      `json:"page,omitempty"`
	Start    uint64      `json:"start_sample,omitempty"`
	End      uint64      `json:"end_sample,omitempty"`
}

func (a Asset) Locate(number int, p Passage) PassageLocator {
	return PassageLocator{a.Name, a.Artifact, number, p.Page, p.Start, p.End}
}

func searchVersion(ctx context.Context, store artifact.Reader, id artifact.ID) (Document, error) {
	corpus, err := documentCodec().Require(ctx, store, id)
	if err != nil {
		return Document{}, err
	}
	if corpus.Type != TypeVersion {
		return Document{}, errors.New("dataset: search requires a corpus version")
	}
	return corpus, nil
}

// ReadSearch loads the exact document revision of a verified corpus member.
func (a Asset) ReadSearch(ctx context.Context, store artifact.Reader) (SearchDocument, error) {
	d, err := artifact.RequireCanonicalJSON[SearchDocument](ctx, store, searchDocument, a.Artifact)
	if err != nil {
		return SearchDocument{}, err
	}
	if d.Name != a.Name || uint64(len(d.Passages)) != a.Records {
		return SearchDocument{}, fmt.Errorf("dataset: stale search asset %q", a.Name)
	}
	return d, nil
}

// ResolvePassage checks membership before opening the named revision.
// Coordinates are checked against the stored passage and never used as
// offsets into media supplied by the caller.
func ResolvePassage(ctx context.Context, store artifact.Reader, corpusID artifact.ID, loc PassageLocator) (Passage, error) {
	corpus, err := searchVersion(ctx, store, corpusID)
	if err != nil {
		return Passage{}, err
	}
	i, ok := slices.BinarySearchFunc(corpus.Assets, loc.Document, func(a Asset, name string) int { return strings.Compare(a.Name, name) })
	if !ok || corpus.Assets[i].Artifact != loc.Revision {
		return Passage{}, errors.New("dataset: passage revision is not in this corpus")
	}
	asset := corpus.Assets[i]
	d, err := asset.ReadSearch(ctx, store)
	if err != nil {
		return Passage{}, err
	}
	if loc.Number <= 0 || loc.Number > len(d.Passages) {
		return Passage{}, errors.New("dataset: invalid passage number")
	}
	p := d.Passages[loc.Number-1]
	if asset.Locate(loc.Number, p) != loc {
		return Passage{}, errors.New("dataset: passage coordinates changed")
	}
	return p, nil
}

// ReadSearchCorpus visits one verified revision at a time in name order.
func ReadSearchCorpus(ctx context.Context, store artifact.Reader, id artifact.ID, visit func(Asset, SearchDocument) error) error {
	corpus, err := searchVersion(ctx, store, id)
	if err != nil {
		return err
	}
	for _, asset := range corpus.Assets {
		d, err := asset.ReadSearch(ctx, store)
		if err != nil {
			return err
		}
		if err := visit(asset, d); err != nil {
			return err
		}
	}
	return nil
}
