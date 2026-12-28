package dataset

import (
	"context"
	"errors"
	"fmt"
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

// ReadSearchCorpus visits one verified revision at a time in name order.
func ReadSearchCorpus(ctx context.Context, store artifact.Reader, id artifact.ID, visit func(SearchDocument) error) error {
	corpus, err := documentCodec().Require(ctx, store, id)
	if err != nil {
		return err
	}
	if corpus.Type != TypeVersion {
		return errors.New("dataset: search requires a corpus version")
	}
	for _, asset := range corpus.Assets {
		d, err := artifact.RequireCanonicalJSON[SearchDocument](ctx, store, searchDocument, asset.Artifact)
		if err != nil {
			return err
		}
		if d.Name != asset.Name || uint64(len(d.Passages)) != asset.Records {
			return fmt.Errorf("dataset: stale search asset %q", asset.Name)
		}
		if err := visit(d); err != nil {
			return err
		}
	}
	return nil
}
