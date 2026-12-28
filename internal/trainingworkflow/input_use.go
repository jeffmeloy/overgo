package trainingworkflow

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"unicode/utf8"

	"overgo/internal/artifact"
	"overgo/internal/curation"
	"overgo/internal/dataroot"
	"overgo/internal/dataset"
	"overgo/internal/evaluation"
	"overgo/internal/overgodb"
	"overgo/internal/strictjson"
	"overgo/internal/trainingdata"
	"overgo/internal/trainingprogram"
)

// Previously supplied restrictions and additional exclusions remain binding.
// A local source needs no sidecar to participate in the automatic checks.
type trainingUse struct {
	Sources []dataset.CatalogSource `json:"sources"`
	Scored  []struct {
		Reference string                `json:"reference"`
		SHA256    string                `json:"sha256"`
		Messages  []dataset.ChatMessage `json:"messages,omitempty"`
	} `json:"scored"`
}

type referenceSet struct {
	Catalog    artifact.ID    `json:"catalog,omitzero"`
	Suites     artifact.ID    `json:"suites,omitzero"`
	Imports    []artifact.ID  `json:"imports,omitempty"`
	Held       []TrainingItem `json:"held,omitempty"`
	Additional artifact.ID    `json:"additional,omitzero"`
}

type inputUse struct {
	references       referenceSet
	dataset, policy  artifact.ID
	held             map[string]string
	index            *curation.OverlapIndex
	selected, reads  []TrainingItem
	previous, resume artifact.ID
	supplemental     []artifact.ID
	admitted         map[string][]TrainingItem
}

func loadInputUse(ctx context.Context, reader artifact.Reader, source artifact.ID) (*inputUse, error) {
	store, ok := reader.(interface {
		DataRoots() dataroot.Roots
		ReadAtHead() *overgodb.HeadRead
	})
	if !ok || source.Kind() != artifact.KindDataset {
		return nil, errors.New("training input: missing data root or dataset")
	}
	roots := store.DataRoots()
	head := store.ReadAtHead()
	use := &inputUse{dataset: source, held: map[string]string{}, index: curation.NewIdentityIndex()}
	refs := &use.references
	var proof trainingUse
	path := filepath.Join(filepath.Dir(roots.Store), "training-use.json")
	raw, err := os.ReadFile(dataroot.ReadPath(path))
	if err == nil {
		if err := strictjson.DecodeBytes(raw, &proof); err != nil {
			return nil, fmt.Errorf("training input: %s: %w", path, err)
		}
		refs.Additional, err = artifact.IdentifyBytes(artifact.KindEvidence, raw)
	}
	if err != nil && !errors.Is(err, os.ErrNotExist) {
		return nil, err
	}
	original := source
	if render, ok := ctx.Value(renderingKey{}).(rendering); ok && render.rendered == source {
		original = render.source
		if _, err := dataset.CheckTrainingUse(ctx, head, source, proof.Sources); err != nil {
			return nil, err
		}
	}
	refs.Catalog, err = dataset.CheckTrainingUse(ctx, head, original, proof.Sources)
	if err != nil {
		return nil, err
	}
	for _, held := range proof.Scored {
		item := TrainingItem{Name: held.Reference, Digest: strings.ToLower(held.SHA256)}
		if held.Messages != nil {
			item.Content, err = curation.ConversationItem(dataset.Conversation{Messages: held.Messages})
			if err != nil || item.Content.Digest() != item.Digest {
				return nil, errors.Join(err, fmt.Errorf("training input: scored reference %q changed", held.Reference))
			}
		}
		if err := use.exclude(item); err != nil {
			return nil, err
		}
	}
	refs.Suites, err = evaluation.VisitScoredInputs(ctx, head, func(imported dataset.BenchmarkImport, record dataset.BenchmarkRecord) error {
		if record.Ordinal == 0 {
			refs.Imports = append(refs.Imports, imported.ID)
			if err := use.exclude(TrainingItem{Name: imported.ID.String(), Digest: imported.Spec.SHA256}); err != nil {
				return err
			}
		}
		for _, field := range record.Fields {
			if err := visitScoredValue(record.ID.String(), field.Name, field.Value, use.exclude); err != nil {
				return fmt.Errorf("training input: %s/%s: %w", record.ID, field.Name, err)
			}
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	if err := visitHeldFiles(ctx, roots, func(item TrainingItem) error {
		refs.Held = append(refs.Held, TrainingItem{Name: item.Name, Digest: item.Digest})
		return use.exclude(item)
	}); err != nil {
		return nil, err
	}
	for _, id := range []artifact.ID{source, original} {
		if name := use.held[id.DigestHex()]; name != "" {
			return nil, fmt.Errorf("training input: held-out overlap shared=1 with %s", name)
		}
	}
	use.policy, err = artifact.JSONID(artifact.KindEvidence, refs)
	return use, err
}

func (use *inputUse) exclude(item TrainingItem) error {
	if !dataset.ValidName(item.Name) || !artifact.ValidHexDigest(item.Digest) {
		return fmt.Errorf("training input: invalid scored reference %q", item.Name)
	}
	use.held[strings.ToLower(item.Digest)] = item.Name
	if item.Content.Digest() != "" {
		return use.index.Add(item.Name, item.Content)
	}
	return nil
}

// TrainingItem identifies one input from the values consumed by the trainer.
type TrainingItem struct {
	Name    string               `json:"name"`
	Digest  string               `json:"sha256"`
	Content curation.OverlapItem `json:"-"`
}

func BytesItem(name string, data []byte) TrainingItem {
	if len(data) == 0 {
		return TrainingItem{Name: name}
	}
	return TrainingItem{Name: name, Digest: fmt.Sprintf("%x", sha256.Sum256(data))}
}

func contentItem(name string, item curation.OverlapItem) TrainingItem {
	return TrainingItem{Name: name, Digest: item.Digest(), Content: item}
}

func TextItem(name, text string) (TrainingItem, error) {
	item, err := curation.QuestionItem(text)
	return contentItem(name, item), err
}

// CheckInputs checks a selection against the scored index and this run's
// own held items. Prose alone does not identify a templated task.
func (s SessionAuthority) CheckInputs(training, held []TrainingItem) (int, error) {
	if s.use == nil || len(training) == 0 {
		return 0, errors.New("training input: missing input proof or selection")
	}
	local := make(map[string]string, len(held))
	localIndex := curation.NewIdentityIndex()
	for _, item := range held {
		if item.Name == "" || !artifact.ValidHexDigest(item.Digest) {
			return 0, errors.New("training input: missing held-out identity")
		}
		local[strings.ToLower(item.Digest)] = item.Name
		if item.Content.Digest() != "" {
			if item.Content.Digest() != item.Digest {
				return 0, errors.New("training input: held item differs from content")
			}
			if err := localIndex.Add(item.Name, item.Content); err != nil {
				return 0, err
			}
		}
	}
	var first string
	shared := 0
	for _, item := range training {
		if item.Name == "" || !artifact.ValidHexDigest(item.Digest) {
			return 0, errors.New("training input: missing selected item identity")
		}
		item.Digest = strings.ToLower(item.Digest)
		ref := local[item.Digest]
		if ref == "" {
			ref = s.use.held[item.Digest]
		}
		if item.Content.Digest() != "" && ref == "" {
			if item.Content.Digest() != item.Digest {
				return 0, errors.New("training input: item digest differs from content")
			}
			for _, index := range []*curation.OverlapIndex{localIndex, s.use.index} {
				hit := index.Match(item.Content)
				switch hit.Kind {
				case "contained":
					// A local text document can be a short sample of a repeated
					// pattern. Only scored questions are checked inside wrappers.
					if index == localIndex {
						continue
					}
					fallthrough
				case "exact", "prefix":
					ref = hit.Reference
				}
				if ref != "" {
					break
				}
			}
		}
		if ref != "" {
			shared++
			if first == "" {
				first = fmt.Sprintf("%s with %s", item.Name, ref)
			}
		}
	}
	if shared > 0 {
		return shared, fmt.Errorf("training input: held-out overlap shared=%d of %d, first %s", shared, len(training), first)
	}
	if s.use.admitted == nil {
		s.use.admitted = map[string][]TrainingItem{}
	}
	for _, item := range training {
		read := TrainingItem{Name: item.Name, Digest: item.Digest}
		s.use.selected = append(s.use.selected, read)
		s.use.admitted[item.Name] = append(s.use.admitted[item.Name], read)
	}
	return 0, nil
}

// CheckSelection checks an independent ordered selection
// outside the recipe's dataset, including a closed-form fit without a recipe.
func (s SessionAuthority) CheckSelection(ctx context.Context, reader artifact.Reader, selected, held []TrainingItem) (artifact.ID, error) {
	id, err := artifact.JSONID(artifact.KindDataset, selected)
	if err != nil {
		return artifact.ID{}, err
	}
	use, err := loadInputUse(ctx, reader, id)
	if err != nil {
		return id, err
	}
	if s.use == nil {
		s.use = use
	} else if s.use.policy != use.policy {
		return id, errors.New("training input: policy changed during selection")
	}
	if _, err := s.CheckInputs(selected, held); err != nil {
		return id, err
	}
	s.use.supplemental = append(s.use.supplemental, id)
	return id, nil
}

// RecordInputs keeps selection and stream position beside the checkpoint
// and its resume sidecar. An objective's publisher runs under a fresh
// binding. Its caller records the materialized membership in runHeldout.
func (s SessionAuthority) RecordInputs(ctx context.Context, store artifact.Repository, checkpoint trainingprogram.Checkpoint, previous *trainingprogram.Checkpoint) error {
	content, err := s.inputEvidence(checkpoint, previous)
	if err != nil {
		return err
	}
	id := content.Descriptor.ID
	return PublishTrainingEvidence(ctx, store, TrainingEvidencePublication{Batch: artifact.Batch{
		Key: "training/evidence/inputs/" + id.String(), Contents: []artifact.Content{content}, Lineage: []artifact.Lineage{{Child: id, Parent: checkpoint.ID(), Relation: artifact.RelationDependsOn}},
	}})
}

// CheckRaw binds the exact bytes the route parsed. Text is checked both as
// bytes and as a normalized document. Structured routes also check their
// decoded items after selecting them.
func (s SessionAuthority) CheckRaw(data []byte) error {
	item := BytesItem("dataset", data)
	if s.use == nil || item.Digest != s.use.dataset.DigestHex() {
		return errors.New("training input: bytes differ from authorized dataset")
	}
	items := []TrainingItem{item}
	if utf8.Valid(data) && len(bytes.TrimSpace(data)) != 0 && !bytes.ContainsRune(data, 0) {
		if err := checkMarkers(data); err != nil {
			return err
		}
		text, err := TextItem("document", string(data))
		if err != nil {
			return err
		}
		items = append(items, text)
	}
	_, err := s.CheckInputs(items, nil)
	return err
}

func MediaItem(name string, value trainingdata.Value) (TrainingItem, error) {
	content, err := curation.DecodedItem(value)
	return contentItem(name, content), err
}

var inputContract = artifact.DocumentContract{Kind: artifact.KindEvidence, MediaType: artifact.JSONMediaType, Schema: "overgo/training-inputs/v1"}

type checkedInputs struct {
	References     *referenceSet                `json:"references,omitempty"`
	Policy         artifact.ID                  `json:"policy"`
	Dataset        artifact.ID                  `json:"dataset"`
	Supplemental   []artifact.ID                `json:"supplemental,omitempty"`
	Checkpoint     artifact.ID                  `json:"checkpoint"`
	Resume         artifact.ID                  `json:"resume"`
	Previous       artifact.ID                  `json:"previous,omitzero"`
	PreviousResume artifact.ID                  `json:"previous_resume,omitzero"`
	Stream         trainingprogram.DatasetState `json:"stream"`
	Selected       []TrainingItem               `json:"selected"`
	Reads          []TrainingItem               `json:"reads,omitempty"`
	Shared         *int                         `json:"shared"`
}

func (s SessionAuthority) inputEvidence(checkpoint trainingprogram.Checkpoint, previous *trainingprogram.Checkpoint) (artifact.Content, error) {
	use := s.use
	if use == nil || len(use.selected) == 0 {
		return artifact.Content{}, errors.New("training input: no checked selection")
	}
	if checkpoint.Dataset != use.dataset {
		return artifact.Content{}, errors.New("training input: checkpoint dataset differs from selection")
	}
	if previous != nil && previous.ID().Valid() {
		use.previous, use.resume = previous.ID(), previous.Resume
	}
	return artifact.JSONContent(inputContract, checkedInputs{&use.references, use.policy, use.dataset, use.supplemental, checkpoint.ID(), checkpoint.Resume, use.previous, use.resume, checkpoint.Stream, use.selected, use.reads, new(int)})
}

// ReadInput records a read only if the preflight admitted the same value.
func (s SessionAuthority) ReadInput(item TrainingItem) error {
	if s.use != nil {
		for _, selected := range s.use.admitted[item.Name] {
			if selected.Name == item.Name && selected.Digest == item.Digest {
				s.use.reads = append(s.use.reads, selected)
				return nil
			}
		}
	}
	return fmt.Errorf("training input: unselected read %q", item.Name)
}

func ValueItem(name string, value any) (TrainingItem, error) {
	id, err := artifact.JSONID(artifact.KindProfile, value)
	if err != nil {
		return TrainingItem{}, err
	}
	return TrainingItem{Name: name, Digest: id.DigestHex()}, nil
}

// A publisher's explicit marker survives JSON arrays, line records and
// nested wrappers. This is independent of the source's permission.
func checkMarkers(raw []byte) error {
	raw = bytes.TrimSpace(raw)
	if len(raw) == 0 || raw[0] != '{' && raw[0] != '[' || !bytes.ContainsRune(raw, '"') || !bytes.ContainsRune(raw, ':') {
		return nil
	}
	d := json.NewDecoder(bytes.NewReader(raw))
	d.UseNumber()
	var key string
	for {
		token, err := d.Token()
		if errors.Is(err, io.EOF) {
			return nil
		}
		if err != nil {
			return fmt.Errorf("training input: cannot inspect publisher marker: %w", err)
		}
		// The next token after a key is its value, including an opening
		// delimiter. Keep walking nested objects even inside metadata.
		if name, ok := token.(string); ok && bytes.HasPrefix(bytes.TrimLeft(raw[d.InputOffset():], " \n\r\t"), []byte(":")) {
			key = strings.ToLower(strings.ReplaceAll(name, "-", "_"))
			continue
		}
		prohibited := false
		switch key {
		case "canary_string":
			if token != nil && token != "" {
				return errors.New("training input: prohibited canary")
			}
		case "terms", "license", "use":
			if text, ok := token.(string); ok {
				prohibited = dataset.ProhibitedTerms(text) || key == "use" && strings.EqualFold(text, dataset.UseEval)
			}
		case "training_permitted":
			prohibited = token != true
		case "do_not_train", "no_train", "no_training", "training_prohibited", "eval_only", "evaluation_only":
			prohibited = token != nil && token != "" && token != false && token != "false"
		}
		if prohibited {
			return errors.New("training input: prohibited by publisher")
		}
		key = ""
	}
}
