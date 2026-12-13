// Package finding owns the store's findings surface: the live adversarial
// register skill.md Evidence Standards names. A finding is a typed, immutable,
// content-addressed document with an owner surface, evidence lineage, a
// closure path, and a failable check -- findings persist while live, close
// only with an implemented fix plus failable check, refute only with direct
// counter-evidence.
package finding

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strings"
	"sync"

	"overgo/internal/artifact"
	"overgo/internal/strictjson"
	"overgo/internal/textcheck"
)

const (
	Version   uint16 = 1
	MediaType        = "application/vnd.overgo.finding+json"
	Schema           = "overgo/finding/v1"
)

type Severity string

const (
	SeverityLow    Severity = "low"
	SeverityMedium Severity = "medium"
	SeverityHigh   Severity = "high"
)

type Status string

const (
	StatusOpen    Status = "open"
	StatusClosed  Status = "closed"
	StatusRefuted Status = "refuted"
	// StatusDeferred records an owner decision to keep a finding parked with
	// a stated reason; it is acknowledged debt, not a live row.
	StatusDeferred Status = "deferred"
)

var contract = artifact.DocumentContract{
	Kind: artifact.KindEvidence, MediaType: MediaType, Schema: Schema,
}

var codec = sync.OnceValue(func() artifact.DocumentCodec[Document] {
	return artifact.DocumentCodec[Document]{
		Name: "finding", Contract: contract,
		Decode: func(data []byte, value *Document) error { return strictjson.DecodeBytes(data, value) },
		Encode: func(document Document) ([]byte, error) {
			document.ID = artifact.ID{}
			return json.Marshal(document)
		},
		Canonicalize: canonicalize,
		Clone:        artifact.DeepCopy[Document](),
		Identity:     func(document Document) artifact.ID { return document.ID },
		SetIdentity:  func(document *Document, id artifact.ID) { document.ID = id },
	}
})

// Document: one live finding.
type Document struct {
	Version       uint16        `json:"version"`
	Title         string        `json:"title"`
	Severity      Severity      `json:"severity"`
	Status        Status        `json:"status"`
	OwnerSurfaces []artifact.ID `json:"owner_surfaces"`
	Evidence      []artifact.ID `json:"evidence"`
	ClosurePath   string        `json:"closure_path"`
	FailableCheck string        `json:"failable_check"`
	ID            artifact.ID   `json:"-"`
}

func New(
	title string,
	severity Severity,
	status Status,
	ownerSurfaces, evidence []artifact.ID,
	closurePath, failableCheck string,
) (Document, error) {
	return codec().New(Document{
		Version: Version, Title: title, Severity: severity, Status: status,
		OwnerSurfaces: slices.Clone(ownerSurfaces), Evidence: slices.Clone(evidence),
		ClosurePath: closurePath, FailableCheck: failableCheck,
	})
}

func Parse(data []byte) (Document, error)             { return codec().Parse(data) }
func Normalize(data []byte) (Document, []byte, error) { return codec().Normalize(data) }
func (d Document) Content() (artifact.Content, error) { return codec().Content(d) }
func (d Document) Lineage() []artifact.Lineage {
	parents := append(slices.Clone(d.OwnerSurfaces), d.Evidence...)
	edges := make([]artifact.Lineage, len(parents))
	for index, parent := range parents {
		edges[index] = artifact.Lineage{Child: d.ID, Parent: parent, Relation: artifact.RelationDependsOn}
	}
	return edges
}

// NewTextBatch packages an agent-authored finding and its textual owner and
// evidence anchors into one atomic store commit. The typed document remains
// the authority; text inputs are content-addressed parents, not a side ledger.
func NewTextBatch(title string, severity Severity, ownerSurfaces, evidence []string, closurePath, failableCheck string) (Document, artifact.Batch, error) {
	owners, ownerContents, err := textContents(artifact.KindFile, ownerSurfaces)
	if err != nil {
		return Document{}, artifact.Batch{}, err
	}
	evidenceIDs, evidenceContents, err := textContents(artifact.KindEvidence, evidence)
	if err != nil {
		return Document{}, artifact.Batch{}, err
	}
	document, err := New(title, severity, StatusOpen, owners, evidenceIDs, closurePath, failableCheck)
	if err != nil {
		return Document{}, artifact.Batch{}, err
	}
	content, err := document.Content()
	if err != nil {
		return Document{}, artifact.Batch{}, err
	}
	contents := append(append(ownerContents, evidenceContents...), content)
	batch, err := artifact.NewDocumentBatch("finding/"+document.ID.String(), contents, document.Lineage(), nil)
	return document, batch, err
}

// NewLeftOutBatch builds a typed open finding for one changed path a scoped
// landing left outside stepRef's commit, under a cross-OS failable check that
// fails while the path stays dirty and passes once clean (SQA-533). If an open
// finding is already bound to path's active alias, it returns that finding with
// alreadyOpen=true so repeated landings do not mint duplicate findings.
func NewLeftOutBatch(ctx context.Context, reader artifact.Reader, stepRef, rawPath, commit string) (Document, artifact.Batch, bool, error) {
	cleaned := strings.TrimSpace(strings.ReplaceAll(rawPath, "\\", "/"))
	if cleaned == "" {
		return Document{}, artifact.Batch{}, false, errors.New("finding: left-out finding requires a path")
	}
	aliasName := LeftOutAliasPrefix + cleaned
	previous, hadAlias, err := artifact.ResolveAlias(ctx, reader, aliasName)
	if err != nil {
		return Document{}, artifact.Batch{}, false, err
	}
	if hadAlias {
		_, disposed, err := Disposition(ctx, reader, previous)
		if err != nil {
			return Document{}, artifact.Batch{}, false, err
		}
		if !disposed {
			return Document{ID: previous}, artifact.Batch{}, true, nil
		}
	}
	ref := strings.TrimSpace(stepRef)
	shortCommit := strings.TrimSpace(commit)
	if len(shortCommit) > 12 {
		shortCommit = shortCommit[:12]
	}
	title := leftOutTitle + cleaned
	evidence := []string{leftOutStep + ref + leftOutLanded + shortCommit + leftOutPath + cleaned}
	closure := fmt.Sprintf("Land the left-out changes to %s under their own plan step or revert them intentionally and close this finding.", cleaned)
	check := fmt.Sprintf("go run ./cmd/finding -clean %s", cleaned)
	owners, ownerContents, err := textContents(artifact.KindFile, []string{cleaned})
	if err != nil {
		return Document{}, artifact.Batch{}, false, err
	}
	evidenceIDs, evidenceContents, err := textContents(artifact.KindEvidence, evidence)
	if err != nil {
		return Document{}, artifact.Batch{}, false, err
	}
	document, err := New(title, SeverityMedium, StatusOpen, owners, evidenceIDs, closure, check)
	if err != nil {
		return Document{}, artifact.Batch{}, false, err
	}
	content, err := document.Content()
	if err != nil {
		return Document{}, artifact.Batch{}, false, err
	}
	alias := artifact.AliasBinding{Name: aliasName, Target: document.ID}
	if hadAlias {
		alias = artifact.AliasMove(aliasName, document.ID, previous)
	}
	contents := append(append(ownerContents, evidenceContents...), content)
	batch, err := artifact.NewDocumentBatch("finding/"+document.ID.String(), contents, document.Lineage(), []artifact.AliasBinding{alias})
	return document, batch, false, err
}

// The words a left-out finding is filed in (NewLeftOutBatch) and read back by (ReadLeftOut): its title is
// leftOutTitle and its path, and its evidence names the landing as leftOutStep, the step, leftOutLanded, the
// commit, leftOutPath and the path.
const (
	leftOutTitle  = "Path left outside a scoped landing: "
	leftOutStep   = "step "
	leftOutLanded = " landed as "
	leftOutPath   = " leaving out "
)

// LeftOut is the landing a left-out finding (NewLeftOutBatch) records: the step that landed, the commit it landed as,
// abbreviated as it was filed, and the path the landing left out of that commit.
type LeftOut struct {
	Step, Commit, Path string
}

// ReadLeftOut reads the landing a left-out finding records from its evidence, in the words NewLeftOutBatch filed it
// in, and false for a finding of any other kind.
func ReadLeftOut(ctx context.Context, reader artifact.Reader, document Document) (LeftOut, bool, error) {
	path, filed := strings.CutPrefix(document.Title, leftOutTitle)
	if !filed {
		return LeftOut{}, false, nil
	}
	for _, id := range document.Evidence {
		content, found, err := artifact.ReadContent(ctx, reader, id)
		if err != nil || !found {
			return LeftOut{}, false, err
		}
		landing, named := strings.CutSuffix(string(content.Data), leftOutPath+path)
		landing, stepNamed := strings.CutPrefix(landing, leftOutStep)
		step, commit, landed := strings.Cut(landing, leftOutLanded)
		if named && stepNamed && landed {
			return LeftOut{Step: step, Commit: commit, Path: path}, true, nil
		}
	}
	return LeftOut{}, false, nil
}

func textContents(kind artifact.Kind, values []string) ([]artifact.ID, []artifact.Content, error) {
	ids := make([]artifact.ID, 0, len(values))
	contents := make([]artifact.Content, 0, len(values))
	seen := make(map[artifact.ID]bool, len(values))
	for _, value := range values {
		value = strings.TrimSpace(value)
		if !textcheck.Bounded(value, 4096, "\x00\r") {
			return nil, nil, errors.New("finding: invalid text anchor")
		}
		// A value that is already an artifact identity anchors that artifact
		// itself, so a census, a receipt or a run binds as the record it is and
		// not as the text of its name.
		id, err := artifact.ParseID(value)
		if err != nil && !errors.Is(err, artifact.ErrInvalidID) {
			return nil, nil, err
		}
		if err == nil {
			if !seen[id] {
				seen[id] = true
				ids = append(ids, id)
			}
			continue
		}
		data := []byte(value)
		id, err = artifact.IdentifyBytes(kind, data)
		if err != nil {
			return nil, nil, err
		}
		if seen[id] {
			continue
		}
		seen[id] = true
		ids = append(ids, id)
		contents = append(contents, artifact.Content{Descriptor: artifact.Descriptor{
			ID: id, Size: uint64(len(data)), MediaType: "text/plain",
		}, Data: data})
	}
	return ids, contents, nil
}

func canonicalize(document *Document) error {
	if document == nil || document.Version != Version ||
		!textcheck.Bounded(document.Title, 4096, "\x00\r") || !textcheck.Bounded(document.ClosurePath, 4096, "\x00\r") ||
		!textcheck.Bounded(document.FailableCheck, 4096, "\x00\r") ||
		len(document.OwnerSurfaces) == 0 || len(document.Evidence) == 0 {
		return errors.New("finding: invalid document")
	}
	switch document.Severity {
	case SeverityLow, SeverityMedium, SeverityHigh:
	default:
		return errors.New("finding: invalid severity")
	}
	switch document.Status {
	case StatusOpen, StatusClosed, StatusRefuted, StatusDeferred:
	default:
		return errors.New("finding: invalid status")
	}
	for _, list := range [][]artifact.ID{document.OwnerSurfaces, document.Evidence} {
		for _, id := range list {
			if !id.Valid() {
				return errors.New("finding: invalid reference")
			}
		}
	}
	sortIDs(document.OwnerSurfaces)
	sortIDs(document.Evidence)
	return nil
}

func sortIDs(ids []artifact.ID) {
	slices.SortFunc(ids, func(a, b artifact.ID) int {
		return strings.Compare(a.String(), b.String())
	})
}
