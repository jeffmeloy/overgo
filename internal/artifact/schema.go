package artifact

import (
	"context"
	"errors"
	"fmt"
	"io"
	"slices"
	"strings"
)

const maxRepositoryKeyBytes = 512

var (
	// ErrCommitPrecondition reports repository drift after batch preparation.
	ErrCommitPrecondition = errors.New("artifact: commit precondition failed")
	// ErrNoChange reports a batch that leaves repository state unchanged.
	ErrNoChange = errors.New("artifact: batch has no effective change")
)

// Descriptor defines immutable content fact.
type Descriptor struct {
	ID        ID     `json:"id"`
	Size      uint64 `json:"size"`
	MediaType string `json:"media_type,omitzero"`
	Schema    string `json:"schema,omitzero"`
}

func (d Descriptor) Validate() error {
	if !d.ID.Valid() {
		return errors.New("artifact: descriptor has invalid ID")
	}
	if strings.TrimSpace(d.MediaType) != d.MediaType || strings.ContainsAny(d.MediaType, "\r\n") {
		return errors.New("artifact: descriptor has invalid media type")
	}
	if strings.TrimSpace(d.Schema) != d.Schema || strings.ContainsAny(d.Schema, "\r\n") {
		return errors.New("artifact: descriptor has invalid schema")
	}
	return nil
}

// Relation defines child-to-parent lineage role.
type Relation uint8

const (
	RelationInvalid Relation = iota
	RelationDerivedFrom
	RelationContains
	RelationConvertedFrom
	RelationQuantizedFrom
	RelationTrainedFrom
	RelationAdaptedFrom
	RelationTokenizedBy
	RelationProjectedBy
	RelationProducedBy
	RelationDependsOn
	RelationDuplicateOf
)

var relationNames = [...]string{
	RelationInvalid:       "invalid",
	RelationDerivedFrom:   "derived-from",
	RelationContains:      "contains",
	RelationConvertedFrom: "converted-from",
	RelationQuantizedFrom: "quantized-from",
	RelationTrainedFrom:   "trained-from",
	RelationAdaptedFrom:   "adapted-from",
	RelationTokenizedBy:   "tokenized-by",
	RelationProjectedBy:   "projected-by",
	RelationProducedBy:    "produced-by",
	RelationDependsOn:     "depends-on",
	RelationDuplicateOf:   "duplicate-of",
}

func (r Relation) String() string {
	if int(r) >= len(relationNames) {
		return relationNames[RelationInvalid]
	}
	return relationNames[r]
}

func ParseRelation(value string) (Relation, error) {
	parsed, err := parseEnum(value, relationNames[:], "relation")
	return Relation(parsed), err
}

func (r Relation) MarshalText() ([]byte, error) {
	if r == RelationInvalid || int(r) >= len(relationNames) {
		return nil, errors.New("artifact: invalid relation")
	}
	return []byte(r.String()), nil
}

func (r Relation) MarshalJSON() ([]byte, error) {
	return marshalEnumJSON(int(r), relationNames[:], "relation")
}

func (r *Relation) UnmarshalText(data []byte) error {
	return unmarshalParsedText(r, data, ParseRelation, "relation")
}

func (r *Relation) UnmarshalJSON(data []byte) error {
	return unmarshalEnumInto(r, data, relationNames[:], "relation")
}

// Lineage defines immutable dependency edge.
type Lineage struct {
	Child    ID       `json:"child"`
	Parent   ID       `json:"parent"`
	Relation Relation `json:"relation"`
}

// CausalLink is the storage-neutral projection input for one execution.
// Typed record packages own trigger semantics; repositories only index the
// immutable artifact identities needed to traverse the operational chain.
type CausalLink struct {
	Execution  ID     `json:"execution"`
	Root       ID     `json:"root"`
	Trigger    string `json:"trigger"`
	Subject    ID     `json:"subject,omitzero"`
	Motivation []ID   `json:"motivation,omitempty"`
}

// Clone returns an isolated causal link.
func (link CausalLink) Clone() CausalLink {
	link.Motivation = slices.Clone(link.Motivation)
	return link
}

// Equal reports exact causal fact equality, including motivation order.
func (link CausalLink) Equal(other CausalLink) bool {
	return link.Execution == other.Execution && link.Root == other.Root &&
		link.Trigger == other.Trigger && link.Subject == other.Subject &&
		slices.Equal(link.Motivation, other.Motivation)
}

// Validate checks repository-generic causal facts. Trigger-specific field
// rules remain the canonical record owner's responsibility.
func (link CausalLink) Validate() error {
	if link.Execution.Kind() != KindEvidence || link.Root.Kind() != KindEvidence ||
		strings.TrimSpace(link.Trigger) == "" || strings.TrimSpace(link.Trigger) != link.Trigger ||
		strings.ContainsAny(link.Trigger, " /\x00\r\n\t") {
		return errors.New("artifact: invalid causal link")
	}
	if link.Execution == link.Root || link.Subject.Valid() && link.Subject.Kind() != KindEvidence {
		return errors.New("artifact: invalid causal endpoint")
	}
	if !slices.IsSortedFunc(link.Motivation, CompareID) {
		return errors.New("artifact: causal motivation is not sorted")
	}
	for index, evidence := range link.Motivation {
		if evidence.Kind() != KindEvidence || index > 0 && evidence == link.Motivation[index-1] {
			return errors.New("artifact: invalid causal motivation")
		}
	}
	return nil
}

func (l Lineage) Validate() error {
	if !l.Child.Valid() || !l.Parent.Valid() {
		return errors.New("artifact: lineage has invalid endpoint")
	}
	if l.Child == l.Parent {
		return errors.New("artifact: lineage self-cycle")
	}
	if l.Relation == RelationInvalid || int(l.Relation) >= len(relationNames) {
		return errors.New("artifact: lineage has invalid relation")
	}
	return nil
}

// AliasBinding defines compare-and-set alias update or retirement.
type AliasBinding struct {
	Name     string `json:"name"`
	Target   ID     `json:"target"`
	Previous *ID    `json:"previous,omitempty"`
	Remove   bool   `json:"remove,omitzero"`
}

func (b AliasBinding) Validate() error {
	if b.Name == "" || len(b.Name) > maxRepositoryKeyBytes || strings.TrimSpace(b.Name) != b.Name || strings.ContainsAny(b.Name, "\r\n") {
		return errors.New("artifact: invalid alias")
	}
	if !b.Target.Valid() {
		return errors.New("artifact: alias has invalid target")
	}
	if b.Previous != nil && !b.Previous.Valid() {
		return errors.New("artifact: alias has invalid previous target")
	}
	if b.Remove && (b.Previous == nil || b.Target != *b.Previous) {
		return errors.New("artifact: alias retirement must name its current target")
	}
	return nil
}

// Batch defines one atomic repository commit.
type Batch struct {
	Key string `json:"key"`
	// ExpectedHead is a store-wide compare-and-set precondition. Nil accepts
	// any head; a pointer to the zero CommitID requires an empty repository.
	ExpectedHead *CommitID       `json:"expected_head,omitempty"`
	Artifacts    []Descriptor    `json:"artifacts,omitempty"`
	Contents     []Content       `json:"contents,omitempty"`
	Manifests    []Manifest      `json:"manifests,omitempty"`
	Lineage      []Lineage       `json:"lineage,omitempty"`
	Causality    []CausalLink    `json:"causality,omitempty"`
	Aliases      []AliasBinding  `json:"aliases,omitempty"`
	Locations    []LocationEvent `json:"locations,omitempty"`
	// Releases names artifacts whose content bytes leave durable storage.
	// The descriptor, lineage, locations and the commit that introduced the
	// bytes remain; only the bytes are gone, and the release is itself a
	// commit in the chain.
	Releases []ID `json:"releases,omitempty"`
	// Producer names the capability the batch was committed under. The store
	// writes it at its commit door -- empty through Commit, the capability's
	// name through CommitAs -- so a caller's own value never reaches a frame.
	Producer string `json:"producer,omitzero"`
	// Rides leaves the batch to the next commit's sync. Its committer says by it that the batch lost with the power is
	// the batch never written: a stage's start, whose work the same loss ends. The store writes the batch where every
	// reader sees it and waits on no sync of its own; the mark is no part of a frame.
	Rides bool `json:"rides,omitzero"`
}

// Empty reports whether the batch carries no catalog mutation.
func (b Batch) Empty() bool {
	return len(b.Artifacts)+len(b.Contents)+len(b.Manifests)+len(b.Lineage)+len(b.Causality)+len(b.Aliases)+len(b.Locations)+len(b.Releases) == 0
}

func (b Batch) Validate() error {
	if b.Key == "" || len(b.Key) > maxRepositoryKeyBytes || strings.TrimSpace(b.Key) != b.Key || strings.ContainsAny(b.Key, "\r\n") {
		return errors.New("artifact: invalid batch key")
	}
	if b.Empty() {
		return errors.New("artifact: empty batch")
	}
	for _, descriptor := range b.Artifacts {
		if err := descriptor.Validate(); err != nil {
			return err
		}
	}
	for _, content := range b.Contents {
		if err := content.Validate(); err != nil {
			return err
		}
	}
	for _, edge := range b.Lineage {
		if err := edge.Validate(); err != nil {
			return err
		}
	}
	for _, link := range b.Causality {
		if err := link.Validate(); err != nil {
			return err
		}
	}
	for _, manifest := range b.Manifests {
		if err := manifest.Validate(); err != nil {
			return err
		}
	}
	for _, alias := range b.Aliases {
		if err := alias.Validate(); err != nil {
			return err
		}
	}
	for _, location := range b.Locations {
		if err := location.Validate(); err != nil {
			return err
		}
	}
	for _, release := range b.Releases {
		if !release.Valid() {
			return errors.New("artifact: invalid release identity")
		}
		if slices.ContainsFunc(b.Contents, func(content Content) bool { return content.Descriptor.ID == release }) {
			return fmt.Errorf("artifact: batch both introduces and releases %s", release)
		}
	}
	return nil
}

// CommitID defines hash-chained transaction identity.
type CommitID [32]byte

func (id CommitID) String() string {
	return fmt.Sprintf("%x", id[:])
}

func (id CommitID) Valid() bool {
	return id != CommitID{}
}

// Reader defines storage-neutral artifact queries.
type Reader interface {
	Artifact(context.Context, ID) (Descriptor, bool, error)
	OpenContent(context.Context, ID) (Descriptor, io.Reader, bool, error)
	Manifest(context.Context, ID) (Manifest, bool, error)
	ResolveAlias(context.Context, string) (ID, bool, error)
	Parents(context.Context, ID) ([]Lineage, error)
	Children(context.Context, ID) ([]Lineage, error)
	Locations(context.Context, ID) ([]Location, error)
}

// Repository defines transactional artifact catalog.
type Repository interface {
	Reader
	Head() (CommitID, uint64)
	Commit(context.Context, Batch) (CommitID, error)
	Close() error
}

func CommitBatch(ctx context.Context, repository Repository, batch Batch) (CommitID, error) {
	if ctx == nil || repository == nil {
		return CommitID{}, errors.New("artifact: nil commit context or repository")
	}
	if err := ctx.Err(); err != nil {
		return CommitID{}, err
	}
	if err := batch.Validate(); err != nil {
		return CommitID{}, err
	}
	encoded, err := ManagedBatch(repository, batch)
	if err != nil {
		return CommitID{}, err
	}
	return repository.Commit(ctx, encoded)
}

// Publish commits a batch whose repeat is success: a batch the repository
// already holds changes nothing and is not an error, and changed says which
// of the two happened.
func Publish(ctx context.Context, repository Repository, batch Batch) (changed bool, err error) {
	_, err = CommitBatch(ctx, repository, batch)
	if errors.Is(err, ErrNoChange) {
		return false, nil
	}
	return err == nil, err
}

func ResolveAlias(ctx context.Context, reader Reader, name string) (ID, bool, error) {
	if ctx == nil || reader == nil {
		return ID{}, false, errors.New("artifact: nil alias context or reader")
	}
	if err := ctx.Err(); err != nil {
		return ID{}, false, err
	}
	return reader.ResolveAlias(ctx, name)
}

// AliasMove binds name to target and names the target it held, which the
// store holds the move to; an invalid previous is a first binding.
func AliasMove(name string, target, previous ID) AliasBinding {
	binding := AliasBinding{Name: name, Target: target}
	if previous.Valid() {
		binding.Previous = IDPointer(previous)
	}
	return binding
}

// AliasMoveFrom is AliasMove for a caller that already holds the previous
// target as the optional identity a binding carries; nil is a first binding.
func AliasMoveFrom(name string, target ID, previous *ID) AliasBinding {
	return AliasBinding{Name: name, Target: target, Previous: CloneID(previous)}
}

// AliasRemoval unbinds name, which the store allows only while it still
// holds target.
func AliasRemoval(name string, target ID) AliasBinding {
	return AliasBinding{Name: name, Target: target, Previous: IDPointer(target), Remove: true}
}

// MoveAlias resolves what name is bound to and returns the move to target;
// moved is false when it is bound there already and nothing need be written.
func MoveAlias(ctx context.Context, reader Reader, name string, target ID) (binding AliasBinding, moved bool, err error) {
	current, _, err := ResolveAlias(ctx, reader, name)
	return AliasMove(name, target, current), err == nil && current != target, err
}
