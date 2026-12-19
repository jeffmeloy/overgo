//overgo:runtime-inputs caller

// Package overgodbimport ingests wire-format import streams into the
// catalog, verifying digests and upgrading legacy profile schemas; the
// wire labels keep their original repodb names because published
// history is immutable.
package overgodbimport

import (
	"bufio"
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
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
	"overgo/internal/dataset"
	"overgo/internal/evaluation"
	"overgo/internal/finding"
	"overgo/internal/model"
	"overgo/internal/modelartifact"
	"overgo/internal/modelrecipe"
	"overgo/internal/objectstore"
	"overgo/internal/pathidentity"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/strictjson"
	"overgo/internal/tensor"
	"overgo/internal/textcheck"
)

const (
	// Version is the import stream wire version this reader accepts.
	Version uint16 = 1
	// SourceMediaType is the immutable wire label committed documents carry.
	SourceMediaType = "application/vnd.overgo.repodb-import+json"
	// SourceSchema is the immutable wire schema committed documents carry.
	SourceSchema         = "overgo/repodb-import/v1"
	maxLineBytes         = artifact.MaxContentBytes
	maxImportBytes       = 512 << 20
	maxRecords           = 1_000_000
	legacyProfileSchema  = "overgo/model-profile/v1"
	renamedProfileSchema = "overgo/model-profile/v2"
)

var sourceContract = artifact.DocumentContract{
	Kind: artifact.KindEvidence, MediaType: SourceMediaType, Schema: SourceSchema,
}

// Header is the first stream line: type, version, provenance, and
// declared record counts the body must reconcile against.
type Header struct {
	Type         string            `json:"type"`
	Version      uint16            `json:"version"`
	SourceCommit string            `json:"source_commit"`
	Counts       map[string]uint64 `json:"counts"`
}

type componentRecord struct {
	Role     string `json:"role"`
	Ordinal  uint32 `json:"ordinal"`
	Name     string `json:"name"`
	Artifact string `json:"artifact"`
}

type wireRecord struct {
	Type       string            `json:"type"`
	Name       string            `json:"name,omitzero"`
	Kind       string            `json:"kind,omitzero"`
	Path       string            `json:"path,omitzero"`
	Document   json.RawMessage   `json:"document,omitempty"`
	MediaType  string            `json:"media_type,omitzero"`
	Schema     string            `json:"schema,omitzero"`
	Components []componentRecord `json:"components,omitempty"`
	Child      string            `json:"child,omitzero"`
	Parent     string            `json:"parent,omitzero"`
	Relation   string            `json:"relation,omitzero"`
	Target     string            `json:"target,omitzero"`
	Previous   string            `json:"previous,omitzero"`
}

type sourceBody struct {
	Version      uint16            `json:"version"`
	SourceCommit string            `json:"source_commit"`
	ExportSHA256 string            `json:"export_sha256"`
	Counts       map[string]uint64 `json:"counts"`
}

// Result reports the committed import: the commit, the provenance
// document, and the imported artifacts by name.
type Result struct {
	Commit artifact.CommitID
	Source artifact.ID
	Names  map[string]artifact.ID
}

type pendingNode struct {
	record wireRecord
	kind   artifact.Kind
}

// ImportStored ingests file records through streaming object storage before
// committing the import's manifests, lineage, aliases, and source evidence.
func ImportStored(
	ctx context.Context,
	repository artifact.Repository,
	root string,
	objects *objectstore.Store,
	input io.Reader,
) (Result, error) {
	if objects == nil {
		return Result{}, errors.New("repodb import: object store is required")
	}
	return importRecords(ctx, repository, root, objects, input)
}

func importRecords(
	ctx context.Context,
	repository artifact.Repository,
	root string,
	objects *objectstore.Store,
	input io.Reader,
) (Result, error) {
	if ctx == nil || repository == nil || input == nil {
		return Result{}, errors.New("repodb import: nil input")
	}
	if strings.TrimSpace(root) == "" {
		return Result{}, errors.New("repodb import: artifact root is empty")
	}
	absoluteRoot, err := filepath.Abs(root)
	if err != nil {
		return Result{}, err
	}
	absoluteRoot, err = filepath.EvalSymlinks(absoluteRoot)
	if err != nil {
		return Result{}, fmt.Errorf("repodb import: resolve artifact root: %w", err)
	}
	raw, err := io.ReadAll(io.LimitReader(input, maxImportBytes+1))
	if err != nil {
		return Result{}, err
	}
	if len(raw) > maxImportBytes {
		return Result{}, errors.New("repodb import: stream exceeds size limit")
	}
	lines, err := canonicalLines(raw)
	if err != nil || len(lines) < 2 {
		return Result{}, errors.Join(err, errors.New("repodb import: invalid JSONL stream"))
	}
	var header Header
	if err := strictjson.DecodeBytes(lines[0], &header); err != nil || header.Type != "manifest" ||
		header.Version != Version || !validCommit(header.SourceCommit) || len(header.Counts) == 0 {
		return Result{}, errors.Join(err, errors.New("repodb import: invalid manifest"))
	}
	if canonical, err := json.Marshal(header); err != nil || !bytes.Equal(canonical, lines[0]) {
		return Result{}, errors.Join(err, errors.New("repodb import: non-canonical manifest"))
	}
	records := make([]wireRecord, len(lines)-1)
	actualCounts := make(map[string]uint64)
	for index, line := range lines[1:] {
		if err := strictjson.DecodeBytes(line, &records[index]); err != nil {
			return Result{}, fmt.Errorf("repodb import: record %d: %w", index+1, err)
		}
		if canonical, err := json.Marshal(records[index]); err != nil || !bytes.Equal(canonical, line) {
			return Result{}, errors.Join(err, fmt.Errorf("repodb import: record %d is not canonical", index+1))
		}
		actualCounts[recordCountKey(records[index])]++
	}
	if !equalCounts(header.Counts, actualCounts) {
		return Result{}, errors.New("repodb import: manifest counts differ")
	}
	digest := exportDigest(raw)
	batch := artifact.Batch{Key: "import/" + header.SourceCommit + "/" + digest}
	names := make(map[string]artifact.ID)
	pending := make([]pendingNode, 0)
	for _, record := range records {
		switch record.Type {
		case "artifact":
			kind, err := artifact.ParseKind(record.Kind)
			if err != nil || !textcheck.Bounded(record.Name, 512, "\x00\r\n") {
				return Result{}, errors.Join(err, errors.New("repodb import: invalid artifact record"))
			}
			if _, duplicate := names[record.Name]; duplicate || containsPending(pending, record.Name) {
				return Result{}, errors.New("repodb import: duplicate logical name")
			}
			if record.Path != "" {
				if objects != nil {
					publication, err := importStoredFile(ctx, absoluteRoot, objects, kind, record)
					if err != nil {
						return Result{}, err
					}
					names[record.Name] = publication.Descriptor.ID
					continue
				}
				id, descriptor, location, err := importFile(absoluteRoot, kind, record.Path)
				if err != nil {
					return Result{}, err
				}
				names[record.Name] = id
				batch.Artifacts = append(batch.Artifacts, descriptor)
				batch.Locations = append(batch.Locations, location)
			} else if len(record.Document) != 0 && record.MediaType != "" && record.Schema != "" {
				pending = append(pending, pendingNode{record: record, kind: kind})
			} else {
				return Result{}, errors.New("repodb import: artifact has no valid source")
			}
		case "manifest":
			kind, err := artifact.ParseKind(record.Kind)
			if err != nil || !textcheck.Bounded(record.Name, 512, "\x00\r\n") || len(record.Components) == 0 ||
				containsPending(pending, record.Name) {
				return Result{}, errors.Join(err, errors.New("repodb import: invalid manifest record"))
			}
			if _, duplicate := names[record.Name]; duplicate {
				return Result{}, errors.New("repodb import: duplicate logical name")
			}
			pending = append(pending, pendingNode{record: record, kind: kind})
		case "lineage", "alias":
		default:
			return Result{}, fmt.Errorf("repodb import: unknown record type %q", record.Type)
		}
	}
	for len(pending) > 0 {
		progress := false
		rest := pending[:0]
		for _, node := range pending {
			resolved, id, content, manifest, err := resolveNode(node, names)
			if err != nil {
				return Result{}, err
			}
			if !resolved {
				rest = append(rest, node)
				continue
			}
			names[node.record.Name] = id
			if content != nil {
				batch.Contents = append(batch.Contents, *content)
				lineage, lineageErr := nativeDocumentLineage(*content)
				if lineageErr != nil {
					return Result{}, lineageErr
				}
				batch.Lineage = append(batch.Lineage, lineage...)
			} else {
				batch.Manifests = append(batch.Manifests, *manifest)
				batch.Lineage = append(batch.Lineage, manifest.Lineage()...)
			}
			progress = true
		}
		pending = rest
		if !progress {
			return Result{}, errors.New("repodb import: unresolved or cyclic artifact references")
		}
	}
	for _, record := range records {
		switch record.Type {
		case "lineage":
			child, childOK := names[record.Child]
			parent, parentOK := names[record.Parent]
			relation, err := artifact.ParseRelation(record.Relation)
			if err != nil || !childOK || !parentOK {
				return Result{}, errors.Join(err, errors.New("repodb import: invalid lineage record"))
			}
			batch.Lineage = append(batch.Lineage, artifact.Lineage{
				Child: child, Parent: parent, Relation: relation,
			})
		case "alias":
			target, ok := names[record.Target]
			if !ok || record.Name == "" {
				return Result{}, errors.New("repodb import: invalid alias record")
			}
			previous, known := names[record.Previous]
			if record.Previous != "" && !known {
				return Result{}, errors.New("repodb import: alias previous target is unknown")
			}
			batch.Aliases = append(batch.Aliases, artifact.AliasMove(record.Name, target, previous))
		}
	}
	sourceContent, sourceID, err := importSource(header, raw)
	if err != nil {
		return Result{}, err
	}
	batch.Contents = append(batch.Contents, sourceContent)
	for _, id := range names {
		batch.Lineage = append(batch.Lineage, artifact.Lineage{
			Child: id, Parent: sourceID, Relation: artifact.RelationConvertedFrom,
		})
	}
	commit, err := artifact.CommitBatch(ctx, repository, batch)
	if err != nil {
		return Result{}, err
	}
	return Result{Commit: commit, Source: sourceID, Names: cloneNames(names)}, nil
}

func canonicalLines(raw []byte) ([][]byte, error) {
	scanner := bufio.NewScanner(bytes.NewReader(raw))
	scanner.Buffer(make([]byte, 64<<10), maxLineBytes)
	lines := make([][]byte, 0)
	for scanner.Scan() {
		line := slices.Clone(scanner.Bytes())
		if len(bytes.TrimSpace(line)) == 0 || !bytes.Equal(line, bytes.TrimSpace(line)) {
			return nil, errors.New("repodb import: non-canonical line")
		}
		lines = append(lines, line)
		if len(lines) > maxRecords+1 {
			return nil, errors.New("repodb import: record limit exceeded")
		}
	}
	return lines, scanner.Err()
}

func resolveNode(
	node pendingNode,
	names map[string]artifact.ID,
) (bool, artifact.ID, *artifact.Content, *artifact.Manifest, error) {
	if node.record.Type == "manifest" {
		components := make([]artifact.Component, len(node.record.Components))
		for index, source := range node.record.Components {
			id, ok := names[source.Artifact]
			if !ok {
				return false, artifact.ID{}, nil, nil, nil
			}
			role, err := artifact.ParseComponentRole(source.Role)
			if err != nil {
				return false, artifact.ID{}, nil, nil, err
			}
			components[index] = artifact.Component{
				Role: role, Ordinal: source.Ordinal, Name: source.Name, Artifact: id,
			}
		}
		manifest, err := artifact.NewManifest(node.kind, components)
		return true, manifest.ID, nil, &manifest, err
	}
	var value any
	decoder := json.NewDecoder(bytes.NewReader(node.record.Document))
	decoder.UseNumber()
	if err := decoder.Decode(&value); err != nil {
		return false, artifact.ID{}, nil, nil, err
	}
	resolved, complete, err := resolveReferences(value, names)
	if err != nil || !complete {
		return false, artifact.ID{}, nil, nil, err
	}
	data, err := json.Marshal(resolved)
	if err != nil {
		return false, artifact.ID{}, nil, nil, err
	}
	// Known documents are canonicalized by their OWN codec before identity:
	// the reference-resolution marshal above is generic and cannot know each
	// type's canonical field order, and stored bytes are identity.
	data, schema, err := canonicalizeKnownDocument(node.record.MediaType, node.record.Schema, data)
	if err != nil {
		return false, artifact.ID{}, nil, nil, err
	}
	id, err := artifact.IdentifyBytes(node.kind, data)
	if err != nil {
		return false, artifact.ID{}, nil, nil, err
	}
	content := artifact.Content{Descriptor: artifact.Descriptor{
		ID: id, Size: uint64(len(data)), MediaType: node.record.MediaType, Schema: schema,
	}, Data: data}
	if err := content.Validate(); err != nil {
		return false, artifact.ID{}, nil, nil, err
	}
	return true, id, &content, nil, nil
}

// canonicalizeKnownDocument returns the domain codec's canonical bytes for a
// known media type (admitting any field order), and the input unchanged for
// unknown types. Each codec owns its canonical-form fact.
func canonicalizeKnownDocument(mediaType, schema string, data []byte) ([]byte, string, error) {
	schemas, canonicalize, known := knownDocument(mediaType)
	if !known {
		return data, schema, nil
	}
	if !slices.Contains(schemas, schema) {
		return nil, "", fmt.Errorf("repodb import: invalid %q document: schema differs from media type", mediaType)
	}
	canonical, resolvedSchema, err := canonicalize(schema, data)
	if err != nil {
		return nil, "", fmt.Errorf("repodb import: invalid %q document: %w", mediaType, err)
	}
	return canonical, resolvedSchema, nil
}

// canonicalizer gives a document's canonical bytes and the schema it is kept under.
type canonicalizer func(schema string, data []byte) ([]byte, string, error)

// normalized is the canonicalizer of a codec that keeps a document under the schema it was written in.
func normalized[T any](normalize func([]byte) (T, []byte, error)) canonicalizer {
	return func(schema string, data []byte) ([]byte, string, error) {
		_, canonical, err := normalize(data)
		return canonical, schema, err
	}
}

// knownDocument is, for a media type the importer knows, the schemas it is written under and its canonicalizer.
func knownDocument(mediaType string) ([]string, canonicalizer, bool) {
	switch mediaType {
	case recipe.MediaType:
		return []string{recipe.Schema}, normalized(recipe.NormalizeDefinition), true
	case recipe.LifecycleMediaType:
		return []string{recipe.LifecycleSchema}, normalized(recipe.NormalizeLifecycleEvent), true
	case recipe.DecisionMediaType:
		return []string{recipe.DecisionSchema}, normalized(recipe.NormalizeDecision), true
	case modelrecipe.ProfileMediaType:
		return []string{modelrecipe.ProfileSchema, legacyProfileSchema, renamedProfileSchema}, canonicalProfile, true
	case modelrecipe.CatalogProfileDerivationMediaType:
		return []string{modelrecipe.CatalogProfileDerivationSchema}, normalized(modelrecipe.NormalizeCatalogProfileDerivation), true
	case modelrecipe.ModelDefinitionMediaType:
		return []string{modelrecipe.ModelDefinitionSchema}, normalized(modelrecipe.NormalizeModelDefinitionDocument), true
	case dataset.MediaType:
		return []string{dataset.Schema}, normalized(dataset.Normalize), true
	case dataset.MembershipMediaType:
		return []string{dataset.MembershipSchema}, normalized(dataset.NormalizeMembership), true
	case finding.MediaType:
		return []string{finding.Schema}, normalized(finding.Normalize), true
	case runrecord.RunMediaType:
		return []string{runrecord.RunSchema, runrecord.LegacyRunSchema}, normalized(runrecord.NormalizeRun), true
	case runrecord.EvaluationMediaType:
		return []string{runrecord.EvaluationSchema}, normalized(runrecord.NormalizeEvaluation), true
	case evaluation.EvaluationPlanMediaType:
		return []string{evaluation.EvaluationPlanSchema}, normalized(evaluation.NormalizeEvaluationPlan), true
	case evaluation.EvaluationEvidenceMediaType:
		return []string{evaluation.EvaluationEvidenceSchema}, normalized(evaluation.NormalizeEvaluationEvidence), true
	case runrecord.EnvironmentMediaType:
		return []string{runrecord.EnvironmentSchema}, normalized(runrecord.NormalizeEnvironment), true
	case runrecord.AdvisoryMediaType:
		return []string{runrecord.AdvisorySchema}, normalized(runrecord.NormalizeAdvisory), true
	case runrecord.GateMediaType:
		return []string{runrecord.GateSchema}, normalized(runrecord.NormalizeGateResult), true
	case modelartifact.TensorInventoryMediaType:
		return []string{modelartifact.TensorInventorySchema}, normalized(modelartifact.NormalizeTensorInventoryDocument), true
	case modelartifact.TensorMeasurementMediaType:
		return []string{modelartifact.TensorMeasurementSchema}, normalized(modelartifact.NormalizeTensorMeasurementDocument), true
	}
	return nil, nil, false
}

// canonicalProfile keeps a profile under the current schema, upgrading one written under a legacy or renamed schema.
func canonicalProfile(schema string, data []byte) ([]byte, string, error) {
	switch schema {
	case legacyProfileSchema:
		canonical, err := upgradeLegacyProfile(data)
		return canonical, modelrecipe.ProfileSchema, err
	case renamedProfileSchema:
		canonical, err := upgradeRenamedProfile(data)
		return canonical, modelrecipe.ProfileSchema, err
	}
	_, canonical, err := modelrecipe.NormalizeProfileDocument(data)
	return canonical, schema, err
}

// nativeDocumentLineage maps imported execution documents into OvergoDB's
// authority graph. External lineage may add provenance but cannot replace the
// relationships derived by the native codecs.
func nativeDocumentLineage(content artifact.Content) ([]artifact.Lineage, error) {
	switch content.Descriptor.MediaType {
	case runrecord.RunMediaType:
		value, err := runrecord.ParseRun(content.Data)
		return value.Lineage(), err
	case runrecord.EvaluationMediaType:
		value, err := runrecord.ParseEvaluation(content.Data)
		return value.Lineage(), err
	case evaluation.EvaluationPlanMediaType:
		value, _, err := evaluation.NormalizeEvaluationPlan(content.Data)
		return value.Lineage(), err
	case evaluation.EvaluationEvidenceMediaType:
		value, _, err := evaluation.NormalizeEvaluationEvidence(content.Data)
		return value.Lineage(), err
	default:
		return nil, nil
	}
}

func upgradeLegacyProfile(data []byte) ([]byte, error) {
	var legacy struct {
		Version      uint16                    `json:"version"`
		Architecture string                    `json:"architecture"`
		Policy       model.ArchitectureProfile `json:"policy"`
	}
	if err := strictjson.DecodeBytes(data, &legacy); err != nil {
		return nil, err
	}
	if legacy.Version != 1 || legacy.Architecture == "" || legacy.Policy.Name != legacy.Architecture {
		return nil, errors.New("invalid legacy model profile")
	}
	document, err := modelrecipe.NewProfileDocument(legacy.Policy)
	if err != nil {
		return nil, err
	}
	return document.Content()
}

// renamedProfileExcludedExperts is the expert count the pre-v3 boolean held
// implicitly: PostRotaryRMSNon128 was true exactly when post-rotary RMS applied
// to every expert count except this one. v3 declares the count as data, so the
// upgrade is exact in both directions -- true becomes this count, false becomes
// the disabled sentinel.
const renamedProfileExcludedExperts float64 = 128

// upgradeRenamedProfile rewrites a v2 profile whose DenseStages still carries
// PostRotaryRMSNon128. The stored policy is decoded onto the architecture's
// registered catalog profile after renaming that legacy key, because strict
// decoding refuses PostRotaryRMSNon128 before the rename runs and older
// published documents omit fields added to ArchitectureProfile since v2.
func upgradeRenamedProfile(data []byte) ([]byte, error) {
	var body struct {
		Architecture string                     `json:"architecture"`
		Policy       map[string]json.RawMessage `json:"policy"`
	}
	if err := json.Unmarshal(data, &body); err != nil {
		return nil, err
	}
	if body.Policy == nil {
		return nil, errors.New("renamed model profile: policy is absent")
	}
	// Documents published before v3 predate more than the rename: policy fields
	// added to ArchitectureProfile since then are simply absent, and decoding
	// them as zero values fails the current validator. The registered catalog is
	// the declared authority for architecture facts, so decoding stored fields
	// onto it supplies whatever the document never recorded while every value it
	// did record still wins. No model fact is named here; the architecture the
	// document declares selects its own defaults.
	profile, found := model.LookupArchitecture(body.Architecture)
	if !found {
		return nil, fmt.Errorf("renamed model profile: architecture %q is not registered", body.Architecture)
	}
	rawStages, ok := body.Policy["DenseStages"]
	if !ok {
		return nil, errors.New("renamed model profile: dense stages are absent")
	}
	var stages map[string]json.RawMessage
	if err := json.Unmarshal(rawStages, &stages); err != nil || stages == nil {
		return nil, errors.Join(err, errors.New("renamed model profile: dense stages are absent"))
	}
	if legacy, present := stages["PostRotaryRMSNon128"]; present {
		var applied *bool
		if err := json.Unmarshal(legacy, &applied); err != nil || applied == nil {
			return nil, errors.Join(err, errors.New("renamed model profile: PostRotaryRMSNon128 is not boolean"))
		}
		delete(stages, "PostRotaryRMSNon128")
		excluded := uint32(tensor.FirstOffset)
		if *applied {
			excluded = uint32(renamedProfileExcludedExperts)
		}
		stages["PostRotaryRMSExcludedExperts"] = json.RawMessage(fmt.Appendf(nil, "%d", excluded))
		remappedStages, err := json.Marshal(stages)
		if err != nil {
			return nil, err
		}
		body.Policy["DenseStages"] = remappedStages
	}
	remapped, err := json.Marshal(body.Policy)
	if err != nil {
		return nil, err
	}
	if err := strictjson.DecodeBytes(remapped, &profile); err != nil {
		return nil, err
	}
	if body.Architecture == "" || profile.Name != body.Architecture {
		return nil, errors.New("invalid renamed model profile")
	}
	document, err := modelrecipe.NewProfileDocument(profile)
	if err != nil {
		return nil, err
	}
	return document.Content()
}

func resolveReferences(value any, names map[string]artifact.ID) (any, bool, error) {
	switch typed := value.(type) {
	case map[string]any:
		if len(typed) == 1 {
			if logical, ok := typed["$artifact"].(string); ok {
				id, found := names[logical]
				return id.String(), found, nil
			}
		}
		result := make(map[string]any, len(typed))
		for key, child := range typed {
			resolved, complete, err := resolveReferences(child, names)
			if err != nil || !complete {
				return nil, complete, err
			}
			result[key] = resolved
		}
		return result, true, nil
	case []any:
		result := make([]any, len(typed))
		for index, child := range typed {
			resolved, complete, err := resolveReferences(child, names)
			if err != nil || !complete {
				return nil, complete, err
			}
			result[index] = resolved
		}
		return result, true, nil
	default:
		return value, true, nil
	}
}

func importFile(root string, kind artifact.Kind, relative string) (
	artifact.ID, artifact.Descriptor, artifact.LocationEvent, error,
) {
	resolved, file, err := openImportFile(root, relative)
	if err != nil {
		return artifact.ID{}, artifact.Descriptor{}, artifact.LocationEvent{}, err
	}
	defer file.Close()
	id, size, err := artifact.Identify(kind, file)
	if err != nil {
		return artifact.ID{}, artifact.Descriptor{}, artifact.LocationEvent{}, err
	}
	location, err := artifact.CanonicalLocalLocation(id, artifact.LocationFile, resolved)
	if err != nil {
		return artifact.ID{}, artifact.Descriptor{}, artifact.LocationEvent{}, err
	}
	return id, artifact.Descriptor{ID: id, Size: size}, artifact.LocationEvent{Location: location, Action: artifact.LocationAdd}, nil
}

func importStoredFile(ctx context.Context, root string, objects *objectstore.Store, kind artifact.Kind, record wireRecord) (objectstore.Publication, error) {
	_, file, err := openImportFile(root, record.Path)
	if err != nil {
		return objectstore.Publication{}, err
	}
	defer file.Close()
	return objects.Publish(ctx, objectstore.PublishRequest{
		Kind: kind, MediaType: record.MediaType, Schema: record.Schema, Reader: file,
	})
}

func openImportFile(root, relative string) (string, *os.File, error) {
	if filepath.IsAbs(relative) || filepath.Clean(relative) != relative {
		return "", nil, errors.New("repodb import: unsafe file path")
	}
	path := filepath.Join(root, relative)
	resolved, err := filepath.Abs(path)
	if err != nil {
		return "", nil, err
	}
	resolved, err = filepath.EvalSymlinks(resolved)
	if err != nil {
		return "", nil, err
	}
	if !pathidentity.Within(root, resolved) {
		return "", nil, errors.New("repodb import: file path escapes root")
	}
	file, err := os.Open(resolved)
	if err != nil {
		return "", nil, err
	}
	return resolved, file, nil
}

func importSource(header Header, raw []byte) (artifact.Content, artifact.ID, error) {
	body := sourceBody{
		Version: Version, SourceCommit: header.SourceCommit,
		ExportSHA256: exportDigest(raw), Counts: header.Counts,
	}
	data, err := json.Marshal(body)
	if err != nil {
		return artifact.Content{}, artifact.ID{}, err
	}
	content, err := sourceContract.ContentBytes(data)
	return content, content.Descriptor.ID, err
}

func exportDigest(raw []byte) string {
	sum := sha256.Sum256(raw)
	return hex.EncodeToString(sum[:])
}

func containsPending(nodes []pendingNode, name string) bool {
	for _, node := range nodes {
		if node.record.Name == name {
			return true
		}
	}
	return false
}

func validCommit(value string) bool {
	if len(value) != 40 && len(value) != 64 {
		return false
	}
	_, err := hex.DecodeString(value)
	return err == nil && value == strings.ToLower(value)
}

func equalCounts(left, right map[string]uint64) bool {
	if len(left) != len(right) {
		return false
	}
	for key, value := range left {
		if value == 0 || right[key] != value {
			return false
		}
	}
	return true
}

func recordCountKey(record wireRecord) string {
	switch record.Type {
	case "artifact", "manifest":
		return "kind:" + record.Kind
	default:
		return record.Type
	}
}

func cloneNames(names map[string]artifact.ID) map[string]artifact.ID {
	cloned := make(map[string]artifact.ID, len(names))
	maps.Copy(cloned, names)
	return cloned
}
