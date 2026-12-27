// Package trainingdata materializes immutable datasets into typed training streams.
package trainingdata

import (
	"bufio"
	"bytes"
	"cmp"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"iter"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"

	"overgo/internal/artifact"
	"overgo/internal/checked"
	"overgo/internal/dataroot"
	"overgo/internal/dataset"
	"overgo/internal/pathidentity"
	"overgo/internal/recipecontract"
)

// Authority seals dataset, split, processor, and order facts.
type Authority struct {
	Dataset    artifact.ID
	Split      artifact.ID
	Processors []artifact.ID
	Seed       uint64
	Shuffle    bool
	Signature  recipecontract.ModalitySignature
}

// RawRecord is one immutable source record before processor conversion.
type RawRecord struct {
	ID     string
	Group  string
	Fields []string
	Data   []byte
}

type ValueRole string

const (
	RoleInput    ValueRole = "input"
	RoleTarget   ValueRole = "target"
	RoleChosen   ValueRole = "chosen"
	RoleRejected ValueRole = "rejected"
)

// Value is one processor-produced typed payload.
type Value struct {
	Role       ValueRole
	Modality   recipecontract.Modality
	Encoding   string
	Shape      []int
	SampleRate int
	Data       []byte
	Completion []bool
}

// Example preserves source identity across processing and batching.
type Example struct {
	// Source identifies a separately addressed recording. SourceRecord
	// distinguishes samples of a shared latent producer.
	Source       artifact.ID `json:",omitzero"`
	SourceRecord string      `json:",omitempty"`
	ID           string
	Group        string
	Values       []Value
}

// Processor converts one raw record. Binding supplies its profile identity.
type Processor func(context.Context, RawRecord) (Example, error)

// ProcessorBinding maps dataset assets to one run-bound processor profile.
// A sole binding may omit Assets and becomes the dataset default.
type ProcessorBinding struct {
	Artifact   artifact.ID
	Assets     []string
	Modalities []recipecontract.Modality
	Process    Processor
}

type compiledProcessor struct {
	process    Processor
	modalities map[recipecontract.Modality]bool
}

// Passthrough returns a processor for already encoded single-value records.
func Passthrough(role ValueRole, modality recipecontract.Modality, encoding string) Processor {
	return func(_ context.Context, record RawRecord) (Example, error) {
		if !validRole(role) || !recipecontract.ValidModality(modality) || strings.TrimSpace(encoding) == "" {
			return Example{}, errors.New("training data: invalid passthrough processor")
		}
		return Example{
			ID: record.ID, Group: record.Group,
			Values: []Value{{Role: role, Modality: modality, Encoding: encoding, Data: record.Data}},
		}, nil
	}
}

type recordRef struct {
	id        string
	group     string
	fields    []string
	processor artifact.ID
	file      *indexedFile
	offset    int64
	length    int64
	digest    [sha256.Size]byte
	inline    []byte
}

func (record recordRef) read() ([]byte, error) {
	if record.inline != nil {
		return slices.Clone(record.inline), nil
	}
	if record.file == nil || record.length < 0 {
		return nil, errors.New("training data: invalid record source")
	}
	length, ok := checked.Int(uint64(record.length))
	if !ok {
		return nil, errors.New("training data: record exceeds addressable memory")
	}
	data := make([]byte, length)
	n, err := record.file.file.ReadAt(data, record.offset)
	if err != nil && !errors.Is(err, io.EOF) {
		return nil, err
	}
	if n != length {
		return nil, fmt.Errorf("short read: got %d of %d bytes", n, length)
	}
	return data, nil
}

type member struct {
	identity string
	weight   uint64
	records  []recordRef
}

// Dataset owns indexed files and canonical member records.
type Dataset struct {
	authority  Authority
	identity   artifact.ID
	members    []member
	processors map[artifact.ID]compiledProcessor
	files      []*indexedFile
}

func (d *Dataset) Identity() artifact.ID {
	if d == nil {
		return artifact.ID{}
	}
	return d.identity
}

func (d *Dataset) Records() int {
	if d == nil {
		return 0
	}
	total := 0
	for _, member := range d.members {
		total += len(member.records)
	}
	return total
}

func (d *Dataset) Close() error {
	if d == nil {
		return nil
	}
	var first error
	for _, file := range d.files {
		if err := file.close(); err != nil {
			first = cmp.Or(first, err)
		}
	}
	d.files = nil
	return first
}

// Materialize resolves dataset composition, file locations, memberships, and deduplication.
func Materialize(
	ctx context.Context,
	reader artifact.Reader,
	authority Authority,
	bindings []ProcessorBinding,
) (*Dataset, error) {
	if ctx == nil || reader == nil {
		return nil, errors.New("training data: nil materializer input")
	}
	if authority.Split.Kind() != artifact.KindDatasetShard {
		return nil, errors.New("training data: invalid dataset authority")
	}
	return materialize(ctx, reader, authority, bindings)
}

// MaterializeWhole reads every record of a dataset for inspection, as a
// registration commits it with no split; training materializes a split.
func MaterializeWhole(
	ctx context.Context,
	reader artifact.Reader,
	authority Authority,
	bindings []ProcessorBinding,
) (*Dataset, error) {
	if ctx == nil || reader == nil {
		return nil, errors.New("training data: nil materializer input")
	}
	if authority.Split.Valid() {
		return nil, errors.New("training data: a whole dataset names no split")
	}
	return materialize(ctx, reader, authority, bindings)
}

// materialize: a zero split reads every record, a split filters to its membership.
func materialize(
	ctx context.Context,
	reader artifact.Reader,
	authority Authority,
	bindings []ProcessorBinding,
) (*Dataset, error) {
	if authority.Dataset.Kind() != artifact.KindDataset {
		return nil, errors.New("training data: invalid dataset authority")
	}
	processors, assets, fallback, err := compileBindings(authority, bindings)
	if err != nil {
		return nil, err
	}
	state := materializeState{
		reader: reader, processors: processors, assets: assets, fallback: fallback,
		filesByArtifact: map[artifact.ID]*indexedFile{},
	}
	// A split is read before the dataset is resolved, so an asset holding none of its records is never opened and a
	// record outside it is never hashed: the dataset decodes only what the split keeps.
	var kept *keptRecords
	if authority.Split.Valid() {
		kept, err = state.selection(ctx, authority.Dataset, authority.Split)
		if err != nil {
			return nil, err
		}
	}
	members, err := state.resolve(ctx, authority.Dataset, nil, map[artifact.ID]bool{}, kept)
	if err == nil && kept != nil {
		err = kept.allFound()
	}
	if err != nil {
		state.close()
		return nil, err
	}
	deduplicate(members)
	members = nonemptyMembers(members)
	if len(members) == 0 {
		state.close()
		return nil, errors.New("training data: split has no records after deduplication")
	}
	identity, err := identifyAuthority(authority)
	if err != nil {
		state.close()
		return nil, err
	}
	return &Dataset{authority: cloneAuthority(authority), identity: identity, members: members, processors: processors, files: state.files}, nil
}

// MaterializeDocuments routes in-memory documents through the same stream owner.
// Dataset and split identities remain caller-owned authority facts.
func MaterializeDocuments(authority Authority, processor artifact.ID, documents []string, binding ProcessorBinding) (*Dataset, error) {
	records := make([]RawRecord, len(documents))
	for index, document := range documents {
		if document == "" {
			return nil, errors.New("training data: empty document")
		}
		id := fmt.Sprintf("%s/document/%d", authority.Dataset, index)
		records[index] = RawRecord{ID: id, Group: id, Data: []byte(document)}
	}
	return MaterializeRecords(authority, processor, records, binding)
}

// MaterializeRecords routes in-memory binary records through the shared stream.
func MaterializeRecords(authority Authority, processor artifact.ID, records []RawRecord, binding ProcessorBinding) (*Dataset, error) {
	if authority.Dataset.Kind() != artifact.KindDataset || authority.Split.Kind() != artifact.KindDatasetShard ||
		processor.Kind() != artifact.KindProfile || binding.Artifact != processor || len(records) == 0 {
		return nil, errors.New("training data: invalid record materialization")
	}
	processors, _, _, err := compileBindings(authority, []ProcessorBinding{binding})
	if err != nil {
		return nil, err
	}
	indexed := make([]recordRef, len(records))
	for index, record := range records {
		if strings.TrimSpace(record.ID) == "" || len(record.Data) == 0 {
			return nil, errors.New("training data: record identity and data required")
		}
		group := record.Group
		if group == "" {
			group = record.ID
		}
		data := slices.Clone(record.Data)
		indexed[index] = recordRef{
			id: record.ID, group: group, fields: slices.Clone(record.Fields), processor: processor,
			length: int64(len(data)), digest: sha256.Sum256(data), inline: data,
		}
	}
	members := []member{{identity: authority.Dataset.String(), weight: 1, records: indexed}}
	deduplicate(members)
	identity, err := identifyAuthority(authority)
	if err != nil {
		return nil, err
	}
	return &Dataset{
		authority: cloneAuthority(authority), identity: identity, processors: processors,
		members: members,
	}, nil
}

type materializeState struct {
	reader          artifact.Reader
	processors      map[artifact.ID]compiledProcessor
	assets          map[string]artifact.ID
	fallback        artifact.ID
	files           []*indexedFile
	filesByArtifact map[artifact.ID]*indexedFile
}

func (state *materializeState) close() {
	for _, file := range state.files {
		_ = file.close()
	}
	state.files = nil
}

// resolve is the members of the dataset id, each with the records kept keeps (every record where kept is nil).
func (state *materializeState) resolve(
	ctx context.Context,
	id artifact.ID,
	fields []string,
	stack map[artifact.ID]bool,
	kept *keptRecords,
) ([]member, error) {
	if stack[id] {
		return nil, errors.New("training data: cyclic dataset composition")
	}
	stack[id] = true
	defer delete(stack, id)
	document, ok, err := dataset.Load(ctx, state.reader, id)
	if err != nil || !ok {
		if err == nil {
			err = errors.New("dataset document absent")
		}
		return nil, err
	}
	switch document.Type {
	case dataset.TypeVersion:
		records := make([]recordRef, 0)
		for _, asset := range document.Assets {
			processor, err := state.processorFor(asset.Name)
			if err != nil {
				return nil, err
			}
			indexed, err := state.openAsset(ctx, id, asset, processor, fields, kept)
			if err != nil {
				return nil, err
			}
			records = append(records, indexed...)
		}
		return []member{{identity: id.String(), weight: 1, records: records}}, nil
	case dataset.TypeView:
		selected := fields
		if len(document.Fields) != 0 {
			selected = document.Fields
		}
		if document.Selector == nil {
			return state.resolve(ctx, *document.Source, selected, stack, kept)
		}
		// Resolve the view's own membership first, so an outer split cannot
		// conceal an invalid selector or bring back an excluded record.
		inner, err := state.selection(ctx, *document.Source, *document.Selector)
		if err != nil {
			return nil, err
		}
		members, err := state.resolve(ctx, *document.Source, selected, stack, inner)
		if err != nil {
			return nil, err
		}
		if err := inner.allFound(); err != nil {
			return nil, err
		}
		if kept != nil {
			if err := kept.keep(members); err != nil {
				return nil, err
			}
		}
		return members, nil
	case dataset.TypeMixture:
		var members []member
		for _, source := range document.Members {
			resolved, err := state.resolve(ctx, source.Dataset, fields, stack, kept)
			if err != nil {
				return nil, err
			}
			for index := range resolved {
				weight, valid := checked.Mul64(resolved[index].weight, source.Weight)
				if !valid {
					return nil, errors.New("training data: mixture weight overflows")
				}
				resolved[index].weight = weight
				resolved[index].identity = source.Dataset.String() + "/" + resolved[index].identity
			}
			members = append(members, resolved...)
		}
		return members, nil
	case dataset.TypeSplit:
		return nil, errors.New("training data: materialize a split view, not the split document")
	default:
		return nil, errors.New("training data: unsupported dataset document")
	}
}

func (state *materializeState) processorFor(asset string) (artifact.ID, error) {
	if id, ok := state.assets[asset]; ok {
		return id, nil
	}
	if state.fallback.Valid() {
		return state.fallback, nil
	}
	return artifact.ID{}, fmt.Errorf("training data: asset %q has no processor binding", asset)
}

// openAsset is the records of a dataset's asset that kept keeps, each indexed and hashed: an asset holding none is not
// opened, and a record kept does not keep is not hashed.
func (state *materializeState) openAsset(
	ctx context.Context,
	datasetID artifact.ID,
	asset dataset.Asset,
	processor artifact.ID,
	fields []string,
	kept *keptRecords,
) ([]recordRef, error) {
	if asset.Records == 0 {
		return nil, fmt.Errorf("training data: asset %q has zero records", asset.Name)
	}
	wanted, keeps := kept.of(datasetID, asset.Name)
	if !keeps {
		return nil, nil
	}
	indexed := state.filesByArtifact[asset.Artifact]
	if indexed == nil {
		descriptor, ok, err := state.reader.Artifact(ctx, asset.Artifact)
		if err != nil || !ok {
			if err == nil {
				err = errors.New("artifact descriptor absent")
			}
			return nil, fmt.Errorf("training data: asset %q: %w", asset.Name, err)
		}
		if descriptor.MediaType == dataset.InventoryMediaType {
			return state.openInventoryAsset(ctx, datasetID, asset, processor, fields, wanted)
		}
		locations, err := state.reader.Locations(ctx, asset.Artifact)
		if err != nil {
			return nil, err
		}
		path := localLocation(locations, artifact.LocationFile)
		if path == "" {
			content, found, readErr := artifact.ReadContent(ctx, state.reader, asset.Artifact)
			if readErr != nil {
				return nil, readErr
			}
			if !found {
				return nil, fmt.Errorf("training data: asset %q has no file location or inline content", asset.Name)
			}
			indexed, err = indexRecords(bytes.NewReader(content.Data), int64(len(content.Data)), asset.Records, wanted)
		} else {
			indexed, err = openIndexedFile(path, descriptor.Size, asset.Records, wanted)
		}
		if err != nil {
			return nil, fmt.Errorf("training data: index %q: %w", asset.Name, err)
		}
		state.files = append(state.files, indexed)
		state.filesByArtifact[asset.Artifact] = indexed
	} else if uint64(len(indexed.spans)) != asset.Records {
		return nil, fmt.Errorf("training data: asset %q record declaration differs across uses", asset.Name)
	}
	records := make([]recordRef, 0, wanted.capacity(len(indexed.spans)))
	for index, group := range wanted.read(len(indexed.spans)) {
		id := dataset.RecordID(datasetID, asset.Name, uint64(index))
		span, err := indexed.hashed(index)
		if err != nil {
			return nil, fmt.Errorf("training data: hash %q record %d: %w", asset.Name, index, err)
		}
		records = append(records, recordRef{
			id: id, group: cmp.Or(group, id), fields: slices.Clone(fields), processor: processor,
			file: indexed, offset: span.offset, length: span.length, digest: span.digest,
		})
	}
	return records, nil
}

// openInventoryAsset reads a directory dataset's inventory asset as the files
// it lists: record i is the i-th file, read whole. Each record's identity is
// the content digest registration recorded, so deduplication needs no read;
// the file opens on first use and is refused if its bytes changed since.
func (state *materializeState) openInventoryAsset(
	ctx context.Context,
	datasetID artifact.ID,
	asset dataset.Asset,
	processor artifact.ID,
	fields []string,
	wanted keptAsset,
) ([]recordRef, error) {
	inventory, found, err := dataset.LoadInventory(ctx, state.reader, asset.Artifact)
	if err != nil {
		return nil, err
	}
	if !found || uint64(len(inventory.Files)) != asset.Records {
		return nil, fmt.Errorf("training data: inventory %q does not list the %d files its asset declares", asset.Name, asset.Records)
	}
	// Inventory paths are relative to the directory the dataset version was
	// registered from, recorded as its location.
	locations, err := state.reader.Locations(ctx, datasetID)
	if err != nil {
		return nil, err
	}
	root := localLocation(locations, artifact.LocationDirectory)
	if root == "" {
		return nil, fmt.Errorf("training data: dataset %s records no directory its inventory is relative to", datasetID)
	}
	records := make([]recordRef, 0, wanted.capacity(len(inventory.Files)))
	for index, group := range wanted.read(len(inventory.Files)) {
		file := inventory.Files[index]
		id := dataset.RecordID(datasetID, asset.Name, uint64(index))
		if !filepath.IsLocal(filepath.FromSlash(file.Path)) {
			return nil, fmt.Errorf("training data: inventory path %q leaves its dataset directory", file.Path)
		}
		path := filepath.Join(root, filepath.FromSlash(file.Path))
		digest, err := hex.DecodeString(file.Digest)
		if err != nil || len(digest) != sha256.Size {
			return nil, errors.Join(err, fmt.Errorf("training data: inventory file %q records no content digest; register the dataset again", file.Path))
		}
		size, ok := checked.Int(file.Bytes)
		if !ok || size == 0 {
			return nil, fmt.Errorf("training data: inventory file %q is empty or too large", file.Path)
		}
		length := int64(size)
		lazy := newLazyFile(path, length, [sha256.Size]byte(digest))
		indexed := &indexedFile{file: lazy, closer: lazy}
		state.files = append(state.files, indexed)
		records = append(records, recordRef{
			id: id, group: cmp.Or(group, id), fields: slices.Clone(fields), processor: processor,
			file: indexed, length: length, digest: lazy.digest,
		})
	}
	return records, nil
}

// lazyFile opens one inventory file on first read and refuses it when its
// size or content digest differs from the inventory's record of it.
type lazyFile struct {
	path   string
	size   int64
	digest [sha256.Size]byte
	open   func() (*os.File, error)
	file   *os.File
}

func newLazyFile(path string, size int64, digest [sha256.Size]byte) *lazyFile {
	lazy := &lazyFile{path: path, size: size, digest: digest}
	lazy.open = sync.OnceValues(lazy.openVerified)
	return lazy
}

// ReadAt reads from the file, opening and verifying it on first use.
func (f *lazyFile) ReadAt(data []byte, offset int64) (int, error) {
	file, err := f.open()
	if err != nil {
		return 0, err
	}
	return file.ReadAt(data, offset)
}

func (f *lazyFile) openVerified() (*os.File, error) {
	file, err := os.Open(dataroot.ReadPath(f.path))
	if err != nil {
		return nil, err
	}
	info, err := file.Stat()
	if err == nil && (!info.Mode().IsRegular() || info.Size() != f.size) {
		err = fmt.Errorf("training data: %s size differs from its inventory entry", f.path)
	}
	if err == nil {
		var digest [sha256.Size]byte
		if digest, err = hashSection(file, 0, f.size); err == nil && digest != f.digest {
			err = fmt.Errorf("training data: %s changed since its dataset was registered", f.path)
		}
	}
	if err != nil {
		return nil, errors.Join(err, file.Close())
	}
	f.file = file
	return file, nil
}

// Close closes the file if a read opened it.
func (f *lazyFile) Close() error {
	if f.file == nil {
		return nil
	}
	return f.file.Close()
}

type indexedFile struct {
	file   io.ReaderAt
	closer io.Closer
	spans  []recordSpan
}

func (file *indexedFile) close() error {
	if file.closer == nil {
		return nil
	}
	err := file.closer.Close()
	file.closer = nil
	return err
}

type recordSpan struct {
	offset int64
	length int64
	digest [sha256.Size]byte
	// hashed says digest is the span's: a span a split did not keep is indexed and not hashed (indexRecords).
	hashed bool
}

// hashed is the file's span index with its digest, hashed now where the index left it unhashed.
func (file *indexedFile) hashed(index int) (recordSpan, error) {
	span := &file.spans[index]
	if !span.hashed {
		digest, err := hashSection(file.file, span.offset, span.length)
		if err != nil {
			return recordSpan{}, err
		}
		span.digest, span.hashed = digest, true
	}
	return *span, nil
}

func openIndexedFile(path string, expectedBytes, records uint64, wanted keptAsset) (*indexedFile, error) {
	absolute, err := filepath.Abs(path)
	if err != nil {
		return nil, err
	}
	file, err := os.Open(dataroot.ReadPath(absolute))
	if err != nil {
		return nil, err
	}
	fail := func(err error) (*indexedFile, error) {
		return nil, errors.Join(err, file.Close())
	}
	info, err := file.Stat()
	if err != nil {
		return fail(err)
	}
	if !info.Mode().IsRegular() || uint64(info.Size()) != expectedBytes {
		return fail(errors.New("file size differs from artifact descriptor"))
	}
	indexed, err := indexRecords(file, info.Size(), records, wanted)
	if err != nil {
		return fail(err)
	}
	indexed.closer = file
	return indexed, nil
}

// indexRecords indexes a file of records, one a line or the file whole for one record, hashing each record wanted keeps
// and every record where wanted is nil.
func indexRecords(file io.ReaderAt, size int64, records uint64, wanted keptAsset) (*indexedFile, error) {
	indexed := &indexedFile{file: file}
	if records == 1 {
		if size == 0 {
			return nil, errors.New("empty record file")
		}
		indexed.spans = []recordSpan{{length: size}}
		if wanted == nil || len(wanted) != 0 && wanted[0].index == 0 {
			if _, err := indexed.hashed(0); err != nil {
				return nil, err
			}
		}
		return indexed, nil
	}
	reader := bufio.NewReader(io.NewSectionReader(file, 0, size))
	var offset int64
	for {
		line, readErr := reader.ReadBytes('\n')
		if len(line) != 0 {
			length := len(line)
			if line[length-1] == '\n' {
				length--
			}
			if length > 0 && line[length-1] == '\r' {
				length--
			}
			if length == 0 {
				return nil, errors.New("empty line record")
			}
			span := recordSpan{offset: offset, length: int64(length)}
			if wanted == nil || len(wanted) != 0 && wanted[0].index == uint64(len(indexed.spans)) {
				span.digest, span.hashed = sha256.Sum256(line[:length]), true
				if wanted != nil {
					wanted = wanted[1:]
				}
			}
			indexed.spans = append(indexed.spans, span)
			offset += int64(len(line))
		}
		if errors.Is(readErr, io.EOF) {
			break
		}
		if readErr != nil {
			return nil, readErr
		}
	}
	if uint64(len(indexed.spans)) != records {
		return nil, fmt.Errorf("record count %d differs from declared %d", len(indexed.spans), records)
	}
	return indexed, nil
}

func hashSection(file io.ReaderAt, offset, length int64) ([sha256.Size]byte, error) {
	hasher := sha256.New()
	if _, err := io.CopyN(hasher, io.NewSectionReader(file, offset, length), length); err != nil {
		return [sha256.Size]byte{}, err
	}
	var digest [sha256.Size]byte
	copy(digest[:], hasher.Sum(nil))
	return digest, nil
}

func localLocation(locations []artifact.Location, kind artifact.LocationKind) string {
	paths := make([]string, 0, len(locations))
	for _, location := range locations {
		if location.Kind == kind {
			paths = append(paths, location.Value)
		}
	}
	slices.Sort(paths)
	if len(paths) == 0 {
		return ""
	}
	// A path that cannot be stated is the one taken, for its reader to say why.
	for _, raw := range paths {
		if _, present, err := pathidentity.Present(dataroot.ReadPath(raw)); present || err != nil {
			return raw
		}
	}
	return paths[0]
}

func compileBindings(authority Authority, bindings []ProcessorBinding) (
	map[artifact.ID]compiledProcessor,
	map[string]artifact.ID,
	artifact.ID,
	error,
) {
	if len(authority.Processors) == 0 || len(bindings) != len(authority.Processors) || authority.Signature.Validate() != nil {
		return nil, nil, artifact.ID{}, errors.New("training data: processor bindings differ from authority")
	}
	want := make(map[artifact.ID]bool, len(authority.Processors))
	for _, id := range authority.Processors {
		if id.Kind() != artifact.KindProfile || want[id] {
			return nil, nil, artifact.ID{}, errors.New("training data: invalid processor authority")
		}
		want[id] = true
	}
	processors := make(map[artifact.ID]compiledProcessor, len(bindings))
	covered := map[recipecontract.Modality]bool{}
	assets := map[string]artifact.ID{}
	var fallback artifact.ID
	for _, binding := range bindings {
		if !want[binding.Artifact] || binding.Process == nil {
			return nil, nil, artifact.ID{}, errors.New("training data: invalid processor binding")
		}
		if _, duplicate := processors[binding.Artifact]; duplicate || len(binding.Modalities) == 0 {
			return nil, nil, artifact.ID{}, errors.New("training data: invalid processor binding")
		}
		modalities := make(map[recipecontract.Modality]bool, len(binding.Modalities))
		for _, modality := range binding.Modalities {
			if !recipecontract.ValidModality(modality) || modalities[modality] {
				return nil, nil, artifact.ID{}, errors.New("training data: invalid processor modality binding")
			}
			modalities[modality] = true
			covered[modality] = true
		}
		processors[binding.Artifact] = compiledProcessor{process: binding.Process, modalities: modalities}
		if len(binding.Assets) == 0 {
			if len(bindings) != 1 {
				return nil, nil, artifact.ID{}, errors.New("training data: multiple processors require asset bindings")
			}
			fallback = binding.Artifact
		}
		for _, asset := range binding.Assets {
			if strings.TrimSpace(asset) == "" || assets[asset].Valid() {
				return nil, nil, artifact.ID{}, errors.New("training data: invalid processor asset binding")
			}
			assets[asset] = binding.Artifact
		}
	}
	for _, modalities := range [][]recipecontract.Modality{authority.Signature.Inputs, authority.Signature.Outputs} {
		for _, modality := range modalities {
			if !covered[modality] {
				return nil, nil, artifact.ID{}, fmt.Errorf("training data: modality %q has no processor", modality)
			}
		}
	}
	return processors, assets, fallback, nil
}

// keptRecords are the records a split keeps, by what names the dataset asset each is of (recordOf), and how many it
// names.
type keptRecords struct {
	assets  map[string]keptAsset
	records int
}

// keptAsset is the records a split keeps of one dataset asset, ascending by index and each once: as many as the split
// names, whatever index one names. A nil keptAsset keeps every record.
type keptAsset []keptRecord

// keptRecord is a record a split keeps: its index in its asset, its group, and whether a read has resolved it.
type keptRecord struct {
	index uint64
	group string
	found bool
}

// selection binds a split or view to its source before opening any assets.
func (state *materializeState) selection(ctx context.Context, source, split artifact.ID) (*keptRecords, error) {
	membership, ok, err := dataset.LoadMembership(ctx, state.reader, split)
	if err != nil || !ok {
		return nil, fmt.Errorf("training data: load split: %w", cmp.Or(err, errors.New("split membership absent")))
	}
	if membership.Source != source {
		return nil, errors.New("training data: split source differs from dataset")
	}
	kept := &keptRecords{assets: map[string]keptAsset{}, records: len(membership.Records)}
	for _, record := range membership.Records {
		of, index, err := recordOf(record.ID)
		if err != nil {
			return nil, fmt.Errorf("training data: split record %q names no record of a dataset asset: %w", record.ID, err)
		}
		kept.assets[of] = append(kept.assets[of], keptRecord{index: index, group: record.Group})
	}
	for _, wanted := range kept.assets {
		slices.SortFunc(wanted, func(left, right keptRecord) int { return cmp.Compare(left.index, right.index) })
	}
	return kept, nil
}

// recordOf splits a record identity (dataset.RecordID) into what names its dataset's asset and its index in it; an
// identity RecordID would not spell names no record.
func recordOf(id string) (string, uint64, error) {
	at := strings.LastIndexByte(id, '/')
	if at < 0 {
		return "", 0, errors.New("no index")
	}
	index, err := strconv.ParseUint(id[at+1:], 10, 64)
	if err == nil && strconv.FormatUint(index, 10) != id[at+1:] {
		err = errors.New("an index RecordID does not spell")
	}
	return id[:at], index, err
}

// of is the records kept keeps of the dataset's asset, and false where it keeps none of them; a nil kept keeps every
// record (a nil keptAsset).
func (kept *keptRecords) of(datasetID artifact.ID, asset string) (keptAsset, bool) {
	if kept == nil {
		return nil, true
	}
	of, _, _ := recordOf(dataset.RecordID(datasetID, asset, 0))
	wanted := kept.assets[of]
	return wanted, len(wanted) != 0
}

// capacity bounds the result by the selection and the actual asset length.
func (wanted keptAsset) capacity(total int) int {
	if wanted == nil {
		return total
	}
	return min(total, len(wanted))
}

// read yields the index and group of each record wanted keeps below count, ascending, marking it found; every record
// where wanted is nil, each its own group, which it yields empty.
func (wanted keptAsset) read(count int) iter.Seq2[int, string] {
	return func(yield func(int, string) bool) {
		if wanted == nil {
			for index := range count {
				if !yield(index, "") {
					return
				}
			}
			return
		}
		for at := range wanted {
			record := &wanted[at]
			if record.index >= uint64(count) || !yield(int(record.index), record.group) {
				return
			}
			record.found = true
		}
	}
}

// keep filters members to the records kept keeps, with their groups, marking each found; a record whose identity names
// no record of a dataset asset (recordOf) is refused.
func (kept *keptRecords) keep(members []member) error {
	for memberIndex := range members {
		records := members[memberIndex].records[:0]
		for _, record := range members[memberIndex].records {
			of, index, err := recordOf(record.id)
			if err != nil {
				return fmt.Errorf("training data: record %q names no record of a dataset asset: %w", record.id, err)
			}
			wanted := kept.assets[of]
			at, keeps := slices.BinarySearchFunc(wanted, index, func(candidate keptRecord, index uint64) int { return cmp.Compare(candidate.index, index) })
			if !keeps {
				continue
			}
			wanted[at].found = true
			record.group = wanted[at].group
			records = append(records, record)
		}
		members[memberIndex].records = records
	}
	return nil
}

// allFound refuses a split some of whose records no asset resolved.
func (kept *keptRecords) allFound() error {
	found := 0
	for _, wanted := range kept.assets {
		for _, record := range wanted {
			if record.found {
				found++
			}
		}
	}
	if found != kept.records {
		return fmt.Errorf("training data: membership resolved %d of %d records", found, kept.records)
	}
	return nil
}

func deduplicate(members []member) {
	type key struct {
		processor artifact.ID
		digest    [sha256.Size]byte
		fields    string
	}
	seen := map[key]bool{}
	for memberIndex := range members {
		kept := members[memberIndex].records[:0]
		for _, record := range members[memberIndex].records {
			identity := key{processor: record.processor, digest: record.digest, fields: strings.Join(record.fields, "\x00")}
			if seen[identity] {
				continue
			}
			seen[identity] = true
			kept = append(kept, record)
		}
		members[memberIndex].records = kept
	}
}

func nonemptyMembers(source []member) []member {
	result := source[:0]
	for _, member := range source {
		if len(member.records) != 0 && member.weight != 0 {
			result = append(result, member)
		}
	}
	return result
}

func identifyAuthority(authority Authority) (artifact.ID, error) {
	payload, err := json.Marshal(struct {
		Dataset    artifact.ID                      `json:"dataset"`
		Split      artifact.ID                      `json:"split,omitzero"` // a whole dataset names none
		Processors []artifact.ID                    `json:"processors"`
		Seed       uint64                           `json:"seed"`
		Shuffle    bool                             `json:"shuffle"`
		Signature  recipecontract.ModalitySignature `json:"signature"`
	}{authority.Dataset, authority.Split, slices.Clone(authority.Processors), authority.Seed, authority.Shuffle, authority.Signature.Clone()})
	if err != nil {
		return artifact.ID{}, err
	}
	return artifact.IdentifyBytes(artifact.KindProfile, payload)
}

func cloneAuthority(authority Authority) Authority {
	authority.Processors = slices.Clone(authority.Processors)
	authority.Signature = authority.Signature.Clone()
	return authority
}

func validRole(role ValueRole) bool {
	return role == RoleInput || role == RoleTarget || role == RoleChosen || role == RoleRejected
}
