package overgodb

import (
	"bytes"
	"cmp"
	"encoding/binary"
	"errors"
	"fmt"
	"maps"
	"slices"

	"overgo/internal/artifact"
	"overgo/internal/corepool"
)

// A binary checkpoint member is the magic, its header's fields and the projection's body, every number a varint and
// every identity its kind and digest: an open reads it with no JSON to decode. A JSON member, which a store written
// before binary checkpoints holds, opens with its header's brace, so the two never read as each other; the trunk
// before them refuses a binary member for want of a header line and falls back to the JSON generation a writer keeps
// (writeProjectionCheckpoints).

// binaryCheckpointMagic opens a binary checkpoint member.
const binaryCheckpointMagic = "OVGCKBN1"

// commitDigestBytes is a commit identity's and a payload digest's width.
const commitDigestBytes = len(artifact.CommitID{})

// binaryEncoder appends a binary checkpoint's fields.
type binaryEncoder struct{ buf []byte }

func (e *binaryEncoder) uvarint(value uint64) { e.buf = binary.AppendUvarint(e.buf, value) }
func (e *binaryEncoder) varint(value int64)   { e.buf = binary.AppendVarint(e.buf, value) }
func (e *binaryEncoder) flag(set bool) {
	if set {
		e.buf = append(e.buf, 1)
		return
	}
	e.buf = append(e.buf, 0)
}
func (e *binaryEncoder) fixed(value []byte) { e.buf = append(e.buf, value...) }
func (e *binaryEncoder) text(value string) {
	e.uvarint(uint64(len(value)))
	e.buf = append(e.buf, value...)
}

// id appends an identity: its kind, then its digest.
func (e *binaryEncoder) id(id artifact.ID) {
	digest := id.Digest()
	e.buf = append(e.buf, byte(id.Kind()))
	e.buf = append(e.buf, digest[:]...)
}

// binaryDecoder reads a binary checkpoint's fields, the first failure kept and every read after it answering zero.
type binaryDecoder struct {
	data []byte
	err  error
}

// fail keeps the decoder's first failure and leaves it nothing more to read.
func (d *binaryDecoder) fail(what string) {
	d.err = cmp.Or(d.err, fmt.Errorf("binary checkpoint: %s", what))
	d.data = nil
}

func (d *binaryDecoder) uvarint() uint64 { return readNumber(d, binary.Uvarint) }
func (d *binaryDecoder) varint() int64   { return readNumber(d, binary.Varint) }

// readNumber reads one varint the way decode reads it, zero where the body holds none whole.
func readNumber[T uint64 | int64](d *binaryDecoder, decode func([]byte) (T, int)) T {
	value, read := decode(d.data)
	if read <= 0 {
		d.fail("a number is cut short")
		return 0
	}
	d.data = d.data[read:]
	return value
}

func (d *binaryDecoder) fixed(width int) []byte {
	if len(d.data) < width {
		d.fail("a field is cut short")
		return make([]byte, width)
	}
	value := d.data[:width]
	d.data = d.data[width:]
	return value
}

func (d *binaryDecoder) flag() bool {
	switch d.fixed(1)[0] {
	case 0:
		return false
	case 1:
		return true
	}
	d.fail("a flag is neither set nor clear")
	return false
}

func (d *binaryDecoder) text() string {
	length := d.uvarint()
	if length > uint64(len(d.data)) {
		d.fail("a text is cut short")
		return ""
	}
	return string(d.fixed(int(length)))
}

// count reads how many records follow, each at least width bytes: a count the body cannot hold is refused before
// anything is sized to it.
func (d *binaryDecoder) count(width int) int {
	count := d.uvarint()
	if count > uint64(len(d.data)/max(width, 1)) {
		d.fail("a count exceeds the body")
		return 0
	}
	return int(count)
}

// id reads an identity: its kind, then its digest.
func (d *binaryDecoder) id() artifact.ID {
	kind := artifact.Kind(d.fixed(1)[0])
	digest := [commitDigestBytes]byte(d.fixed(commitDigestBytes))
	if d.err != nil {
		return artifact.ID{}
	}
	id, err := artifact.NewID(kind, digest)
	if err != nil {
		d.fail(err.Error())
	}
	return id
}

// done is the first failure, or the bytes left over past the body.
func (d *binaryDecoder) done() error {
	if d.err == nil && len(d.data) != 0 {
		d.fail(fmt.Sprintf("%d bytes past the body", len(d.data)))
	}
	return d.err
}

// idBytes is the least an identity takes: its kind and digest.
const idBytes = 1 + commitDigestBytes

// binaryCheckpointHeader is a binary member's header: the projection, its body's version, and the journal anchor the
// body was written at, with the body's digest.
type binaryCheckpointHeader struct {
	name          string
	version       uint16
	sequence      uint64
	head          artifact.CommitID
	logOffset     int64
	logAnchor     [commitDigestBytes]byte
	payloadDigest [commitDigestBytes]byte
}

// encodeBinaryMember is the member a writer publishes: the magic, the header, then the body.
func encodeBinaryMember(header binaryCheckpointHeader, payload []byte) []byte {
	encoder := binaryEncoder{buf: make([]byte, 0, len(binaryCheckpointMagic)+len(header.name)+4*commitDigestBytes+len(payload))}
	encoder.fixed([]byte(binaryCheckpointMagic))
	encoder.text(header.name)
	encoder.uvarint(uint64(header.version))
	encoder.uvarint(header.sequence)
	encoder.fixed(header.head[:])
	encoder.varint(header.logOffset)
	encoder.fixed(header.logAnchor[:])
	encoder.fixed(header.payloadDigest[:])
	encoder.fixed(payload)
	return encoder.buf
}

// binaryMember says the document is a binary member and reads its header and body; a document that opens with the
// magic and does not read is an error.
func binaryMember(document []byte) (binaryCheckpointHeader, []byte, bool, error) {
	rest, binaryForm := bytes.CutPrefix(document, []byte(binaryCheckpointMagic))
	if !binaryForm {
		return binaryCheckpointHeader{}, nil, false, nil
	}
	decoder := binaryDecoder{data: rest}
	header := binaryCheckpointHeader{name: decoder.text()}
	version := decoder.uvarint()
	header.sequence = decoder.uvarint()
	header.head = artifact.CommitID(decoder.fixed(commitDigestBytes))
	header.logOffset = decoder.varint()
	header.logAnchor = [commitDigestBytes]byte(decoder.fixed(commitDigestBytes))
	header.payloadDigest = [commitDigestBytes]byte(decoder.fixed(commitDigestBytes))
	if version > uint64(^uint16(0)) {
		decoder.fail("the version exceeds its width")
	}
	header.version = uint16(version)
	return header, decoder.data, true, decoder.err
}

// textTable numbers texts in the order a body first meets them, so a text many records share is written once.
type textTable struct {
	index map[string]uint64
	texts []string
}

func (t *textTable) number(text string) uint64 {
	if number, found := t.index[text]; found {
		return number
	}
	if t.index == nil {
		t.index = map[string]uint64{}
	}
	number := uint64(len(t.texts))
	t.index[text], t.texts = number, append(t.texts, text)
	return number
}

func (t *textTable) encode(encoder *binaryEncoder) {
	encoder.uvarint(uint64(len(t.texts)))
	for _, text := range t.texts {
		encoder.text(text)
	}
}

// readTextTable reads a body's table of texts.
func readTextTable(decoder *binaryDecoder) []string {
	texts := make([]string, decoder.count(1))
	for index := range texts {
		texts[index] = decoder.text()
	}
	return texts
}

// tableText is the table's text numbered number.
func tableText(decoder *binaryDecoder, texts []string) string {
	number := decoder.uvarint()
	if number >= uint64(len(texts)) {
		decoder.fail("a text number names no text of the table")
		return ""
	}
	return texts[number]
}

// checkpoint is the artifacts in sequence order behind a table of the media types, schemas and component names they
// share; each its identity, size, those texts by number, its sequence, and its manifest where it has one.
func (f *artifactFacet) checkpoint() ([]byte, error) {
	var table textTable
	for _, id := range f.bySequence {
		record := f.records[id]
		table.number(record.descriptor.MediaType)
		table.number(record.descriptor.Schema)
		for _, component := range record.manifest.Components {
			table.number(component.Name)
		}
	}
	var encoder binaryEncoder
	encoder.uvarint(uint64(len(f.bySequence)))
	table.encode(&encoder)
	for _, id := range f.bySequence {
		record := f.records[id]
		encoder.id(record.descriptor.ID)
		encoder.uvarint(record.descriptor.Size)
		encoder.uvarint(table.number(record.descriptor.MediaType))
		encoder.uvarint(table.number(record.descriptor.Schema))
		encoder.uvarint(record.sequence)
		encoder.flag(record.hasManifest)
		if record.hasManifest {
			encoder.uvarint(uint64(record.manifest.Version))
			encoder.id(record.manifest.ID)
			encoder.uvarint(uint64(len(record.manifest.Components)))
			for _, component := range record.manifest.Components {
				encoder.uvarint(uint64(component.Role))
				encoder.uvarint(uint64(component.Ordinal))
				encoder.uvarint(table.number(component.Name))
				encoder.id(component.Artifact)
			}
		}
	}
	return encoder.buf, nil
}

// restore reads the artifacts into one block in their sequence order and files the records and their indexes at
// once, on the cores; a record written twice is refused.
func (f *artifactFacet) restore(data []byte) error {
	decoder := binaryDecoder{data: data}
	count := decoder.count(idBytes)
	texts := readTextTable(&decoder)
	block := make([]artifactRecord, count)
	for position := range block {
		block[position].position = position
		readArtifactRecord(&decoder, texts, &block[position])
	}
	if err := decoder.done(); err != nil {
		return fmt.Errorf("artifacts checkpoint: %w", err)
	}
	return f.fileBlock(block)
}

// readArtifactRecord reads one record of the artifacts' body into record.
func readArtifactRecord(decoder *binaryDecoder, texts []string, record *artifactRecord) {
	record.descriptor.ID = decoder.id()
	record.descriptor.Size = decoder.uvarint()
	record.descriptor.MediaType = tableText(decoder, texts)
	record.descriptor.Schema = tableText(decoder, texts)
	record.sequence = decoder.uvarint()
	if record.hasManifest = decoder.flag(); record.hasManifest {
		record.manifest.Version = uint16(decoder.uvarint())
		record.manifest.ID = decoder.id()
		record.manifest.Components = make([]artifact.Component, decoder.count(idBytes))
		for index := range record.manifest.Components {
			component := &record.manifest.Components[index]
			component.Role = artifact.ComponentRole(decoder.uvarint())
			component.Ordinal = uint32(decoder.uvarint())
			component.Name = tableText(decoder, texts)
			component.Artifact = decoder.id()
		}
	}
}

// fileBlock makes the facet the block's records, filing the records map and the indexes at once, on the cores, with room
// in its sequence for the tail an open replays onto it (checkpointTail): filled to its count, the first replayed
// record moved every one before it. A record written twice is refused.
func (f *artifactFacet) fileBlock(block []artifactRecord) error {
	*f = newArtifactFacet(len(block), checkpointTail)
	var filing corepool.Group
	filing.Go(func() {
		for position := range block {
			f.records[block[position].descriptor.ID] = &block[position]
		}
	})
	filing.Go(func() {
		for position := range block {
			f.index(&block[position])
		}
	})
	filing.Wait()
	if len(f.records) != len(block) {
		return errors.New("artifacts checkpoint: a record is written twice")
	}
	return nil
}

// contentFlags are a content locator's flags, one bit each.
const contentBlobFlag = 1

// checkpoint is the contents in identity order, each its identity, offset, size, sequence, flags, release and
// segment.
func (f *contentFacet) checkpoint() ([]byte, error) {
	ids := slices.SortedFunc(maps.Keys(f.locators), artifact.CompareID)
	var encoder binaryEncoder
	encoder.uvarint(uint64(len(ids)))
	for _, id := range ids {
		locator := f.locators[id]
		encoder.id(id)
		encoder.varint(locator.offset)
		encoder.varint(locator.size)
		encoder.uvarint(locator.sequence)
		var flags uint64
		if locator.blob {
			flags |= contentBlobFlag
		}
		encoder.uvarint(flags)
		encoder.uvarint(locator.released)
		encoder.uvarint(locator.segment)
	}
	return encoder.buf, nil
}

func (f *contentFacet) restore(data []byte) error {
	decoder := binaryDecoder{data: data}
	count := decoder.count(idBytes)
	*f = newContentFacet(count)
	for range count {
		id, locator, sequence, flags := readContentRecord(&decoder)
		if decoder.err != nil {
			break
		}
		if flags&^contentBlobFlag != 0 {
			return errors.New("contents checkpoint: an unknown flag is set")
		}
		if err := f.restoreLocator(id, locator, sequence); err != nil {
			return err
		}
	}
	if err := decoder.done(); err != nil {
		return fmt.Errorf("contents checkpoint: %w", err)
	}
	return nil
}

// readContentRecord reads one record of the contents' body: its identity, locator, sequence and flags.
func readContentRecord(decoder *binaryDecoder) (artifact.ID, contentLocator, uint64, uint64) {
	id := decoder.id()
	locator := contentLocator{offset: decoder.varint(), size: decoder.varint()}
	sequence := decoder.uvarint()
	flags := decoder.uvarint()
	locator.blob = flags&contentBlobFlag != 0
	locator.released, locator.segment = decoder.uvarint(), decoder.uvarint()
	return id, locator, sequence, flags
}

// restoreLocator files one content a checkpoint holds, refusing one introduced at no sequence or released before it
// was introduced.
func (f *contentFacet) restoreLocator(id artifact.ID, locator contentLocator, sequence uint64) error {
	if sequence == 0 {
		return errors.New("contents checkpoint: invalid introduction sequence")
	}
	if locator.released != 0 && locator.released <= sequence {
		return errors.New("contents checkpoint: release precedes introduction")
	}
	f.set(id, locator, sequence)
	return nil
}

// checkpoint is lineage's compact body (lineageCheckpointBody): its identities, its relations, and each edge's three
// indexes into them.
func (f *lineageFacet) checkpoint() ([]byte, error) {
	body := f.compactBody()
	var encoder binaryEncoder
	encoder.uvarint(uint64(len(body.IDs)))
	for _, id := range body.IDs {
		encoder.id(id)
	}
	encoder.uvarint(uint64(len(body.Relations)))
	for _, relation := range body.Relations {
		encoder.uvarint(uint64(relation))
	}
	encoder.uvarint(uint64(len(body.Edges)))
	for _, index := range body.Edges {
		encoder.uvarint(uint64(index))
	}
	return encoder.buf, nil
}

func (f *lineageFacet) restore(data []byte) error {
	decoder := binaryDecoder{data: data}
	body := lineageCheckpointBody{IDs: make([]artifact.ID, decoder.count(idBytes))}
	for index := range body.IDs {
		body.IDs[index] = decoder.id()
	}
	body.Relations = make([]artifact.Relation, decoder.count(1))
	for index := range body.Relations {
		body.Relations[index] = artifact.Relation(decoder.uvarint())
	}
	body.Edges = make([]uint32, decoder.count(1))
	for index := range body.Edges {
		body.Edges[index] = uint32(decoder.uvarint())
	}
	if err := decoder.done(); err != nil {
		return fmt.Errorf("lineage checkpoint: %w", err)
	}
	return f.restoreBody(body)
}

// checkpoint is the causal links in execution order, each its execution, root, trigger, subject where it has one,
// and motivation.
func (f *causalityFacet) checkpoint() ([]byte, error) {
	executions := slices.SortedFunc(maps.Keys(f.records), artifact.CompareID)
	var encoder binaryEncoder
	encoder.uvarint(uint64(len(executions)))
	for _, execution := range executions {
		link := f.records[execution]
		encoder.id(link.Execution)
		encoder.id(link.Root)
		encoder.text(link.Trigger)
		encoder.flag(link.Subject.Valid())
		if link.Subject.Valid() {
			encoder.id(link.Subject)
		}
		encoder.uvarint(uint64(len(link.Motivation)))
		for _, motivation := range link.Motivation {
			encoder.id(motivation)
		}
	}
	return encoder.buf, nil
}

func (f *causalityFacet) restore(data []byte) error {
	decoder := binaryDecoder{data: data}
	links := make([]artifact.CausalLink, decoder.count(2*idBytes))
	for index := range links {
		links[index] = readCausalLink(&decoder)
	}
	if err := decoder.done(); err != nil {
		return fmt.Errorf("causality checkpoint: %w", err)
	}
	return f.restoreLinks(links)
}

// readCausalLink reads one record of causality's body.
func readCausalLink(decoder *binaryDecoder) artifact.CausalLink {
	link := artifact.CausalLink{Execution: decoder.id(), Root: decoder.id(), Trigger: decoder.text()}
	if decoder.flag() {
		link.Subject = decoder.id()
	}
	if motivations := decoder.count(idBytes); motivations > 0 {
		link.Motivation = make([]artifact.ID, motivations)
		for at := range link.Motivation {
			link.Motivation[at] = decoder.id()
		}
	}
	return link
}

// checkpoint is the locations in identity order, each identity's in the order the facet holds them: each its
// identity, kind and value.
func (f *locationFacet) checkpoint() ([]byte, error) {
	var encoder binaryEncoder
	ids := slices.SortedFunc(maps.Keys(f.byArtifact), artifact.CompareID)
	count := 0
	for _, id := range ids {
		count += len(f.byArtifact[id])
	}
	encoder.uvarint(uint64(count))
	for _, id := range ids {
		for _, location := range f.byArtifact[id] {
			encoder.id(location.Artifact)
			encoder.uvarint(uint64(location.Kind))
			encoder.text(location.Value)
		}
	}
	return encoder.buf, nil
}

func (f *locationFacet) restore(data []byte) error {
	decoder := binaryDecoder{data: data}
	count := decoder.count(idBytes)
	*f = newLocationFacet()
	for range count {
		location := readLocation(&decoder)
		if decoder.err != nil {
			break
		}
		f.apply(artifact.LocationEvent{Location: location, Action: artifact.LocationAdd})
	}
	if err := decoder.done(); err != nil {
		return fmt.Errorf("locations checkpoint: %w", err)
	}
	return nil
}

// readLocation reads one record of the locations' body.
func readLocation(decoder *binaryDecoder) artifact.Location {
	return artifact.Location{Artifact: decoder.id(), Kind: artifact.LocationKind(decoder.uvarint()), Value: decoder.text()}
}

// checkpoint is the aliases in name order, each its name and target.
func (f *aliasFacet) checkpoint() ([]byte, error) {
	names := slices.Sorted(maps.Keys(f.bindings))
	var encoder binaryEncoder
	encoder.uvarint(uint64(len(names)))
	for _, name := range names {
		encoder.text(name)
		encoder.id(f.bindings[name])
	}
	return encoder.buf, nil
}

func (f *aliasFacet) restore(data []byte) error {
	decoder := binaryDecoder{data: data}
	count := decoder.count(idBytes)
	*f = newAliasFacet(count)
	for range count {
		binding := readAlias(&decoder)
		if decoder.err != nil {
			break
		}
		f.apply(binding)
	}
	if err := decoder.done(); err != nil {
		return fmt.Errorf("aliases checkpoint: %w", err)
	}
	return nil
}

// readAlias reads one record of the aliases' body.
func readAlias(decoder *binaryDecoder) artifact.AliasBinding {
	return artifact.AliasBinding{Name: decoder.text(), Target: decoder.id()}
}

// checkpoint is the commits in journal order, each its key, identity, payload digest, sequence and journal
// coordinate.
func (f *commitFacet) checkpoint() ([]byte, error) {
	var encoder binaryEncoder
	encoder.uvarint(uint64(len(f.ordered)))
	for _, commit := range f.ordered {
		encoder.text(commit.key)
		encoder.fixed(commit.id[:])
		encoder.fixed(commit.payload[:])
		encoder.uvarint(commit.sequence)
		encoder.uvarint(commit.coordinate.segment)
		encoder.varint(commit.coordinate.offset)
		encoder.uvarint(uint64(commit.coordinate.size))
	}
	return encoder.buf, nil
}

func (f *commitFacet) restore(data []byte) error {
	decoder := binaryDecoder{data: data}
	count := decoder.count(2 * commitDigestBytes)
	// With room in its order for the tail an open replays onto it, as an artifacts restore has.
	*f = newCommitFacet(count, checkpointTail)
	for range count {
		commit, size := readCommit(&decoder)
		if decoder.err != nil {
			break
		}
		if size > uint64(^uint32(0)) || !commit.coordinate.valid() {
			return errors.New("commits checkpoint: invalid journal coordinate")
		}
		f.add(commit)
	}
	if err := decoder.done(); err != nil {
		return fmt.Errorf("commits checkpoint: %w", err)
	}
	return nil
}

// readCommit reads one record of the commits' body, and the payload size it states, which its coordinate holds where it
// fits.
func readCommit(decoder *binaryDecoder) (committedBatch, uint64) {
	commit := committedBatch{key: decoder.text(), id: artifact.CommitID(decoder.fixed(commitDigestBytes))}
	commit.payload = [commitDigestBytes]byte(decoder.fixed(commitDigestBytes))
	commit.sequence = decoder.uvarint()
	commit.coordinate = commitCoordinate{segment: decoder.uvarint(), offset: decoder.varint()}
	size := decoder.uvarint()
	commit.coordinate.size = uint32(size)
	return commit, size
}
