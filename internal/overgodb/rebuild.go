package overgodb

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"sort"

	"overgo/internal/artifact"
)

// RebuildReport states what a rebuild carried and what it stripped, so
// the operation is auditable from its own output.
type RebuildReport struct {
	Artifacts       int
	ContentsKept    int
	ContentsDropped int
	BytesKept       uint64
	BytesDropped    uint64
	Manifests       int
	LineageEdges    int
	CausalLinks     int
	Locations       int
	Aliases         int
	Batches         int
	// retired is what the rebuild did with each retired family, in the
	// table's order, when it was asked to leave them out.
	retired []retiredCount
}

// Retired gives one line for each retired family of a rebuild that left them
// out, and none for a rebuild that did not. A line names the key the family
// is under and counts the records of that key left out, then what went with
// them when they are artifacts: content locators, the bytes of the content
// the source held, lineage edges and locations. It then counts the records
// kept because a kept record names them, and ends with the family's name.
func (report RebuildReport) Retired() []string {
	lines := make([]string, len(report.retired))
	for at, count := range report.retired {
		lines[at] = fmt.Sprintf("retired %s left-out %d contents %d content-bytes %d lineage %d locations %d kept %d %s",
			count.keyed, count.leftOut, count.contents, count.bytes, count.edges, count.locations, count.kept, count.name)
	}
	return lines
}

// rebuildBatchBytes bounds one rebuild batch comfortably inside the
// frame payload limit so a large kept content never overflows a frame.
const (
	rebuildBatchBytes        = 16 << 20
	rebuildManifestChunkSize = 256
	rebuildGraphChunkSize    = 2048
	rebuildAliasChunkSize    = 512
)

// Rebuild writes the source store's projected state into a fresh store
// at destination, in original creation order so every dependency
// precedes its dependents. strip decides whose CONTENT is dropped; a
// stripped artifact keeps its registered identity, size, lineage, and
// locations, so references to it stay resolvable. withoutRetired leaves out
// the records of the retired families, whole, but for the ones a kept record
// names (leaveOutRetired). Every rebuild registers what it carries in the
// order the source registered it. The source is not modified.
func Rebuild(ctx context.Context, source *Store, destination string, strip func(artifact.Descriptor) bool, admit StoreLocalAdmission, withoutRetired bool) (RebuildReport, error) {
	if source == nil || destination == "" {
		return RebuildReport{}, errors.New("overgodb: rebuild needs a source store and destination")
	}
	if strip == nil {
		strip = func(artifact.Descriptor) bool { return false }
	}
	source.mu.RLock()
	if err := source.ready(false); err != nil {
		source.mu.RUnlock()
		return RebuildReport{}, err
	}
	if err := admitStoreLocalAliases("rebuild", source.state.aliasViews(""), admit); err != nil {
		source.mu.RUnlock()
		return RebuildReport{}, err
	}
	source.mu.RUnlock()
	target, err := Create(destination)
	if err != nil {
		return RebuildReport{}, err
	}
	defer target.Close()

	source.mu.RLock()
	var leave omission
	if withoutRetired {
		leave = leaveOutRetired(&source.state)
	}
	order := append([]artifact.ID(nil), source.state.artifacts.bySequence...)
	causalLinks := make([]artifact.CausalLink, 0, len(source.state.causality.records))
	for _, link := range source.state.causality.records {
		causalLinks = append(causalLinks, link.Clone())
	}
	sort.Slice(causalLinks, func(i, j int) bool {
		return artifact.CompareID(causalLinks[i].Execution, causalLinks[j].Execution) < 0
	})
	source.mu.RUnlock()

	report := RebuildReport{retired: leave.counts}
	var manifests []artifact.Manifest
	var edges []relationKey
	batch := artifact.Batch{}
	var batchBytes uint64
	// previous is the identity of the artifact a batch took last.
	var previous string
	flush := func() error {
		if len(batch.Artifacts) == 0 && len(batch.Contents) == 0 && len(batch.Manifests) == 0 &&
			len(batch.Lineage) == 0 && len(batch.Causality) == 0 && len(batch.Locations) == 0 && len(batch.Aliases) == 0 {
			return nil
		}
		batch.Key = fmt.Sprintf("rebuild/%06d", report.Batches)
		if _, err := target.CommitAs(ctx, Producer{name: "overgodb-rebuild", transplant: true}, batch); err != nil && !errors.Is(err, artifact.ErrNoChange) {
			return fmt.Errorf("overgodb: rebuild batch %d: %w", report.Batches, err)
		}
		report.Batches++
		batch = artifact.Batch{}
		batchBytes = uint64(len(batch.Contents))
		return nil
	}

	for _, id := range order {
		if leave.artifacts[id] {
			continue
		}
		source.mu.RLock()
		record, ok := source.state.artifacts.record(id)
		if !ok {
			source.mu.RUnlock()
			continue
		}
		descriptor := record.descriptor
		hasManifest := record.manifest.ID.Valid()
		manifest := record.manifest
		parents := append([]relationKey(nil), source.state.lineage.parentsOf(id)...)
		locations := append([]artifact.Location(nil), source.state.locations.of(id)...)
		locator, hasContent := source.state.contents.locator(id)
		source.mu.RUnlock()

		// A commit registers its artifacts in the order of their identities,
		// so a batch that takes one out of that order loses the order the
		// source registered them in, which a read of the newest record goes
		// by. The rebuild closes its batch there.
		name := id.String()
		if len(batch.Artifacts) > 0 && name < previous {
			if err := flush(); err != nil {
				return report, err
			}
		}
		previous = name
		report.Artifacts++
		batch.Artifacts = append(batch.Artifacts, descriptor)
		if hasContent {
			// Released bytes are already gone; the rebuild carries the
			// identity as it does for a stripped one.
			if locator.released != 0 || strip(descriptor) {
				report.ContentsDropped++
				report.BytesDropped += descriptor.Size
			} else {
				// strip ran unlocked, so the bytes are read from the locator
				// current now, not the one looked up before it.
				source.mu.RLock()
				read, _, err := source.contentLocked(id)
				source.mu.RUnlock()
				var data []byte
				if err == nil {
					data, err = read.bytes()
				}
				if err != nil {
					return report, fmt.Errorf("overgodb: rebuild content %s: %w", id, err)
				}
				batch.Contents = append(batch.Contents, artifact.Content{Descriptor: descriptor, Data: data})
				report.ContentsKept++
				report.BytesKept += descriptor.Size
				batchBytes += descriptor.Size
			}
		}
		if hasManifest {
			manifests = append(manifests, manifest)
		}
		edges = append(edges, parents...)
		for _, location := range locations {
			batch.Locations = append(batch.Locations, artifact.LocationEvent{
				Location: location, Action: artifact.LocationAdd,
			})
			report.Locations++
		}
		if batchBytes >= rebuildBatchBytes {
			if err := flush(); err != nil {
				return report, err
			}
		}
	}
	if err := flush(); err != nil {
		return report, err
	}
	// Manifests and lineage land after every artifact is registered:
	// an edge or component may join artifacts from different eras.
	for len(manifests) > 0 {
		chunk := manifests
		if len(chunk) > rebuildManifestChunkSize {
			chunk = manifests[:rebuildManifestChunkSize]
		}
		batch = artifact.Batch{Manifests: chunk}
		if err := flush(); err != nil {
			return report, err
		}
		report.Manifests += len(chunk)
		manifests = manifests[len(chunk):]
	}
	for len(edges) > 0 {
		chunk := edges
		if len(chunk) > rebuildGraphChunkSize {
			chunk = edges[:rebuildGraphChunkSize]
		}
		lineage := make([]artifact.Lineage, len(chunk))
		for index, edge := range chunk {
			lineage[index] = artifact.Lineage{Child: edge.child, Parent: edge.parent, Relation: edge.relation}
		}
		batch = artifact.Batch{Lineage: lineage}
		if err := flush(); err != nil {
			return report, err
		}
		report.LineageEdges += len(chunk)
		edges = edges[len(chunk):]
	}
	for len(causalLinks) > 0 {
		chunk := causalLinks
		if len(chunk) > rebuildGraphChunkSize {
			chunk = causalLinks[:rebuildGraphChunkSize]
		}
		batch = artifact.Batch{Causality: chunk}
		if err := flush(); err != nil {
			return report, err
		}
		report.CausalLinks += len(chunk)
		causalLinks = causalLinks[len(chunk):]
	}

	source.mu.RLock()
	names := make([]string, 0, source.state.aliases.count())
	source.state.aliases.each(func(name string, _ artifact.ID) {
		if !leave.aliases[name] {
			names = append(names, name)
		}
	})
	slices.Sort(names)
	bindings := make([]artifact.AliasBinding, 0, len(names))
	for _, name := range names {
		target, _ := source.state.aliases.resolve(name)
		bindings = append(bindings, artifact.AliasBinding{Name: name, Target: target})
	}
	source.mu.RUnlock()
	for len(bindings) > 0 {
		chunk := bindings
		if len(chunk) > rebuildAliasChunkSize {
			chunk = bindings[:rebuildAliasChunkSize]
		}
		batch = artifact.Batch{Aliases: chunk}
		if err := flush(); err != nil {
			return report, err
		}
		report.Aliases += len(chunk)
		bindings = bindings[len(chunk):]
	}
	return report, nil
}
