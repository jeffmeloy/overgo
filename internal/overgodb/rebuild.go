package overgodb

import (
	"context"
	"encoding/base64"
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

// rebuildEntry is an artifact a rebuild registers, with the content it carries, nil where it carries none, and its
// locations.
type rebuildEntry struct {
	descriptor artifact.Descriptor
	content    *artifact.Content
	locations  []artifact.LocationEvent
}

// rebuildBatch is the batch that registers entries, in their order.
func rebuildBatch(entries []rebuildEntry) artifact.Batch {
	var batch artifact.Batch
	for _, entry := range entries {
		batch.Artifacts = append(batch.Artifacts, entry.descriptor)
		if entry.content != nil {
			batch.Contents = append(batch.Contents, *entry.content)
		}
		batch.Locations = append(batch.Locations, entry.locations...)
	}
	return batch
}

// commitRecords commits records, as many to a batch as a frame admits (commitWithinFrames), each batch made by batch
// and committed by commit, and adds those committed to counted.
func commitRecords[T any](records []T, commit func(artifact.Batch) error, batch func([]T) artifact.Batch, counted *int) error {
	return commitWithinFrames(records, func(chunk []T) error {
		err := commit(batch(chunk))
		if err == nil {
			*counted += len(chunk)
		}
		return err
	})
}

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
	aliases := source.state.aliasViews("")
	if err := admitStoreLocalAliases("rebuild", aliases, admit); err != nil {
		source.mu.RUnlock()
		return RebuildReport{}, err
	}
	var leave omission
	if withoutRetired {
		leave = leaveOutRetired(&source.state)
	}
	// A content read may refresh the source after a seal. Take all metadata
	// at the admitted head, including aliases and edges. Only immutable bytes
	// are looked up again, one at a time, with the source unlocked between reads.
	type selection struct {
		descriptor           artifact.Descriptor
		locations            []artifact.Location
		hasContent, released bool
	}
	order := make([]selection, 0, len(source.state.artifacts.bySequence))
	var manifests []artifact.Manifest
	var lineage []artifact.Lineage
	for _, id := range source.state.artifacts.bySequence {
		if leave.artifacts[id] {
			continue
		}
		record, found := source.state.artifacts.record(id)
		if !found {
			source.mu.RUnlock()
			return RebuildReport{}, fmt.Errorf("overgodb: missing rebuild descriptor for %s", id)
		}
		locator, held := source.state.contents.locator(id)
		order = append(order, selection{record.descriptor, slices.Clone(source.state.locations.of(id)), held, locator.released != 0})
		if record.hasManifest {
			manifests = append(manifests, record.manifest)
		}
		for _, edge := range source.state.lineage.parentsOf(id) {
			lineage = append(lineage, artifact.Lineage{Child: edge.child, Parent: edge.parent, Relation: edge.relation})
		}
	}

	causalLinks := make([]artifact.CausalLink, 0, len(source.state.causality.records))
	for _, link := range source.state.causality.records {
		causalLinks = append(causalLinks, link.Clone())
	}
	source.mu.RUnlock()
	sort.Slice(causalLinks, func(i, j int) bool {
		return artifact.CompareID(causalLinks[i].Execution, causalLinks[j].Execution) < 0
	})
	target, err := Create(destination)
	if err != nil {
		return RebuildReport{}, err
	}
	defer target.Close()
	report := RebuildReport{retired: leave.counts}

	// commit commits one batch of the rebuild under the next batch's key. Every batch is as large as a frame admits
	// (commitWithinFrames): no chunk size is chosen.
	commit := func(batch artifact.Batch) error {
		batch.Key = fmt.Sprintf("rebuild/%06d", report.Batches)
		if _, err := target.CommitAs(ctx, Producer{name: "overgodb-rebuild", transplant: true}, batch); err != nil && !errors.Is(err, artifact.ErrNoChange) {
			return fmt.Errorf("overgodb: rebuild batch %d: %w", report.Batches, err)
		}
		report.Batches++
		return nil
	}
	// run is the artifacts the next batch registers, in the order the source registered them, and encoded the bytes
	// their contents take in it: a batch carries its contents encoded (encodeBatch), so a run that would pass what a
	// frame admits is committed first, and holds no more than one frame's worth of content.
	var run []rebuildEntry
	encoded := 0
	flush := func() error {
		err := commitWithinFrames(run, func(entries []rebuildEntry) error { return commit(rebuildBatch(entries)) })
		run, encoded = nil, 0
		return err
	}
	// previous is the identity of the artifact a batch took last.
	var previous string

	for _, selected := range order {
		descriptor := selected.descriptor
		id := descriptor.ID
		// A commit registers its artifacts in the order of their identities,
		// so a batch that takes one out of that order loses the order the
		// source registered them in, which a read of the newest record goes
		// by. The rebuild closes its batch there.
		name := id.String()
		if len(run) > 0 && name < previous {
			if err := flush(); err != nil {
				return report, err
			}
		}
		previous = name
		report.Artifacts++
		entry := rebuildEntry{descriptor: descriptor}
		if selected.hasContent {
			// Released bytes are already gone; the rebuild carries the
			// identity as it does for a stripped one.
			if selected.released || strip(descriptor) {
				report.ContentsDropped++
				report.BytesDropped += descriptor.Size
			} else {
				// strip ran unlocked, so the bytes are read from the locator
				// current now, not the one looked up before it.
				read, err := source.selectedContent(ctx, id)
				var data []byte
				if err == nil {
					data, err = read.bytes()
				}
				if err != nil {
					return report, fmt.Errorf("overgodb: rebuild content %s: %w", id, err)
				}
				size := base64.StdEncoding.EncodedLen(len(data))
				if len(run) > 0 && encoded+size > maxFramePayload {
					if err := flush(); err != nil {
						return report, err
					}
				}
				entry.content = &artifact.Content{Descriptor: descriptor, Data: data}
				encoded += size
				report.ContentsKept++
				report.BytesKept += descriptor.Size
			}
		}
		for _, location := range selected.locations {
			entry.locations = append(entry.locations, artifact.LocationEvent{
				Location: location, Action: artifact.LocationAdd,
			})
			report.Locations++
		}
		run = append(run, entry)
	}
	if err := flush(); err != nil {
		return report, err
	}
	// Manifests and lineage land after every artifact is registered:
	// an edge or component may join artifacts from different eras.
	if err := commitRecords(manifests, commit, func(chunk []artifact.Manifest) artifact.Batch { return artifact.Batch{Manifests: chunk} }, &report.Manifests); err != nil {
		return report, err
	}
	if err := commitRecords(lineage, commit, func(chunk []artifact.Lineage) artifact.Batch { return artifact.Batch{Lineage: chunk} }, &report.LineageEdges); err != nil {
		return report, err
	}
	if err := commitRecords(causalLinks, commit, func(chunk []artifact.CausalLink) artifact.Batch { return artifact.Batch{Causality: chunk} }, &report.CausalLinks); err != nil {
		return report, err
	}

	bindings := make([]artifact.AliasBinding, 0, len(aliases))
	for _, alias := range aliases {
		if !leave.aliases[alias.Name] {
			bindings = append(bindings, artifact.AliasBinding{Name: alias.Name, Target: alias.Target})
		}
	}

	if err := commitRecords(bindings, commit, func(chunk []artifact.AliasBinding) artifact.Batch { return artifact.Batch{Aliases: chunk} }, &report.Aliases); err != nil {
		return report, err
	}
	return report, nil
}
