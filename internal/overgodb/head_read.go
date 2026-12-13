package overgodb

import (
	"context"
	"errors"
	"fmt"
	"io"
	"slices"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/checked"
	"overgo/internal/extent"
)

// HeadRead is a read of the store bound to one commit of its chain. Every
// read through it answers as the store stood at that commit: a record, edge,
// manifest, location or content a later commit introduced is absent, and an
// alias a later commit moved resolves where it stood. A caller that walks
// nested records through one HeadRead sees one head whatever commits beside
// it, so it has no head to compare and nothing to refuse. Each later commit
// is read back from the journal once, when a read that depends on it first
// meets it. A HeadRead serves one goroutine.
//
// A HeadRead is bounded by the store's own replay bound: it reads back at
// most the store's checkpoint tail of commits past its head, the records a
// writer may leave past a checkpoint and an open replays (checkpointTail).
// A read that needs more is ErrHeadReadExpired, so a read's cost and the
// memory of what it read back follow that bound, not the history since its
// head. It holds no lock or handle between reads: each read takes the
// store's read lock for itself, so writers commit beside a walk without
// waiting on it, and a read that ends, however it ends, has nothing to
// release.
type HeadRead struct {
	store *Store
	// bound is false only in the read Store.VisitDocuments makes: it binds
	// the head under the lock its selection runs under.
	bound    bool
	head     artifact.CommitID
	sequence uint64
	later    laterCommits
	// targets holds, per alias prefix set, the names under it that bound
	// each target at the head. That is the same at every read, so the
	// pages of a walk build it once.
	targets map[string]map[artifact.ID][]string
}

// laterCommits is what the commits after a HeadRead's head changed, read
// back from the journal through sequence through.
type laterCommits struct {
	through   uint64
	edges     map[relationKey]struct{}
	manifests map[artifact.ID]struct{}
	// aliases holds, for each name a later commit bound, moved or removed,
	// the binding it had at the head: the first such binding's previous
	// target, which the store's compare-and-set makes exact.
	aliases   map[string]priorAlias
	locations []artifact.LocationEvent
}

type priorAlias struct {
	target artifact.ID
	bound  bool
}

// ErrUnknownHead reports a read bound to a head that is not the commit at
// its sequence in this store's chain.
var ErrUnknownHead = errors.New("overgodb: the read's head is not a commit of this store")

// ErrHeadReadExpired reports a read whose head lies further behind the
// store's head than a read may read back: more commits than the store's
// checkpoint tail. Reading again from a current head answers it.
var ErrHeadReadExpired = errors.New("overgodb: the read's head is further behind the store's head than a read reads back")

var (
	_ artifact.Reader = (*HeadRead)(nil)
	_ DocumentReader  = (*HeadRead)(nil)
)

// ReadAtHead binds a read to the store's current head.
func (s *Store) ReadAtHead() *HeadRead {
	head, sequence := s.Head()
	return s.headRead(head, sequence)
}

// ReadAt binds a read to the commit at sequence, which must be head: the
// head an earlier read's cursor carries, or a cutoff the caller looked up
// with CommitAt. A head the chain does not hold there is ErrUnknownHead.
func (s *Store) ReadAt(ctx context.Context, head artifact.CommitID, sequence uint64) (*HeadRead, error) {
	commit, found, err := s.CommitAt(ctx, sequence)
	if err != nil {
		return nil, err
	}
	if !found || commit.ID != head {
		return nil, fmt.Errorf("%w: %s at %d", ErrUnknownHead, head, sequence)
	}
	return s.headRead(head, sequence), nil
}

func (s *Store) headRead(head artifact.CommitID, sequence uint64) *HeadRead {
	read := &HeadRead{store: s}
	read.bind(head, sequence)
	return read
}

func (r *HeadRead) bind(head artifact.CommitID, sequence uint64) {
	r.bound, r.head, r.sequence, r.targets = true, head, sequence, map[string]map[artifact.ID][]string{}
	r.later = laterCommits{
		through: sequence, edges: map[relationKey]struct{}{}, manifests: map[artifact.ID]struct{}{}, aliases: map[string]priorAlias{},
	}
}

// Head returns the commit the read is bound to and its sequence number.
func (r *HeadRead) Head() (artifact.CommitID, uint64) { return r.head, r.sequence }

// at runs read under the store's read lock, binding an unbound read to the
// head that lock holds. A read that names later, because it answers from
// what a later commit changed, runs over a state every commit of which past
// the head has been read back; the others answer from record and content
// sequences alone and read nothing back.
func (r *HeadRead) at(ctx context.Context, later bool, read func(state *catalogState) error) error {
	for {
		if err := contextError(ctx); err != nil {
			return err
		}
		r.store.mu.RLock()
		if err := r.store.ready(false); err != nil {
			r.store.mu.RUnlock()
			return err
		}
		if !r.bound {
			r.bind(r.store.head, r.store.sequence)
		}
		current := r.store.sequence
		if !later || current <= r.later.through {
			err := read(&r.store.state)
			r.store.mu.RUnlock()
			return err
		}
		r.store.mu.RUnlock()
		if err := r.readBack(ctx, current); err != nil {
			return err
		}
	}
}

// readBack reads the commits after r.later.through through sequence from
// the journal, metadata only: at most the store's checkpoint tail past the
// head, beyond which the read is ErrHeadReadExpired.
func (r *HeadRead) readBack(ctx context.Context, sequence uint64) error {
	if sequence-r.sequence > r.store.tail {
		return fmt.Errorf("%w: %d commits past its head at %d, the store reads back %d", ErrHeadReadExpired, sequence-r.sequence, r.sequence, r.store.tail)
	}
	for next := r.later.through + 1; next <= sequence; next++ {
		commit, found, err := r.store.commitDeltaAt(ctx, next, false)
		if err != nil {
			return err
		}
		if !found {
			return fmt.Errorf("overgodb: commit %d past the read's head is not in the journal", next)
		}
		for _, edge := range commit.Delta.Lineage {
			r.later.edges[relationKey{child: edge.Child, parent: edge.Parent, relation: edge.Relation}] = struct{}{}
		}
		for _, manifest := range commit.Delta.Manifests {
			r.later.manifests[manifest.ID] = struct{}{}
		}
		for _, binding := range commit.Delta.Aliases {
			if _, touched := r.later.aliases[binding.Name]; !touched {
				prior := priorAlias{}
				if binding.Previous != nil {
					prior = priorAlias{target: *binding.Previous, bound: true}
				}
				r.later.aliases[binding.Name] = prior
			}
		}
		r.later.locations = append(r.later.locations, commit.Delta.Locations...)
		r.later.through = next
	}
	return nil
}

// visible returns id's record when a commit through the head introduced it.
func (r *HeadRead) visible(state *catalogState, id artifact.ID) (*artifactRecord, bool) {
	record, found := state.artifacts.record(id)
	return record, found && record.sequence <= r.sequence
}

// Artifact returns the descriptor for id as committed at the head.
func (r *HeadRead) Artifact(ctx context.Context, id artifact.ID) (descriptor artifact.Descriptor, found bool, err error) {
	err = r.at(ctx, false, func(state *catalogState) error {
		var record *artifactRecord
		if record, found = r.visible(state, id); found {
			descriptor = record.descriptor
		}
		return nil
	})
	return descriptor, found, err
}

// Manifest returns a clone of id's manifest as committed at the head.
func (r *HeadRead) Manifest(ctx context.Context, id artifact.ID) (manifest artifact.Manifest, found bool, err error) {
	err = r.at(ctx, true, func(state *catalogState) error {
		record, visible := r.visible(state, id)
		_, later := r.later.manifests[id]
		if found = visible && record.hasManifest && !later; found {
			manifest = record.manifest.Clone()
		}
		return nil
	})
	return manifest, found, err
}

// OpenContent returns the descriptor and a payload reader for id's content
// when it was committed and held at the head, as Store.OpenContent does.
func (r *HeadRead) OpenContent(ctx context.Context, id artifact.ID) (descriptor artifact.Descriptor, payload io.Reader, found bool, err error) {
	err = r.at(ctx, false, func(state *catalogState) error {
		record, visible := r.visible(state, id)
		locator, held := state.contents.locator(id)
		if !visible || !held || locator.sequence > r.sequence {
			return nil
		}
		read, present, err := r.store.contentLocked(id)
		if !present || errors.Is(err, ErrContentReleased) {
			return nil
		}
		if err != nil {
			return err
		}
		descriptor, payload, found = record.descriptor, read.reader(), true
		return nil
	})
	return descriptor, payload, found, err
}

// ResolveAlias returns the artifact name was bound to at the head.
func (r *HeadRead) ResolveAlias(ctx context.Context, name string) (target artifact.ID, found bool, err error) {
	err = r.at(ctx, true, func(state *catalogState) error {
		target, found = r.resolveAlias(state, name)
		return nil
	})
	return target, found, err
}

// resolveAlias is name's binding at the head, over a state every later
// commit of which has been read back.
func (r *HeadRead) resolveAlias(state *catalogState, name string) (artifact.ID, bool) {
	if prior, touched := r.later.aliases[name]; touched {
		return prior.target, prior.bound
	}
	return state.aliases.resolve(name)
}

// Parents returns the lineage edges naming id as child at the head, in the
// lineage facet's order.
func (r *HeadRead) Parents(ctx context.Context, id artifact.ID) ([]artifact.Lineage, error) {
	return r.lineage(ctx, id, true)
}

// Children returns the lineage edges naming id as parent at the head, in
// the lineage facet's order.
func (r *HeadRead) Children(ctx context.Context, id artifact.ID) ([]artifact.Lineage, error) {
	return r.lineage(ctx, id, false)
}

func (r *HeadRead) lineage(ctx context.Context, id artifact.ID, parents bool) (result []artifact.Lineage, err error) {
	err = r.at(ctx, true, func(state *catalogState) error {
		edges := state.lineage.childrenOf(id)
		if parents {
			edges = state.lineage.parentsOf(id)
		}
		for _, key := range edges {
			if _, later := r.later.edges[key]; !later {
				result = append(result, artifact.Lineage{Child: key.child, Parent: key.parent, Relation: key.relation})
			}
		}
		return nil
	})
	return result, err
}

// Locations returns id's locations as recorded at the head, resolved as
// Store.Locations resolves them: the later commits' events are undone,
// newest first.
func (r *HeadRead) Locations(ctx context.Context, id artifact.ID) ([]artifact.Location, error) {
	held := locationFacet{byArtifact: map[artifact.ID][]artifact.Location{}}
	err := r.at(ctx, true, func(state *catalogState) error {
		held.byArtifact[id] = slices.Clone(state.locations.of(id))
		return nil
	})
	if err != nil {
		return nil, err
	}
	for _, event := range slices.Backward(r.later.locations) {
		if event.Artifact != id {
			continue
		}
		undo := artifact.LocationEvent{Location: event.Location, Action: artifact.LocationAdd}
		if event.Action == artifact.LocationAdd {
			undo.Action = artifact.LocationRemove
		}
		held.apply(undo)
	}
	roots, err := r.store.dataRoots()
	if err != nil {
		return nil, err
	}
	return artifact.ResolveLocationsFor(roots, held.of(id))
}

// VisitDocuments streams the documents query selects at the head, with
// aliases as they stood there, in introduction order: the one selection of
// a document read, which Store.VisitDocuments makes at the current head. A
// cursor continues only the head and query it was taken at. The read walks
// only its window (catalogState.documentWindow), from the cursor, and stops
// one match past the page: its cost follows the page, not the history.
// Exceeding the byte budget refuses the page before any content is read or
// visited.
func (r *HeadRead) VisitDocuments(ctx context.Context, query DocumentQuery, visit func(DocumentView) error) (DocumentPage, error) {
	if err := validateDocumentQuery(query, visit); err != nil {
		return DocumentPage{}, err
	}
	contract, err := documentQueryDigest(query)
	if err != nil {
		return DocumentPage{}, err
	}
	var page DocumentPage
	var entries []documentEntry
	err = r.at(ctx, len(query.AliasPrefixes) != 0, func(state *catalogState) error {
		if err := r.checkCursor(query.Cursor, contract); err != nil {
			return err
		}
		page = DocumentPage{Head: r.head, Sequence: r.sequence}
		aliases := r.aliasesByTarget(state, query.AliasPrefixes)
		window := state.documentWindow(query.Contracts, aliases)
		newestFirst := query.Order == DocumentNewestFirst
		if query.Cursor != nil {
			record, found := r.visible(state, query.Cursor.After)
			if !found {
				return fmt.Errorf("%w: it names no record at its head", ErrForeignCursor)
			}
			// The window holds what lies past the cursor in the read's order.
			at, on := slices.BinarySearch(window, record.position)
			switch {
			case newestFirst:
				window = window[:at]
			case on:
				// The cursor's own record was the previous page's last.
				window = window[at+extent.SingletonExtent:]
			default:
				window = window[at:]
			}
		}
		positions := slices.Values(window)
		if newestFirst {
			positions = func(yield func(int) bool) {
				for _, position := range slices.Backward(window) {
					if !yield(position) {
						return
					}
				}
			}
		}
		for position := range positions {
			entry, matched := state.documentAt(position, query, r.sequence, aliases)
			if !matched {
				continue
			}
			if query.MaxResults != 0 && len(entries) == query.MaxResults {
				page.Truncated = true
				break
			}
			contentBytes, fits := checked.Add64(page.ContentBytes, entry.descriptor.Size)
			if !fits || query.MaxContentBytes != 0 && contentBytes > query.MaxContentBytes {
				return errors.New("overgodb: document page exceeds its content byte budget")
			}
			page.ContentBytes = contentBytes
			entries = append(entries, entry)
		}
		return nil
	})
	if err != nil {
		return DocumentPage{}, err
	}
	if page.Truncated {
		last := entries[len(entries)-1]
		page.Next = &QueryCursor{Head: r.head, Sequence: r.sequence, Contract: contract, After: last.descriptor.ID, AfterSequence: last.sequence}
	}
	for _, entry := range entries {
		// The page was chosen under an earlier lock; a seal since may have
		// moved its inline bytes, so each is read from the locator current now.
		var read contentRead
		err := r.at(ctx, false, func(*catalogState) error {
			var err error
			read, _, err = r.store.contentLocked(entry.descriptor.ID)
			return err
		})
		if err != nil {
			return DocumentPage{}, err
		}
		data, err := read.bytes()
		if err != nil {
			return DocumentPage{}, err
		}
		if err := visit(DocumentView{
			Content:  artifact.Content{Descriptor: entry.descriptor, Data: data},
			Sequence: entry.sequence, Aliases: entry.aliases,
		}); err != nil {
			return DocumentPage{}, err
		}
	}
	return page, nil
}

// aliasesByTarget is catalogState.aliasesByTarget at the head: each name a
// later commit touched leaves the target it holds now for the one it held.
// The caller only reads the map.
func (r *HeadRead) aliasesByTarget(state *catalogState, prefixes []string) map[artifact.ID][]string {
	key := fmt.Sprintf("%q", prefixes)
	if result, built := r.targets[key]; built {
		return result
	}
	result := state.aliasesByTarget(prefixes)
	r.targets[key] = result
	if result == nil {
		return nil
	}
	for name, prior := range r.later.aliases {
		if !slices.ContainsFunc(prefixes, func(prefix string) bool { return strings.HasPrefix(name, prefix) }) {
			continue
		}
		if current, bound := state.aliases.resolve(name); bound {
			result[current] = slices.DeleteFunc(result[current], func(held string) bool { return held == name })
			if len(result[current]) == 0 {
				delete(result, current)
			}
		}
		if prior.bound {
			result[prior.target] = append(result[prior.target], name)
			slices.Sort(result[prior.target])
		}
	}
	return result
}

// CountDocuments is the explicit census of a document query at the head:
// how many documents it matches in all, a walk of its schemas that paging
// never pays for.
func (r *HeadRead) CountDocuments(ctx context.Context, query DocumentQuery) (count int, err error) {
	if err := validateDocumentQuery(query, func(DocumentView) error { return nil }); err != nil {
		return 0, err
	}
	err = r.at(ctx, len(query.AliasPrefixes) != 0, func(state *catalogState) error {
		aliases := r.aliasesByTarget(state, query.AliasPrefixes)
		for _, position := range state.documentWindow(query.Contracts, aliases) {
			if _, matched := state.documentAt(position, query, r.sequence, aliases); matched {
				count++
			}
		}
		return nil
	})
	return count, err
}
