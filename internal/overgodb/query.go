package overgodb

import (
	"cmp"
	"context"
	"crypto/sha256"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"slices"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/strictjson"
)

// FollowDirection selects which lineage edges a query traverses.
type FollowDirection uint8

const (
	// FollowNone traverses no lineage edges.
	FollowNone FollowDirection = iota
	// FollowParents traverses edges toward ancestors.
	FollowParents
	// FollowChildren traverses edges toward descendants.
	FollowChildren
	// FollowBoth traverses edges in both directions.
	FollowBoth
)

// QueryProjection selects returned catalog facts.
type QueryProjection uint16

const (
	// ProjectArtifacts returns descriptors.
	ProjectArtifacts QueryProjection = 1 << iota
	// ProjectContentPresence returns payload identities.
	ProjectContentPresence
	// ProjectManifests returns selected manifests.
	ProjectManifests
	// ProjectAliases returns selected alias bindings.
	ProjectAliases
	projectLineage
	// ProjectParents returns selected parent edges.
	ProjectParents
	// ProjectCommits returns selected commit facts.
	ProjectCommits

	// ProjectCatalog returns the original catalog query surface.
	ProjectCatalog = ProjectArtifacts | ProjectManifests | ProjectAliases | projectLineage | ProjectCommits
	projectAll     = ProjectCatalog | ProjectContentPresence | ProjectParents
)

func (p QueryProjection) includes(field QueryProjection) bool {
	return p&field != 0
}

// QueryCursor binds continuation to a catalog head and query contract.
// Sequence is the head's sequence, where Store.ReadAtCursor binds the read
// that continues it.
type QueryCursor struct {
	Head          artifact.CommitID `json:"head"`
	Sequence      uint64            `json:"sequence,omitzero"`
	Contract      [sha256.Size]byte `json:"contract"`
	After         artifact.ID       `json:"after"`
	AfterSequence uint64            `json:"after_sequence,omitzero"`
}

// ErrForeignCursor reports a cursor that does not continue the query it is
// given to: one taken under another query, or naming no record at its head.
var ErrForeignCursor = errors.New("overgodb: the cursor does not continue this query")

// ReadAtCursor binds the read a page reads at: the current head for a first
// page (no cursor), the head a continuation's cursor names otherwise, as
// ReadAt binds it.
func (s *Store) ReadAtCursor(ctx context.Context, cursor *QueryCursor) (*HeadRead, error) {
	if cursor == nil {
		return s.ReadAtHead(), nil
	}
	return s.ReadAt(ctx, cursor.Head, cursor.Sequence)
}

// checkCursor refuses a cursor of another contract, or of another head than
// the read's.
func (r *HeadRead) checkCursor(cursor *QueryCursor, contract [sha256.Size]byte) error {
	switch {
	case cursor == nil:
		return nil
	case cursor.Contract != contract:
		return ErrForeignCursor
	case cursor.Head != r.head:
		return errors.New("overgodb: the cursor is stale: its head is not the read's")
	}
	return nil
}

// EncodeQueryCursor encodes a URL-safe continuation.
func EncodeQueryCursor(cursor QueryCursor) (string, error) {
	payload, err := json.Marshal(cursor)
	if err != nil {
		return "", err
	}
	return base64.RawURLEncoding.EncodeToString(payload), nil
}

// ParseQueryCursor decodes a URL-safe continuation.
func ParseQueryCursor(value string) (QueryCursor, error) {
	payload, err := base64.RawURLEncoding.DecodeString(value)
	if err != nil {
		return QueryCursor{}, errors.New("overgodb: invalid query cursor encoding")
	}
	var cursor QueryCursor
	if err := strictjson.DecodeBytes(payload, &cursor); err != nil {
		return QueryCursor{}, errors.New("overgodb: invalid query cursor document")
	}
	return cursor, nil
}

// Query filters the catalog by identity, alias, lineage, and commit
// range, bounding results and selecting projections through one value.
type Query struct {
	Kind         artifact.Kind
	MediaType    string
	Schema       string
	Artifact     *artifact.ID
	Alias        string
	Relation     artifact.Relation
	Follow       FollowDirection
	MaxDepth     uint32
	MaxResults   int
	FromSequence uint64
	ToSequence   uint64
	Projection   QueryProjection
	Cursor       *QueryCursor
	// RequireIndex refuses a query no projection index owns instead of
	// silently scanning the complete catalog.
	RequireIndex bool
}

// QueryPlanReport states which owning projection served a query and what it
// cost: candidates inspected, descriptors matched, rows returned, and
// projected facts loaded. The plan is deterministic for one query contract
// and head, so equal queries at equal heads report equal plans.
type QueryPlanReport struct {
	Index     string `json:"index"`
	Inspected int    `json:"inspected"`
	Matched   int    `json:"matched"`
	Returned  int    `json:"returned"`
	Loaded    int    `json:"loaded"`
}

// AliasView carries one projected alias binding.
type AliasView struct {
	Name   string      `json:"name"`
	Target artifact.ID `json:"target"`
}

// CommitView carries one projected commit fact.
type CommitView struct {
	Key      string            `json:"key"`
	ID       artifact.CommitID `json:"id"`
	Sequence uint64            `json:"sequence"`
}

// ArtifactIntroduction identifies the exact commit that first made an
// artifact's content bytes durable. Descriptor declarations do not establish
// this authority, and repeated content never moves it.
type ArtifactIntroduction struct {
	Artifact artifact.ID       `json:"artifact"`
	Commit   artifact.CommitID `json:"commit"`
	Sequence uint64            `json:"sequence"`
}

// ContentView carries projected payload identity.
type ContentView struct {
	Artifact artifact.ID `json:"artifact"`
}

// QueryResult carries the matched projections plus the head coordinates
// they were derived from and a cursor when the result was truncated.
type QueryResult struct {
	Head      artifact.CommitID     `json:"head"`
	Sequence  uint64                `json:"sequence"`
	Matched   int                   `json:"matched"`
	Artifacts []artifact.Descriptor `json:"artifacts,omitempty"`
	Contents  []ContentView         `json:"contents,omitempty"`
	Manifests []artifact.Manifest   `json:"manifests,omitempty"`
	Aliases   []AliasView           `json:"aliases,omitempty"`
	Lineage   []artifact.Lineage    `json:"lineage,omitempty"`
	Commits   []CommitView          `json:"commits,omitempty"`
	Truncated bool                  `json:"truncated,omitzero"`
	Next      *QueryCursor          `json:"next,omitempty"`
	Plan      QueryPlanReport       `json:"plan"`
}

// ArtifactIntroduction returns the immutable first-durable-content commit
// authority for one artifact. It is a constant-time lookup over the content
// and commit projections rather than an unbounded document scan.
func (s *Store) ArtifactIntroduction(
	ctx context.Context,
	id artifact.ID,
) (ArtifactIntroduction, bool, error) {
	if !id.Valid() {
		return ArtifactIntroduction{}, false, errors.New("overgodb: invalid artifact introduction identity")
	}
	if err := contextError(ctx); err != nil {
		return ArtifactIntroduction{}, false, err
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	if err := s.ready(false); err != nil {
		return ArtifactIntroduction{}, false, err
	}
	locator, found := s.state.contents.locator(id)
	if !found {
		return ArtifactIntroduction{}, false, nil
	}
	record, described := s.state.artifacts.record(id)
	if !described || locator.sequence < record.sequence || locator.sequence > uint64(s.state.commits.count()) {
		return ArtifactIntroduction{}, false, errors.New("overgodb: content introduction sequence is corrupt")
	}
	commit := s.state.commits.at(int(locator.sequence - 1))
	if commit.sequence != locator.sequence || !commit.id.Valid() {
		return ArtifactIntroduction{}, false, errors.New("overgodb: content introduction commit is corrupt")
	}
	return ArtifactIntroduction{Artifact: id, Commit: commit.id, Sequence: locator.sequence}, true, nil
}

// Query evaluates one filtered, bounded catalog read at the current head:
// an unbound HeadRead's query, bound to the head the lock it runs under
// holds.
func (s *Store) Query(ctx context.Context, query Query) (QueryResult, error) {
	return (&HeadRead{store: s}).Query(ctx, query)
}

// Query evaluates one filtered, bounded catalog read at the head: records,
// content, manifests, edges, aliases and commits a later commit made are
// absent, an alias a later commit moved selects where it stood, and the plan
// inspects the candidates visible there, so equal queries at equal heads
// answer equal results and plans. A cursor continues only the head and query
// it was taken at.
func (r *HeadRead) Query(ctx context.Context, query Query) (QueryResult, error) {
	if err := validateQuery(query); err != nil {
		return QueryResult{}, err
	}
	contract, err := queryContractDigest(query)
	if err != nil {
		return QueryResult{}, err
	}
	var result QueryResult
	err = r.at(ctx, true, func(state *catalogState) error {
		result, err = queryView{catalogState: state, read: r}.query(query, contract)
		return err
	})
	return result, err
}

func (s queryView) query(query Query, contract [sha256.Size]byte) (QueryResult, error) {
	if query.MaxResults == 0 && (s.artifacts.count() != 0 || s.aliases.count() != 0 ||
		s.lineage.count() != 0 || s.commits.count() != 0) {
		return QueryResult{}, errors.New("overgodb: zero query bound requires an empty catalog")
	}
	if err := s.read.checkCursor(query.Cursor, contract); err != nil {
		return QueryResult{}, err
	}
	planIndex := "seed"
	if query.Artifact == nil && query.Alias == "" {
		if query.FromSequence != 0 || query.ToSequence != 0 {
			planIndex = "sequence"
		} else {
			planIndex, _ = s.queryIndexPlan(query)
		}
	}
	if query.RequireIndex && planIndex == "catalog" {
		return QueryResult{}, errors.New(
			"overgodb: no projection index owns this query contract; narrow the contract or drop the index requirement",
		)
	}
	head, sequence := s.read.Head()
	result := QueryResult{Head: head, Sequence: sequence}
	selected, ids, edges, inspected, matched, truncated, err := s.querySelection(query)
	if err != nil {
		return QueryResult{}, err
	}
	result.Truncated = truncated
	result.Matched = matched
	for _, id := range ids {
		record, ok := s.read.visible(s.catalogState, id)
		if !ok {
			continue
		}
		if query.Projection.includes(ProjectArtifacts) {
			result.Artifacts = append(result.Artifacts, record.descriptor)
		}
		if s.hasContent(id) && query.Projection.includes(ProjectContentPresence) {
			result.Contents = append(result.Contents, ContentView{Artifact: id})
		}
		if _, later := s.read.later.manifests[id]; record.hasManifest && !later && query.Projection.includes(ProjectManifests) {
			result.Manifests = append(result.Manifests, record.manifest.Clone())
		}
	}
	if query.Projection.includes(ProjectAliases) {
		result.Aliases = s.queryAliases(query, selected, &result.Truncated)
	}
	if query.Projection.includes(ProjectParents) {
		edges = append(edges, s.indexedLineage(selected, true, query.Relation)...)
	}
	if query.Projection.includes(projectLineage | ProjectParents) {
		result.Lineage = sortedQueryLineage(edges, query, &result.Truncated)
	}
	if query.Projection.includes(ProjectCommits) {
		result.Commits = s.queryCommits(query, &result.Truncated)
	}
	if truncated && len(ids) > 0 && query.pagesByRecord() {
		result.Next = &QueryCursor{Head: head, Sequence: sequence, Contract: contract, After: ids[len(ids)-1]}
	}
	result.Plan = QueryPlanReport{
		Index: planIndex, Inspected: inspected, Matched: matched, Returned: len(ids),
		Loaded: len(result.Artifacts) + len(result.Contents) + len(result.Manifests) +
			len(result.Aliases) + len(result.Lineage) + len(result.Commits),
	}
	return result, nil
}

// queryView is the catalog as a query sees it at its read's head.
type queryView struct {
	*catalogState
	read *HeadRead
}

// hasContent reports whether id's content was committed through the head
// and its bytes are held, as OpenContent reads them.
func (s queryView) hasContent(id artifact.ID) bool {
	locator, held := s.contents.locator(id)
	return held && locator.released == 0 && locator.sequence <= s.read.sequence
}

// edge reports whether the lineage edge key stood at the head.
func (s queryView) edge(key relationKey) bool {
	_, later := s.read.later.edges[key]
	return !later
}

func validateQuery(query Query) error {
	if query.MaxResults < 0 {
		return errors.New("overgodb: query result bound is invalid")
	}
	if query.Projection == 0 || query.Projection&^projectAll != 0 {
		return errors.New("overgodb: query projection is invalid")
	}
	if query.Kind != artifact.KindInvalid {
		if _, err := artifact.ParseKind(query.Kind.String()); err != nil {
			return err
		}
	}
	if !validDescriptorFilter(query.MediaType) || !validDescriptorFilter(query.Schema) {
		return errors.New("overgodb: query descriptor filter is invalid")
	}
	if query.Artifact != nil && !query.Artifact.Valid() {
		return errors.New("overgodb: query artifact is invalid")
	}
	if query.Alias != "" && (strings.TrimSpace(query.Alias) != query.Alias || strings.ContainsAny(query.Alias, "\r\n")) {
		return errors.New("overgodb: query alias is invalid")
	}
	if query.Relation != artifact.RelationInvalid {
		if _, err := artifact.ParseRelation(query.Relation.String()); err != nil {
			return err
		}
	}
	if query.Follow > FollowBoth || query.Follow != FollowNone && query.Artifact == nil && query.Alias == "" {
		return errors.New("overgodb: lineage follow requires one artifact or alias")
	}
	if query.Follow != FollowNone && query.MaxDepth == 0 {
		return errors.New("overgodb: lineage depth bound is invalid")
	}
	if query.ToSequence != 0 && query.FromSequence > query.ToSequence {
		return errors.New("overgodb: commit sequence range is invalid")
	}
	if query.Cursor != nil {
		if !query.Cursor.After.Valid() || query.Artifact != nil || query.Alias != "" || query.Follow != FollowNone ||
			query.FromSequence != 0 || query.ToSequence != 0 {
			return fmt.Errorf("%w: a cursor continues no query of this shape", ErrForeignCursor)
		}
	}
	return nil
}

func queryContractDigest(query Query) ([sha256.Size]byte, error) {
	contract := struct {
		Kind         uint8
		MediaType    string
		Schema       string
		Artifact     string
		Alias        string
		Relation     uint8
		Follow       uint8
		MaxDepth     uint32
		From, To     uint64
		Projection   uint16
		RequireIndex bool
	}{
		Kind: uint8(query.Kind), MediaType: query.MediaType, Schema: query.Schema,
		Alias: query.Alias, Relation: uint8(query.Relation), Follow: uint8(query.Follow), MaxDepth: query.MaxDepth,
		From: query.FromSequence, To: query.ToSequence, Projection: uint16(query.Projection),
		RequireIndex: query.RequireIndex,
	}
	if query.Artifact != nil {
		contract.Artifact = query.Artifact.String()
	}
	payload, err := json.Marshal(contract)
	if err != nil {
		return [sha256.Size]byte{}, err
	}
	return sha256.Sum256(payload), nil
}

func (s queryView) querySelection(query Query) (map[artifact.ID]struct{}, []artifact.ID, []artifact.Lineage, int, int, bool, error) {
	seed, seeded, err := s.querySeed(query)
	if err != nil {
		return nil, nil, nil, 0, 0, false, err
	}
	selected := make(map[artifact.ID]struct{})
	if !seeded {
		if query.FromSequence != 0 || query.ToSequence != 0 {
			return selected, nil, nil, 0, 0, false, nil
		}
		_, candidateCount := s.queryIndexPlan(query)
		bounded := query.Cursor != nil || query.MaxResults < candidateCount
		ids := make([]artifact.ID, 0, min(candidateCount, query.MaxResults))
		inspected, matched := 0, 0
		truncated := false
		s.visitDescriptorCandidates(query, func(id artifact.ID) {
			if _, visible := s.read.visible(s.catalogState, id); !visible {
				return
			}
			inspected++
			if !s.matchesDescriptor(query, id) {
				return
			}
			matched++
			if query.Cursor != nil && artifact.CompareID(id, query.Cursor.After) <= 0 {
				return
			}
			if !bounded {
				ids = append(ids, id)
				return
			}
			index, _ := slices.BinarySearchFunc(ids, id, artifact.CompareID)
			if len(ids) < query.MaxResults {
				ids = append(ids, artifact.ID{})
				copy(ids[index+1:], ids[index:])
				ids[index] = id
				return
			}
			truncated = true
			if index < len(ids) {
				copy(ids[index+1:], ids[index:len(ids)-1])
				ids[index] = id
			}
		})
		if !bounded {
			slices.SortFunc(ids, artifact.CompareID)
		}
		for _, id := range ids {
			selected[id] = struct{}{}
		}
		var edges []artifact.Lineage
		if query.Projection.includes(projectLineage) {
			edges = s.lineageWithin(selected, query.Relation)
		}
		return selected, ids, edges, inspected, matched, truncated, nil
	}
	if query.Kind != artifact.KindInvalid && seed.Kind() != query.Kind {
		return selected, nil, nil, len(selected), 0, false, nil
	}
	type queuedID struct {
		id    artifact.ID
		depth uint32
	}
	queue := []queuedID{{id: seed}}
	selected[seed] = struct{}{}
	var edges []artifact.Lineage
	truncated := false
	for len(queue) > 0 {
		current := queue[0]
		queue = queue[1:]
		if query.Follow == FollowNone || current.depth >= query.MaxDepth {
			continue
		}
		for _, edge := range s.followEdges(current.id, query.Follow, query.Relation) {
			edges = append(edges, edge)
			next := edge.Parent
			if edge.Parent == current.id {
				next = edge.Child
			}
			if _, seen := selected[next]; seen {
				continue
			}
			if len(selected) >= query.MaxResults {
				truncated = true
				continue
			}
			selected[next] = struct{}{}
			queue = append(queue, queuedID{id: next, depth: current.depth + 1})
		}
	}
	inspected := len(selected)
	if query.MediaType != "" || query.Schema != "" {
		maps.DeleteFunc(selected, func(id artifact.ID, _ struct{}) bool {
			return !s.matchesDescriptor(query, id)
		})
	}
	ids := slices.SortedFunc(maps.Keys(selected), artifact.CompareID)
	switch {
	case ids == nil:
		ids = []artifact.ID{}
	}
	return selected, ids, edges, inspected, len(selected), truncated, nil
}

func validDescriptorFilter(value string) bool {
	return strings.TrimSpace(value) == value && !strings.ContainsAny(value, "\r\n")
}

// queryIndexPlan names the owning projection index for one descriptor query,
// deterministically for the contract and head: the narrowest declared filter
// wins, and a media/schema pair tie-breaks by measured candidate width at
// this exact head.
func (s catalogState) queryIndexPlan(query Query) (string, int) {
	media, schema := query.MediaType != "", query.Schema != ""
	switch {
	case media && schema:
		if len(s.artifacts.byMedia[query.MediaType]) <= len(s.artifacts.bySchema[query.Schema]) {
			return "media", len(s.artifacts.byMedia[query.MediaType])
		}
		return "schema", len(s.artifacts.bySchema[query.Schema])
	case media:
		return "media", len(s.artifacts.byMedia[query.MediaType])
	case schema:
		return "schema", len(s.artifacts.bySchema[query.Schema])
	case query.Kind != artifact.KindInvalid:
		return "kind", len(s.artifacts.byKind[query.Kind])
	default:
		return "catalog", s.artifacts.count()
	}
}

func (s catalogState) visitDescriptorCandidates(query Query, visit func(artifact.ID)) {
	index, _ := s.queryIndexPlan(query)
	switch index {
	case "media":
		for _, id := range s.artifacts.byMedia[query.MediaType] {
			visit(id)
		}
	case "schema":
		for _, id := range s.artifacts.bySchema[query.Schema] {
			visit(id)
		}
	case "kind":
		for _, id := range s.artifacts.byKind[query.Kind] {
			visit(id)
		}
	default:
		for id := range s.artifacts.records {
			visit(id)
		}
	}
}

func (s queryView) matchesDescriptor(query Query, id artifact.ID) bool {
	record, ok := s.read.visible(s.catalogState, id)
	return ok && (query.Kind == artifact.KindInvalid || id.Kind() == query.Kind) &&
		(query.MediaType == "" || record.descriptor.MediaType == query.MediaType) &&
		(query.Schema == "" || record.descriptor.Schema == query.Schema)
}

func (s queryView) querySeed(query Query) (artifact.ID, bool, error) {
	var seed artifact.ID
	seeded := false
	if query.Alias != "" {
		var ok bool
		seed, ok = s.read.resolveAlias(s.catalogState, query.Alias)
		if !ok {
			return artifact.ID{}, false, errors.New("overgodb: query alias is not bound")
		}
		seeded = true
	}
	if query.Artifact != nil {
		if seeded && seed != *query.Artifact {
			return artifact.ID{}, false, errors.New("overgodb: query alias and artifact differ")
		}
		seed, seeded = *query.Artifact, true
	}
	if seeded {
		if _, visible := s.read.visible(s.catalogState, seed); !visible {
			return artifact.ID{}, false, errors.New("overgodb: query artifact is unknown")
		}
	}
	return seed, seeded, nil
}

func (s queryView) followEdges(id artifact.ID, direction FollowDirection, relation artifact.Relation) []artifact.Lineage {
	var edges []artifact.Lineage
	appendIndex := func(index []relationKey) {
		for _, key := range index {
			edge := artifact.Lineage{Child: key.child, Parent: key.parent, Relation: key.relation}
			if s.edge(key) && (relation == artifact.RelationInvalid || edge.Relation == relation) {
				edges = append(edges, edge)
			}
		}
	}
	if direction == FollowParents || direction == FollowBoth {
		appendIndex(s.lineage.parentsOf(id))
	}
	if direction == FollowChildren || direction == FollowBoth {
		appendIndex(s.lineage.childrenOf(id))
	}
	sortLineage(edges)
	return edges
}

// sortLineage orders edges by relation, then child, then parent, an identity by its spelling.
func sortLineage(edges []artifact.Lineage) {
	slices.SortFunc(edges, func(left, right artifact.Lineage) int {
		if order := cmp.Compare(left.Relation, right.Relation); order != 0 {
			return order
		}
		if left.Child != right.Child {
			return strings.Compare(left.Child.String(), right.Child.String())
		}
		return strings.Compare(left.Parent.String(), right.Parent.String())
	})
}

func (s queryView) lineageWithin(selected map[artifact.ID]struct{}, relation artifact.Relation) []artifact.Lineage {
	edges := make([]artifact.Lineage, 0)
	for id := range selected {
		for _, key := range s.lineage.parentsOf(id) {
			if _, parent := selected[key.parent]; parent && s.edge(key) && (relation == artifact.RelationInvalid || key.relation == relation) {
				edges = append(edges, artifact.Lineage{Child: key.child, Parent: key.parent, Relation: key.relation})
			}
		}
	}
	return edges
}

func (s queryView) indexedLineage(
	selected map[artifact.ID]struct{},
	parents bool,
	relation artifact.Relation,
) []artifact.Lineage {
	edges := make([]artifact.Lineage, 0)
	for id := range selected {
		index := s.lineage.childrenOf(id)
		if parents {
			index = s.lineage.parentsOf(id)
		}
		for _, key := range index {
			edge := artifact.Lineage{Child: key.child, Parent: key.parent, Relation: key.relation}
			if s.edge(key) && (relation == artifact.RelationInvalid || edge.Relation == relation) {
				edges = append(edges, edge)
			}
		}
	}
	return edges
}

func (s queryView) queryAliases(query Query, selected map[artifact.ID]struct{}, truncated *bool) []AliasView {
	aliases := make([]AliasView, 0)
	for target, names := range s.read.aliasesByTarget(s.catalogState, []string{query.Alias}) {
		if _, ok := selected[target]; !ok {
			continue
		}
		for _, name := range names {
			if query.Alias == "" || name == query.Alias {
				aliases = append(aliases, AliasView{Name: name, Target: target})
			}
		}
	}
	slices.SortFunc(aliases, func(left, right AliasView) int { return strings.Compare(left.Name, right.Name) })
	return truncateQuery(aliases, query, truncated)
}

func sortedQueryLineage(edges []artifact.Lineage, query Query, truncated *bool) []artifact.Lineage {
	sortLineage(edges)
	return truncateQuery(slices.Compact(edges), query, truncated)
}

func (s queryView) queryCommits(query Query, truncated *bool) []CommitView {
	if query.FromSequence == 0 && query.ToSequence == 0 {
		return nil
	}
	to := query.ToSequence
	if to == 0 {
		to = ^uint64(0)
	}
	commits := make([]CommitView, 0)
	for _, commit := range s.commits.all() {
		if commit.sequence >= query.FromSequence && commit.sequence <= min(to, s.read.sequence) {
			commits = append(commits, CommitView{Key: commit.key, ID: commit.id, Sequence: commit.sequence})
		}
	}
	return truncateQuery(commits, query, truncated)
}

// pagesByRecord reports whether the query selects a kind's records a page
// at a time, its cursor moving past every record a page holds.
func (q Query) pagesByRecord() bool {
	return q.Artifact == nil && q.Alias == "" && q.FromSequence == 0 && q.ToSequence == 0
}

// truncateQuery bounds what a query attaches to its selection by its
// MaxResults. A query that pages by record answers each of a page's records
// whole: a binding or edge cut from the page would fall behind the cursor,
// read by no page.
func truncateQuery[T any](values []T, query Query, truncated *bool) []T {
	if query.pagesByRecord() || len(values) <= query.MaxResults {
		return values
	}
	*truncated = true
	return values[:query.MaxResults]
}
