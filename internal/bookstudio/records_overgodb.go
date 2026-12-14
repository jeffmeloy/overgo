package bookstudio

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/overgodb"
)

// Content-addressed OvergoDB document contracts for BookStudio's immutable records.
var (
	contractBookSource = artifact.DocumentContract{
		Kind:      artifact.KindOutput,
		MediaType: "application/json",
		Schema:    "bookstudio.book_source.v1",
	}
	contractScreenplayVersion = artifact.DocumentContract{
		Kind:      artifact.KindOutput,
		MediaType: "application/json",
		Schema:    "bookstudio.screenplay_version.v1",
	}
	contractSceneState = artifact.DocumentContract{
		Kind:      artifact.KindOutput,
		MediaType: "application/json",
		Schema:    "bookstudio.scene_state.v1",
	}
	contractShotSpec = artifact.DocumentContract{
		Kind:      artifact.KindOutput,
		MediaType: "application/json",
		Schema:    "bookstudio.shot_spec.v1",
	}
	contractTakeRecord = artifact.DocumentContract{
		Kind:      artifact.KindOutput,
		MediaType: "application/json",
		Schema:    "bookstudio.take.v1",
	}
	contractProjectSnapshot = artifact.DocumentContract{
		Kind:      artifact.KindCheckpoint,
		MediaType: "application/json",
		Schema:    "bookstudio.project_snapshot.v1",
	}
)

// ProjectCommitReceipt summarizes the immutable OvergoDB record IDs produced by one project save.
type ProjectCommitReceipt struct {
	CommitID     artifact.CommitID      `json:"commit_id"`
	SnapshotID   artifact.ID            `json:"snapshot_id"`
	BookSourceID artifact.ID            `json:"book_source_id"`
	ScreenplayID artifact.ID            `json:"screenplay_id"`
	SceneStateID map[string]artifact.ID `json:"scene_state_ids"`
	ShotSpecID   map[string]artifact.ID `json:"shot_spec_ids"`
	TakeID       map[string]artifact.ID `json:"take_ids,omitempty"`
}

// RecordStore persists BookStudio projects as immutable, content-addressed OvergoDB records
// with causal dependency lineage and compare-and-set project aliases.
type RecordStore struct {
	db *overgodb.Store
}

// OpenRecordStore opens or creates an OvergoDB-backed BookStudio record store at root.
func OpenRecordStore(root string) (*RecordStore, error) {
	if strings.TrimSpace(root) == "" {
		return nil, errors.New("bookstudio record store root is required")
	}
	db, err := overgodb.Open(root)
	if err != nil {
		if strings.Contains(err.Error(), "no store here") {
			db, err = overgodb.Create(root)
		}
		if err != nil {
			return nil, err
		}
	}
	return &RecordStore{db: db}, nil
}

// Close closes the underlying OvergoDB store.
func (r *RecordStore) Close() error {
	if r == nil || r.db == nil {
		return nil
	}
	return r.db.Close()
}

func projectAlias(projectID string) string {
	return "bookstudio/project/" + sanitizeID(projectID)
}

func marshalContract(c artifact.DocumentContract, v any) (artifact.Content, error) {
	raw, err := json.Marshal(v)
	if err != nil {
		return artifact.Content{}, fmt.Errorf("marshal %s: %w", c.Schema, err)
	}
	return c.OwnedContentBytes(raw)
}

// CommitProject decomposes p into immutable content-addressed OvergoDB records (book_source,
// screenplay_version, scene_state, shot_spec, take, project_snapshot), records dependency
// lineage between them, and advances the project's alias atomically.
func (r *RecordStore) CommitProject(ctx context.Context, p *Project) (ProjectCommitReceipt, error) {
	if p == nil || strings.TrimSpace(p.ID) == "" {
		return ProjectCommitReceipt{}, errors.New("project id is required")
	}
	if ctx == nil {
		ctx = context.Background()
	}
	NormalizeScreenplayAssetsAndLines(p)

	var (
		contents []artifact.Content
		lineage  []artifact.Lineage
		seenID   = map[artifact.ID]bool{}
	)
	addContent := func(c artifact.Content) {
		if !seenID[c.Descriptor.ID] {
			seenID[c.Descriptor.ID] = true
			contents = append(contents, c)
		}
	}

	bookRec, err := marshalContract(contractBookSource, struct {
		ProjectID string `json:"project_id"`
		Title     string `json:"title"`
		BookText  string `json:"book_text"`
	}{ProjectID: p.ID, Title: p.Title, BookText: p.BookText})
	if err != nil {
		return ProjectCommitReceipt{}, err
	}
	addContent(bookRec)

	rec := ProjectCommitReceipt{
		BookSourceID: bookRec.Descriptor.ID,
		SceneStateID: map[string]artifact.ID{},
		ShotSpecID:   map[string]artifact.ID{},
		TakeID:       map[string]artifact.ID{},
	}

	// Build screenplay version record over chapters/cast/locations structure.
	spRec, err := marshalContract(contractScreenplayVersion, struct {
		Revision   int             `json:"revision"`
		Characters []CharacterCard `json:"characters"`
		Locations  []AssetCard     `json:"locations"`
		Chapters   []Chapter       `json:"chapters"`
	}{
		Revision:   p.Revision,
		Characters: p.Characters,
		Locations:  p.Locations,
		Chapters:   p.Chapters,
	})
	if err != nil {
		return ProjectCommitReceipt{}, err
	}
	addContent(spRec)
	rec.ScreenplayID = spRec.Descriptor.ID
	lineage = append(lineage, artifact.UniqueDependencyLineage(spRec.Descriptor.ID, bookRec.Descriptor.ID)...)

	var snapParents []artifact.ID
	snapParents = append(snapParents, bookRec.Descriptor.ID, spRec.Descriptor.ID)

	for ci := range p.Chapters {
		for si := range p.Chapters[ci].Scenes {
			sc := &p.Chapters[ci].Scenes[si]
			ssRec, err := marshalContract(contractSceneState, struct {
				SceneID    string      `json:"scene_id"`
				LocationID string      `json:"location_id"`
				Lighting   string      `json:"lighting_key"`
				State      *SceneState `json:"scene_state"`
				SetLayout  *SetLayout  `json:"set_layout,omitempty"`
			}{
				SceneID:    sc.ID,
				LocationID: sc.LocationID,
				Lighting:   sc.LightingKey,
				State:      sc.SceneState,
				SetLayout:  sc.SetLayout,
			})
			if err != nil {
				return ProjectCommitReceipt{}, err
			}
			addContent(ssRec)
			rec.SceneStateID[sc.ID] = ssRec.Descriptor.ID
			lineage = append(lineage, artifact.UniqueDependencyLineage(ssRec.Descriptor.ID, spRec.Descriptor.ID)...)

			for hi := range sc.Shots {
				sh := &sc.Shots[hi]
				// Content-address each shot strictly by its own inputs & input digest so an
				// edit to one dialogue line alters ONLY that shot's ShotSpecID.
				shRec, err := marshalContract(contractShotSpec, struct {
					ShotID       string   `json:"shot_id"`
					InputDigest  string   `json:"input_digest"`
					Mode         string   `json:"mode"`
					TransitionIn string   `json:"transition_in"`
					DialogText   string   `json:"dialog_text"`
					VisualPrompt string   `json:"visual_prompt"`
					SpeakerID    string   `json:"speaker_id"`
					AssetRefs    []string `json:"asset_refs"`
					TargetSec    float64  `json:"target_seconds"`
					Seed         int64    `json:"seed"`
				}{
					ShotID:       sh.ID,
					InputDigest:  sh.InputDigest,
					Mode:         sh.Mode,
					TransitionIn: sh.TransitionIn,
					DialogText:   sh.DialogText,
					VisualPrompt: sh.VisualPrompt,
					SpeakerID:    sh.SpeakerID,
					AssetRefs:    sh.AssetRefs,
					TargetSec:    sh.TargetSeconds,
					Seed:         sh.Seed,
				})
				if err != nil {
					return ProjectCommitReceipt{}, err
				}
				addContent(shRec)
				rec.ShotSpecID[sh.ID] = shRec.Descriptor.ID
				lineage = append(lineage, artifact.UniqueDependencyLineage(shRec.Descriptor.ID, ssRec.Descriptor.ID)...)
				snapParents = append(snapParents, shRec.Descriptor.ID)

				for _, att := range sh.Attempts {
					tRec, err := marshalContract(contractTakeRecord, struct {
						ShotID  string      `json:"shot_id"`
						Attempt ShotAttempt `json:"attempt"`
					}{ShotID: sh.ID, Attempt: att})
					if err != nil {
						return ProjectCommitReceipt{}, err
					}
					addContent(tRec)
					rec.TakeID[sh.ID+"/"+att.ID] = tRec.Descriptor.ID
					lineage = append(lineage, artifact.UniqueDependencyLineage(tRec.Descriptor.ID, shRec.Descriptor.ID)...)
				}
			}
		}
	}

	snapRec, err := marshalContract(contractProjectSnapshot, p)
	if err != nil {
		return ProjectCommitReceipt{}, err
	}
	addContent(snapRec)
	rec.SnapshotID = snapRec.Descriptor.ID
	lineage = append(lineage, artifact.UniqueDependencyLineage(snapRec.Descriptor.ID, snapParents...)...)

	aliasName := projectAlias(p.ID)
	var prevPtr *artifact.ID
	if prev, found, err := r.db.ResolveAlias(ctx, aliasName); err != nil {
		return ProjectCommitReceipt{}, err
	} else if found {
		prevCopy := prev
		prevPtr = &prevCopy
	}

	aliases := []artifact.AliasBinding{{
		Name:     aliasName,
		Target:   snapRec.Descriptor.ID,
		Previous: prevPtr,
	}}
	key := fmt.Sprintf("bookstudio:%s:%s", sanitizeID(p.ID), snapRec.Descriptor.ID.String())
	batch, err := artifact.NewDocumentBatch(key, contents, lineage, aliases)
	if err != nil {
		return ProjectCommitReceipt{}, err
	}
	commitID, err := r.db.Commit(ctx, batch)
	if err != nil {
		return ProjectCommitReceipt{}, err
	}
	rec.CommitID = commitID
	return rec, nil
}

// LoadProject resolves projectID's current OvergoDB alias and decodes its immutable Project snapshot.
func (r *RecordStore) LoadProject(ctx context.Context, projectID string) (*Project, artifact.ID, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	id, found, err := r.db.ResolveAlias(ctx, projectAlias(projectID))
	if err != nil {
		return nil, artifact.ID{}, err
	}
	if !found {
		return nil, artifact.ID{}, fmt.Errorf("project %q not found in OvergoDB", projectID)
	}
	p, err := r.LoadSnapshot(ctx, id)
	return p, id, err
}

// LoadSnapshot reads any historical immutable Project snapshot directly by content-addressed ID.
func (r *RecordStore) LoadSnapshot(ctx context.Context, snapshotID artifact.ID) (*Project, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	content, found, err := artifact.ReadContent(ctx, r.db, snapshotID)
	if err != nil {
		return nil, err
	}
	if !found {
		return nil, fmt.Errorf("snapshot %s absent", snapshotID)
	}
	var p Project
	if err := json.Unmarshal(content.Data, &p); err != nil {
		return nil, fmt.Errorf("decode project snapshot: %w", err)
	}
	return &p, nil
}

// RestoreSnapshot moves a project's alias back to an earlier immutable snapshot ID with zero
// media duplication and zero re-rendering.
func (r *RecordStore) RestoreSnapshot(ctx context.Context, projectID string, targetID artifact.ID) (*Project, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	p, err := r.LoadSnapshot(ctx, targetID)
	if err != nil {
		return nil, err
	}
	aliasName := projectAlias(projectID)
	prev, found, err := r.db.ResolveAlias(ctx, aliasName)
	if err != nil {
		return nil, err
	}
	if found && prev == targetID {
		return p, nil
	}
	var prevPtr *artifact.ID
	if found {
		prevCopy := prev
		prevPtr = &prevCopy
	}
	batch, err := artifact.NewDocumentBatch(
		fmt.Sprintf("bookstudio-restore:%s:%s", sanitizeID(projectID), targetID.String()),
		nil,
		nil,
		[]artifact.AliasBinding{{
			Name:     aliasName,
			Target:   targetID,
			Previous: prevPtr,
		}},
	)
	if err != nil {
		return nil, err
	}
	if _, err := r.db.Commit(ctx, batch); err != nil {
		return nil, err
	}
	return p, nil
}

// MigrateLegacyJSONProject imports an existing JSON store project.json file once into OvergoDB.
func (r *RecordStore) MigrateLegacyJSONProject(ctx context.Context, legacyProjectJSON string) (ProjectCommitReceipt, error) {
	raw, err := os.ReadFile(legacyProjectJSON)
	if err != nil {
		return ProjectCommitReceipt{}, err
	}
	var p Project
	if err := json.Unmarshal(raw, &p); err != nil {
		return ProjectCommitReceipt{}, fmt.Errorf("decode legacy project json: %w", err)
	}
	return r.CommitProject(ctx, &p)
}
