package workflowruntime

import (
	"encoding/json"
	"errors"

	"overgo/internal/artifact"
)

// BookStudio v1 hashes the bytes of each Go record. Field order and the
// presence of zero values are part of the identity. Keep normalized nested
// documents verbatim and project only the fields each record owns.
type bookSource struct {
	ProjectID string `json:"project_id"`
	Title     string `json:"title"`
	BookText  string `json:"book_text"`
}

type bookScreenplay struct {
	Revision   int             `json:"revision"`
	Characters json.RawMessage `json:"characters"`
	Locations  json.RawMessage `json:"locations"`
	Chapters   json.RawMessage `json:"chapters"`
}

type bookSceneState struct {
	SceneID    string          `json:"scene_id"`
	LocationID string          `json:"location_id"`
	Lighting   string          `json:"lighting_key"`
	State      json.RawMessage `json:"scene_state"`
	SetLayout  json.RawMessage `json:"set_layout,omitempty"`
}

type bookShotSpec struct {
	ShotID      string   `json:"shot_id"`
	InputDigest string   `json:"input_digest"`
	Mode        string   `json:"mode"`
	Transition  string   `json:"transition_in"`
	Dialog      string   `json:"dialog_text"`
	Prompt      string   `json:"visual_prompt"`
	Speaker     string   `json:"speaker_id"`
	Refs        []string `json:"asset_refs"`
	Seconds     float64  `json:"target_seconds"`
	Seed        int64    `json:"seed"`
}

// BookStudioRecords splits a verified project into the v1 documents used by
// BookStudio. Preserve the supplied inputs and snapshot, including unknown
// editor fields. A replay cannot normalize edits or publish project aliases.
func BookStudioRecords(project, manifest []byte, replay artifact.Content) (artifact.Batch, error) {
	var p struct {
		ID string
		bookSource
		bookScreenplay
	}
	if err := json.Unmarshal(project, &p); err != nil {
		return artifact.Batch{}, err
	}
	var chapters []struct {
		Scenes []struct {
			ID string
			bookSceneState
			Shots []struct {
				ID string
				bookShotSpec
				Attempts []json.RawMessage
			}
		}
	}
	if err := json.Unmarshal(p.Chapters, &chapters); err != nil {
		return artifact.Batch{}, err
	}
	if p.ID == "" || len(chapters) == 0 {
		return artifact.Batch{}, errors.New("missing BookStudio project or chapters")
	}
	var batch artifact.Batch
	// An existing replay may already have published the old map projections.
	batch.Key = "bookstudio/replay/records-v1/" + replay.Descriptor.ID.String()
	var failure error
	add := func(kind artifact.Kind, schema string, value any, parents ...artifact.ID) artifact.ID {
		if failure != nil {
			return artifact.ID{}
		}
		contract := artifact.DocumentContract{Kind: kind, MediaType: artifact.JSONMediaType, Schema: schema}
		var content artifact.Content
		if data, ok := value.([]byte); ok {
			content, failure = contract.ContentBytes(data)
		} else {
			content, failure = artifact.JSONContent(contract, value)
		}
		if failure != nil {
			return artifact.ID{}
		}
		id := content.Descriptor.ID
		batch.Contents = append(batch.Contents, content)
		batch.Lineage = append(batch.Lineage, artifact.UniqueDependencyLineage(id, parents...)...)
		return id
	}
	p.ProjectID = p.ID
	book := add(artifact.KindOutput, "bookstudio.book_source.v1", p.bookSource)
	script := add(artifact.KindOutput, "bookstudio.screenplay_version.v1", p.bookScreenplay, book)
	parents := []artifact.ID{book, script}
	for _, chapter := range chapters {
		for _, sc := range chapter.Scenes {
			sc.SceneID = sc.ID
			state := add(artifact.KindOutput, "bookstudio.scene_state.v1", sc.bookSceneState, script)
			parents = append(parents, state)
			for _, sh := range sc.Shots {
				sh.ShotID = sh.ID
				// Normalization builds an empty list when no card is used.
				// The snapshot omits it but the v1 shot record writes [].
				if sh.Refs == nil {
					sh.Refs = []string{}
				}
				spec := add(artifact.KindOutput, "bookstudio.shot_spec.v1", sh.bookShotSpec, state)
				parents = append(parents, spec)
				for _, attempt := range sh.Attempts {
					take := add(artifact.KindOutput, "bookstudio.take.v1", struct {
						Shot    string          `json:"shot_id"`
						Attempt json.RawMessage `json:"attempt"`
					}{sh.ID, attempt}, spec)
					parents = append(parents, take)
				}
			}
		}
	}
	snapshot := add(artifact.KindCheckpoint, "bookstudio.project_snapshot.v1", project, parents...)
	release := add(artifact.KindOutput, "bookstudio.golden_release.v1", manifest, snapshot)
	if failure != nil {
		return artifact.Batch{}, failure
	}
	batch.Contents = append(batch.Contents, replay)
	batch.Lineage = append(batch.Lineage, artifact.DependencyLineage(replay.Descriptor.ID, release)...)
	return batch, batch.Validate()
}
