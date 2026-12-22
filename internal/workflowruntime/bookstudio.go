package workflowruntime

import (
	"encoding/json"
	"errors"

	"overgo/internal/artifact"
)

// BookStudioRecords splits a verified project into the v1 documents used by
// BookStudio. Keep the original snapshot and manifest, including editor fields
// unknown to the replay reader. A replay has no authority to move a project
// alias or mark a take approved.
func BookStudioRecords(project, manifest []byte, replay artifact.Content) (artifact.Batch, error) {
	type fields = map[string]json.RawMessage
	type shot struct {
		ID       string
		Attempts []json.RawMessage
	}
	var p struct {
		ID       string
		Chapters []struct {
			Scenes []json.RawMessage
		}
	}
	if err := json.Unmarshal(project, &p); err != nil {
		return artifact.Batch{}, err
	}
	if p.ID == "" || len(p.Chapters) == 0 {
		return artifact.Batch{}, errors.New("missing BookStudio project or chapters")
	}
	var batch artifact.Batch
	batch.Key = "bookstudio/replay/" + replay.Descriptor.ID.String()
	var failure error
	add := func(kind artifact.Kind, schema string, data []byte, parents ...artifact.ID) artifact.ID {
		if failure != nil {
			return artifact.ID{}
		}
		content, err := artifact.JSONContract(kind, schema).ContentBytes(data)
		if err != nil {
			failure = err
			return artifact.ID{}
		}
		id := content.Descriptor.ID
		batch.Contents = append(batch.Contents, content)
		batch.Lineage = append(batch.Lineage, artifact.UniqueDependencyLineage(id, parents...)...)
		return id
	}
	// The stage projections exclude downstream edits. In particular, a
	// revised take leaves its shot specification and sibling takes intact.
	stage := func(schema string, src []byte, key string, names []string, parents ...artifact.ID) artifact.ID {
		if failure != nil {
			return artifact.ID{}
		}
		var in fields
		if failure = json.Unmarshal(src, &in); failure != nil {
			return artifact.ID{}
		}
		out := fields{}
		if key != "" {
			out[key] = in["id"]
		}
		for _, name := range names {
			if value, ok := in[name]; ok {
				out[name] = value
			}
		}
		data, err := json.Marshal(out)
		if err != nil {
			failure = err
			return artifact.ID{}
		}
		return add(artifact.KindOutput, schema, data, parents...)
	}
	book := stage("bookstudio.book_source.v1", project, "project_id", []string{"title", "book_text"})
	script := stage("bookstudio.screenplay_version.v1", project, "", []string{"revision", "characters", "locations", "chapters"}, book)
	parents := []artifact.ID{book, script}
	for _, chapter := range p.Chapters {
		for _, scene := range chapter.Scenes {
			state := stage("bookstudio.scene_state.v1", scene, "scene_id", []string{"location_id", "lighting_key", "scene_state", "set_layout"}, script)
			parents = append(parents, state)
			var sc struct{ Shots []json.RawMessage }
			if err := json.Unmarshal(scene, &sc); err != nil {
				return artifact.Batch{}, err
			}
			for _, raw := range sc.Shots {
				var sh shot
				if err := json.Unmarshal(raw, &sh); err != nil {
					return artifact.Batch{}, err
				}
				spec := stage("bookstudio.shot_spec.v1", raw, "shot_id", []string{"input_digest", "mode", "transition_in", "dialog_text", "visual_prompt", "speaker_id", "asset_refs", "target_seconds", "seed"}, state)
				parents = append(parents, spec)
				for _, attempt := range sh.Attempts {
					data, err := json.Marshal(struct {
						Shot    string          `json:"shot_id"`
						Attempt json.RawMessage `json:"attempt"`
					}{sh.ID, attempt})
					if err != nil {
						return artifact.Batch{}, err
					}
					take := add(artifact.KindOutput, "bookstudio.take.v1", data, spec)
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
