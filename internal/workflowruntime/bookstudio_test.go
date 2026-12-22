package workflowruntime

import (
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/testcheck"
)

func TestBookStudioRecordIdentity(t *testing.T) {
	// CommitProject at BookStudio e0f7f5d2d. Keep its normalized chapters
	// and omit unrelated project fields, including empty book_text.
	const project = `{"id":"p","title":"Bridge","revision":1,"chapters":[{"id":"ch","index":0,"title":"","summary":"","scenes":[{"id":"s","index":0,"title":"","location_id":"","mood":"","scene_state":{"weather_state":"dry_indoors"},"lines":[{"id":"a-dlg","kind":"dialogue","shot_id":"a","text":"Wait.","content_hash":"bdbd5f4400a0e333"}],"shots":[{"id":"a","index":0,"mode":"t2v","visual_prompt":"","camera":"","character_ids":null,"line_ids":["a-dlg"],"input_digest":"6e5030e853b3fc1ee24e4c885b2e67a2","video_continuity":false,"dialog_text":"Wait.","target_seconds":0,"seed":0,"locked":false,"needs_edit":false},
{"id":"b","index":0,"mode":"continue","visual_prompt":"","camera":"","character_ids":null,"input_digest":"f9fddf4e88beace376a307acd2e25e87","video_continuity":true,"target_seconds":0,"seed":9,"locked":false,"needs_edit":false}]}]}]}`
	replay := fixtureContent(t, artifact.KindEvidence, "host replay")
	ids := func(src string) map[string]bool {
		batch := testcheck.Must(BookStudioRecords([]byte(src), []byte(`{"release_id":"r"}`), replay))(t)
		out := map[string]bool{}
		for _, c := range batch.Contents {
			out[strings.TrimPrefix(c.Descriptor.ID.String(), "output:sha256:")] = true
		}
		return out
	}
	original := ids(project)
	changed := ids(strings.Replace(project, `"dialog_text":"Wait."`, `"dialog_text":"Go."`, 1))
	for _, check := range []struct {
		name, digest string
		reused       bool
	}{
		{"book", "8f4dc0a66e8aac7ec6f7ee771d6c061e8e74d758224db5b6ab96bd26ab4aa349", true},
		{"screenplay", "24f74251da892d86f8ac12f06acba9fc78a121bee03c6425d597d7ada892f266", false},
		{"scene", "1819a12686e8d89e3e43c1747a911329b4818d3f3f9070eb0ca267e2d9160267", true},
		{"edited shot", "fc426518e058cddd51291ce07962c25556d670496e3cc1cf5c88e162e55d732f", false},
		{"other shot", "6ded04d44ce7b226b9121d4c860f6d39ef589ef882c8e6538055e8a0c17fd080", true},
	} {
		if !original[check.digest] || changed[check.digest] != check.reused {
			t.Errorf("%s matched=%t reused=%t", check.name, original[check.digest], changed[check.digest])
		}
	}
}
