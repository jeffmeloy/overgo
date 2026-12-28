package modelrecipe

import (
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/strictjson"
	"overgo/internal/testcheck"
)

func TestOnlyTheMeasuredWorkerUsesPackedPanels(t *testing.T) {
	var rows []repairPanelWidth
	testcheck.NoError(t, strictjson.DecodeBytes(repairPanelWidthsJSON, &rows))
	if len(rows) == 0 {
		t.Fatal("no measured repair panel")
	}
	for _, row := range rows {
		id := ProgramIdentity{Model: row.Model, Recipe: row.Recipe}
		policy := RuntimePolicy{ID: row.Policy}
		env := row.Environment
		if got := testcheck.Must(policy.RepairPanelWidth(id, env))(t); got != row.Width || got <= 1 {
			t.Fatalf("qualified width %d, read %d", row.Width, got)
		}
		for _, field := range []*artifact.ID{&id.Model, &id.Recipe, &policy.ID, &env} {
			original := *field
			*field = testcheck.Must(artifact.IdentifyBytes(original.Kind(), []byte("unmeasured")))(t)
			if got := testcheck.Must(policy.RepairPanelWidth(id, env))(t); got != 1 {
				t.Errorf("unmeasured %s received width %d", original.Kind(), got)
			}
			*field = original
		}
	}
}
