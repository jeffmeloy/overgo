package agenttool

import (
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/testcheck"
)

func TestCatalogSnapshotIsCanonical(t *testing.T) {
	weather := catalogSearchManual(t, "weather.forecast", "Forecast weather by place.", "place")
	repository := catalogSearchManual(t, "repo.search", "Search source code.", "pattern")
	first := testcheck.Must(NewCatalogSnapshot([]Manual{weather, repository}))(t)
	second := testcheck.Must(NewCatalogSnapshot([]Manual{repository, weather}))(t)
	if first.ID != second.ID || first.Entries[0].Name != "repo.search" {
		t.Fatalf("catalogs differ: %+v %+v", first, second)
	}
	content, err := first.ArtifactContent()
	if err != nil || content.Descriptor.ID.Kind() != artifact.KindProfile {
		t.Fatalf("catalog content = %+v, %v", content.Descriptor, err)
	}
}

func catalogSearchManual(t *testing.T, name, description, field string) Manual {
	t.Helper()
	manual := testcheck.Must(NewManual(Manual{
		Name: name, Description: description, Effect: EffectInspection,
		Arguments: []Field{{Name: field, Kind: FieldString, Required: true}},
		Transport: Transport{Kind: TransportBuiltin},
	}))(t)
	return manual
}
