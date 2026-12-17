package modelrecipe

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/hfrepo"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
)

// TestQwen4ComparisonBindsEachComponentAndSharesIdenticalShards checks the
// projection session identities built from the two releases' file claims.
// The second shard is identical. The first includes the draft and the
// projector files differ even though their tensor payloads agree.
func TestQwen4ComparisonBindsEachComponentAndSharesIdenticalShards(t *testing.T) {
	t.Parallel()
	var families []struct {
		Releases []struct {
			Name      string
			Shards    []hfrepo.SourceFile
			Projector hfrepo.SourceFile
		}
	}
	testcheck.NoError(t, json.Unmarshal(testcheck.Must(os.ReadFile("../model/pinned_recipes.json"))(t), &families))
	ids := map[string][3]artifact.ID{}
	sizes := map[artifact.ID]uint64{}
	for _, family := range families {
		for _, release := range family.Releases {
			if release.Name != "Qwen4-35B-A3B" && release.Name != "AtomicChat-Qwen4-35B-A3B-Uncensored" {
				continue
			}
			if _, duplicate := ids[release.Name]; duplicate || len(release.Shards) != 2 {
				t.Fatalf("ambiguous or incomplete split for %s", release.Name)
			}
			var files [3]artifact.ID
			for i, file := range append(release.Shards, release.Projector) {
				files[i] = testcheck.Must(artifact.ParseID("tensor-set:sha256:" + file.SHA256))(t)
				if size, seen := sizes[files[i]]; file.Bytes <= 0 || seen && size != uint64(file.Bytes) {
					t.Fatalf("inconsistent extent for %s", file.Path)
				}
				sizes[files[i]] = uint64(file.Bytes)
			}
			ids[release.Name] = files
		}
	}
	base, candidate := ids["Qwen4-35B-A3B"], ids["AtomicChat-Qwen4-35B-A3B-Uncensored"]
	if len(ids) != 2 || base[0] == candidate[0] || base[1] != candidate[1] || base[2] == candidate[2] {
		t.Fatalf("only the lexical shard should have the same file identity: %v", ids)
	}
	projection := func(files [3]artifact.ID) ComponentSessionPlan {
		t.Helper()
		trunk := testcheck.Must(artifact.NewManifest(artifact.KindModel, []artifact.Component{
			{Role: artifact.ComponentWeightsShard, Name: "weights/00001", Artifact: files[0]},
			{Role: artifact.ComponentWeightsShard, Ordinal: 1, Name: "weights/00002", Artifact: files[1]},
		}))(t)
		projector := testcheck.Must(artifact.NewManifest(artifact.KindProjector, []artifact.Component{
			{Role: artifact.ComponentWeights, Name: "weights", Artifact: files[2]},
		}))(t)
		return projectionSessions(t, trunk.ID, projector.ID, sizes[files[2]])
	}
	original := projection(base)
	if other := projection(candidate); other.Identity == original.Identity || other.Recipe == original.Recipe {
		t.Fatal("the two releases share a session plan or recipe")
	}
	for i, file := range candidate {
		swap := base
		swap[i] = file
		if (projection(swap).Identity == original.Identity) != (i == 1) {
			t.Fatalf("component %d gave the wrong recipe identity", i)
		}
	}
}

// TestProjectionSessionPlanBindsProjector checks the lifetime and extent of both media branches.
func TestProjectionSessionPlanBindsProjector(t *testing.T) {
	modelID := testcheck.Must(artifact.IdentifyBytes(artifact.KindModel, []byte("language-model")))(t)
	projectorID := testcheck.Must(artifact.IdentifyBytes(artifact.KindProjector, []byte("vision-projector")))(t)
	projectionSessions(t, modelID, projectorID, 931)
}

func projectionSessions(t *testing.T, modelID, projectorID artifact.ID, projectorBytes uint64) ComponentSessionPlan {
	t.Helper()
	definition := testcheck.Must(ProjectionDefinition(modelID, projectorID, artifact.ID{}, recipe.DataImage, recipe.DataVideo))(t)
	program := testcheck.Must(CompileCapability(definition))(t)
	plan, err := CompileComponentSessionPlanWithExtents(
		t.Context(), program,
		func(_ context.Context, id artifact.ID) (uint64, error) {
			if id == projectorID {
				return projectorBytes, nil
			}
			return 0, errors.New("projection sessions must not load the language model")
		},
	)
	if err != nil {
		t.Fatalf("projection session plan: %v", err)
	}
	if len(plan.Components) != 2 {
		t.Fatalf("projection plan holds %d components, want one per media branch", len(plan.Components))
	}
	for _, component := range plan.Components {
		if component.Model != projectorID {
			t.Fatalf("component %s binds %s, want the projector artifact", component.Node, component.Model)
		}
		if component.Session != recipe.SessionRequest {
			t.Fatalf("component %s session = %s, want request scope", component.Node, component.Session)
		}
		if component.ArtifactBytes != projectorBytes {
			t.Fatalf("component %s accounts %d bytes, want the projector extent", component.Node, component.ArtifactBytes)
		}
	}
	return plan
}
