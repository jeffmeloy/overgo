package server

import (
	"encoding/json"
	"net/http"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/evaluation"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// launchWorkflows is the shape cmd/server builds: the workflow workspaces
// the launch enabled, which the launch supplies through Config.Workflows
// beside Config.Evaluation.
func launchWorkflows(t testing.TB, kinds ...WorkflowKind) *trainingExportGenerator {
	t.Helper()
	capabilities := make(map[WorkflowKind]WorkflowCapability, len(kinds))
	for _, kind := range kinds {
		capabilities[kind] = WorkflowCapability{
			Task:     recipe.TaskTraining,
			Recipe:   testutil.ArtifactID(t, artifact.KindRecipe, string(kind)+"-launch-recipe"),
			Stages:   []recipe.Stage{{Node: recipe.Node{ID: "execute", Module: recipe.ModuleID(kind + ".execute")}}},
			Controls: []workflowControl{{Name: "source", Type: workflowControlText, Required: true}},
		}
	}
	return &trainingExportGenerator{capabilities: capabilities}
}

// launchEvaluationWorkspace is the evaluation workspace a launch opens: one
// evaluable model with one compiled plan, enough for the tab to mount.
func launchEvaluationWorkspace(t testing.TB) *evaluationWorkspaceFixture {
	t.Helper()
	modelID := testutil.ArtifactID(t, artifact.KindModel, "launch-evaluation-model")
	recipeID := testutil.ArtifactID(t, artifact.KindRecipe, "launch-evaluation-recipe")
	data := testcheck.Must(json.Marshal(evaluation.ExactSuite{
		Schema: "fixture/v1", Source: "fixture",
		Cases: []evaluation.ExactCase{{Name: "case", Prompt: "prompt", MaxTokens: 1, Text: "A", PromptTokens: 2, GeneratedTokens: 1}},
	}))(t)
	compiled := testcheck.Must(evaluation.CompileSuite(data, evaluation.ExactAuthorities{
		ModelDefinition: testutil.ArtifactID(t, artifact.KindModelDefinition, "launch-evaluation-definition"),
		RuntimeRecipe:   recipeID, CodeCommit: evaluationTestCommit,
		Environment: testcheck.Must(runrecord.CurrentEnvironment("host", "go"))(t),
		Execution:   evaluation.ExecutionPolicy{Lifecycle: evaluation.LifecycleResident},
	}))(t)
	return &evaluationWorkspaceFixture{
		capability: evaluationCapability{Model: modelID, Recipe: recipeID, Suite: compiled.Descriptor()},
		run:        testutil.ArtifactID(t, artifact.KindRun, "launch-evaluation-run"),
	}
}

func workspaceTabsByID(t testing.TB, handler *Handler) map[string]workspaceTab {
	t.Helper()
	response := serveTestRequest(handler, http.MethodGet, "/workspace/manifest", "")
	var manifest workspaceManifestResponse
	if response.Code != http.StatusOK || json.Unmarshal(response.Body.Bytes(), &manifest) != nil {
		t.Fatalf("workspace manifest status=%d body=%s", response.Code, response.Body.String())
	}
	byID := make(map[string]workspaceTab, len(manifest.Tabs))
	for _, tab := range manifest.Tabs {
		byID[tab.ID] = tab
	}
	return byID
}

// TestWorkspaceManifestShippedLaunch: the manifest built the way cmd/server
// assembles its workspaces lists Train, Model Builder and Evaluations when the
// launch enabled them, and refuses each with its reason when it did not.
func TestWorkspaceManifestShippedLaunch(t *testing.T) {
	t.Parallel()
	enabled := testcheck.Must(New(Config{Evaluation: launchEvaluationWorkspace(t), Workflows: launchWorkflows(t, WorkflowTraining, workflowModelBuild)}, &fakeGenerator{}))(t)
	defer enabled.Close()
	tabs := workspaceTabsByID(t, enabled)
	for _, id := range []string{"training-jobs", "model-builder", "evaluations"} {
		if !tabs[id].Enabled || tabs[id].Refusal != "" {
			t.Fatalf("enabled launch refuses %s: %+v", id, tabs[id])
		}
	}
	if tabs["export-jobs"].Enabled || tabs["export-jobs"].Refusal == "" {
		t.Fatalf("workspace the launch did not enable is not refused: %+v", tabs["export-jobs"])
	}
	refused := testcheck.Must(New(Config{Workflows: launchWorkflows(t)}, &fakeGenerator{}))(t)
	defer refused.Close()
	tabs = workspaceTabsByID(t, refused)
	for _, id := range []string{"training-jobs", "model-builder", "evaluations"} {
		if tabs[id].Enabled || tabs[id].Refusal == "" {
			t.Fatalf("plain launch does not refuse %s with a reason: %+v", id, tabs[id])
		}
	}
}
