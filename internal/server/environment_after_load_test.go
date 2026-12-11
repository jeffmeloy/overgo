package server

import (
	"context"
	"errors"
	"reflect"
	"testing"

	"overgo/internal/devicelibraries"
	"overgo/internal/modelrecipe"
	"overgo/internal/operation"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
)

// TestAnEnvironmentIsNamedAfterTheCardLoads holds an attempt the handler records to the environment of the libraries
// its work ran on (libraries-everywhere/named-after-load). A handler made over a host-only startup model names no
// libraries as it is made; when a workspace's card model loads later and an attempt is served on it, the attempt is
// recorded under an environment named then, with the card's libraries, published in the store. It had been recorded
// under the environment named as the handler was made, which no driver or cuBLAS upgrade changed.
func TestAnEnvironmentIsNamedAfterTheCardLoads(t *testing.T) {
	// Serial: it records a card load in the process, as a card model's load does (devicelibraries.RanOn), which every
	// test after it names; Go runs it before any parallel test resumes, so none sees the load half made.
	ctx := t.Context()
	_, store := overgodbtest.DataRoot(t)
	modelID := activatedImageModel(t, store)
	activation, found, err := modelrecipe.ActiveRecord(ctx, store, modelID, recipe.TaskImageGen)
	if err != nil || !found {
		t.Fatalf("activation = (%v, %v)", found, err)
	}
	handler := testcheck.Must(New(Config{ModelID: testModelID, MaxTokens: testMaxTokens, Repository: store}, &fakeGenerator{}))(t)
	defer handler.Close()
	// The workspace's card model loads after the handler was made.
	devicelibraries.RanOn(devicelibraries.Card{Driver: "NVRM version: fixture kernel module 615.78.08", CUDA: 13040, Major: 8, Minor: 9, Processors: 114})
	devicelibraries.LoadedCuBLASLt(130800)
	loaded := devicelibraries.Loaded()
	operationID := testcheck.Must(handler.operations.Submit(ctx, operation.Request{Task: recipe.TaskImageGen, Recipe: activation.Definition.ID},
		func(ctx context.Context, reporter operation.Reporter) (operation.Completion, error) {
			return handler.executeObservedOperation(ctx, reporter, recipe.TaskImageGen, activation.Definition.ID, modelID,
				func(context.Context, operation.Reporter) (operation.Completion, error) {
					return operation.Completion{}, errors.New("fixture: the card model answered nothing")
				})
		}))(t)
	if _, err := handler.operations.Wait(ctx, operationID); err != nil {
		t.Fatal(err)
	}
	recorded := 0
	for _, observation := range storedServingObservations(t, store) {
		if observation.Recipe != activation.Definition.ID {
			continue
		}
		recorded++
		environment, err := runrecord.RequireEnvironment(ctx, store, observation.Environment)
		if err != nil {
			t.Fatalf("the attempt's environment %s is not in the store: %v", observation.Environment, err)
		}
		if !reflect.DeepEqual(environment.Libraries, loaded) {
			t.Errorf("the attempt on the card is recorded under an environment naming libraries %+v; want the card's %+v", environment.Libraries, loaded)
		}
	}
	if recorded != 1 {
		t.Fatalf("the handler recorded %d attempts under the recipe; want 1", recorded)
	}
}
