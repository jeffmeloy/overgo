//go:build modeltest

package evaluation_test

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/evaluation"
	"overgo/internal/inference"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/servingtest"
	"overgo/internal/testcheck"
)

func TestServingGoldenEvidence(t *testing.T) {
	// Serial: each model is loaded alone on the card.
	roots := testcheck.Must(dataroot.Resolve())(t)
	for _, test := range servingGoldenCases {
		t.Run(test.Name, func(t *testing.T) {
			modelPath := filepath.Join(roots.Checkpoints, "overgo-hfconvert", test.Model)
			if _, err := os.Stat(modelPath); err != nil {
				t.Fatalf("UNAVAILABLE: converted artifact absent at %s", modelPath)
			}
			memo := testcheck.Must(servingtest.ModelMemo())(t)
			weights, _, err := memo.Identify(t.Context(), modelPath, artifact.KindTensorSet)
			testcheck.NoError(t, err)
			if id := testcheck.Must(artifact.NewID(artifact.KindModel, weights.Digest()))(t); id.String() != test.ModelIdentity {
				t.Fatalf("%s identity = %s, want %s", modelPath, id, test.ModelIdentity)
			}
			golden, suite := readServingGolden(t, test)
			if _, err := evaluateExactGGUF(t, context.Background(), modelPath, suite); err != nil {
				t.Fatal(err)
			}
			t.Logf("%s real serving: %d cases match %s", test.Name, len(golden.Cases), golden.Source)
		})
	}
}

// evaluateExactGGUF: exact suite through compiled serving authority.
func evaluateExactGGUF(t testing.TB, ctx context.Context, path string, suite []byte) (evaluation.CampaignResult, error) {
	t.Helper()
	if ctx == nil {
		return evaluation.CampaignResult{}, errors.New("serving test: evaluation context is absent")
	}
	liveRoots, err := dataroot.Resolve()
	if err != nil {
		return evaluation.CampaignResult{}, err
	}
	_, store := overgodbtest.ScratchDataRoot(t, filepath.Dir(liveRoots.Store))
	if err := servingtest.PublishActiveGGUFWithPolicy(
		ctx, store, path, recipe.PlacementHybrid,
		modelrecipe.DecodeSessionCapacity, recipe.ResidencyDeviceNative,
	); err != nil {
		return evaluation.CampaignResult{}, err
	}
	loaded, err := modelrecipe.ResolveClaimedGGUF(ctx, store, path, nil, testcheck.Must(servingtest.ModelMemo())(t).Claim)
	if err != nil {
		return evaluation.CampaignResult{}, err
	}
	identity, err := loaded.Identity()
	if err != nil {
		_ = loaded.Close()
		return evaluation.CampaignResult{}, err
	}
	// The goldens were drawn on F32 keys and values, and the cache serving keeps in BF16 (c857f459a), admitted by
	// held-out quality, moves Qwen2.5's greedy text after five tokens: the forward meets its reference on the cache the
	// reference was drawn on, and the BF16 cache is held by TestTheKeyValueCacheIsStoredInBF16.
	runner, err := inference.OpenWithProgram(ctx, &loaded, inference.OpenOptions{F32Cache: true})
	if err != nil {
		_ = loaded.Close()
		return evaluation.CampaignResult{}, err
	}
	environment, err := runrecord.CurrentEnvironment("cuda:0", "cuda")
	if err != nil {
		_ = runner.Close()
		return evaluation.CampaignResult{}, err
	}
	campaign, err := evaluation.NewCampaign(store, runner, identity, environment, strings.Repeat("0", 40))
	if err != nil {
		_ = runner.Close()
		return evaluation.CampaignResult{}, err
	}
	compiled, err := evaluation.CompileSuite(suite, campaign.Authorities())
	if err != nil {
		_ = runner.Close()
		return evaluation.CampaignResult{}, fmt.Errorf("serving test: compile exact suite: %w", err)
	}
	result, evaluateErr := campaign.Evaluate(ctx, compiled)
	return result, errors.Join(evaluateErr, runner.Close())
}
