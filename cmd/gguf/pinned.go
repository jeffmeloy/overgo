package main

import (
	"context"
	"flag"
	"fmt"
	"os"

	"overgo/internal/clioptions"
	"overgo/internal/model"
)

// pinnedReport is what gguf pinned reports of a bound recipe: its files, the trunk's geometry, its execution order,
// the shards holding the draft layer and the n-gram table, and the upstream token ids.
type pinnedReport struct {
	HeaderOnly        bool                `json:"headerOnly"`
	Name              string              `json:"name"`
	Paths             []string            `json:"paths"`
	Blocks            uint32              `json:"blocks"`
	DraftLayers       uint32              `json:"draftLayers"`
	Width             uint32              `json:"width"`
	Experts           uint32              `json:"experts"`
	RoutedExperts     uint32              `json:"routedExperts"`
	ExpertWidth       uint32              `json:"expertWidth"`
	SharedExpertWidth uint32              `json:"sharedExpertWidth"`
	Streams           uint32              `json:"streams"`
	StreamRank        uint32              `json:"streamRank"`
	Layers            []model.RecipeLayer `json:"layers"`
	DraftShard        uint16              `json:"draftShard"`
	TableShard        uint16              `json:"tableShard"`
	Tokens            map[string]uint32   `json:"tokens"`
	DigestsVerified   bool                `json:"digestsVerified"`
}

// pinnedCommand is gguf pinned: it binds a pinned recipe to its model folder from the files' headers and download
// receipt, and with -digests hashes every file against its pinned SHA-256, reporting what the recipe derives as JSON.
func pinnedCommand(flags *flag.FlagSet, arguments []string) error {
	digests := flags.Bool("digests", false, "also hash every file against its pinned SHA-256")
	if err := flags.Parse(arguments); err != nil {
		return err
	}
	if flags.NArg() != 2 {
		return fmt.Errorf("usage: %s [-digests] <recipe> <model folder>", flags.Name())
	}
	recipe, err := model.OpenPinnedRecipe(flags.Arg(0), flags.Arg(1))
	if err != nil {
		return err
	}
	if *digests {
		if err := recipe.VerifyDigests(context.Background()); err != nil {
			return err
		}
	}
	spec := recipe.Spec()
	return clioptions.WritePrettyJSON(os.Stdout, pinnedReport{
		Name: flags.Arg(0), HeaderOnly: recipe.HeaderOnly(), Paths: recipe.Paths(), Blocks: spec.BlockCount, DraftLayers: spec.NextNPredictLayers,
		Width: spec.EmbeddingLength, Experts: spec.ExpertCount, RoutedExperts: spec.ExpertUsedCount,
		ExpertWidth: spec.ExpertFeedForward, SharedExpertWidth: spec.SharedExpertFF,
		Streams: spec.HyperConnectionCount, StreamRank: spec.HyperConnectionRank, Layers: recipe.Layers(),
		DraftShard: recipe.DraftShard(), TableShard: recipe.TableShard(), Tokens: recipe.Tokens(), DigestsVerified: *digests,
	})
}
