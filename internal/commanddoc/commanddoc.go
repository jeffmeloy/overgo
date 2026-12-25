// Package commanddoc is the single source for a shipped command's help identity
// and its API-manifest discovery classification, so a command's help output and
// its manifest projection share one owner-declared declaration rather than
// drifting between a help string and a parallel manifest registry.
package commanddoc

import (
	"overgo/internal/clioptions"
	"sync"
)

// Descriptor pairs the command's help identity with the caller classification the
// manifest records. Purpose, audience, and constraints render in help; the
// classification is manifest-only, decided by the command's actual callers.
type Descriptor struct {
	Command        clioptions.Command
	Classification string
}

// Plan describes the plan command: the master-lead session and its unattended
// driver dispatch through it, and operators inspect and steer it, so it is
// called both ways.
var Plan = Descriptor{
	Command: clioptions.Command{
		Name:     "plan",
		Purpose:  "edit and dispatch the campaign in docs/plan.json; a landing (cmd/loop -land) verifies and advances it",
		Audience: "the master-lead session and its unattended driver working one dispatched row at a time",
		Constraints: []string{
			"-add takes the step's verify command through -vcmd; boolean -verify runs the top open step's verify",
			"one operation per invocation; committing and advancing a row belong to cmd/loop -land, not plan",
			"help opens no store and mutates no plan",
			"scratch probes live in tmp/<row id>/ under the root module's ignore ./tmp directive. Run one with go run ./tmp/<row id>/<file>.go from the repository root or go run ./<row id>/<file>.go from tmp. Probes stay outside ./... and a commit clears only finished folders of rows it landed. Lock a checkout to be used again with git worktree lock",
		},
	},
	Classification: "both",
}

// OvergodbQuery describes the overgodb query subcommand: an operator or an
// agent reads the committed catalog through it without mutating anything.
var OvergodbQuery = Descriptor{
	Command: clioptions.Command{
		Name:     "overgodb query",
		Purpose:  "read the catalog: filtered artifact listings, lineage traversals, and the derived operational ledgers",
		Audience: "an operator or agent inspecting committed OvergoDB state without mutating it",
		Constraints: []string{
			"OVERGO_DATA_ROOT selects the store and -limit is a positive result bound",
			"-content prints the raw committed bytes of the artifact named by -id",
			"help opens no store and reads nothing",
		},
	},
	Classification: "both",
}

// operator declares a command an operator runs by hand, whose help identity
// is its purpose and audience alone.
func operator(name, purpose, audience string) Descriptor {
	return Descriptor{Command: clioptions.Command{Name: name, Purpose: purpose, Audience: audience}, Classification: "operator-facing"}
}

// Declared is every command whose caller the tree does not otherwise show:
// the manifest projects each identity, and a command nothing names and
// nothing declares is refused by TestEveryCommandHasACaller.
var Declared = sync.OnceValue(func() map[string]Descriptor {
	return map[string]Descriptor{
		"plan": Plan,
		"overgodb": operator("overgodb", "back up, check, import, precheck, query, rebuild or repair an OvergoDB store, or count its checkpoint by record family, one subcommand each",
			"an operator maintaining or inspecting the store"),
		"seam-align": operator("seam-align", "compute a seam's alignment residual, the causal proxy for whether a linear adapter composes it, and bias-audit recorded residuals against measured bridge parity",
			"an operator studying model composition before training a bridge"),
		"buildscrub": operator("buildscrub", "report, and with -apply remove, build/ artifacts that build/RETAINED.json does not declare",
			"an operator keeping build/ to declared artifacts"),
		"hf-hub": operator("hf-hub", "search the Hugging Face hub, resolve a revision's files and download them with size and digest verification",
			"an operator bringing models in from the hub"),
		"comfy-reference": operator("comfy-reference", "keep a ComfyUI workflow as its page saves it, with ComfyUI's own API request for each of its sections, as a fixture, print a section's request, and record a section run in ComfyUI",
			"an operator recording ComfyUI references"),
		"depth": operator("depth", "write a picture's relative depth map, white for near, as the MOSS Ultra workflow makes it with Depth Anything V2 Small",
			"an operator reading a picture's depth"),
		"remote-provider": operator("remote-provider", "declare hosted OpenAI-compatible models in the store and list them",
			"an operator connecting hosted models"),
		"model-config": operator("model-config", "record a model's provided generation configuration and recommended sampling in the store",
			"an operator onboarding a checkpoint"),
		"expert-profile": operator("expert-profile", "rank a mixture-of-experts model's experts by the decode runs that route them, the profile its loads fill the card from",
			"an operator serving a model whose experts outgrow the card"),
		"gguf": operator("gguf", "convert a Hugging Face checkpoint to GGUF, inspect its safetensors, hash, inspect, merge, split or quantize a GGUF file, or admit a speech dataset's audio, one subcommand each",
			"an operator handling model and audio files"),
		"api-manifest": operator("api-manifest", "regenerate or check docs/api_manifest.json, the declared binaries, routes and contracts",
			"a worker whose change moves the declared API surface"),
		"swap": operator("swap", "serve every servable model in the store from one endpoint, swapping the running server",
			"an operator serving several models"),
		"bookstudio": {Classification: "both", Command: clioptions.Command{Name: "bookstudio",
			Purpose:  "start, change, make and save films with a running server, one operation of BookStudio at a time",
			Audience: "a person or a script that makes films without the workbench"}},
	}
})
