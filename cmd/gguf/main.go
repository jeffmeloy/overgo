// Command gguf holds the model-file tools as subcommands, each with its own
// flags: gguf <subcommand> [flags] [arguments]. They convert Hugging Face
// checkpoints to GGUF, hash, inspect, merge, split or quantize GGUF files,
// check or prepare control vectors, bind a pinned multi-file recipe from its headers,
// convert a LoRA adapter to GGUF or merge it into a safetensors checkpoint,
// and admit the audio files speech datasets are built from.
package main

import (
	"flag"
	"os"

	"overgo/internal/clioptions"
)

// subcommands are the model-file tools, each once its own command.
var subcommands = map[string]func(flags *flag.FlagSet, args []string) error{
	"audio":          audioCommand,
	"control-vector": controlVectorCommand,
	"convert":        convertCommand,
	"convert-gemma4": convertGemma4Command,
	"convert-lora":   convertLoRACommand,
	"hash":           hashCommand,
	"inspect":        inspectCommand,
	"merge":          mergeCommand,
	"merge-lora":     mergeLoRACommand,
	"pinned":         pinnedCommand,
	"quantize":       quantizeCommand,
	"safetensors":    safetensorsCommand,
	"split":          splitCommand,
}

func main() {
	clioptions.MainNamed("gguf", func() error { return runSubcommand(os.Args[1:]) })
}

// runSubcommand dispatches args (the subcommand name, then its flags and
// arguments) to the named tool, parsing its flags on a set named for it.
func runSubcommand(args []string) error {
	return clioptions.RunSubcommand("gguf", subcommands, args)
}
