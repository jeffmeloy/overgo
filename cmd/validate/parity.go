package main

import (
	"flag"
	"fmt"
	"io"
	"maps"
	"overgo/internal/parity"
	"slices"
	"strings"
)

// paritySubcommands lists the reference comparisons validate -parity runs by name.
var paritySubcommands = map[string]func(flags *flag.FlagSet, args []string) error{
	"compare":          compareRecords,
	"kandinsky-vsr":    kandinskyVSRParity,
	"sensenova":        senseNovaParity,
	"vqa":              vqaParity,
	"moss-transformer": mossTransformerParity,
	"xmemtransfer":     xmemParity,
}

func parityNames() string { return strings.Join(slices.Sorted(maps.Keys(paritySubcommands)), ", ") }

// runParity dispatches args (the parity name, then its flags) to the named
// comparison, parsing its flags on a set named for it whose usage goes to
// output.
func runParity(args []string, output io.Writer) error {
	names := parityNames()
	if len(args) == 0 {
		return fmt.Errorf("validate -parity needs a name: %s", names)
	}
	command, known := paritySubcommands[args[0]]
	if !known {
		return fmt.Errorf("validate -parity %q is not a parity; parities: %s", args[0], names)
	}
	flags := flag.NewFlagSet("validate -parity "+args[0], flag.ContinueOnError)
	flags.SetOutput(output)
	return command(flags, args[1:])
}

// compareRecords replays saved captures without loading the model or a device.
func compareRecords(flags *flag.FlagSet, args []string) error {
	model := flags.String("model-sha256", "", "expected model digest in both indexes")
	ref := flags.String("reference", "", "reference JSON index with frozen bounds")
	got := flags.String("candidate", "", "candidate JSON index")
	log := flags.String("log", "parity.log", "campaign log")
	if err := flags.Parse(args); err != nil {
		return err
	}
	if flags.NArg() != 0 || *model == "" || *ref == "" || *got == "" || *log == "" {
		return fmt.Errorf("validate -parity compare requires -model-sha256, -reference and -candidate")
	}
	return parity.NewCampaign(*log).CompareRecords(*model, *ref, *got)
}
