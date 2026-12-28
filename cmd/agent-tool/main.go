//overgo:runtime-inputs caller

// Command agent-tool publishes and audits the agent tool manual
// catalog: UTCP-style tool declarations become store authority under
// registered aliases, and orchestration resolves tools only from there.
package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"strings"

	"overgo/internal/agenttool"
	"overgo/internal/artifact"
	"overgo/internal/clioptions"
	"overgo/internal/dataroot"
	"overgo/internal/overgodb"
	"overgo/internal/server"
	"overgo/internal/speechrecognition"
	"overgo/internal/strictjson"
)

func main() {
	clioptions.MainWithArguments("agent-tool", run)
}

type manualFile struct {
	Manuals []agenttool.Manual `json:"manuals"`
}

func run(args []string, output io.Writer) error {
	flags := flag.NewFlagSet("agent-tool", flag.ContinueOnError)
	flags.SetOutput(io.Discard)
	manualsPath := flags.String("manuals", "", "JSON manual declarations ({manuals:[...]})")
	research := flags.String("research", "", "publish, -inspect or -invoke offline research tools with a pinned corpus, index, context and permissions in protocol JSON")
	openAPIPath := flags.String("openapi", "", "compile one bounded OpenAPI JSON document into inactive candidate manuals")
	baseURL := flags.String("base-url", "", "exact endpoint base used with -openapi")
	stage := flags.Bool("stage", false, "with -openapi, commit an inactive candidate catalog")
	verifyCandidate := flags.String("verify-candidate", "", "publish compatibility evidence for one staged candidate ID")
	activateCandidate := flags.String("activate-candidate", "", "atomically activate one staged candidate ID")
	verification := flags.String("verification", "", "exact verification evidence ID required by -activate-candidate")
	argvAllow := flags.String("argv-allow", "", "comma-separated programs to publish as the durable argv policy before the manuals; the committed policy is what publication and invocation enforce")
	inspect := flags.Bool("inspect", false, "audit the declared manuals against the store without publishing")
	resolve := flags.String("resolve", "", "resolve one registered tool manual by name")
	invoke := flags.String("invoke", "", "invoke one registered tool manual by name over its declared transport")
	arguments := flags.String("arguments", "{}", "strict JSON object of tool arguments for -invoke")
	if err := flags.Parse(args); err != nil {
		return err
	}
	if flags.NArg() != 0 {
		return errors.New("usage: agent-tool -manuals <file> [-inspect] | -resolve <name>")
	}
	if *research != "" {
		var conflict bool
		flags.Visit(func(f *flag.Flag) {
			switch f.Name {
			case "research", "inspect", "invoke", "arguments":
			default:
				conflict = true
			}
		})
		if conflict || *inspect && *invoke != "" {
			return errors.New("usage: agent-tool -research protocol.json [-inspect | -invoke name -arguments JSON]")
		}
	}
	if path := strings.TrimSpace(*openAPIPath); path != "" {
		file, err := os.Open(path)
		if err != nil {
			return err
		}
		defer file.Close()
		compilation, err := agenttool.CompileOpenAPI(file, strings.TrimSpace(*baseURL))
		if err != nil {
			return err
		}
		if *stage {
			roots, err := dataroot.Resolve()
			if err != nil {
				return err
			}
			store, err := overgodb.Open(roots.Store)
			if err != nil {
				return err
			}
			defer store.Close()
			source, err := compilation.SourceContent()
			if err != nil {
				return err
			}
			staging, err := agenttool.StageManualCandidates(context.Background(), store, source, compilation.Manuals)
			if err != nil {
				return err
			}
			return clioptions.WritePrettyJSON(output, staging)
		}
		return clioptions.WritePrettyJSON(output, compilation)
	}
	if *stage {
		return errors.New("agent-tool: -stage requires -openapi")
	}
	roots, err := dataroot.Resolve()
	if err != nil {
		return err
	}
	root := roots.Store
	if text := strings.TrimSpace(*verifyCandidate); text != "" {
		candidateID, err := artifact.ParseID(text)
		if err != nil {
			return err
		}
		store, err := overgodb.Open(root)
		if err != nil {
			return err
		}
		defer store.Close()
		evidence, commit, err := agenttool.PublishCandidateVerification(
			context.Background(), store, candidateID, agenttool.NewOperatorExecutor(),
		)
		if err != nil {
			return err
		}
		return clioptions.WritePrettyJSON(output, struct {
			Commit     artifact.CommitID               `json:"commit"`
			EvidenceID artifact.ID                     `json:"evidence_id"`
			Evidence   agenttool.CandidateVerification `json:"evidence"`
		}{Commit: commit, EvidenceID: evidence.ID, Evidence: evidence})
	}
	if text := strings.TrimSpace(*activateCandidate); text != "" {
		candidateID, err := artifact.ParseID(text)
		if err != nil {
			return err
		}
		verificationID, err := artifact.ParseID(strings.TrimSpace(*verification))
		if err != nil {
			return err
		}
		store, err := overgodb.Open(root)
		if err != nil {
			return err
		}
		defer store.Close()
		activation, err := agenttool.ActivateCandidateCatalog(
			context.Background(), store, candidateID, verificationID,
		)
		if err != nil {
			return err
		}
		return clioptions.WritePrettyJSON(output, activation)
	}
	if name := strings.TrimSpace(*resolve); name != "" {
		store, err := overgodb.OpenReadOnly(root)
		if err != nil {
			return err
		}
		defer store.Close()
		manual, err := agenttool.ResolveRegisteredManual(context.Background(), store, name)
		if err != nil {
			return err
		}
		return clioptions.WritePrettyJSON(output, manual)
	}
	if name := strings.TrimSpace(*invoke); name != "" {
		store, err := overgodb.OpenReadOnly(root)
		if err != nil {
			return err
		}
		defer store.Close()
		ctx := context.Background()
		manual, err := agenttool.ResolveRegisteredManual(ctx, store, name)
		if err != nil {
			return err
		}
		if err := agenttool.CheckArgvAuthority(ctx, store, manual); err != nil {
			return err
		}
		var executor *agenttool.Executor
		if *research != "" {
			executor, _, err = researchTools(ctx, store, roots, *research)
		} else {
			executor = agenttool.NewOperatorExecutor()
			err = agenttool.RegisterStandardBuiltins(executor, store)
		}
		if err != nil {
			return err
		}
		result, err := executor.Invoke(ctx, manual, json.RawMessage(*arguments))
		if err != nil {
			return err
		}
		_, err = fmt.Fprintf(output, "%s\n", result)
		return err
	}
	var manuals []agenttool.Manual
	if *research != "" {
		store, openErr := overgodb.OpenReadOnly(root)
		if openErr != nil {
			return openErr
		}
		_, manuals, err = researchTools(context.Background(), store, roots, *research)
		err = errors.Join(err, store.Close())
	} else {
		manuals, err = loadManuals(*manualsPath)
	}
	if err != nil {
		return err
	}
	if *inspect {
		store, err := overgodb.OpenReadOnly(root)
		if err != nil {
			return err
		}
		defer store.Close()
		coverage, err := agenttool.InspectManualCatalog(context.Background(), store, manuals)
		if err != nil {
			return err
		}
		_, err = fmt.Fprintf(output, "tools registered=%d published=%d complete=%t\n",
			coverage.Registered, coverage.Published, coverage.Complete)
		return err
	}
	store, err := overgodb.Open(root)
	if err != nil {
		return err
	}
	defer store.Close()
	if strings.TrimSpace(*argvAllow) != "" {
		var programs []string
		for program := range strings.SplitSeq(*argvAllow, ",") {
			if trimmed := strings.TrimSpace(program); trimmed != "" {
				programs = append(programs, trimmed)
			}
		}
		policy, err := agenttool.PublishArgvPolicy(context.Background(), store, programs)
		if err != nil {
			return err
		}
		fmt.Fprintf(output, "argv policy %s programs=%d\n", policy.ID, len(policy.Programs))
	}
	publication, err := agenttool.PublishManualCatalog(context.Background(), store, manuals)
	if err != nil {
		return err
	}
	_, err = fmt.Fprintf(output, "tools registered=%d published=%d changed=%t commit=%s\n",
		publication.Coverage.Registered, publication.Coverage.Published,
		publication.Changed, publication.Commit)
	return err
}

func researchTools(ctx context.Context, store artifact.Reader, roots dataroot.Roots, path string) (*agenttool.Executor, []agenttool.Manual, error) {
	data, err := artifact.ReadContentFile(path)
	if err != nil {
		return nil, nil, err
	}
	var protocol agenttool.ResearchProtocol
	if err := strictjson.DecodeBytes(data, &protocol); err != nil {
		return nil, nil, err
	}
	var window uint64
	if len(protocol.Listen) != 0 {
		policy, err := server.LoadTranscriptionPolicy(roots.File(dataroot.TranscriptionPolicy))
		if err != nil {
			return nil, nil, err
		}
		window = policy.Inspection.MaximumSamples
	}
	return agenttool.NewResearchTools(ctx, store, protocol, window, speechrecognition.RequireHeardWords)
}

// loadManuals returns the standard store-inspection manuals plus any
// declared in the optional file; declarations never shadow a standard
// name, so the inspection ground stays canonical.
func loadManuals(path string) ([]agenttool.Manual, error) {
	manuals, err := agenttool.StandardManuals()
	if err != nil {
		return nil, err
	}
	if strings.TrimSpace(path) == "" {
		return manuals, nil
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var declared manualFile
	if err := strictjson.DecodeBytes(raw, &declared); err != nil {
		return nil, fmt.Errorf("agent-tool: decode manuals: %w", err)
	}
	standard := map[string]bool{}
	for _, manual := range manuals {
		standard[manual.Name] = true
	}
	for _, declaration := range declared.Manuals {
		manual, err := agenttool.NewManual(declaration)
		if err != nil {
			return nil, err
		}
		if standard[manual.Name] {
			return nil, fmt.Errorf("agent-tool: %q shadows a standard manual", manual.Name)
		}
		manuals = append(manuals, manual)
	}
	return manuals, nil
}
