package main

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/capabilityruntime"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/vqaserve"
	"overgo/internal/workflowruntime"
)

type vqaExecution struct {
	chain  []int
	text   string
	result vqaserve.Result
	walls  []workflowruntime.NodeWall
}

// vqaRuntime is what a parity run of the VQA recipe executes: its processor and decoder (vqaserve.Prepare,
// vqaserve.Answer) and the code revision its verification records (runrecord.ExecutableCodeCommit), each the run's
// context's where it names one (vqaRuntimeKey). They had been package variables a test replaced, so each such test ran
// alone.
type vqaRuntime struct {
	prepare    func(modelDir string, image []byte, question string) (vqaserve.Prepared, error)
	answer     func(ctx context.Context, modelDir string, prepared vqaserve.Prepared, steps int, log func(string)) (vqaserve.Result, string, error)
	codeCommit func(dir string) (string, error)
}

// vqaRuntimeKey keys, in a parity run's context, what the run executes in place of the real processor, decoder or code
// revision (vqaRuntimeOf): a test's stand-ins, so tests that name different ones run at once.
type vqaRuntimeKey struct{}

// vqaRuntimeOf is what the parity run under ctx executes: each part its context names (vqaRuntimeKey), the real one
// where it names none.
func vqaRuntimeOf(ctx context.Context) vqaRuntime {
	named, _ := ctx.Value(vqaRuntimeKey{}).(vqaRuntime)
	runtime := vqaRuntime{prepare: vqaserve.Prepare, answer: vqaserve.Answer, codeCommit: runrecord.ExecutableCodeCommit}
	if named.prepare != nil {
		runtime.prepare = named.prepare
	}
	if named.answer != nil {
		runtime.answer = named.answer
	}
	if named.codeCommit != nil {
		runtime.codeCommit = named.codeCommit
	}
	return runtime
}

func executeVQAProgram(
	l *campaignContext, ctx context.Context,
	store artifact.Repository,
	modelID artifact.ID,
	program recipe.Program,
	imagePath, question, tag string,
) (vqaExecution, error) {
	if _, statErr := os.Stat(imagePath); statErr != nil {
		return vqaExecution{}, fmt.Errorf("serve image not found: %s", imagePath)
	}
	rawImg, err := os.ReadFile(imagePath)
	if err != nil {
		return vqaExecution{}, err
	}
	image, err := vqaserve.ImageContract.ContentBytes(rawImg)
	if err != nil {
		return vqaExecution{}, err
	}
	var execution vqaExecution
	runtime := vqaRuntimeOf(ctx)
	answer, result, err := vqaserve.RunProgram(
		capabilityruntime.FreshRun(ctx), store, modelID, program, "recipe/vqa/"+strings.ToLower(tag), image, question,
		func(image []byte, question string) (vqaserve.Prepared, error) {
			prepared, prepareErr := runtime.prepare(l.modelDir, image, question)
			if prepareErr == nil {
				l.Log(fmt.Sprintf("RECIPE serve %s PROCESSOR image=%s grid=[%d,%d,%d] promptLen=%d imageTokens=%d question=%q",
					tag, filepath.Base(imagePath), prepared.GridT, prepared.GridH, prepared.GridW,
					len(prepared.InputIDs), len(prepared.Positions), question))
			}
			return prepared, prepareErr
		},
		func(executeContext context.Context, prepared vqaserve.Prepared) (string, error) {
			result, text, answerErr := runtime.answer(executeContext, l.modelDir, prepared, vqaserve.Policy().DecodeMaxSteps, l.Log)
			if answerErr != nil {
				return "", answerErr
			}
			execution.result, execution.chain = result, result.Generated
			return text, nil
		},
	)
	if err != nil {
		return vqaExecution{}, err
	}
	execution.text, execution.walls = answer, result.NodeWalls
	l.Log(fmt.Sprintf("RECIPE serve %s chain=%v", tag, execution.chain))
	l.Log(fmt.Sprintf("RECIPE serve %s TEXT %q", tag, execution.text))
	l.Log(fmt.Sprintf("RECIPE serve %s MEASURE e2e=%s decode=%s (%d steps, %.3f ms/token)",
		tag, execution.result.E2EWall.Round(time.Millisecond), execution.result.DecodeWall.Round(time.Millisecond),
		execution.result.Steps, float64(execution.result.DecodeWall.Microseconds())/1000.0/float64(max(execution.result.Steps, 1))))
	return execution, nil
}

func validateCanonicalVQA(l *campaignContext, execution vqaExecution, tag string) error {
	dg, err := loadGoldenJSON[decodeStepsGolden](l.fixturesDir, "rxbrain_vqa_decode_steps_golden.json")
	if err != nil {
		return err
	}
	if len(execution.chain) < len(dg.GeneratedTokens) {
		return fmt.Errorf("recipe serve chain len %d < golden prefix %d", len(execution.chain), len(dg.GeneratedTokens))
	}
	if err := requireIntSliceEqual("recipe serve golden-prefix chain", execution.chain[:len(dg.GeneratedTokens)], dg.GeneratedTokens); err != nil {
		return err
	}
	const wantPrefix = "The stovetop holds a metal pot on the left burner"
	if !strings.HasPrefix(execution.text, wantPrefix) {
		return fmt.Errorf("recipe serve answer %q does not start with %q", execution.text, wantPrefix)
	}
	l.Log(fmt.Sprintf("RECIPE serve %s EXACT golden-prefix (%d tokens) + phrase; full answer %d tokens, first=%d e2e=%s",
		tag, len(dg.GeneratedTokens), len(execution.chain), execution.chain[0], execution.result.E2EWall.Round(time.Millisecond)))
	return nil
}
