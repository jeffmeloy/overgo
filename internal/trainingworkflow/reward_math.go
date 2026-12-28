package trainingworkflow

import (
	"context"
	"errors"
	"path/filepath"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/dataset"
	"overgo/internal/evaluation"
	"overgo/internal/overgodb"
)

const MathSource = "DAPO-Math-17k"

type MathReport struct {
	Dataset, Policy, Suites artifact.ID
	HeldMathCases           uint64
	Census                  evaluation.MathCensus
	Seed                    int64
	Sample                  []string
	Base                    *MathReading `json:",omitempty"`
}

func (s SessionAuthority) admitMath(p evaluation.MathProblem) (bool, error) {
	if err := checkMarkers([]byte(p.Problem)); err != nil {
		return false, err
	}
	question, err := TextItem(p.ID, p.Problem)
	if err != nil {
		return false, err
	}
	prompt, err := TextItem(p.ID+"/prompt", p.Prompt)
	if err != nil {
		return false, err
	}
	shared, err := s.CheckInputs([]TrainingItem{question, prompt}, nil)
	if shared > 0 {
		return false, nil
	}
	return err == nil, err
}

// MathBase selects from all eligible questions before any model is opened.
// Its sample is identified by the source, policy, seed and ordered problem IDs.
func MathBase(ctx context.Context, store *overgodb.Store, source artifact.ID, model string) (MathReport, error) {
	use, err := loadInputUse(ctx, store, source)
	if err != nil {
		return MathReport{}, err
	}
	report := MathReport{Dataset: source, Policy: use.policy, Suites: use.references.Suites, Seed: 20261228}
	head := store.ReadAtHead()
	report.HeldMathCases, err = evaluation.HeldMathCases(ctx, head, report.Suites)
	if err != nil {
		return MathReport{}, err
	}
	dir, err := dataset.VerifiedDirectory(ctx, head, MathSource, source)
	if err != nil {
		return MathReport{}, err
	}
	session := SessionAuthority{use: use}
	counts, problems, err := evaluation.ReadMathPool(ctx, filepath.Join(dir, "data", "dapo-math-17k.parquet"), report.Seed, session.admitMath)
	if err != nil {
		return MathReport{}, err
	}
	report.Census = counts
	if len(problems) == 0 {
		return report, errors.New("training input: no eligible math problems")
	}
	problems = problems[:min(32, len(problems))]
	for _, p := range problems {
		report.Sample = append(report.Sample, p.ID)
	}
	if model != "" {
		report.Base, err = readMath(ctx, store, model, report.Seed, problems)
	}
	return report, err
}

type MathReading struct {
	Model                   artifact.ID
	Code                    string
	Draws, Passed, Replayed int
	ReplayedTokens          uint64
	PassShare               float64
	Trace                   RewardTrace
	Groups                  []MathGroup
}

type MathGroup struct {
	Identity artifact.ID
	evaluation.MathDraws
}

// Draw from the GGUF's declared chat template and unmodified distribution.
// Load no optimizer or training weights. The caller bounds total wall time.
// 32 problems x 4 draws x the MATH suite's 512-token limit caps completion
// work at 65,536 tokens, including answers recovered from the store.
func readMath(ctx context.Context, store *overgodb.Store, model string, seed int64, problems []evaluation.MathProblem) (_ *MathReading, err error) {
	if !isGGUFModelInput(model) {
		return nil, errors.New("math base reading requires a GGUF")
	}
	code, err := executableCodeCommit(ctx)
	if err != nil {
		return nil, err
	}
	base, err := identifyModel(model)
	if err != nil {
		return nil, err
	}
	tokens, err := loadTrainableTokenizerFor(model, true)
	if err != nil {
		return nil, err
	}
	if !tokens.ended {
		return nil, errors.New("math base tokenizer lacks end tokens")
	}
	sampler := rewardSampler{tokens: tokens, session: denseSession{ctx: ctx, inputDirectory: model, request: Request{Repository: store, Observations: store}}}
	defer func() { err = errors.Join(err, sampler.release()) }()
	rewards := RewardSampling{Code: code, Seed: seed, Draws: 4, Protocol: evaluation.InstructionProtocol{Template: "chat-template", Window: 4096, MaxTokens: 512}}
	result := &MathReading{Model: base, Code: code}
	for _, p := range problems {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		start := phaseClock()
		group, answers, err := sampler.draw(rewards, p.ID, p.Prompt, int(rewards.Protocol.MaxTokens), base, base)
		if err != nil {
			return nil, err
		}
		draw := phaseClock() - start
		id, err := group.Identity()
		if err != nil {
			return nil, err
		}
		start = phaseClock()
		scores := p.Score(answers)
		result.record(id, scores, draw, phaseClock()-start)
	}
	return result, nil
}

func (r *MathReading) record(id artifact.ID, scores evaluation.MathDraws, draw, score time.Duration) {
	cost := RewardGroupCost{Position: uint64(len(r.Groups) + 1), Draw: draw, Score: score, Mixed: scores.Mixed(), Skipped: !scores.Mixed(), Tokens: scores.Tokens}
	r.Trace.observe(cost)
	r.Trace.Generation += cost.Draw
	r.Trace.Scoring += cost.Score
	r.Trace.Truncated += scores.Truncated
	r.Groups = append(r.Groups, MathGroup{id, scores})
	r.Draws += len(scores.Seeds)
	r.Passed += scores.Passed
	r.Replayed += scores.Replayed
	r.ReplayedTokens += scores.ReplayedTokens
	r.PassShare = float64(r.Passed) / float64(r.Draws)
}
