package main

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"sync"
	"time"

	"overgo/internal/inference"
	"overgo/internal/modelapi"
	"overgo/internal/modelrecipe"
	"overgo/internal/runrecord"
	"overgo/internal/tokenizer"
)

// panelAttempts gives each attempt its original position. An error belongs
// to that position alone and cannot cancel another attempt.
func panelAttempts(start, end, width int, run func(int) error) []error {
	results := make([]error, end-start)
	slots := make(chan struct{}, min(max(width, 1), len(results)))
	var workers sync.WaitGroup
	for i := start; i < end; i++ {
		slots <- struct{}{}
		workers.Go(func() {
			defer func() { <-slots }()
			results[i-start] = run(i)
		})
	}
	workers.Wait()
	return results
}

// A screen decides whether the next attempt may start from the preceding
// result, its cost and (for an editor) its audit. Only independent cases
// can share a claim.
func (plan searchPlan) panelWidth(ctx context.Context, r *inference.Runner, worker modelrecipe.ProgramIdentity) (int, error) {
	if plan.screen != nil {
		return 1, nil
	}
	device, err := r.DeviceUUID(ctx)
	if err != nil {
		return 0, err
	}
	env, err := runrecord.CurrentEnvironment(device, "cuda")
	if err != nil {
		return 0, err
	}
	return r.RuntimePolicy().RepairPanelWidth(worker, env.ID)
}

func panelBatch(width int) modelapi.ContinuousGeneratorOptions {
	return modelapi.ContinuousGeneratorOptions{MaxSequences: width, PackCellRows: true}
}

func panelOptions(ids []tokenizer.TokenID, limit int) modelapi.GenerateOptions {
	// The sequential panel reads whole prompts. Splitting at the shared
	// tool preamble changed six of twelve outputs on 0878c914c. Admit
	// only exact hits, regardless of which requests arrive together.
	return modelapi.GenerateOptions{PromptTokenIDs: ids, MaxNewTokens: limit,
		CachePrompt: true, MinCacheReuse: len(ids), PlainDecode: true, DeviceGreedy: true}
}

func panelReply(r *inference.Runner, protocol presenceProtocol, width int) (repairReply, func() error, error) {
	if width == 1 {
		return func(ctx context.Context, offered []modelapi.ChatTool, q repairRequest) (repairTurn, error) {
			return nativeRepairTurn(ctx, r, offered, q, protocol)
		}, func() error { return nil }, nil
	}
	generator, err := r.NewContinuousGenerator(panelBatch(width))
	if err != nil {
		return nil, nil, err
	}
	reply := func(ctx context.Context, tools []modelapi.ChatTool, q repairRequest) (repairTurn, error) {
		// Leave overflow handling to the pinned worker. It owns the order in
		// which to evict excerpts, past exchanges and oversized proposals.
		messages := q.messages()
		prompt, err := r.FormatChatWithOptions(messages, modelapi.ChatFormatOptions{Tools: tools, AddGenerationPrompt: true})
		if err != nil {
			return repairTurn{}, err
		}
		ids, err := r.TokenizeText(prompt, true, true)
		if err != nil {
			return repairTurn{}, err
		}
		if len(ids) > protocol.inputLimit() {
			return nativeRepairTurn(ctx, r, tools, q, protocol)
		}
		stream, err := r.NewChatOutputStreamForPrompt(prompt, ids, tools)
		if err != nil {
			return repairTurn{}, err
		}
		var read modelapi.PromptEvaluation
		var malformed error
		started := time.Now()
		opts := panelOptions(ids, min(protocol.Output, protocol.Context-len(ids)))
		opts.TokenEventDecoder = stream.(modelapi.ChatOutputTokenDecoder).TokenEventDecoder()
		opts.OnPromptEvaluated = func(e modelapi.PromptEvaluation) { read = e }
		// A malformed tool call ends this turn. Keep the offending token.
		opts.ShouldStop = func(e modelapi.TokenEvent) bool { _, malformed = stream.Accept(e.Piece); return malformed != nil }
		tokens, _, err := generator.Generate(ctx, prompt, opts)
		turn := repairTurn{Generation: time.Since(started), window: messages, PromptTokens: len(ids), OutputTokens: max(0, len(tokens)-len(ids))}
		// A cancelled caller can return while the scheduler is still in a callback.
		if err != nil {
			return turn, err
		}
		turn.CachedTokens, turn.Prefill = read.Cached, read.Duration
		if malformed == nil {
			turn.Reply, malformed = stream.Finish()
		}
		if malformed != nil {
			turn.Result = "malformed tool call"
		}
		return turn, nil
	}
	return reply, generator.(io.Closer).Close, nil
}

func (p *presenceReading) finishThrough(end int) {
	p.ClaimEnd = 0
	p.Verdict = "checkpoint"
	if end == len(p.Attempts) {
		p.Verdict = p.Protocol.zeroVerdict()
		if p.Solved > 0 {
			p.Verdict = "presence only"
		}
	}
}

// charge measures the entire process tree, including children. Keep that
// charge on the attempt when it ran alone. For overlapping attempts count
// the CPU once, separately from each attempt's own elapsed time.
func (p *presenceReading) chargePanel(first, next, width int, solve func(int) error) (results []error, err error) {
	if next-first == 1 {
		return []error{p.Attempts[first].charge(func() error { return solve(first) })}, nil
	}
	var group presenceAttempt
	err = group.charge(func() error {
		results = panelAttempts(first, next, width, func(i int) error {
			started := time.Now()
			err := solve(i)
			p.Attempts[i].Wall += time.Since(started)
			return err
		})
		return nil
	})
	p.ParallelCPU += group.CPU
	return results, err
}

// Each publication claims a bounded group before any of its workers start.
// If a worker fails, keep the claim through every subsequent independent
// group. Only an explicit forfeit can retire holes in the recorded results.
func (p *presenceReading) runPanel(ctx context.Context, start, end, width int, screen *adviceScreen, elapsed func() time.Duration, publish func(context.Context) error, solve func(int) error) error {
	if width < 1 || width > 1 && screen != nil {
		return errors.New("invalid width for repair panel")
	}
	var failures error
	for first := start; first < end && p.Stopped == ""; {
		if err := ctx.Err(); err != nil {
			return errors.Join(failures, err)
		}
		p.CardWall = elapsed()
		if screen != nil {
			if p.Stopped = screen.stop(*p, first); p.Stopped != "" {
				p.Verdict = "stopped"
				return publish(ctx)
			}
		}
		next := first + min(width, end-first)
		p.Verdict = "in flight"
		if width > 1 {
			p.ClaimEnd = next
		}
		if p.Protocol.Shown != "" {
			// These attempts share one interval of card time.
			p.CardWall += p.Protocol.Wall
		}
		if err := publish(ctx); err != nil {
			return errors.Join(failures, err)
		}
		reserved := p.CardWall
		results, err := p.chargePanel(first, next, width, solve)
		if err != nil {
			return errors.Join(failures, err)
		}
		for j, err := range results {
			i := first + j
			a := &p.Attempts[i]
			if err != nil {
				// Even a charge failure after verification belongs to this
				// claim. Forfeiting it cannot consume its successor.
				a.Outcome = ""
				failures = errors.Join(failures, fmt.Errorf("worker %d: %w", i+1, err))
			} else if a.Outcome == "verified" {
				p.Solved++
			}
		}
		p.CardWall = elapsed()
		if failures == nil {
			p.finishThrough(next)
		} else if screen != nil {
			p.CardWall = max(p.CardWall, reserved)
		}
		if err := publish(context.WithoutCancel(ctx)); err != nil {
			return errors.Join(failures, err)
		}
		for i := first; i < next; i++ {
			a := p.Attempts[i]
			if a.Outcome != "" {
				fmt.Fprintf(os.Stderr, "worker %d/%d %s in %v\n", i+1, len(p.Attempts), a.Outcome, a.Wall)
			}
		}
		if width == 1 && failures != nil || p.pendingAudit() {
			break
		}
		first = next
	}
	return failures
}
