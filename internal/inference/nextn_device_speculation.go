package inference

import (
	"context"
	"errors"
	"slices"
	"strings"
	"time"

	"overgo/internal/cuda/executor"
	"overgo/internal/modelapi"
	"overgo/internal/tensor"
	"overgo/internal/tensor/reference"
	"overgo/internal/tokenizer"
)

// deviceSpeculationDraftTokens: NextN self-drafting depth per verify span.
// Audited on the 27B across draft depths two, three, and four: three wins
// on both a predictable-text regime (28.5 tokens per second, 74-78 percent
// chain acceptance) and open-ended prose (17.2, about 40 percent); two
// under-drafts and four over-pays for decayed tail acceptance: it trades a
// deeper chain's accepted drafts against its decayed tail's verify.
const deviceSpeculationDraftTokens = 3

// hyperDraftTokens: a hyper-connection draft layer's depth per verify span.
// On Flash-Next's short chat a draft from a fresh session holds 63 percent
// at depth one and 43 and 27 percent at depths two and three, so deeper
// spans pay more in verify and draft time than their accepted tokens return:
// it trades a span's accepted drafts against its verify and draft time. The
// window step's chained drafts replace it.
const hyperDraftTokens = 1

// speculationDraftTokens is the depth the runner's draft program drafts per verify span.
func (r *Runner) speculationDraftTokens() int {
	if r.hyperDraft != nil {
		return hyperDraftTokens
	}
	return deviceSpeculationDraftTokens
}

// q8InputSpanColumnsWindow mirrors the executor's q8-input span-column
// window: a verify span longer than this falls off the single-weight-read
// kernels, so drafting is gated to keep spans inside it.
const q8InputSpanColumnsWindow = 8

// deviceSpeculationReady reports whether raw-greedy device generation can
// ride NextN speculation: a complete single-head draft catalog in the same
// model or an attached hyper-connection draft layer, device-resident
// weights, and no context shifting (spans append monotonically).
func (r *Runner) deviceSpeculationReady(options modelapi.GenerateOptions) bool {
	if r == nil || !options.SpeculativeDecode || options.ContextShift ||
		!r.hasPreloadedWeights() {
		return false
	}
	if r.hyperDraft != nil {
		return true
	}
	_, catalog, ok := r.lookupSingleHeadMTP()
	return ok && !catalog.MTPOnly
}

// SpeculativeDraftTokens declares the tokens each speculative verify span
// drafts under raw-greedy device decoding, or zero when the model has no
// draft head this runner drafts from or its weights are not device-resident;
// a round runner's are its window's drafts beside the pending token.
func (r *Runner) SpeculativeDraftTokens() int {
	if r.card.strataRound {
		return r.strataWindowCapacity() - 1
	}
	if !r.deviceSpeculationReady(modelapi.GenerateOptions{SpeculativeDecode: true}) {
		return 0
	}
	return r.speculationDraftTokens()
}

// SpeculatesByDefault reports whether the runner's raw-greedy device decoding speculates unless a request decodes
// plainly: a draft the runner was opened with - its draft layer, or the round's drafter - or its model's own next-token
// layer (ownDraftLayer).
func (r *Runner) SpeculatesByDefault() bool {
	return (r.hyperDraft != nil || r.card.strataRound || r.ownDraftLayer()) && r.SpeculativeDraftTokens() > 0
}

// ownDraftLayer reports whether the runner drafts through its model's own next-token layer, one its file carries (an
// appended next-token layer, nextn_predict_layers, or a single-head MTP catalog), its weights on the card, unless its
// drafts were refused (JudgeOwnDrafts): Qwen3.8-27B's drafted windows, their K-quant products read once a window,
// decode a predictable list at 68 to 72 tok/s and prose at 45 to 46 against 37.7 plainly, the answers byte for byte the
// plain ones.
func (r *Runner) ownDraftLayer() bool {
	return r.hyperDraft == nil && !r.card.strataRound && !r.ownDraftsRefused.Load() &&
		r.deviceSpeculationReady(modelapi.GenerateOptions{SpeculativeDecode: true})
}

// ownDraftProbe is the text a runner opened to judge its own next-token layer (OpenOptions.JudgeOwnDrafts) decodes at
// open, and ownDraftProbeTokens the tokens each of its two decodings returns: past its first step or window, several
// windows.
const (
	ownDraftProbe       = "The capital of France is"
	ownDraftProbeTokens = 16
)

// JudgeOwnDrafts decodes ownDraftProbe plainly and then drafted through the model's own next-token layer, greedy on the
// card, and refuses the layer's drafting by default where its tokens come slower than plain decoding's. A window's cost
// against a plain step is the model's: Qwen3.8-27B's trunk dominates a window, which costs about a plain step, and the
// probe decodes at 42 to 54 tok/s drafted against 37 plainly; Qwen3.5-4B's four-token verify costs about two plain steps
// beside its three 2 ms draft steps, so keeping half its drafts it decodes at about 57 tok/s drafted against 95
// plainly. Each decoding's first use of the card is the open's, not a request's: 0.64 s of the 4B's load and 1.0 s of
// the 27B's, its first request's first output 133 ms sooner on the 4B and 99 ms on the 27B. A refusal's open ends with
// a third, plain decoding (judgeOwnDraftsBy). Where recorded holds the verdict a judgement on this model, build and
// card reached (true where drafting was refused), as a restore's load holds its first load's (readyCard), it decodes
// the probe once in the mode the verdict serves, which keeps the first use of the card the load's, and probes nothing. It reports
// whether drafting is refused and whether this call judged it; a model without its own layer is neither.
func (r *Runner) JudgeOwnDrafts(ctx context.Context, recorded *bool) (refused, judged bool, err error) {
	if !r.ownDraftLayer() {
		return false, false, nil
	}
	return r.judgeOwnDraftsBy(recorded, func(held heldRunner, plain bool) (float64, bool, error) { return held.probeDecodeRate(ctx, plain) })
}

// holdForProbes holds the runner for the open's trial decodes with its route accounting suspended (BeginExpertProbe),
// and its release gives both back: no request may run with route accounting suspended, even between probes.
func (r *Runner) holdForProbes() (heldRunner, func(), error) {
	held, err := r.lockOpen()
	if err != nil {
		return heldRunner{}, nil, err
	}
	resume := func() {}
	if held.rawWeights.HasExpertResidency() {
		resume = held.rawWeights.BeginExpertProbe()
	}
	return held, func() {
		resume()
		r.mu.Unlock()
	}, nil
}

// heldReadyTokens is the tokens each of a held runner's readiness decodes returns (readyHeldDecode): the prompt
// read's and one decode step's, whose run makes the decode's allocations.
const heldReadyTokens = 2

// readyHeldDecode makes at a held runner's load what its first request otherwise made after its prompt read - the
// decode's arena, graph room, doorbell and live state - for each way a request's tokens are chosen, the card's argmax
// and the host's from the rows read back, so their reservations move the held experts before any request runs: a
// request then reads its prompt and decodes under one placement, as every later request of its prompt does. Flash-Next's
// first request had read its prompt under one placement and decoded under another, choosing " box" where the next,
// under one placement throughout, chose " fridge" (flash-next-agreement). It decodes the open's probe text
// (ownDraftProbe) with route accounting suspended, as the open's other trial decodes do.
func (r *Runner) readyHeldDecode(ctx context.Context) error {
	held, release, err := r.holdForProbes()
	if err != nil {
		return err
	}
	defer release()
	if !held.rawWeights.HasExpertResidency() {
		return nil
	}
	for _, card := range []bool{true, false} {
		options := modelapi.GenerateOptions{MaxNewTokens: heldReadyTokens, DeviceGreedy: card, ContinueAfterEOG: true, PlainDecode: true}
		if !card {
			// A callback without DeviceGreedy reads the rows back (deviceGreedyOn).
			options.OnToken = func(modelapi.TokenEvent) error { return nil }
		}
		if err := normalizeGenerateOptions(&options, r.runtimePolicy.Serving.Limits.StopSequences); err != nil {
			return err
		}
		if _, _, err := held.generateHeld(ctx, ownDraftProbe, options, nil, nil); err != nil {
			return err
		}
	}
	return nil
}

// errDraftProbeRelease: a judgement could not give back what its probes made (releaseDraftProbe).
var errDraftProbeRelease = errors.New("inference: a judgement could not give back its probe")

// judgeOwnDraftsBy is JudgeOwnDrafts with probe, a decode of the probe text plainly or drafted (judgeDrafts).
//   - a judgement gives back what its plain probe made (releaseDraftProbe) before its drafted probe decodes, so the
//     drafted probe starts from what an open given a recorded verdict to draft starts from and the open's recorded
//     maximum is the drafted probe's: Qwen3.8-27B's first open had read 235 MB above every later one
//   - a judgement that refuses drafting gives back what its probes made and decodes the probe plainly once more, as an
//     open given the recorded refusal decodes it, so the runner holds what that open holds whatever an earlier open
//     recorded: Qwen3.5-4B's drafted probe had left about 149 MB in 9 allocations for the runner's life, its first open
//     reading 9905024640 bytes at a 4096-token request's peak and every later one 9762234880
//   - a judgement that keeps drafting keeps its drafted probe's state, through which its first request drafts
func (r *Runner) judgeOwnDraftsBy(recorded *bool, decode func(heldRunner, bool) (float64, bool, error)) (refused, judged bool, err error) {
	held, release, err := r.holdForProbes()
	if err != nil {
		return false, false, err
	}
	defer release()
	loaded, err := held.peakBytes()
	if err != nil {
		return false, false, err
	}
	probe := func(plain bool) (float64, bool, error) { return decode(held, plain) }
	judge := probe
	if recorded == nil {
		judge = func(plain bool) (float64, bool, error) {
			if !plain {
				if err := held.releaseDraftProbe(loaded); err != nil {
					return 0, false, errors.Join(errDraftProbeRelease, err)
				}
			}
			return probe(plain)
		}
	}
	refused, judged, err = judgeDrafts(recorded, judge)
	if !refused {
		return refused, judged, err
	}
	r.ownDraftsRefused.Store(true)
	if !judged {
		return refused, judged, err
	}
	if err = held.releaseDraftProbe(loaded); err != nil {
		return refused, judged, errors.Join(errDraftProbeRelease, err)
	}
	_, _, err = probe(true)
	return refused, judged, err
}

// releaseDraftProbe gives back what a judgement's probes made the runner hold: the drafted probe's speculation
// (stopSpeculatingLocked) and what both probes' runs left the executor, its arena, staging and idle buffers
// (ReleaseStageMemory); the compiled programs stay. It runs whatever ctx says, as every release does. The worker's
// recorded maximum goes with them: a probe's is no part of what the open holds, and an open that judged read 149 MB
// (Qwen3.5-4B) or 235 MB (Qwen3.8-27B) above every later one for it (SQA-1022). It falls to what the runner
// holds now (ResetPeakBytes) unless the load before the probes reached higher than that, loaded, which stays.
func (r heldRunner) releaseDraftProbe(loaded uint64) error {
	err := errors.Join(r.stopSpeculatingLocked(), r.cuda.ReleaseStageMemory())
	if err != nil || r.worker == nil {
		return err
	}
	held, err := r.worker.MemoryStats()
	if err != nil || loaded > held.CurrentBytes {
		return err
	}
	_, err = r.worker.ResetPeakBytes()
	return err
}

// peakBytes is the worker's recorded maximum, none where the runner has no card.
func (r heldRunner) peakBytes() (uint64, error) {
	if r.worker == nil {
		return 0, nil
	}
	stats, err := r.worker.MemoryStats()
	return stats.PeakBytes, err
}

// judgeDrafts reaches the verdict on a model's own drafting from probe, a decode of the probe text plainly or drafted
// returning its rate and whether a window drafted: a recorded verdict decodes once in the mode it serves; none, both
// modes, drafting refused where its tokens came slower.
func judgeDrafts(recorded *bool, probe func(plain bool) (float64, bool, error)) (refused, judged bool, err error) {
	if recorded != nil {
		_, _, err = probe(*recorded)
		return *recorded, false, err
	}
	plain, _, err := probe(true)
	if err != nil {
		return false, false, err
	}
	drafted, windowed, err := probe(false)
	return err == nil && windowed && drafted < plain, err == nil, err
}

// probeDecodeRate decodes ownDraftProbe greedily on the card, plainly or drafted, and returns its tokens a second past
// its first step, or past its first drafted window, and whether a window drafted.
func (r heldRunner) probeDecodeRate(ctx context.Context, plain bool) (float64, bool, error) {
	var times []time.Time
	// The rate is timed from the token at from and counts the tokens after it: the first step's, the prompt's before
	// it, or the last the first drafted window emits.
	from, windowed := 1, false
	options := modelapi.GenerateOptions{
		MaxNewTokens: ownDraftProbeTokens, DeviceGreedy: true, ContinueAfterEOG: true,
		PlainDecode: plain, SpeculativeDecode: !plain,
		OnToken: func(modelapi.TokenEvent) error {
			times = append(times, time.Now())
			return nil
		},
		OnDraftSpan: func(_, accepted int) {
			if !windowed {
				from, windowed = len(times)+accepted, true
			}
		},
	}
	if err := normalizeGenerateOptions(&options, r.runtimePolicy.Serving.Limits.StopSequences); err != nil {
		return 0, false, err
	}
	if _, _, err := r.generateHeld(ctx, ownDraftProbe, options, nil, nil); err != nil {
		return 0, false, err
	}
	last := len(times) - 1
	if last <= from {
		return 0, false, nil
	}
	return float64(last-from) / times[last].Sub(times[from]).Seconds(), windowed, nil
}

func greedyTokenID(logits []float32) tokenizer.TokenID {
	best := 0
	for index, value := range logits {
		if value > logits[best] {
			best = index
		}
	}
	return tokenizer.TokenID(best)
}

// newDeviceMTPSessionLocked seeds a draft session from a device span hidden
// row: the trunk lives in a device KV cache, so the session carries only the
// pending hidden and its absolute position. The session is the window loop's
// own, made and read within one request and never saved, so it binds no model
// signature: sessionModelSignature reads each tensor's edges, which a model
// served from its own files converts whole (0.75 s of Qwen3.5-4B's first window).
func (r *Runner) newDeviceMTPSessionLocked(
	hidden reference.Value,
	position uint32,
) (*MTPSession, error) {
	session := &MTPSession{
		PendingHidden: hidden, MTPStart: position, Position: position,
	}
	if r.hyperDraft != nil {
		// A hyper draft's cell sits at its streams' position, one before the token they selected; the draft step checks the streams.
		if position == 0 {
			return nil, errors.New("inference: hyper-connection draft seed has no position")
		}
		session.MTPStart, session.Position = position-1, position-1
	} else if _, _, err := r.mtpProgram(session); err != nil {
		return nil, err
	}
	return session, nil
}

// draftDeviceTokenLocked runs one draft step through whichever draft program
// the runner holds and returns its greedy token.
func (r heldRunner) draftDeviceTokenLocked(
	ctx context.Context,
	tokenID tokenizer.TokenID,
	session *MTPSession,
) (tokenizer.TokenID, *MTPSession, error) {
	if r.hyperDraft != nil {
		return r.advanceHyperDraftLocked(ctx, tokenID, session)
	}
	logits, next, err := r.advanceMTPLocked(ctx, tokenID, session)
	if err != nil {
		return 0, nil, err
	}
	return greedyTokenID(logits.Data), next, nil
}

// draftNextNLocked starts a fresh chain at the last kept hidden row and feeds each guess back to the draft head.
func (r heldRunner) draftNextNLocked(
	ctx context.Context, hidden reference.Value, position uint32, token tokenizer.TokenID, drafts []tokenizer.TokenID,
) error {
	session, err := r.newDeviceMTPSessionLocked(hidden, position)
	if err != nil {
		return err
	}
	for i := range drafts {
		token, session, err = r.draftDeviceTokenLocked(ctx, token, session)
		if err != nil {
			return err
		}
		drafts[i] = token
	}
	return nil
}

// spanHiddenRow extracts one pre-output-norm hidden column from a span
// append as a draft-session seed.
func spanHiddenRow(hidden reference.Value, width uint64, row int) (reference.Value, error) {
	start := uint64(row) * width
	if len(hidden.Data) < int(start+width) {
		return reference.Value{}, errors.New("inference: span hidden row is out of range")
	}
	data := make([]float32, width)
	copy(data, hidden.Data[start:start+width])
	return reference.Value{Shape: tensor.MustShape(width, 1), Data: data}, nil
}

// generateDeviceSpeculative: the NextN MTP generation loop. Each round
// drafts up to speculationDraftTokens successors with the draft head,
// then verifies the pending emitted tokens plus the draft in ONE device span
// forward — one trunk weight read that commits acceptedTokens+1 emissions.
// The boundary cache is the recurrent-state checkpoint: a fully accepted
// span becomes the next boundary, a rejected suffix is rolled back by
// releasing the span cache and re-spanning from the boundary.
//   - a lazy grammar awaiting its trigger takes each token, and the loop ends at the token that triggers it, the
//     cache it answers then holding every id before the ones still pending; sampled reports that ending, after which
//     the grammar chooses the tokens
//   - a sampled request (drawing) verifies by Strata's rule (src/core/verify.cpp run, sampler.cu): the window's rows
//     publish their logits and are drawn in order after the window, each at its own position, and a draft is kept while
//     it equals its row's draw; the first row that differs gives the correction, and no row past it is drawn, so the
//     sampler moves as plain sampling moves and a seed gives the text plain decoding gives
func (r heldRunner) generateDeviceSpeculative(
	ctx context.Context,
	ids []tokenizer.TokenID,
	prefill *deviceKVCache,
	options modelapi.GenerateOptions,
	drawing bool,
) (_ []tokenizer.TokenID, _ *deviceKVCache, sampled bool, _ string, _ error) {
	var generatedText strings.Builder
	emitted := 0
	stopped, ended, triggered := false, false, false
	lazy := options.Sampler.GreedyUntilTrigger()
	deliver := func(event modelapi.TokenEvent) error {
		event.Index = emitted
		ids = append(ids, event.ID)
		emitted++
		stop, err := r.deliverGenerationToken(&event, options, &generatedText)
		if err != nil {
			return err
		}
		ended = stop || emitted >= options.MaxNewTokens
		stopped = ended || triggered
		return nil
	}
	// A verified span can deliver several tokens without another device
	// call. Honor cancellation before advancing the grammar or sampler.
	emit := func(id tokenizer.TokenID) error {
		if err := ctx.Err(); err != nil {
			return err
		}
		if lazy {
			if err := options.Sampler.AcceptToken(int(id)); err != nil {
				return err
			}
			triggered = !options.Sampler.GreedyUntilTrigger()
		}
		return deliver(modelapi.TokenEvent{ID: id})
	}
	// draw samples a row, its logits or the card's top K of them, after the ids emitted so far, at the position of the
	// last: the sampler's draw is keyed by it.
	draw := func(logits []float32, candidates []LogitCandidate) (modelapi.TokenEvent, error) {
		if err := ctx.Err(); err != nil {
			return modelapi.TokenEvent{}, err
		}
		if forced, ok := options.ForcedReasoningToken(); ok {
			return modelapi.TokenEvent{ID: forced, Logits: logits}, nil
		}
		return r.sampleGenerationRow(logits, candidates, ids, options)
	}
	boundary := prefill
	first := boundary.Selected
	if drawing {
		event, err := draw(boundary.Logits, boundary.Candidates)
		if err == nil {
			err = deliver(event)
		}
		if err != nil {
			return ids, boundary, false, "", err
		}
		first = event.ID
	} else if err := emit(first); err != nil {
		return ids, boundary, false, "", err
	}
	pending := []tokenizer.TokenID{first}
	// A QSA runner's windows read its sequence's live state, into which the prompt read's state moves first.
	if r.windowsDecode() {
		live, err := r.liveDeviceCache(ctx, boundary)
		if err != nil {
			return ids, boundary, false, "", err
		}
		if live != boundary && !r.ownsDevicePromptCache(boundary) {
			if err := boundary.Release(); err != nil {
				return ids, boundary, false, "", errors.Join(err, live.Release())
			}
		}
		boundary = live
	}
	maxDepth := r.speculationDraftTokens()
	width := uint64(r.spec.EmbeddingLength)
	if r.hyperDraft != nil {
		width = r.hyperDraftWidth()
	}
	var seedHidden reference.Value
	var seedPosition uint32
	haveSeed := false
	// A hyper draft's round reads the last span's kept rows, each with the token after it, into its history (seedRows
	// from the row at seedStart, seedTokens their next tokens), and drafts from the last.
	var seedRows reference.Value
	var seedTokens []tokenizer.TokenID
	var seedStart uint32
	if prompt := r.hyperDraft.promptRead(); prompt != nil && prompt.position+1 == boundary.Tokens {
		// The prompt's cells are in the history: the first round writes its last row's, with the token it selected, and
		// drafts from it.
		seedRows, seedTokens, seedStart, haveSeed = prompt.last, []tokenizer.TokenID{boundary.Selected}, prompt.position, true
	} else if r.hyperDraft != nil {
		cells := min(options.MaxNewTokens, int(r.spec.ContextLength)) + int(q8InputSpanColumnsWindow) + 1
		if err := r.ensureHyperDraftHistory(ctx, uint32(cells)); err != nil {
			return ids, boundary, false, "", err
		}
	}
	// The source reads the seed left by the last verification. A device failure ends the request before the
	// deferred commit, even when the source produced no tokens.
	source := r.strataTestDrafts
	var draftErr error
	var offered [deviceSpeculationDraftTokens]tokenizer.TokenID
	if source == nil && r.hyperDraft != nil {
		source = func(_ []tokenizer.TokenID, _ int) []tokenizer.TokenID {
			offered[0], draftErr = r.draftHyperFromHistoryLocked(ctx, seedRows, seedTokens, seedStart)
			return offered[:1]
		}
	} else if source == nil {
		source = func(ids []tokenizer.TokenID, want int) []tokenizer.TokenID {
			draftErr = r.draftNextNLocked(ctx, seedHidden, seedPosition, ids[len(ids)-1], offered[:want])
			return offered[:want]
		}
	}
	// deferred is the last window's commit, which runs after the next draft.
	var deferred func() error
	for !stopped {
		depth := options.ReasoningDrafts(maxDepth)
		var drafts []tokenizer.TokenID
		// A long pending run means the last drafts were rejected past the
		// first; run a draft-less span to collapse it into a new boundary.
		// A one-draft round commits its checkpoint after every rejection,
		// so each span it verifies is two tokens long and replays one of
		// two frames a cache capacity.
		// A round drafts no more than the output and the context have left: its span emits the accepted drafts and
		// one token more and appends its pending tokens and drafts to the boundary, so the request ends where plain
		// decoding ends.
		room := min(depth, options.MaxNewTokens-emitted-1, int(r.spec.ContextLength)-int(boundary.Tokens)-len(pending))
		if haveSeed && room > 0 && len(pending)+depth <= int(q8InputSpanColumnsWindow) && (depth > 1 || len(pending) == 1) {
			drafts = source(ids, room)
			if draftErr != nil {
				return ids, boundary, false, "", draftErr
			}
		}
		if deferred != nil {
			if err := deferred(); err != nil {
				return ids, boundary, false, "", err
			}
			deferred = nil
		}
		spanTokens := append(append([]tokenizer.TokenID(nil), pending...), drafts...)
		// A window with drafts keeps its layers' state after its pending tokens and after each prefix of its drafts
		// but the whole, so a window that keeps part of them commits to it without reading them again.
		checkpoints := make([]uint32, len(drafts))
		for index := range checkpoints {
			checkpoints[index] = uint32(len(pending) + index)
		}
		// A window keeps every row in the head: greedy, each row's selection; sampled, each row's logits, or the card's top
		// K of them while the sampler cuts to the top K first (a tool request's, until its grammar triggers).
		spanMode, spanTopK := deviceOutputGreedySpan, uint32(0)
		if drawing {
			if spanMode, spanTopK = deviceOutputLogitsSpan, r.sampledTopK(options); spanTopK != 0 {
				spanMode = deviceOutputTopKSpan
			}
		}
		spanPlan, err := compileDeviceOutputPlan(spanMode, spanTopK, r.spec.VocabularySize)
		if err != nil {
			return ids, boundary, false, "", err
		}
		var span *deviceKVCache
		if r.windowsDecode() {
			// Strata's verifier: the window reads the live state where it sits; its commit keeps what it accepts.
			span, err = r.forwardDeviceWindowLocked(ctx, spanPlan, spanTokens, boundary)
		} else {
			var next []*deviceKVCache
			appended := deviceBatchAppend{Tokens: spanTokens, Past: boundary, Checkpoints: checkpoints}
			if next, err = r.forwardDeviceCachedBatchLocked(ctx, []deviceBatchAppend{appended}, spanPlan); err == nil {
				span = next[0]
			}
		}
		if err != nil {
			return ids, boundary, false, "", err
		}
		base := len(pending) - 1
		accepted := 0
		var correction tokenizer.TokenID
		if drawing {
			if len(span.SpanLogits)+len(span.SpanCandidates) != len(spanTokens) {
				return ids, boundary, false, "", errors.Join(errors.New("inference: span logits are incomplete"), span.Release())
			}
			// Each row is drawn after the ones before it, at its own position; a draft is kept while it equals its row's
			// draw, and the first row that differs, or the last, gives the correction.
			for row := base; !stopped; row++ {
				event, drawErr := draw(span.spanRow(row))
				if drawErr == nil {
					drawErr = deliver(event)
				}
				if drawErr != nil {
					return ids, boundary, false, "", errors.Join(drawErr, span.Release())
				}
				// A draw that triggers the grammar ends the window: the rows after it came down as their top K, which
				// the grammar now masks; the drawn token is the correction the next window reads.
				if spanTopK != 0 && r.sampledTopK(options) == 0 {
					correction = event.ID
					break
				}
				if offset := row - base; offset < len(drafts) && event.ID == drafts[offset] {
					accepted++
					continue
				}
				correction = event.ID
				break
			}
			if options.OnDraftSpan != nil && len(drafts) > 0 {
				options.OnDraftSpan(len(drafts), accepted)
			}
		} else {
			selections := span.SpanSelected
			if len(selections) != len(spanTokens) {
				releaseErr := span.Release()
				return ids, boundary, false, "", errors.Join(
					errors.New("inference: span selections are incomplete"), releaseErr,
				)
			}
			for accepted < len(drafts) && drafts[accepted] == selections[base+accepted] {
				accepted++
			}
			if options.OnDraftSpan != nil && len(drafts) > 0 {
				options.OnDraftSpan(len(drafts), accepted)
			}
			correction = selections[base+accepted]
			if forced, ok := options.ForcedReasoningToken(); ok {
				correction = forced
			}
			for index := 0; index < accepted && !stopped; index++ {
				if err := emit(drafts[index]); err != nil {
					return ids, boundary, false, "", errors.Join(err, span.Release())
				}
				if triggered && !ended {
					// The span keeps its state before the draft that triggered the grammar, which is all that is pending.
					accepted, correction = index, drafts[index]
				}
			}
			if !stopped {
				if err := emit(correction); err != nil {
					return ids, boundary, false, "", errors.Join(err, span.Release())
				}
			}
		}
		spanStart := span.Position - uint32(len(spanTokens))
		seedHidden, err = spanHiddenRow(span.SpanHidden, width, base+accepted)
		if err != nil {
			return ids, boundary, false, "", errors.Join(err, span.Release())
		}
		seedPosition = spanStart + uint32(base+accepted) + 1
		haveSeed = true
		if r.hyperDraft != nil {
			// The kept rows are the span's up to the correction's, each followed by the span's next token, the last by the
			// correction.
			kept := base + accepted + 1
			seedRows = reference.Value{Shape: tensor.MustShape(width, uint64(kept)), Data: slices.Clone(span.SpanHidden.Data[:uint64(kept)*width])}
			seedTokens = append(slices.Clone(spanTokens[1:kept]), correction)
			seedStart = spanStart
		}
		// A window whose drafts were all accepted is the next boundary; one that rejected a draft keeps the span at its
		// checkpoint after the pending tokens and the drafts accepted, so the correction is all that is pending.
		committed := accepted == len(drafts)
		if r.windowsDecode() {
			// verify.cpp commit: the window's pending token and accepted drafts advance the live state; a one-token
			// window advanced it itself.
			kept := len(pending) + accepted
			if len(spanTokens) > tensor.SingletonExtent {
				// The commit waits for the next draft, which reads only the window's rows and its own cache, so the
				// experts' advance runs behind the draft as before; the next window, or the request's end, runs it first.
				storage, pastTokens, tokens := boundary.storage, boundary.Tokens, len(spanTokens)
				deferred = func() error { return r.commitWindowLocked(ctx, storage, pastTokens, tokens, kept) }
			}
			if err := r.followNGramHistory(ctx, span, boundary, spanTokens[:kept]); err != nil {
				return ids, boundary, false, "", errors.Join(err, span.Release())
			}
			span.Tokens, span.Position = boundary.Tokens+uint32(kept), boundary.Position+uint32(kept)
			span.Selection = executor.DeviceValue{}
			committed = true
		} else if !committed && len(span.checkpoints) != 0 {
			kept := append(slices.Clone(pending), drafts[:accepted]...)
			if err := r.commitSpanCheckpoint(ctx, span, boundary, kept); err != nil {
				return ids, boundary, false, "", errors.Join(err, span.Release())
			}
			committed = true
		}
		if committed {
			previous := boundary
			boundary = span
			// A boundary the prompt cache holds stays its entry.
			if !r.ownsDevicePromptCache(previous) {
				if err := previous.Release(); err != nil {
					return ids, boundary, false, "", err
				}
			}
			pending = []tokenizer.TokenID{correction}
		} else {
			if err := span.Release(); err != nil {
				return ids, boundary, false, "", err
			}
			pending = append(append(pending, drafts[:accepted]...), correction)
		}
	}
	if deferred != nil {
		if err := deferred(); err != nil {
			return ids, boundary, false, "", err
		}
	}
	text, err := r.vocab.Decode(ids, false)
	if err != nil {
		return ids, boundary, false, "", err
	}
	return ids, boundary, triggered && !ended, text, nil
}
