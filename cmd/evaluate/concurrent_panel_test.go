package main

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/benchmarkrecord"
	"overgo/internal/benchmarkrecord/sequencebatch"
	"overgo/internal/inference"
	"overgo/internal/tensorstats"
	"overgo/internal/testcheck"
	"overgo/internal/tokenizer"
)

const panelRounds = 5

// Keep the same load, inputs and sequential picks for the width search and both
// comparisons. A packed-row comparison switches the implementation before the
// arm, outside the measurement, and gives both arms the width the search found.
type sequencePanel struct {
	environment     artifact.ID
	boundary        int
	prompts, forced [][]tokenizer.TokenID
	tokens          int
	free            uint64
	usable          func(uint64) (uint32, error)
	open            func(width int, arm panelArm) (sequencebatch.Batch, error)
	start           func() benchmarkrecord.GenerationTiming
}

type panelArm struct {
	name   string
	width  int
	packed bool
	shared bool
}

type panelTime struct {
	prefill, decode uint64
	reused          int
}

func (m panelTime) total() uint64 { return m.prefill + m.decode }

// Match -batch-sequences: the first step evaluates all the prompts and picks
// the first tokens. Every subsequent step appends one token per live row,
// continuing even after EOG. Keep the actual picks beside the forced feedback.
func (p *sequencePanel) group(t *testing.T, arm panelArm, first int, rows [][]tokenizer.TokenID, elapsed *panelTime) (err error) {
	// A final singleton has no peer to pack. Failed groups can also
	// shrink to one survivor. Keep its picks even as the arm loses.
	arm.packed = arm.packed && len(rows) > 1
	b, err := p.open(len(rows), arm)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, b.Close()) }()
	if !b.DeviceGreedy {
		return errors.New("panel requires the benchmark's device greedy path")
	}
	stepBatch := b.Step
	sharing := arm.shared && len(rows) > 1
	if p.boundary > 0 {
		firstStep := true
		stepBatch = func(ctx context.Context, in []inference.SequenceBatchInput) ([]inference.SequenceBatchOutput, error) {
			if !firstStep {
				return b.Step(ctx, in)
			}
			firstStep = false
			if sharing {
				for i := range in {
					in[i].CachePrompt = true
				}
			} else {
				// The same token at a different prefill boundary can have
				// different logits. Charge both arms for reading the prefix
				// at this boundary. The control owns one copy per row.
				prefix := make([]inference.SequenceBatchInput, len(in))
				for i, row := range in {
					prefix[i] = inference.SequenceBatchInput{ID: row.ID, Tokens: row.Tokens[:p.boundary]}
				}
				if _, err := b.Step(ctx, prefix); err != nil {
					return nil, err
				}
				for i := range in {
					in[i].Tokens = in[i].Tokens[p.boundary:]
				}
			}
			return b.Step(ctx, in)
		}
	}
	var readers, reused int
	var wrongPath error
	clock := p.start()
	err = sequencebatch.Run(t.Context(), p.prompts[first:first+len(rows)], p.tokens, stepBatch,
		func(step int, out inference.SequenceBatchOutput) (tokenizer.TokenID, error) {
			if step == 0 {
				if out.Cached == 0 {
					readers++
				} else if !sharing || out.Cached != p.boundary {
					wrongPath = fmt.Errorf("row %d reused %d tokens at boundary %d", out.ID, out.Cached, p.boundary)
				}
				reused += out.Cached
			}
			if step > 0 && out.PackedCells != arm.packed && wrongPath == nil {
				wrongPath = fmt.Errorf("row %d step %d used packed=%v for %s", out.ID, step, out.PackedCells, arm.name)
			}
			slot := int(out.ID) - 1
			i := first + slot
			if want := len(p.prompts[i]) + step; int(out.Tokens) != want {
				return 0, fmt.Errorf("row %d past %d, want %d", i, out.Tokens, want)
			}
			rows[slot] = append(rows[slot], out.Token)
			if p.forced != nil {
				return p.forced[i][step], nil
			}
			return out.Token, nil
		}, clock.Token)
	wall, prefill, decode, counterErr := clock.Finish()
	err = errors.Join(err, wrongPath)
	if counterErr != nil || wall <= 0 {
		return errors.Join(err, counterErr, errors.New("invalid panel interval"))
	}
	if sharing && (readers != 1 || reused == 0) {
		err = errors.Join(err, fmt.Errorf("shared %d rows with %d readers and %d cached tokens", len(rows), readers, reused))
	}
	elapsed.reused += reused
	elapsed.prefill += uint64(prefill)
	elapsed.decode += uint64(decode)
	return err
}

// The tail is a smaller batch, never a wrap to the first prompts. A failed
// group disqualifies the width even if all its individual retries succeeded.
// Measure the remaining groups too, keeping the original panel order.
func (p *sequencePanel) measure(t *testing.T, arm panelArm, round int) (panelTime, error) {
	var elapsed panelTime
	if arm.width < 1 || arm.width > len(p.prompts) || p.forced == nil && (arm.width != 1 || round != 0) {
		return elapsed, errors.New("invalid width or missing sequential reference")
	}
	rows := make([][]tokenizer.TokenID, len(p.prompts))
	for i := range rows {
		rows[i] = make([]tokenizer.TokenID, 0, p.tokens)
	}
	var failure error
	for first := 0; first < len(rows); first += arm.width {
		if err := t.Context().Err(); err != nil {
			return elapsed, err
		}
		if err := p.group(t, arm, first, rows[first:min(first+arm.width, len(rows))], &elapsed); err != nil {
			failure = errors.Join(failure, fmt.Errorf("batch starting at %d: %w", first, err))
		}
	}
	complete, picked := 0, 0
	for i, ids := range rows {
		picked += len(ids)
		if len(ids) == p.tokens {
			complete++
		}
		if p.forced != nil && !slices.Equal(ids, p.forced[i]) {
			failure = errors.Join(failure, fmt.Errorf("row %d differs from sequential", i))
		}
	}
	if complete != len(rows) {
		failure = errors.Join(failure, errors.New("incomplete panel"))
	}
	if failure == nil && p.forced == nil {
		p.forced = rows
	}
	t.Logf("arm=%s width=%d packed=%t round=%d completed=%d/%d picked=%d output=%s prefill_ns=%d decode_ns=%d total_ns=%d reused_tokens=%d error=%v",
		arm.name, arm.width, arm.packed, round, complete, len(rows), picked, testcheck.Must(artifact.JSONID(artifact.KindEvidence, rows))(t),
		elapsed.prefill, elapsed.decode, elapsed.total(), elapsed.reused, failure)
	return elapsed, failure
}

// screen includes the sequential reference but only concurrent widths compete.
// Charge every row for the longest input at the same free bytes after load.
// Cache fit is necessary. A real allocation failure also excludes the width.
func (p *sequencePanel) screen(t *testing.T) int {
	t.Helper()
	longest := 0
	for _, ids := range p.prompts {
		longest = max(longest, len(ids))
	}
	var fastest int
	var best uint64
	for width := 1; width <= len(p.prompts); width++ {
		usable := testcheck.Must(p.usable(p.free / uint64(width)))(t)
		if int(usable) < longest+p.tokens {
			if width == 1 {
				t.Fatalf("sequential usable context %d below required %d", usable, longest+p.tokens)
			}
			t.Logf("excluded width=%d usable=%d need=%d", width, usable, longest+p.tokens)
			continue
		}
		m, err := p.measure(t, panelArm{name: "screen", width: width, packed: width > 1}, 0)
		if width == 1 {
			testcheck.NoError(t, err)
		} else if err == nil && (fastest == 0 || m.total() < best) {
			fastest, best = width, m.total()
		}
	}
	if fastest == 0 {
		t.Fatal("no token-exact concurrent width fit and completed the panel")
	}
	t.Logf("fastest exact concurrent width=%d total_ns=%d", fastest, best)
	return fastest
}

func (p *sequencePanel) compare(t *testing.T, control, candidate panelArm) bool {
	t.Helper()
	var controls, gains [panelRounds]float64
	for i := range controls {
		arms := [2]panelArm{control, candidate}
		var times [2]panelTime
		for _, j := range []int{i % 2, 1 - i%2} {
			var err error
			times[j], err = p.measure(t, arms[j], i+1)
			testcheck.NoError(t, err)
		}
		controls[i] = float64(times[0].total())
		gains[i] = controls[i] - float64(times[1].total())
	}
	spread := tensorstats.ConsecutiveSpread(controls[:])
	var nets [panelRounds]int64
	wins := 0
	for i, gain := range gains {
		if gain > spread {
			wins++
		}
		if gain > spread || gain < -spread {
			nets[i] = int64(cmp.Compare(gain, 0))
		}
	}
	t.Logf("%s vs %s gains_ns=%v consecutive_control_spread_ns=%g wins=%d/%d grouped_sign_tail=%g",
		candidate.name, control.name, gains, spread, wins, panelRounds, tensorstats.GroupedSignTail(nets[:]))
	return wins == panelRounds
}

// The fastest apparent widths lose a peer, change a pick, skip input or
// fall back to branches. Include the time of each short final group.
func TestConcurrentPanelControls(t *testing.T) {
	p := sequencePanel{
		prompts: [][]tokenizer.TokenID{{1, 1, 1, 1}, {2}, {3}, {4}, {5}, {6}, {7}},
		tokens:  3, free: 42,
		usable: func(bytes uint64) (uint32, error) { return uint32(bytes), nil },
	}
	var wall uint64
	var order string
	var times map[string][]uint64
	p.start = func() benchmarkrecord.GenerationTiming {
		first := true
		return benchmarkrecord.GenerationTiming{Elapsed: func() (uint64, error) {
			if first {
				first = false
				return 1, nil
			}
			return wall, nil
		}}
	}
	var batches []int
	var survived, forced, closed int
	groupTimes := []uint64{0, 1, 2, 2, 14, 2, 2}
	p.open = func(width int, arm panelArm) (sequencebatch.Batch, error) {
		if arm.packed != (width > 1) {
			t.Fatalf("width %d requested packing %t", width, arm.packed)
		}
		batches = append(batches, width)
		if groupTimes != nil {
			wall = groupTimes[width]
		} else {
			order += arm.name
			wall = times[arm.name][0]
			times[arm.name] = times[arm.name][1:]
		}
		past := make([]int, width)
		step := func(_ context.Context, in []inference.SequenceBatchInput) ([]inference.SequenceBatchOutput, error) {
			if width == 2 && in[0].Tokens[0] == 1 {
				return nil, errors.New("row refused")
			}
			out := make([]inference.SequenceBatchOutput, len(in))
			for i, row := range in {
				j := row.ID - 1
				next := row.Tokens[0] + 1
				if width == 2 && row.ID == 2 && len(in) == 1 {
					survived++
				}
				if width == 3 && row.ID == 1 {
					if past[j] == 0 && row.Tokens[0] == 1 {
						next++
					}
					if past[j] == 4 && row.Tokens[0] == 2 {
						forced++
					}
				}
				past[j] += len(row.Tokens)
				out[i] = inference.SequenceBatchOutput{ID: row.ID, Token: next, Tokens: uint32(past[j]), PackedCells: len(in) > 1 && width != 6}
				if width == 5 && row.ID == 1 {
					out[i].Tokens--
				}
			}
			return out, nil
		}
		return sequencebatch.Batch{DeviceGreedy: true, Step: step, Close: func() error { closed++; return nil }}, nil
	}
	width := p.screen(t)
	want := []int{1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 1, 3, 3, 1, 4, 3, 5, 2, 6, 1}
	if width != 4 || survived != p.tokens || forced != 1 || !slices.Equal(batches, want) || closed != len(want) {
		t.Fatalf("width=%d survived=%d forced=%d batches=%v closed=%d", width, survived, forced, batches, closed)
	}
	if !slices.Equal(p.forced[0], []tokenizer.TokenID{2, 3, 4}) || !slices.Equal(p.forced[6], []tokenizer.TokenID{8, 9, 10}) {
		t.Fatalf("reference was overwritten: %v", p.forced)
	}

	// Exact, same-width arms stand for branches and packed rows. The control
	// moves by 4, 1, 7, 4. A gain equal to that median in one pair must lose.
	groupTimes = nil
	p.prompts, p.forced = p.prompts[:1], p.forced[:1]
	for _, lastGain := range []uint64{4, 5} {
		order = ""
		times = map[string][]uint64{"A": {100, 104, 105, 112, 108}, "B": {95, 99, 100, 107, 108 - lastGain}}
		win := p.compare(t, panelArm{name: "A", width: 1}, panelArm{name: "B", width: 1})
		if order != "ABBAABBAAB" || win != (lastGain > 4) {
			t.Fatalf("round order=%s gain=%d win=%t", order, lastGain, win)
		}
	}
}
