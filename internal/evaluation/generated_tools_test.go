package evaluation

import (
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"reflect"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/modelapi"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
	"overgo/internal/tokenizer"
)

type toolScript struct {
	outputs []string
}

func (*toolScript) FormatChatWithOptions(messages []modelapi.ChatMessage, opts modelapi.ChatFormatOptions) (string, error) {
	if !opts.AddGenerationPrompt || len(opts.Tools) != 2 || messages[0].Role != modelapi.ChatRoleUser {
		return "", errors.New("missing tool chat framing")
	}
	return fmt.Sprint(messages), nil
}

func (*toolScript) NewChatOutputStreamForPrompt(prompt string, _ []tokenizer.TokenID, tools []modelapi.ChatTool) (modelapi.ChatOutputStream, error) {
	return modelapi.NewChatOutputStreamForPrompt("", prompt, tools)
}

func (s *toolScript) Generate(_ context.Context, _ string, opts modelapi.GenerateOptions) ([]tokenizer.TokenID, string, error) {
	if !opts.ParseSpecial || opts.MaxNewTokens <= 0 || len(s.outputs) == 0 {
		return nil, "", errTallyStopped
	}
	output := s.outputs[0]
	s.outputs = s.outputs[1:]
	return nil, "", opts.OnToken(modelapi.TokenEvent{Piece: output})
}

func TestGeneratedToolsHaveIndependentAnswers(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	script := &toolScript{}
	c, store := fixtureCampaign(t, "generated-tools", script)
	model := c.identity.Model
	draw := toolDraw(model, 0, false)
	if !reflect.DeepEqual(draw, toolDraw(model, 0, false)) || draw.Seed == toolDraw(planID(t, artifact.KindModel, "other"), 0, false).Seed {
		t.Fatal("draw is not reproducible and model-bound")
	}
	seen := map[string]bool{}
	for index := range textDraws {
		for _, calibration := range []bool{true, false} {
			s := toolDraw(model, index, calibration)
			want := []string{"follow", "spread"}
			if calibration {
				want = []string{"copy", "extrema"}
			}
			if len(s.Cases) != len(want) {
				t.Fatalf("missing templates: %+v", s)
			}
			for i, q := range s.Cases {
				if q.Group != want[i] || seen[q.Prompt] {
					t.Fatalf("repeated draw or wrong template: %+v", q)
				}
				seen[q.Prompt] = true
			}
		}
	}

	read := func(key int) string {
		return fmt.Sprintf(`<tool_call>{"name":"read","arguments":{"key":%d}}</tool_call>`, key)
	}
	write := func(key, value int) string {
		return fmt.Sprintf(`<tool_call>{"name":"write","arguments":{"key":%d,"value":%d}}</tool_call>`, key, value)
	}
	// Hand-computed answers for the first draws. Reverse the parallel
	// reads in one batch and require each result to follow its own call.
	script.outputs = []string{
		read(96), write(92, 68), "68",
		read(96) + read(40), write(92, 69), "39",
		read(20), read(36), write(16, 48), "84",
		read(38) + read(20), write(16, 124), "6",
	}
	first := testcheck.Must(c.GeneratedTools(ctx, 1, 0))(t)
	if first.Calibration.Correct != 2 || first.Scored.Total != 0 || len(script.outputs) != 7 {
		t.Fatalf("wrong calibration: %+v", first)
	}
	r := testcheck.Must(c.GeneratedTools(ctx, 1, 1))(t)
	if r.Calibration.Previous != 2 || r.Scored.Correct != 2 || r.Scored.Total != 2 || len(r.Scored.Groups) != 2 || len(script.outputs) != 0 {
		t.Fatalf("wrong scoring: %+v", r)
	}
	report := testcheck.Must(artifact.RequireJSON[caseReport[toolObservation]](ctx, store, toolReportContract, r.Scored.Reports[0]))(t)
	plan := testcheck.Must(LoadEvidencePlan(ctx, store, report.Plan))(t)
	saved := testcheck.Must(artifact.RequireJSON[toolSuite](ctx, store, caseProfileContract, plan.body.CaseProfile))(t)
	if policy := testcheck.Must(ReadExecutionPolicy(ctx, store, plan.Execution()))(t); policy.Prompting != PromptingChatTemplate {
		t.Fatalf("wrong tool protocol: %+v", policy)
	}
	if !reflect.DeepEqual(saved, draw) || saved.Generator != fmt.Sprintf("%x", sha256.Sum256(toolGeneratorSource)) || saved.Seed != fmt.Sprintf("%x", sha256.Sum256([]byte(saved.Source))) {
		t.Fatalf("missing generator or draw identity: %+v", saved)
	}
	for i, want := range [][]string{{"36", "48", "ok"}, {"59", "65", "ok"}} {
		o := report.Observations[i]
		var got []string
		var ids []string
		for _, m := range o.Messages {
			for _, call := range m.ToolCalls {
				ids = append(ids, call.ID)
			}
			if m.Role == modelapi.ChatRoleTool {
				if m.ToolCallID == "" || m.ToolCallID != ids[len(got)] {
					t.Fatalf("crossed tool replies: %+v", m)
				}
				got = append(got, m.Content)
			}
		}
		if !slices.Equal(got, want) || len(o.Written) != 1 || o.Written[16] != []int{48, 124}[i] {
			t.Fatalf("wrong tool results or effect: %+v", o)
		}
	}
	var records int
	testcheck.NoError(t, visitEvaluations(ctx, store, 2, func(record runrecord.Evaluation) error {
		records++
		outcomes := testcheck.Must(CaseOutcomes(ctx, store, record.ID))(t)
		groups := testcheck.Must(CaseMedia(ctx, store, record.ID))(t)
		if len(outcomes) != 2 || len(groups) != 2 {
			t.Fatalf("lost outcomes or units: %v, %v", outcomes, groups)
		}
		for name, hit := range outcomes {
			if !hit || !strings.HasSuffix(name, "/"+groups[name]) {
				t.Fatalf("wrong evidence: %s, %v", name, groups)
			}
		}
		return nil
	}))
	if records != 2 {
		t.Fatalf("published %d evaluations", records)
	}
	// Even an oracle given both correct answers scores zero without the
	// required calls. Preserve those losses if the next draw is interrupted.
	second := toolDraw(model, 1, false)
	script.outputs = []string{fmt.Sprint(second.Cases[0].Answer), fmt.Sprint(second.Cases[1].Answer)}
	partial, err := c.GeneratedTools(ctx, 1, 3)
	if !errors.Is(err, errTallyStopped) || partial.Scored.Total != 2 || partial.Scored.Correct != 0 || len(partial.Scored.Reports) != 1 {
		t.Fatalf("lost no-tool control or generation failure: %+v %v", partial, err)
	}
	retry := testcheck.Must(c.GeneratedTools(ctx, 1, 3))(t)
	if retry.Scored.Previous != 6 || retry.Scored.Total != 0 || retry.Scored.P != nil {
		t.Fatalf("rescored exposed cases: %+v", retry)
	}

	tools := testcheck.Must(cellTools())(t)
	for name, outputs := range map[string][]string{
		"wrong order":        {read(36), read(20), write(16, 48), "84"},
		"guessed dependency": {read(20) + read(36)},
		"wrong destination":  {read(20), read(36), write(20, 48)},
		"wrong value":        {read(20), read(36), write(16, 84)},
		"extra effect":       {read(20), read(36), write(16, 48) + write(75, 26)},
		"malformed":          {"<tool_call>"},
		"duplicate":          {read(20) + read(20)},
		"serialized":         {read(20), read(38)},
		"wrong answer":       {read(20), read(36), write(16, 48), "48"},
	} {
		t.Run(name, func(t *testing.T) {
			q := draw.Cases[0]
			if name == "duplicate" || name == "serialized" {
				q = draw.Cases[1]
			}
			o := testcheck.Must(q.ask(ctx, &toolScript{outputs}, tools))(t)
			if o.Accepted || o.Why == "" || (len(o.Written) != 0) != (name == "wrong answer") {
				t.Fatalf("accepted invalid transcript or effect: %+v", o)
			}
		})
	}
}
