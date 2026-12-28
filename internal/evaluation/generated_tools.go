package evaluation

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strconv"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/modelapi"
	"overgo/internal/strictjson"
)

var (
	toolDatasetContract = artifact.DocumentContract{Kind: artifact.KindDataset, MediaType: artifact.JSONMediaType, Schema: "overgo/generated-tools-dataset/v1"}
	toolSplitContract   = artifact.DocumentContract{Kind: artifact.KindDatasetShard, MediaType: artifact.JSONMediaType, Schema: "overgo/generated-tools-split/v1"}
	toolReportContract  = artifact.DocumentContract{Kind: artifact.KindEvaluation, MediaType: artifact.JSONMediaType, Schema: "overgo/generated-tools-report/v1"}
)

type GeneratedToolsReading struct {
	Model       artifact.ID     `json:"model"`
	Calibration GeneratedCounts `json:"calibration"`
	Scored      GeneratedCounts `json:"scored"`
}

type toolObservation struct {
	Name      string                 `json:"name"`
	Messages  []modelapi.ChatMessage `json:"messages"`
	Written   map[int]int            `json:"written,omitempty"`
	Malformed string                 `json:"malformed,omitempty"`
	Why       string                 `json:"why,omitempty"`
	Accepted  bool                   `json:"accepted"`
}

type toolRuntime interface {
	modelapi.ChatTemplate
	modelapi.PromptChatOutputStreamProvider
	modelapi.Generator
}

// GeneratedTools asks the native chat template for one batch at a time.
// Only generated draws can enter this evaluator. A suite file cannot
// supply the private tables, the allowed writes or the answer keys.
func (c *Campaign) GeneratedTools(ctx context.Context, calibration, scored int) (GeneratedToolsReading, error) {
	var r GeneratedToolsReading
	if c == nil || c.runtime == nil {
		return r, errors.New("evaluation: generated tools require a model")
	}
	if err := CheckGeneratedDraws(calibration, scored); err != nil {
		return r, err
	}
	r.Model = c.identity.Model
	var err error
	r.Calibration, err = c.toolDraws(ctx, calibration, true)
	if err == nil {
		r.Scored, err = c.toolDraws(ctx, scored, false)
	}
	return r, err
}

func (c *Campaign) toolDraws(ctx context.Context, draws int, calibration bool) (counts GeneratedCounts, err error) {
	var names []string
	var correct []bool
	defer func() { err = errors.Join(err, counts.tally(names, correct)) }()
	for index := range draws {
		source := toolDraw(c.identity.Model, index, calibration)
		suite, err := source.compile(c.Authorities(), calibration)
		if err != nil {
			return counts, err
		}
		id, err := c.generatedReport(ctx, suite, calibration, &counts)
		if err != nil {
			return counts, err
		}
		if !id.Valid() {
			continue
		}
		report, err := artifact.RequireJSON[caseReport[toolObservation]](ctx, c.repository, toolReportContract, id)
		if err != nil {
			return counts, err
		}
		if report.Plan != suite.plan.Identity() || report.Dataset != suite.plan.Dataset() || len(report.Observations) != len(source.Cases) {
			return counts, errors.New("evaluation: generated tools report does not cover this draw")
		}
		for i, o := range report.Observations {
			q := source.Cases[i]
			if o.Name != q.Name {
				return counts, errors.New("evaluation: generated tool case differs")
			}
			names, correct = append(names, q.Group), append(correct, o.Accepted)
		}
		counts.Reports = append(counts.Reports, id)
	}
	return counts, nil
}

func (s toolSuite) compile(a ExactAuthorities, calibration bool) (CompiledSuite, error) {
	identity, dataset, split, err := suiteIdentities(s, s.Cases)
	if err != nil {
		return CompiledSuite{}, err
	}
	if a.Execution.Prompting == PromptingRawCompletion {
		a.Execution.Prompting = PromptingChatTemplate
	}
	plan, err := bindKindPlan(dataset, split, identity, s, s.Kind, a)
	groups := make(map[string]string, len(s.Cases))
	var names []string
	for _, q := range s.Cases {
		groups[q.Name] = q.Group
		names = append(names, q.Group)
	}
	suite, err := newCompiledSuite(s.Kind, s.Source, uint64(len(s.Cases)), plan, err, accuracyMetricContract(names),
		func(ctx context.Context, repository artifact.Repository, runtime Runtime) (suiteResult, error) {
			r, ok := runtime.(toolRuntime)
			if !ok {
				return suiteResult{}, fmt.Errorf("evaluation: %T lacks native chat tools", runtime)
			}
			if err := publishSuiteDataset(ctx, repository, plan, dataset, split, s.Cases, toolDatasetContract, toolSplitContract); err != nil {
				return suiteResult{}, err
			}
			tools, err := cellTools()
			if err != nil {
				return suiteResult{}, err
			}
			report, err := observeCases(ctx, plan, artifact.InitialDocumentVersion, s.Source, s.Cases, func(q toolCase) (toolObservation, error) {
				return q.ask(ctx, r, tools)
			})
			if err != nil {
				return suiteResult{}, err
			}
			var correct []bool
			for _, o := range report.Observations {
				correct = append(correct, o.Accepted)
			}
			var counts GeneratedCounts
			if err := counts.tally(names, correct); err != nil {
				return suiteResult{}, err
			}
			id, err := publishReport(ctx, repository, report.Plan, report.Dataset, toolReportContract, report)
			return suiteResult{Report: id, Metrics: accuracyMetrics(*counts.P, counts.Groups)}, err
		})
	if err != nil {
		return CompiledSuite{}, err
	}
	err = suite.bindUnits(s, groups, calibration)
	return suite, err
}

// Only the user request and the completed turns enter the template. Check
// the entire batch before releasing any result. A denied call ends the case.
func (q toolCase) ask(ctx context.Context, r toolRuntime, tools []modelapi.ChatTool) (toolObservation, error) {
	o := toolObservation{Name: q.Name, Messages: []modelapi.ChatMessage{{Role: modelapi.ChatRoleUser, Content: q.Prompt}}}
	for turn := 0; ; turn++ {
		prompt, err := r.FormatChatWithOptions(o.Messages, modelapi.ChatFormatOptions{Tools: tools, AddGenerationPrompt: true})
		if err != nil {
			return o, err
		}
		stream, err := r.NewChatOutputStreamForPrompt(prompt, nil, tools)
		if err != nil {
			return o, err
		}
		var raw strings.Builder
		opts := modelapi.GenerateOptions{ParseSpecial: true, MaxNewTokens: bfclAnswerTokens, OnToken: func(event modelapi.TokenEvent) error {
			raw.WriteString(event.Piece)
			return nil
		}}
		if decoder, ok := stream.(modelapi.ChatOutputTokenDecoder); ok {
			opts.TokenEventDecoder = decoder.TokenEventDecoder()
		}
		if _, _, err := r.Generate(ctx, prompt, opts); err != nil {
			return o, err
		}
		var reply modelapi.ChatMessage
		if _, err = stream.Accept(raw.String()); err == nil {
			reply, err = stream.Finish()
		}
		if err != nil {
			o.Malformed, o.Why = raw.String(), err.Error()
			return o, nil
		}
		for i := range reply.ToolCalls {
			reply.ToolCalls[i].ID = fmt.Sprintf("call_%d_%d", turn, i)
		}
		o.Messages = append(o.Messages, reply)
		if turn > len(q.Reads) {
			o.Accepted = len(reply.ToolCalls) == 0 && strings.TrimSpace(reply.Content) == strconv.Itoa(q.Answer)
			if !o.Accepted {
				o.Why = "expected the final integer alone"
			}
			return o, nil
		}
		if err := q.apply(turn, reply.ToolCalls, &o); err != nil {
			o.Why = err.Error()
			return o, nil
		}
	}
}

func (q toolCase) apply(turn int, calls []modelapi.ChatToolCall, o *toolObservation) error {
	var keys []int
	if turn < len(q.Reads) {
		keys = slices.Clone(q.Reads[turn])
	}
	if len(calls) != max(1, len(keys)) {
		return errors.New("wrong number of calls in batch")
	}
	var results []modelapi.ChatMessage
	for _, call := range calls {
		f := call.Function
		result := modelapi.ChatMessage{Role: modelapi.ChatRoleTool, Name: f.Name, ToolCallID: call.ID}
		if turn == len(q.Reads) {
			var write toolWrite
			if err := strictjson.DecodeBytes([]byte(f.Arguments), &write); err != nil {
				return err
			}
			if f.Name != "write" || write != q.Write {
				return errors.New("expected only the authorized write")
			}
			o.Written = map[int]int{write.Key: write.Value}
			result.Content = "ok"
		} else {
			var read struct {
				Key int `json:"key"`
			}
			if err := strictjson.DecodeBytes([]byte(f.Arguments), &read); err != nil {
				return err
			}
			i := slices.Index(keys, read.Key)
			if f.Name != "read" || i < 0 {
				return errors.New("unexpected or repeated read")
			}
			keys = slices.Delete(keys, i, i+1)
			result.Content = strconv.Itoa(q.Cells[read.Key])
		}
		results = append(results, result)
	}
	o.Messages = append(o.Messages, results...)
	return nil
}
