package evaluation

import (
	"context"
	"crypto/rand"
	"encoding/json"
	"errors"
	"fmt"
	"slices"

	"overgo/internal/artifact"
)

// TextLevel counts the decisions at one length. Reused calibration answers
// still inform P. A previously exposed scoring draw earns no second score.
type TextLevel struct {
	Length int `json:"length"`
	GeneratedCounts
}

// GeneratedCounts groups a partition by template and counts previously exposed cases.
type GeneratedCounts struct {
	Previous int             `json:"previous"`
	Correct  int             `json:"correct"`
	Total    int             `json:"total"`
	P        *float64        `json:"p,omitempty"`
	Groups   []accuracyGroup `json:"groups,omitempty"`
	Reports  []artifact.ID   `json:"reports,omitempty"`
}

type GeneratedTextReading struct {
	Model       artifact.ID `json:"model"`
	Calibration []TextLevel `json:"calibration"`
	Selected    int         `json:"selected_length"`
	Scored      TextLevel   `json:"scored"`
}

// CheckGeneratedDraws also validates a request before its worker loads weights.
func CheckGeneratedDraws(calibration, scored int) error {
	if calibration < 1 || calibration > textDraws || scored < 0 || scored > textDraws {
		return fmt.Errorf("evaluation: generated tasks require 1..%d calibration and 0..%d scoring draws per template", textDraws, textDraws)
	}
	return nil
}

// TextCalibrationDraw exposes only the development half of the deck. Scoring
// draws stay inside the campaign, which charges exposure before evaluation.
func TextCalibrationDraw(model artifact.ID, length, index int) (GroupedChoiceSuite, error) {
	if model.Kind() != artifact.KindModel || !slices.Contains(textLengths[:], length) || index < 0 || index >= textDraws {
		return GroupedChoiceSuite{}, errors.New("evaluation: invalid text calibration draw")
	}
	return textDraw(model, length, index, true), nil
}

// GeneratedText measures all levels on this model before opening a scoring
// draw. Each count is the number of draws per template. A scoring count
// of zero requests calibration alone.
func (c *Campaign) GeneratedText(ctx context.Context, calibration, scored int) (GeneratedTextReading, error) {
	if c == nil || c.runtime == nil {
		return GeneratedTextReading{}, errors.New("evaluation: generated text requires a model")
	}
	if err := CheckGeneratedDraws(calibration, scored); err != nil {
		return GeneratedTextReading{}, err
	}
	r := GeneratedTextReading{Model: c.identity.Model}
	best := -1
	for _, length := range textLengths {
		level, err := c.textLevel(ctx, length, calibration, true)
		if err != nil {
			return r, err
		}
		r.Calibration = append(r.Calibration, level)
		// Equal denominators: compare p(1-p) exactly, retaining the shorter
		// level on ties, including complementary rates.
		product := level.Correct * (level.Total - level.Correct)
		if product > best {
			best, r.Selected = product, length
		}
	}
	var err error
	r.Scored, err = c.textLevel(ctx, r.Selected, scored, false)
	return r, err
}

func (c *Campaign) textLevel(ctx context.Context, length, draws int, calibration bool) (level TextLevel, err error) {
	level.Length = length
	var names []string
	var correct []bool
	defer func() { err = errors.Join(err, level.tally(names, correct)) }()
	for index := range draws {
		var source GroupedChoiceSuite
		if calibration {
			var err error
			source, err = TextCalibrationDraw(c.identity.Model, length, index)
			if err != nil {
				return level, err
			}
		} else {
			source = textDraw(c.identity.Model, length, index, false)
		}
		data, err := json.Marshal(source)
		if err != nil {
			return level, err
		}
		suite, err := CompileSuite(data, c.Authorities())
		if err != nil {
			return level, err
		}
		groups := make(map[string]string, len(source.Cases))
		for _, q := range source.Cases {
			groups[q.Name] = q.Group
		}
		if err := suite.bindUnits(source, groups, calibration); err != nil {
			return level, err
		}

		id, err := c.generatedReport(ctx, suite, calibration, &level.GeneratedCounts)
		if err != nil {
			return level, err
		}
		if !id.Valid() {
			continue
		}
		report, err := artifact.RequireJSON[GroupedChoiceReport](ctx, c.repository, groupedChoiceReportContract, id)
		if err != nil {
			return level, err
		}
		if report.Plan != suite.plan.Identity() || report.Dataset != suite.plan.Dataset() || len(report.Observations) != len(source.Cases) {
			return level, errors.New("evaluation: generated text report does not cover this draw")
		}
		for i, o := range report.Observations {
			q := source.Cases[i]
			if o.Name != q.Name || o.Answer != q.Answer {
				return level, errors.New("evaluation: generated text case or key differs")
			}
			hit := choiceCorrect(o, source.TieBreak)
			names, correct = append(names, q.Group), append(correct, hit)
		}
		level.Reports = append(level.Reports, id)
	}
	return level, nil
}

func (r *GeneratedCounts) tally(names []string, correct []bool) error {
	r.Total = len(correct)
	for _, hit := range correct {
		if hit {
			r.Correct++
		}
	}
	if r.Total > 0 {
		p := float64(r.Correct) / float64(r.Total)
		r.P = &p
	}
	var err error
	r.Groups, err = aggregateAccuracy(names, correct)
	return err
}

// Calibration reads the existing report. Charge a scoring draw before
// revealing any of it, even if generation fails. A distinct transaction
// key makes a repeated membership a no-change write even for racing readers.
func (c *Campaign) generatedReport(ctx context.Context, suite CompiledSuite, calibration bool, counts *GeneratedCounts) (artifact.ID, error) {
	if calibration {
		id, found, err := artifact.ResolveAlias(ctx, c.repository, campaignAlias(suite.plan.Identity()))
		if err != nil {
			return artifact.ID{}, err
		}
		if found {
			counts.Previous += len(suite.units.Records)
			return id, nil
		}
	} else {
		content, err := suite.units.Content()
		if err != nil {
			return artifact.ID{}, err
		}
		fresh, err := artifact.Publish(ctx, c.repository, artifact.Batch{
			Key: "evaluation/generated/read/" + rand.Text(), Contents: []artifact.Content{content},
		})
		if err != nil {
			return artifact.ID{}, err
		}
		if !fresh {
			counts.Previous += len(suite.units.Records)
			return artifact.ID{}, nil
		}
	}
	result, err := c.Evaluate(ctx, suite)
	return result.Report, err
}
