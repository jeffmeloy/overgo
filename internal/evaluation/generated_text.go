package evaluation

import (
	"context"
	"crypto/rand"
	"encoding/json"
	"errors"
	"fmt"

	"overgo/internal/artifact"
)

// TextLevel counts the decisions at one length. Reused calibration answers
// still inform P. A previously exposed scoring draw earns no second score.
type TextLevel struct {
	Length   int             `json:"length"`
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

// CheckTextDraws also validates a request before its worker loads weights.
func CheckTextDraws(calibration, scored int) error {
	if calibration < 1 || calibration > textDraws || scored < 0 || scored > textDraws {
		return fmt.Errorf("evaluation: generated text requires 1..%d calibration and 0..%d scoring draws per template", textDraws, textDraws)
	}
	return nil
}

// GeneratedText measures all levels on this model before opening a scoring
// draw. Each count is the number of draws per template. A scoring count
// of zero requests calibration alone.
func (c *Campaign) GeneratedText(ctx context.Context, calibration, scored int) (GeneratedTextReading, error) {
	if c == nil || c.runtime == nil {
		return GeneratedTextReading{}, errors.New("evaluation: generated text requires a model")
	}
	if err := CheckTextDraws(calibration, scored); err != nil {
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

func (c *Campaign) textLevel(ctx context.Context, length, draws int, calibration bool) (TextLevel, error) {
	level := TextLevel{Length: length}
	var names []string
	var correct []bool
	for index := range draws {
		source := textDraw(c.identity.Model, length, index, calibration)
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

		var id artifact.ID
		if calibration {
			id, _, err = artifact.ResolveAlias(ctx, c.repository, campaignAlias(suite.plan.Identity()))
			if err != nil {
				return level, err
			}
			if id.Valid() {
				level.Previous += len(source.Cases)
			}
		} else {
			// Charge the entire draw before revealing it, even if generation
			// fails. A distinct transaction key makes a repeated membership a
			// no-change write, including when two readers race for it.
			content, err := suite.units.Content()
			if err != nil {
				return level, err
			}
			fresh, err := artifact.Publish(ctx, c.repository, artifact.Batch{
				Key: "evaluation/generated-text/read/" + rand.Text(), Contents: []artifact.Content{content},
			})
			if err != nil {
				return level, err
			}
			if !fresh {
				level.Previous += len(source.Cases)
				continue
			}
		}
		if !id.Valid() {
			result, err := c.Evaluate(ctx, suite)
			if err != nil {
				return level, err
			}
			id = result.Report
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
			if hit {
				level.Correct++
			}
			level.Total++
		}
		level.Reports = append(level.Reports, id)
	}
	if level.Total > 0 {
		p := float64(level.Correct) / float64(level.Total)
		level.P = &p
	}
	var err error
	level.Groups, err = aggregateAccuracy(names, correct)
	return level, err
}
