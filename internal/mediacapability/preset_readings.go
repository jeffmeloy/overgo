package mediacapability

import (
	_ "embed"
	"fmt"
	"maps"
	"slices"
	"sync"

	"overgo/internal/evaluation"
	"overgo/internal/strictjson"
)

// presetReadingsJSON is the record of the presets under reading (guidance-ops/preset-readings): each by the model it is
// read on, with its verdict once read against that model's reference at a person's size, the two evaluation records it
// read, and the judge and suite that read them.
//
//go:embed preset_readings.json
var presetReadingsJSON []byte

// presetRecord is the record's form: the judge and each read model's suite, said once, and each model's readings by
// preset, the model by its published name, so two models may each read a preset of one name (a speed choice that every
// model offers alike).
type presetRecord struct {
	Judge    string                              `json:"judge"`
	Suites   map[string]presetSuite              `json:"suites"`
	Readings map[string]map[string]presetReading `json:"readings"`
}

// presetSuite is the suite a model's presets are read on: what it asks, and the questions and media it declares, every
// one of which a verdict counts (preset-evidence/do).
type presetSuite struct {
	Asks      string `json:"asks"`
	Questions uint64 `json:"questions"`
	Media     int    `json:"media"`
}

// whole says a verdict counts the suite whole, units its units: each question of a verdict by questions, each medium of
// a pairwise one, which reads each medium once. A suite asks each of its media at least one question.
func (suite presetSuite) whole(verdict evaluation.PresetVerdict, units uint64) bool {
	return suite.Media > 0 && units >= uint64(suite.Media) && verdict.Media == suite.Media && verdict.Wins+verdict.Losses+verdict.Ties == units
}

// UnmarshalJSON reads the record, refusing a reading whose verdict, or pairwise verdict, does not count the whole suite
// its model declares (presetSuite.whole): a verdict over fewer questions or media was read with cases omitted, alike in
// both arms where its arms paired, as 0 and 1 of 2 answers in both arms admitted a speed preset (preset-evidence/do), and
// a page offers no preset on it.
func (record *presetRecord) UnmarshalJSON(data []byte) error {
	type fields presetRecord
	if err := strictjson.DecodeBytes(data, (*fields)(record)); err != nil {
		return err
	}
	for _, model := range slices.Sorted(maps.Keys(record.Readings)) {
		suite := record.Suites[model]
		for _, preset := range slices.Sorted(maps.Keys(record.Readings[model])) {
			reading := record.Readings[model][preset]
			if reading.Verdict != nil && !suite.whole(*reading.Verdict, suite.Questions) ||
				reading.Pairwise != nil && !suite.whole(reading.Pairwise.Verdict, uint64(suite.Media)) {
				return fmt.Errorf("media capability: %s's preset %s is read by %+v and pairwise %+v, which do not count the %d questions over %d media its suite declares",
					model, preset, reading.Verdict, reading.Pairwise, suite.Questions, suite.Media)
			}
		}
	}
	return nil
}

// presetReading is one preset's reading on its model: pending while it has no verdict.
type presetReading struct {
	Reference string `json:"reference,omitempty"`
	Arm       string `json:"arm,omitempty"`
	// Negative is the negative prompt the arm asked each case with, beside a preset that guides away from one (NAG);
	// none where the arm named none, a model asking its own then (Wan's student, its reference default).
	Negative string                    `json:"negative,omitempty"`
	Verdict  *evaluation.PresetVerdict `json:"verdict,omitempty"`
	// Pairwise is the verdict of the arm's pictures chosen against the reference's in both orders, with the evaluation
	// record it read, where the model's pictures were read so (evaluate -pairwise-evaluation).
	Pairwise *pairwiseReading `json:"pairwise,omitempty"`
}

// pairwiseReading is a preset's pairwise verdict and the judged record of its pairwise suite.
type pairwiseReading struct {
	Record  string                   `json:"record"`
	Verdict evaluation.PresetVerdict `json:"verdict"`
}

// speedPreset is the preset that changes how fast a model draws and nothing of what it is asked to draw, under one name
// on every model that offers it (the profiles' eight-bit-attention, 8-bit attention).
const speedPreset = "eight-bit-attention"

// offered says a page offers the read preset (the owner's direction of 2026-11-16, common-controls/gain-only): its
// verdict, and its pairwise verdict where it was read so, each find no loss beyond chance, and for a guidance method one
// of them a gain; a speed preset, a speed tier with its measured cost, needs none.
func (reading presetReading) offered(speed bool) bool {
	verdict, pairwise := reading.Verdict, reading.Pairwise
	return verdict != nil && verdict.Admitted && (pairwise == nil || pairwise.Verdict.Admitted) &&
		(speed || verdict.Gained() || pairwise != nil && pairwise.Verdict.Gained())
}

// presetReadings is the embedded record, read once.
var presetReadings = sync.OnceValues(func() (presetRecord, error) {
	var record presetRecord
	if err := strictjson.DecodeBytes(presetReadingsJSON, &record); err != nil {
		return presetRecord{}, fmt.Errorf("media capability: preset readings: %w", err)
	}
	return record, nil
})

// offeredPresets are the presets of the named model a page offers: each the record reads only where its readings admit
// it (presetReading.offered), and every other as declared.
func offeredPresets(record presetRecord, model string, presets []string) []string {
	return slices.DeleteFunc(slices.Clone(presets), func(preset string) bool {
		reading, read := record.Readings[model][preset]
		return read && !reading.offered(preset == speedPreset)
	})
}
