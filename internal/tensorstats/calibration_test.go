package tensorstats

import (
	"bufio"
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"math"
	"os"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// referenceWorkedExamples is docs/SPEC.md lines 461-467 of the dataset reference (SPEC.md sha256
// 194542c41b2e113bafac9ba3f80f7eb46808f8c8287285e0285e791920f0e945, as the pin names it): §14's corrected-rate worked
// examples and the tolerance it declares for them.
const referenceWorkedExamples = "testdata/combine_sharegpt_spec_corrected_rate.md"

// workedExample is one row of the SPEC's table: the counts and the corrected rate, variance and interval they give.
type workedExample struct {
	yes, samples              uint64
	judge                     JudgeCounts
	rate, variance, low, high float64
}

// readWorkedExamples reads the SPEC's worked examples and the tolerance it states for them ("(to 1e-9)").
func readWorkedExamples(t *testing.T) (float64, []workedExample) {
	t.Helper()
	text := string(testcheck.Must(os.ReadFile(referenceWorkedExamples))(t))
	declared := regexp.MustCompile(`Worked examples \(to ([0-9.e+-]+)\):`).FindStringSubmatch(text)
	if declared == nil {
		t.Fatalf("%s declares no tolerance", referenceWorkedExamples)
	}
	tolerance := testcheck.Must(strconv.ParseFloat(declared[1], 64))(t)
	var examples []workedExample
	for line := range strings.SplitSeq(text, "\n") {
		cells := strings.Split(strings.Trim(line, "| "), " | ")
		if len(cells) != 6 || cells[0] == "k, n" || strings.HasPrefix(cells[0], "---") {
			continue
		}
		counts := make([]uint64, 0, 6)
		for _, pair := range cells[:3] {
			for count := range strings.SplitSeq(pair, ", ") {
				counts = append(counts, testcheck.Must(strconv.ParseUint(count, 10, 64))(t))
			}
		}
		low, high, _ := strings.Cut(cells[5], " – ")
		values := make([]float64, 0, 4)
		for _, value := range []string{cells[3], cells[4], low, high} {
			values = append(values, testcheck.Must(strconv.ParseFloat(value, 64))(t))
		}
		examples = append(examples, workedExample{counts[0], counts[1], JudgeCounts{counts[2], counts[3], counts[4], counts[5]}, values[0], values[1], values[2], values[3]})
	}
	if len(examples) != 3 {
		t.Fatalf("%s holds %d worked examples, want the SPEC's 3", referenceWorkedExamples, len(examples))
	}
	return tolerance, examples
}

// referenceThresholds is golden m2's threshold dump (combine_sharegpt fixtures/golden/m2/dump/threshold.jsonl), under
// the digest the pin's inventory names.
const (
	referenceThresholds       = "testdata/combine_sharegpt_m2_threshold.jsonl"
	referenceThresholdsSHA256 = "94604833da75a1dff5540311c1abe58ebf299476504cd0e0c8959b543ed1ef01"
)

// A threshold's outcome depends on everything its producer calibrated on: the corrected rate and the threshold rule
// give the reference's numbers, the recorded outcomes of golden m2 resolve as the reference resolved them, and a
// calibration applies only while its producer's population, recipe and vector dimensions are the ones it ran on.
func TestCalibrationDependsOnPopulationRecipeAndVectorDimensions(t *testing.T) {
	t.Parallel()
	t.Run("the corrected rate gives the SPEC's worked examples", func(t *testing.T) {
		t.Parallel()
		tolerance, examples := readWorkedExamples(t)
		for _, example := range examples {
			got := testcheck.Must(JudgeCorrectedRate(example.yes, example.samples, example.judge, 0.5))(t)
			for _, field := range []struct {
				name      string
				got, want float64
			}{{"rate", got.Rate, example.rate}, {"variance", got.Variance, example.variance}, {"low", got.Low, example.low}, {"high", got.High, example.high}} {
				if math.Abs(field.got-field.want) > tolerance {
					t.Errorf("k=%d n=%d: %s = %.12g, want %.9f", example.yes, example.samples, field.name, field.got, field.want)
				}
			}
		}
		// The reference's refusals (tests/calibration/test_estimator.py), word for word.
		refusals := []struct {
			yes, samples uint64
			judge        JudgeCounts
			minYouden    float64
			reason       string
		}{
			{50, 100, JudgeCounts{55, 100, 50, 100}, 0.2, "the judge separates too little: se + sp - 1 = 0.0500, below 0.2"},
			{1, 0, JudgeCounts{1, 1, 1, 1}, 0.1, "a sample is empty"},
		}
		for _, refusal := range refusals {
			_, err := JudgeCorrectedRate(refusal.yes, refusal.samples, refusal.judge, refusal.minYouden)
			if want := (&CalibrationRefusal{}); !errors.As(err, &want) || want.Reason != refusal.reason {
				t.Errorf("corrected rate of %d/%d = %v, want the refusal %q", refusal.yes, refusal.samples, err, refusal.reason)
			}
		}
	})

	t.Run("the threshold rule chooses the reference's value", func(t *testing.T) {
		t.Parallel()
		// stub_sample of tests/calibration/test_threshold_rule.py: pairs scoring 0.9 and up mostly yes, below mostly no.
		stub := func(noisy bool) []JudgedScore {
			sample := make([]JudgedScore, 0, 100)
			for n := range 100 {
				// The reference's score is round(0.5 + n*0.005, 3), at least 0.9 from n = 80 on.
				yes := n >= 80 && n%20 != 0 || n < 80 && n%7 == 0
				sample = append(sample, JudgedScore{Score: math.Round((0.5+float64(n)*0.005)*1000) / 1000, Yes: yes && !(noisy && n%5 == 0)})
			}
			return sample
		}
		tolerance, _ := readWorkedExamples(t)
		judge := JudgeCounts{95, 100, 95, 100}
		choice := testcheck.Must(ThresholdRule{Target: 0.8, MinYouden: 0.5, MinSample: 10}.Choose(stub(false), []float64{0.95, 0.92, 0.88, 0.97}, judge))(t)
		// The reference's choose_threshold at the pin gives value 0.895 of 21 sampled pairs, 19 judged yes, recall 0.75,
		// corrected precision 0.9497354497354499 within [0.8031156670920033, 1].
		if choice.Value != 0.895 || choice.Sampled != 21 || choice.JudgedYes != 19 || choice.Recall != 0.75 || choice.Precision.High != 1 ||
			math.Abs(choice.Precision.Rate-0.9497354497354499) > tolerance || math.Abs(choice.Precision.Low-0.8031156670920033) > tolerance {
			t.Errorf("choice = %+v, want 0.895 of 21 pairs, 19 yes, recall 0.75, precision 0.94973545 in [0.80311567, 1]", choice)
		}
		refusals := []struct {
			rule   ThresholdRule
			sample []JudgedScore
			judge  JudgeCounts
			reason string
		}{
			{ThresholdRule{Target: 0.95, MinYouden: 0.5, MinSample: 10}, stub(true), judge, "no threshold reaches a corrected precision of 0.95 at its lower bound"},
			{ThresholdRule{Target: 0.8, MinYouden: 0.5, MinSample: 200}, stub(false), judge, "no threshold reaches a corrected precision of 0.8 at its lower bound"},
			{ThresholdRule{Target: 0.8, MinYouden: 0.5, MinSample: 30}, stub(false), JudgeCounts{50, 100, 55, 100}, "the judge separates too little: se + sp - 1 = 0.0500, below 0.5"},
		}
		for _, refusal := range refusals {
			_, err := refusal.rule.Choose(refusal.sample, nil, refusal.judge)
			if want := (&CalibrationRefusal{}); !errors.As(err, &want) || want.Reason != refusal.reason {
				t.Errorf("%+v chose %v, want the refusal %q", refusal.rule, err, refusal.reason)
			}
		}
		// A value the caller does not admit is passed over for the next one that meets the target.
		admitted := testcheck.Must(ThresholdRule{Target: 0.8, MinYouden: 0.5, MinSample: 10, Admissible: func(value float64) bool { return value != choice.Value }}.Choose(stub(false), nil, judge))(t)
		if admitted.Value != 0.9 || admitted.Recall != 0 {
			t.Errorf("with 0.895 not admitted the rule chose %v with recall %v, want 0.9 and recall 0 with no constructed positives", admitted.Value, admitted.Recall)
		}
	})

	t.Run("golden m2's recorded outcomes resolve as the reference resolved them", func(t *testing.T) {
		t.Parallel()
		data := testcheck.Must(os.ReadFile(referenceThresholds))(t)
		if sum := sha256.Sum256(data); hex.EncodeToString(sum[:]) != referenceThresholdsSHA256 {
			t.Fatalf("%s is not the pinned golden m2 threshold dump", referenceThresholds)
		}
		evidence := ThresholdEvidence{}
		type recorded struct {
			name, value, status string
			binding             *CalibrationBinding
			refused             string
		}
		var rows []recorded
		lines := bufio.NewScanner(bytes.NewReader(data))
		for lines.Scan() {
			var row struct{ Evidence, Name, Status, Value string }
			testcheck.NoError(t, json.Unmarshal(lines.Bytes(), &row))
			var held struct {
				Inputs  json.RawMessage `json:"inputs"`
				Refused string          `json:"refused"`
			}
			testcheck.NoError(t, json.Unmarshal([]byte(row.Evidence), &held))
			entry := recorded{name: row.Name, value: row.Value, status: row.Status, refused: held.Refused}
			if held.Inputs != nil {
				entry.binding = &CalibrationBinding{}
				testcheck.NoError(t, json.Unmarshal(held.Inputs, entry.binding))
				// The binding re-encodes to the reference's canonical bytes, so its digest is the reference's key.
				if encoded := canonicalJSON(*entry.binding); !bytes.Equal(encoded, held.Inputs) {
					t.Errorf("%s: binding encodes as %s, the reference wrote %s", row.Name, encoded, held.Inputs)
				}
				outcome := RefusedFor(held.Refused)
				if row.Status == "calibrated" {
					outcome = CalibratedTo(row.Value)
				}
				evidence.Record(row.Name, *entry.binding, outcome)
			}
			rows = append(rows, entry)
		}
		testcheck.NoError(t, lines.Err())
		statuses := map[string]int{}
		for _, row := range rows {
			statuses[row.status]++
			producer, want := ProducerState{}, ResolvedThreshold{Value: row.value, Calibrated: row.status == "calibrated", Reason: row.refused}
			if row.binding != nil {
				producer = ProducerOn(*row.binding)
			} else {
				want.Reason = "no stage calibrates it"
			}
			// An uncalibrated row holds the configured value; a calibrated one is related-groups', whose configured
			// value is the one it last recorded.
			if got := evidence.Resolve(row.name, row.value, producer); got != want {
				t.Errorf("%s resolves to %+v, the reference recorded %+v", row.name, got, want)
			}
		}
		if statuses["calibrated"] != 1 || statuses["uncalibrated"] != 11 {
			t.Errorf("golden m2 holds %v, want one calibrated threshold and eleven uncalibrated", statuses)
		}
	})

	t.Run("a calibration applies only on the population, recipe and vector dimensions it ran on", func(t *testing.T) {
		t.Parallel()
		const name, configured, calibrated = "related-groups.min_question", "0.9", "0.952299"
		model := "stub-model"
		digest := func(label string) string { sum := sha256.Sum256([]byte(label)); return hex.EncodeToString(sum[:]) }
		// The search identity key of the embedder's vectors at a dimension; the embedding owner derives it, and here
		// it need only change with the dimension.
		vectors := func(dimension int) string {
			return digest(fmt.Sprintf("%s search identity at %d dimensions", model, dimension))
		}
		population := digest("related-groups input set")
		bound := func(change func(*ProducerInputs, *CalibrationBinding)) CalibrationBinding {
			inputs := ProducerInputs{InputSet: population, Vectors: vectors(256)}
			binding := CalibrationBinding{Config: digest("related-groups configuration"), Producer: "related-groups", Roles: map[string]*string{"embedder": &model}}
			change(&inputs, &binding)
			binding.Inputs = inputs.Hash()
			return binding
		}
		ranOn := bound(func(*ProducerInputs, *CalibrationBinding) {})
		evidence := ThresholdEvidence{}
		evidence.Record(name, ranOn, CalibratedTo(calibrated))
		qualified := ResolvedThreshold{Value: calibrated, Calibrated: true}
		skipped := ResolvedThreshold{Value: configured, Reason: "related-groups has not run on the current inputs"}
		otherModel := "another-model"
		halved := bound(func(inputs *ProducerInputs, _ *CalibrationBinding) { inputs.Vectors = vectors(128) })
		changes := map[string]CalibrationBinding{
			"vector dimensions": halved,
			"population":        bound(func(inputs *ProducerInputs, _ *CalibrationBinding) { inputs.InputSet = digest("another input set") }),
			"configuration":     bound(func(_ *ProducerInputs, binding *CalibrationBinding) { binding.Config = digest("another configuration") }),
			"embedder model": bound(func(_ *ProducerInputs, binding *CalibrationBinding) {
				binding.Roles = map[string]*string{"embedder": &otherModel}
			}),
			"an absent role": bound(func(_ *ProducerInputs, binding *CalibrationBinding) {
				binding.Roles = map[string]*string{"embedder": &model, "judge": nil}
			}),
		}
		for _, change := range slices.Sorted(maps.Keys(changes)) {
			if got := evidence.Resolve(name, configured, ProducerOn(changes[change])); got != skipped {
				t.Errorf("with its %s changed and the calibrator skipped, %s resolves to %+v, want %+v", change, name, got, skipped)
			}
		}
		if got := evidence.Resolve(name, configured, ProducerOn(bound(func(*ProducerInputs, *CalibrationBinding) {}))); got != qualified {
			t.Errorf("a matching replay resolves to %+v, want the qualified %+v", got, qualified)
		}
		// A refusal on the halved vectors leaves the configured value with its reason; the calibration on the full ones
		// stays addressable.
		evidence.Record(name, halved, RefusedFor("no threshold reaches a corrected precision of 0.9 at its lower bound"))
		refused := ResolvedThreshold{Value: configured, Reason: "no threshold reaches a corrected precision of 0.9 at its lower bound"}
		if got := evidence.Resolve(name, configured, ProducerOn(halved)); got != refused {
			t.Errorf("after a refusal on the halved vectors, %s resolves to %+v, want %+v", name, got, refused)
		}
		if got := evidence.Resolve(name, configured, ProducerOn(ranOn)); got != qualified {
			t.Errorf("after a refusal elsewhere, the vectors it calibrated on resolve to %+v, want %+v", got, qualified)
		}
		cannot := ResolvedThreshold{Value: configured, Reason: "related-groups cannot run: models.embedder is not configured"}
		if got := evidence.Resolve(name, configured, ProducerCannotRun("related-groups", "models.embedder is not configured")); got != cannot {
			t.Errorf("a producer that cannot run resolves to %+v, want %+v", got, cannot)
		}
		if noVectors := (ProducerInputs{InputSet: population}); noVectors.Hash() != population {
			t.Errorf("a producer reading no vectors hashes its inputs as %s, want its input set's %s", noVectors.Hash(), population)
		}
	})

	t.Run("tensorstats.Quantile is not the reference's nearest-rank quantile", func(t *testing.T) {
		t.Parallel()
		// media/alignment.py quantile_threshold and slop/topics.py quantile take the k-th smallest, k = ceil(f n): of
		// [1 2 3 4] at one half, 2. Quantile interpolates between order statistics: 2.5.
		if got := Quantile([]float64{1, 2, 3, 4}, 0.5); got != 2.5 {
			t.Errorf("Quantile([1 2 3 4], 0.5) = %v, want 2.5, which the reference's nearest-rank 2 is not", got)
		}
		// numpy's median (dedup/related.py's scale) is the mean of the middle two, (a + b)/2; Quantile at one half is
		// a + (b - a)/2, which differs from it in the last place: of [0.1 0.7], 0.4 against 0.39999999999999997.
		middle := []float64{0.1, 0.7}
		if got, numpy := Quantile(middle, 0.5), (middle[0]+middle[1])/2; got != 0.4 || numpy == got {
			t.Errorf("Quantile([0.1 0.7], 0.5) = %v against numpy's %v, want 0.4 and a difference", got, numpy)
		}
	})
}
