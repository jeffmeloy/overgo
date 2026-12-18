package evaluation

import (
	"cmp"
	"errors"
	"fmt"
	"maps"
	"path/filepath"
	"slices"
	"strings"

	"overgo/internal/dataroot"
	"overgo/internal/jsonfile"
	"overgo/internal/runrecord"
	"overgo/internal/textcheck"
)

// OutputVersions declares a suite that asks about each of its outputs in several versions, each case's group naming its
// version and output as <version>/<output>: Reference is the version the others are read against, and Compared the
// others, each the outputs made worse one way, as the judge's calibration writes its outputs again blurred, noised,
// frozen and swapped for another prompt's (JudgeCalibrations). A judged reading of the suite records, beside its share,
// each compared version's reading against the reference (VersionReadings).
type OutputVersions struct {
	Reference string   `json:"reference"`
	Compared  []string `json:"compared"`
}

// JudgeCalibration is a suite whose own outputs calibrate the judge it names (cmd/evaluate -build-judge-calibration):
// the first Outputs of the pictures or clips it asks about, read from Media, written again unchanged and made worse each
// way that applies, and asked again of that judge as itself, the suite's own questions and the fidelity questions; or,
// Pairwise, every picture of the render in Media set beside each version of itself, as a preset's pairwise reading
// sets the reference's pictures beside the preset's. Suite and Media are relative to the data root's datasets.
type JudgeCalibration struct {
	Suite, Media string
	Outputs      int
	Pairwise     bool
}

// JudgeCalibrations are the suites the judge is calibrated on: the first 12 pictures Krea-2-Turbo drew for the TIFA
// suite and the first 10 clips Wan2.1-T2V-1.3B drew at 81 frames and 832 x 480, and MOSS-Image-SFT's pictures of the
// held-out suite drawn at a person's size, read pairwise. The judge each suite names (GeneratedAnswerSuite.Judge,
// CalibratedJudges) is calibrated on it each cycle; a second judge answers the same suites when asked, its readings on
// its own row beside its agreement with the named judge, rank by rank (the scorecard's judge agreement).
var JudgeCalibrations = []JudgeCalibration{
	{Suite: "tifa_v1.0/krea-2-turbo-suite.json", Media: "tifa_v1.0/krea-2-turbo", Outputs: 12},
	{Suite: "VidGen/wan2.1-generated-832-suite.json", Media: "VidGen/wan2.1-generated-832", Outputs: 10},
	{Suite: "tifa_v1.0/moss-image-sft-person-suite.json", Media: "tifa_v1.0/moss-image-sft-person", Pairwise: true},
}

// CalibratedJudges are the judges the suites of the datasets root a judge is calibrated on (JudgeCalibrations) name, by
// the file name each names its judge by; a suite the root does not hold names none.
func CalibratedJudges(datasets string) (map[string]bool, error) {
	judges := map[string]bool{}
	for _, calibration := range JudgeCalibrations {
		var suite struct {
			Judge string `json:"judge"`
		}
		if kept, err := jsonfile.DecodeKept(dataroot.ReadPath(filepath.Join(datasets, calibration.Suite)), &suite); err != nil || !kept {
			if err != nil {
				return nil, err
			}
			continue
		}
		if suite.Judge != "" {
			judges[suite.Judge] = true
		}
	}
	return judges, nil
}

// The metrics a suite of versions records of each compared version, each named by its prefix and the version: how many
// outputs the version had fewer of their questions answered right on than the reference, more, and as many. More lower,
// and fewer higher or the same, is a judge that sees more of what the version changed.
const (
	versionLowerMetric  = "outputs-lower."
	versionHigherMetric = "outputs-higher."
	versionSameMetric   = "outputs-same."
)

// IsVersionMetric reports whether the metric names a compared version's reading.
func IsVersionMetric(name string) bool { return strings.HasPrefix(name, versionLowerMetric) }

// VersionReading is a compared version's reading against its suite's reference version (OutputVersions), as a judged
// reading records it: of the outputs both were asked about, how many the version had fewer of their questions answered
// right on, more, and as many. Metric names the record's count of the outputs lower, which names the reading.
type VersionReading struct {
	Version string `json:"version"`
	Metric  string `json:"metric"`
	Lower   uint64 `json:"lower"`
	Higher  uint64 `json:"higher"`
	Same    uint64 `json:"same"`
}

// validate refuses versions with no reference or none compared, a version named twice or by a name a metric cannot
// carry, a case whose group names no declared version and output, and a compared version that does not ask about every
// output the reference does and no other.
func (v OutputVersions) validate(cases []GeneratedAnswerCase) error {
	versions := append([]string{v.Reference}, v.Compared...)
	if v.Reference == "" || len(v.Compared) == 0 {
		return errors.New("evaluation: a suite of versions names its reference version and at least one compared with it")
	}
	for at, version := range versions {
		if !textcheck.LowerIdentifier(version, len(version)) || slices.Contains(versions[:at], version) {
			return fmt.Errorf("evaluation: version %q is named twice or is no lower-case identifier", version)
		}
	}
	outputs := map[string]map[string]bool{}
	for _, testCase := range cases {
		version, output, grouped := strings.Cut(testCase.Group, "/")
		if !grouped || output == "" || !slices.Contains(versions, version) {
			return fmt.Errorf("evaluation: case %s's group %q names no declared version and output", testCase.Name, testCase.Group)
		}
		if outputs[version] == nil {
			outputs[version] = map[string]bool{}
		}
		outputs[version][output] = true
	}
	for _, version := range v.Compared {
		if !maps.Equal(outputs[version], outputs[v.Reference]) {
			return fmt.Errorf("evaluation: version %s asks about other outputs than the reference %s", version, v.Reference)
		}
	}
	return nil
}

// Metrics are the readings a judged reading of the suite records of each compared version, from whether each case was
// answered right (accepted, in the cases' order; none before the suite is answered): each output's net, the cases of
// the version it answered right less the reference's, read as presetVerdict reads a pairwise reading's media.
func (v OutputVersions) Metrics(cases []GeneratedAnswerCase, accepted []bool) []runrecord.Metric {
	right := map[string]map[string]int64{}
	for at, testCase := range cases {
		version, output, _ := strings.Cut(testCase.Group, "/")
		if right[version] == nil {
			right[version] = map[string]int64{}
		}
		// Every output is counted, one answered nothing right at zero.
		answered := int64(0)
		if at < len(accepted) && accepted[at] {
			answered = 1
		}
		right[version][output] += answered
	}
	var metrics []runrecord.Metric
	for _, version := range v.Compared {
		var lower, higher, same uint64
		nets := map[string]int64{}
		for output, kept := range right[v.Reference] {
			nets[output] = right[version][output] - kept
			switch {
			case nets[output] < 0:
				lower++
			case nets[output] > 0:
				higher++
			default:
				same++
			}
		}
		read := GroupedPresetVerdict(version, higher, lower, same, nets)
		metrics = append(metrics,
			runrecord.Metric{Name: versionLowerMetric + version, Value: float64(read.Losses), Direction: runrecord.DirectionMaximize},
			runrecord.Metric{Name: versionHigherMetric + version, Value: float64(read.Wins), Direction: runrecord.DirectionMinimize},
			runrecord.Metric{Name: versionSameMetric + version, Value: float64(read.Ties), Direction: runrecord.DirectionMinimize})
	}
	return metrics
}

// VersionReadings are the readings of compared versions a judged reading's metrics carry (OutputVersions.Metrics), by
// version; none for a reading of a suite of no versions.
func VersionReadings(metrics map[string]float64) []VersionReading {
	var readings []VersionReading
	for name, lower := range metrics {
		version, compared := strings.CutPrefix(name, versionLowerMetric)
		if !compared {
			continue
		}
		readings = append(readings, VersionReading{Version: version, Metric: name, Lower: uint64(lower),
			Higher: uint64(metrics[versionHigherMetric+version]), Same: uint64(metrics[versionSameMetric+version])})
	}
	slices.SortFunc(readings, func(left, right VersionReading) int { return cmp.Compare(left.Version, right.Version) })
	return readings
}
