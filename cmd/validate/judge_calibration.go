package main

import (
	"errors"
	"path/filepath"

	"overgo/internal/evaluation"
	"overgo/internal/jsonfile"
)

// judgeCalibration is the cell that calibrates the judge: the projection of the model a suite the judge is calibrated
// on names as its judge (evaluation.JudgeCalibrations) answers that suite's outputs again, unchanged and degraded, as
// itself, and each degradation's reading is a held-out cell of the judge's row. Its command is measured when what it
// reads changes: the judge's code, the suites and their media, the machine (cellCode, reachedCells); an unchanged
// judge, question and picture are asked nothing again (evaluation.Answerer).
const judgeCalibration = "judge-calibration"

// judgeCalibrationPackages are the packages a judge's calibration runs: the runner and projector the judge answers
// through and the code that opens them, the evaluation that asks and reads it, and the clip writer its degraded clips
// are written by.
var judgeCalibrationPackages = []string{
	"overgo/internal/inference", "overgo/internal/projector", "overgo/internal/modelcli", "overgo/internal/evaluation", "overgo/internal/latentvideo",
}

// calibratedJudges are the judges the suites of the datasets root the judge is calibrated on name, by the file name each
// names its judge by; a suite the root does not hold names none.
func calibratedJudges(datasets string) (map[string]bool, error) {
	judges := map[string]bool{}
	for _, calibration := range evaluation.JudgeCalibrations {
		var suite struct {
			Judge string `json:"judge"`
		}
		if kept, err := jsonfile.DecodeKept(filepath.Join(datasets, calibration.Suite), &suite); err != nil || !kept {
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

// judgeCalibrationRun is the command that calibrates a judge's cell into the store the run selected: evaluate's
// calibration of the judge's weights through the projector its active projection recipe binds.
func judgeCalibrationRun(cell ModelValidation) ([]string, error) {
	if cell.Location == "" || cell.Projector == "" {
		return nil, errors.New("a judge's calibration runs on the judge's weights and the projector bytes its active projection recipe binds")
	}
	return []string{"run", "./cmd/evaluate", "-build-judge-calibration", cell.Location, "-projector", cell.Projector}, nil
}
