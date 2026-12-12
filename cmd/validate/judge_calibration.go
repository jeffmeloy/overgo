package main

import "errors"

// judgeCalibration is the cell that calibrates the judge: the projection of the model a suite the judge is calibrated
// on names as its judge (evaluation.JudgeCalibrations) answers that suite's outputs again, unchanged and degraded, as
// itself, and each degradation's reading is a held-out cell of the judge's row. Its command is measured when what it
// reads changes: the judge's code, the suites and their media, the machine (cellCode, reachedCells); an unchanged
// judge, question and picture are asked nothing again (evaluation.Answerer).
const judgeCalibration = "judge-calibration"

// judgeCalibrationRun is the command that calibrates a judge's cell into the store the run selected: evaluate's
// calibration of the judge's weights through the projector its active projection recipe binds.
func judgeCalibrationRun(cell ModelValidation) ([]string, error) {
	if cell.Location == "" || cell.Projector == "" {
		return nil, errors.New("a judge's calibration runs on the judge's weights and the projector bytes its active projection recipe binds")
	}
	return []string{"run", "./cmd/evaluate", "-build-judge-calibration", cell.Location, "-projector", cell.Projector}, nil
}
