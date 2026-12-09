package trainingworkflow

import (
	"errors"
	"io/fs"
	"path/filepath"

	"overgo/internal/clioptions"
	"overgo/internal/jsonfile"
)

// RecordedCommandFile is the file a route's run writes beside the checkpoint it publishes: the route and the arguments
// that trained it, from which validate re-runs the checkpoint's training proof whatever the model or modality. Proofs
// had routed by the objective's kind, and a route whose inputs were chosen by hand, as the caption projector's are,
// could prove no checkpoint it trained (vision-bridge-9b, 2026-12-09).
const RecordedCommandFile = "training-command.json"

// RecordedCommand is a run of a cmd/train route as its checkpoint's folder keeps it.
type RecordedCommand struct {
	Route string   `json:"route"`
	Args  []string `json:"args"`
}

// RecordCommand writes the command beside the checkpoint published in directory.
func RecordCommand(directory string, command RecordedCommand) error {
	return jsonfile.Write(filepath.Join(directory, RecordedCommandFile), command, clioptions.PrivateFileMode)
}

// ReadRecordedCommand reads the command that trained the checkpoint in directory, found false where its run recorded
// none, as a run before commands were recorded did not.
func ReadRecordedCommand(directory string) (RecordedCommand, bool, error) {
	var command RecordedCommand
	err := jsonfile.DecodeStrict(filepath.Join(directory, RecordedCommandFile), &command)
	if errors.Is(err, fs.ErrNotExist) {
		return RecordedCommand{}, false, nil
	}
	return command, err == nil, err
}
