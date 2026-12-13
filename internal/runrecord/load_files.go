package runrecord

import (
	"encoding/json"
	"fmt"
	"io"
	"os"

	"overgo/internal/artifact"
	"overgo/internal/modelartifact"
)

// LoadFiles are the files of the inventories, the files a load of their model reads, each once, in the order the
// inventories list them: what recipe measure drops from the page cache before its clock.
func LoadFiles(inventories ...modelartifact.Inventory) []string {
	var files []string
	listed := map[string]bool{}
	for _, inventory := range inventories {
		for _, location := range inventory.Locations {
			if location.Kind == artifact.LocationFile && !listed[location.Value] {
				listed[location.Value] = true
				files = append(files, location.Value)
			}
		}
	}
	return files
}

// WriteLoadFiles writes to w, as JSON, each of the files a measured load reads with its size now (RestorationInput):
// the one listing recipe load-files gives for a serving load and cmd/train -load-files for a training load, which a
// restoration control freezes as its inputs (validate -restoration-controls freeze).
func WriteLoadFiles(w io.Writer, files ...string) error {
	inputs := make([]RestorationInput, 0, len(files))
	for _, file := range files {
		info, err := os.Stat(file)
		if err != nil {
			return fmt.Errorf("runrecord: a file the load reads: %w", err)
		}
		inputs = append(inputs, RestorationInput{Path: file, Bytes: uint64(info.Size())})
	}
	return json.NewEncoder(w).Encode(inputs)
}
