// Package publication reads the identity and bytes of a published scorecard
// without linking the model implementations that judge its rows.
package publication

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/runrecord"
	"overgo/internal/strictjson"
)

// A published record is named by the time it was published, so the
// directory lists its records oldest first; the directory sits beside the
// store, outside the module.
const (
	recordDirectory = "scorecards"
	recordPrefix    = "scorecard-"
	recordSuffix    = ".json"
	recordTime      = "20060102T150405Z"
)

// Record holds the published fields with rows decoded as the reader requests.
// A cell's producing CodeCommit is separate; publication does not prove currency.
// Name is the file it was read from.
type Record[Row any] struct {
	Commit string `json:"commit"`
	// Cycle is the commit of the measurement run that published the record once its cells phase had passed: the run
	// measured or credited there every cell it chose, a credited cell's command and inputs being the ones its reading
	// was taken under, so each reading of a row the run chose stands at Cycle whatever commit it was taken at. None on a
	// record a run published after cells that did not pass, whose readings stand each at the commit it was taken at
	// (LandingsThatMovedTheSurface).
	Cycle string `json:"cycle,omitzero"`
	// Commands holds the command digest for each bound cell covered by the
	// cycle. An absent entry requires measurement before it can be reused.
	Commands map[string]string `json:"cell_commands,omitempty"`
	// Machine is the machine the record's readings were taken on, and it was published on; none on a record published
	// before records named theirs, whose cells came from any machine the store's readings were taken on, and which is
	// compared with no workflow reference (WorkflowReference.Machine).
	Machine runrecord.Machine `json:"machine,omitzero"`
	// MachineIdentity is the GPU driver, the cards and the device libraries the record was published under, in
	// plan.MachineIdentity's words, which Machine does not name: a cycle under others measures every cell (cmd/validate
	// reachedCells). None on a record published before records named it, which covers no cell of any.
	MachineIdentity string `json:"machine_identity,omitzero"`
	Rows            []Row  `json:"rows"`
	Name            string `json:"-"`
	// Digest is the hex SHA-256 of the file it was read from, as published, whatever the store judges of its readings
	// since (History): what a measurement run's record names its publication by (cmd/validate -check-cycle).
	Digest string `json:"-"`
}

// Directory is where the scorecards of the store at root are published.
func Directory(root string) string {
	return filepath.Join(filepath.Dir(root), recordDirectory)
}

// Name returns the file name for a publication at the given time.
func Name(at time.Time) string {
	return recordPrefix + at.UTC().Format(recordTime) + recordSuffix
}

// Matches reports whether a directory entry names a scorecard.
func Matches(name string) bool {
	return strings.HasPrefix(name, recordPrefix) && strings.HasSuffix(name, recordSuffix)
}

// Published returns the publication time encoded in a scorecard file name.
func Published(name string) (time.Time, bool) {
	stamp, prefixed := strings.CutPrefix(name, recordPrefix)
	stamp, suffixed := strings.CutSuffix(stamp, recordSuffix)
	published, err := time.Parse(recordTime, stamp)
	return published, prefixed && suffixed && err == nil
}

// CycleIdentity reads only the identity of a named cycle publication.
// Reading and judging historical rows belongs to scorecard.History.
func CycleIdentity(store, name string) (commit, digest string, err error) {
	if _, published := Published(name); !published {
		return "", "", fmt.Errorf("no published scorecard named %q", name)
	}
	data, err := os.ReadFile(filepath.Join(Directory(store), name))
	if err != nil {
		return "", "", fmt.Errorf("read published scorecard %q: %w", name, err)
	}
	record, err := Decode[json.RawMessage](name, data)
	if err != nil {
		return "", "", err
	}
	if record.Cycle == "" || record.Cycle != record.Commit {
		return "", "", fmt.Errorf("%s has no successful cells phase bound to its cycle", name)
	}
	return record.Commit, record.Digest, nil
}

// Decode decodes and identifies the same bytes of one publication.
func Decode[Row any](name string, data []byte) (Record[Row], error) {
	published, _, err := artifact.Identify(artifact.KindFile, bytes.NewReader(data))
	if err != nil {
		return Record[Row]{}, err
	}
	record := Record[Row]{Name: name, Digest: published.DigestHex()}
	if err := strictjson.DecodeBytes(data, &record); err != nil {
		return Record[Row]{}, err
	}
	return record, nil
}
