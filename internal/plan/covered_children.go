package plan

import (
	"context"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"overgo/internal/processcontrol"
)

// errChildUnread is a covered run one of whose processes left no coverage, or left some unnamed: what it executed is
// not known, as a process of another program's is not (spawnStarters).
var errChildUnread = errors.New("a process of the run left no coverage it can be read by")

// counterProcess is the process whose counters the file named wrote, as go's coverage names the file
// ("covcounters.<meta hash>.<process>.<time>", internal/coverage's CounterFileTempl): none for any other file, a
// counters file still being written ("tmp." before it) among them.
func counterProcess(name string) (string, bool) {
	parts := strings.Split(name, ".")
	if len(parts) != 4 || parts[0] != "covcounters" {
		return "", false
	}
	return parts[2], true
}

// coveredChildren reads the coverage folder of a covered run whose test binary wrote profile, or of a command built
// covered (CommandReach), which writes none: how many processes of the module's code the run started under it
// (processcontrol.StartedFile), and the profile of what they and the binary executed. A test's folder that holds neither
// counters nor names was handed to no run of the binary (go test ran the test itself), and profile says it all.
// Otherwise the processes that wrote counters must be the named ones and one more, the binary's own, the command's top
// process for a command: a named child that wrote none, killed or still running, and a writer no one named, a child
// started some other way that inherited GOCOVERDIR, make the run errChildUnread, with the named children counted, and
// its test is held to its package reach and keeps no reads; none is read as a child that executed nothing. Where
// children were named, or the run is a command's, the profile is the union of all, which go's coverage tool writes in
// the folder.
func coveredChildren(root, folder, profile string) (int, string, error) {
	listed, err := os.ReadFile(filepath.Join(folder, processcontrol.StartedFile))
	if err != nil && !errors.Is(err, fs.ErrNotExist) {
		return 0, "", err
	}
	started := strings.Fields(string(listed))
	entries, err := os.ReadDir(folder)
	if err != nil {
		return len(started), "", err
	}
	wrote := map[string]bool{}
	for _, entry := range entries {
		if process, counters := counterProcess(entry.Name()); counters {
			wrote[process] = true
		}
	}
	silent := slices.DeleteFunc(slices.Clone(started), func(process string) bool { return wrote[process] })
	unnamed := len(wrote) - (len(started) - len(silent))
	switch {
	case len(started) == 0 && len(wrote) == 0 && profile != "":
		return 0, profile, nil
	case len(silent) > 0 || unnamed != 1:
		return len(started), "", fmt.Errorf("%w: of the %d processes named, %v wrote no counters, and %d processes wrote counters", errChildUnread, len(started), silent, len(wrote))
	case len(started) == 0 && profile != "":
		return 0, profile, nil
	}
	merged := filepath.Join(folder, "all.out")
	output, err := processcontrol.CombinedOutput(context.Background(), processcontrol.Command{Path: "go", Args: []string{"tool", "covdata", "textfmt", "-i=" + folder, "-o=" + merged}, Dir: root})
	if err != nil {
		return len(started), "", fmt.Errorf("merging the coverage of the run's %d processes: %w: %s", len(started)+1, err, strings.TrimSpace(string(output)))
	}
	return len(started), merged, nil
}
