package landing

import (
	"bytes"
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"strconv"
	"syscall"
)

// processes is where the machine lists its processes, each a directory named by its id holding its environment.
const processes = "/proc"

// GateTempUsers are the processes but self whose environment names dir as their temporary folder (TMPDIR), read from
// the machine's process list; a machine whose list cannot be read says so, and the folder is then left as it is.
func GateTempUsers(dir string, self int) ([]int, error) {
	entries, err := os.ReadDir(processes)
	if err != nil {
		return nil, err
	}
	naming := []byte("TMPDIR=" + dir)
	var users []int
	for _, entry := range entries {
		pid, err := strconv.Atoi(entry.Name())
		if err != nil || pid == self {
			continue
		}
		// A process another user runs, or one that ended as it was read, is not one of the gate's.
		// A process that ended as it was read says it is gone (ESRCH) or absent; another user's is not readable.
		environment, err := os.ReadFile(filepath.Join(processes, entry.Name(), "environ"))
		if errors.Is(err, fs.ErrNotExist) || errors.Is(err, syscall.ESRCH) || errors.Is(err, fs.ErrPermission) {
			continue
		}
		if err != nil {
			return nil, err
		}
		for variable := range bytes.SplitSeq(environment, []byte{0}) {
			if bytes.Equal(variable, naming) {
				users = append(users, pid)
				break
			}
		}
	}
	return users, nil
}

// EmptyGateTemp removes what the gate's folder dir holds when no process but self runs with it as its temporary folder
// (users), and says how many entries went: a test stopped mid-run, a landing killed or a go command ended by a signal
// leaves its folders there, where no session's own cleanup reaches (4.8 GB in 1,062 entries in the four hours after
// 67027ca6c moved the folder onto the data volume; working-folders-in-data-root). Where the users cannot be read,
// nothing is removed.
func EmptyGateTemp(dir string, self int, users func(dir string, self int) ([]int, error)) (int, error) {
	live, err := users(dir, self)
	if err != nil || len(live) > 0 {
		return 0, err
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		return 0, err
	}
	var failed error
	removed := 0
	for _, entry := range entries {
		if err := os.RemoveAll(filepath.Join(dir, entry.Name())); err != nil {
			failed = errors.Join(failed, err)
			continue
		}
		removed++
	}
	return removed, failed
}
