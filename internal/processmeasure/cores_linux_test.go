package processmeasure

import (
	"fmt"
	"path/filepath"
	"testing"

	"overgo/internal/testcheck"
)

// TestCoresCountEachCoreOnce holds coresUnder to the topology it reads: two threads of a core are one core, a core
// whose threads the affinity leaves out is none, a kernel before core_cpus_list is read through thread_siblings_list,
// and a processor the topology does not name is an error. Cores on this machine counts at least one core and no more
// than the processors its affinity allows.
func TestCoresCountEachCoreOnce(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	// Two cores of two threads each, numbered as Linux numbers an SMT machine's: a core's threads are n and n+2.
	for processor, siblings := range []string{"0,2", "1,3", "0,2", "1,3"} {
		testcheck.WriteTextFile(t, root, filepath.Join(fmt.Sprintf("cpu%d", processor), "topology", "core_cpus_list"), siblings+"\n")
	}
	testcheck.WriteTextFile(t, root, filepath.Join("cpu4", "topology", "thread_siblings_list"), "4\n")
	for _, test := range []struct {
		allowed []int
		cores   int
	}{
		{allowed: []int{0, 1, 2, 3}, cores: 2},
		{allowed: []int{0, 2}, cores: 1},
		{allowed: []int{0, 1}, cores: 2},
		{allowed: []int{0, 1, 2, 3, 4}, cores: 3},
	} {
		if cores := testcheck.Must(coresUnder(root, test.allowed))(t); cores != test.cores {
			t.Errorf("the processors %v are %d cores, want %d", test.allowed, cores, test.cores)
		}
	}
	if _, err := coresUnder(root, []int{5}); err == nil {
		t.Error("a processor the topology does not name was counted")
	}
	allowed := testcheck.Must(affinity())(t)
	cores, measured, err := Cores()
	if err != nil || !measured || cores < 1 || cores > len(allowed) {
		t.Errorf("Cores = %d, %t, %v; the affinity allows %d processors", cores, measured, err, len(allowed))
	}
}
