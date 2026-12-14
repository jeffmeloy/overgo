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

// TestCacheCoresCountTheCoresOfOneCache holds cacheCoresUnder to the topology it reads: four cores of two threads in
// two caches of two cores each are two cores a cache, the last level is the highest one a processor names whatever its
// index, a cache whose cores the affinity halves counts the cores left, and a processor that names no cache is an error.
// CacheCores on this machine counts at least one core and no more than Cores.
func TestCacheCoresCountTheCoresOfOneCache(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	// Processors 0-3 are four cores, each with a second thread at n+4; cores 0 and 1 share one last-level cache, 2 and 3
	// another. The level 2 cache is each core's own, listed after the shared level 3 to show the order does not matter.
	for processor := range 8 {
		core := processor % 4
		dir := filepath.Join(fmt.Sprintf("cpu%d", processor))
		testcheck.WriteTextFile(t, root, filepath.Join(dir, "topology", "core_cpus_list"), fmt.Sprintf("%d,%d\n", core, core+4))
		cache := map[int]string{0: "0-1,4-5", 1: "0-1,4-5", 2: "2-3,6-7", 3: "2-3,6-7"}[core]
		testcheck.WriteTextFile(t, root, filepath.Join(dir, "cache", "index0", "level"), "3\n")
		testcheck.WriteTextFile(t, root, filepath.Join(dir, "cache", "index0", "shared_cpu_list"), cache+"\n")
		testcheck.WriteTextFile(t, root, filepath.Join(dir, "cache", "index1", "level"), "2\n")
		testcheck.WriteTextFile(t, root, filepath.Join(dir, "cache", "index1", "shared_cpu_list"), fmt.Sprintf("%d,%d\n", core, core+4))
	}
	testcheck.WriteTextFile(t, root, filepath.Join("cpu8", "topology", "core_cpus_list"), "8\n")
	for _, test := range []struct {
		allowed []int
		cores   int
	}{
		{allowed: []int{0, 1, 2, 3, 4, 5, 6, 7}, cores: 2},
		{allowed: []int{0, 4, 2, 3}, cores: 2},
		{allowed: []int{0, 4, 2}, cores: 1},
	} {
		if cores := testcheck.Must(cacheCoresUnder(root, test.allowed))(t); cores != test.cores {
			t.Errorf("the processors %v share a cache with at most %d cores, want %d", test.allowed, cores, test.cores)
		}
	}
	if _, err := cacheCoresUnder(root, []int{8}); err == nil {
		t.Error("a processor that names no cache was counted")
	}
	cache, measured, err := CacheCores()
	cores, _, coresErr := Cores()
	if err != nil || coresErr != nil || !measured || cache < 1 || cache > cores {
		t.Errorf("CacheCores = %d, %t, %v; Cores = %d, %v", cache, measured, err, cores, coresErr)
	}
}
