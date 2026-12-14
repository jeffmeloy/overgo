package repoanalysis

import (
	"bufio"
	"io/fs"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// TestNoKernelStripsVolatile holds every read of memory a kernel declares volatile to a load that fetches it again. A
// const_cast to a const pointer can only strip volatile (adding const needs no cast), and a load through the pointer it
// makes compiles to ld.global.nc, the read-only path, defined only for memory nothing writes while the kernel runs.
// Strata's mapped copies read the host's doorbell rows so (8cc359407), and TestFlashNextWindowRowsAreTheSingleTokenSteps
// read a row the host had replaced now and then. Such a cast feeds an uncached load (__ldcv) on its own line, as
// strata_round::load_mapped's does.
func TestNoKernelStripsVolatile(t *testing.T) {
	t.Parallel()
	root := filepath.Join(checkoutRoot, "kernels", "cuda")
	var stripped []string
	testcheck.NoError(t, filepath.WalkDir(root, func(full string, entry fs.DirEntry, walkErr error) error {
		if walkErr != nil || entry.IsDir() || !(strings.HasSuffix(full, ".cu") || strings.HasSuffix(full, ".cuh")) {
			return walkErr
		}
		file, err := os.Open(full)
		if err != nil {
			return err
		}
		defer file.Close()
		lines := bufio.NewScanner(file)
		for number := 1; lines.Scan(); number++ {
			if line := lines.Text(); strings.Contains(line, "const_cast<const") && !strings.Contains(line, "__ldcv(") {
				stripped = append(stripped, filepath.ToSlash(testcheck.Must(filepath.Rel(checkoutRoot, full))(t))+":"+strconv.Itoa(number)+": "+strings.TrimSpace(line))
			}
		}
		return lines.Err()
	}))
	if len(stripped) > 0 {
		t.Fatalf("a kernel strips volatile into a load that may read what the writer replaced (use strata_round::load_mapped):\n%s", strings.Join(stripped, "\n"))
	}
	// The compiled bundles hold it too: each entry that copies out of mapped memory loads its vectors uncached
	// (ld.global.cv), never through the read-only path (ld.global.nc).
	for _, bundle := range []string{"internal/cuda/kernel/strata_qsa.ptx", "internal/cuda/kernel/sm80/strata_qsa.ptx"} {
		ptx := string(testcheck.Must(os.ReadFile(filepath.Join(checkoutRoot, filepath.FromSlash(bundle))))(t))
		copies := 0
		for _, entry := range strings.Split(ptx, ".entry ")[1:] {
			name, body, _ := strings.Cut(entry, "(")
			body, _, _ = strings.Cut(body, "\n}\n")
			if !strings.Contains(name, "from_mapped") || !strings.Contains(body, ".v4.") {
				continue
			}
			copies++
			if strings.Contains(body, "ld.global.nc.v4") || !strings.Contains(body, "ld.global.cv.v4") {
				t.Errorf("%s: %s loads mapped vectors through the read-only path, not uncached", bundle, name)
			}
		}
		if copies == 0 {
			t.Errorf("%s holds no entry that copies vectors out of mapped memory", bundle)
		}
	}
}
