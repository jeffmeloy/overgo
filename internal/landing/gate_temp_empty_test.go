package landing

import (
	"bufio"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/testcheck"
)

// gateTempUserFixture names, to a process of this test binary, that it is the process TestTheGateFolderEmptiesWhenNothingUsesIt
// reads as running with a gate folder: it says so and waits for its input to close.
const gateTempUserFixture = "OVERGO_TEST_GATE_TEMP_USER"

// TestGateTempUserFixture is that process; it passes at once in any other run.
func TestGateTempUserFixture(t *testing.T) {
	if os.Getenv(gateTempUserFixture) == "" {
		return
	}
	os.Stdout.WriteString("running\n")
	_, _ = bufio.NewReader(os.Stdin).ReadString('\n')
}

// TestTheGateFolderEmptiesWhenNothingUsesIt verifies that the gate's folder is emptied only where no process but the
// caller runs with it as its temporary folder: every entry goes when none does, none while one does or while the users
// cannot be read; and that the users are read from the machine's processes, a process started with the folder as its
// TMPDIR counted while it runs (working-folders-in-data-root: 4.8 GB in 1,062 entries piled up in four hours).
func TestTheGateFolderEmptiesWhenNothingUsesIt(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	fill := func() {
		testcheck.NoError(t, os.MkdirAll(filepath.Join(dir, "TestStopped123", "nested"), 0o755))
		testcheck.NoError(t, os.WriteFile(filepath.Join(dir, "overgo-deferred-paths-1.txt"), []byte("x"), 0o600))
	}
	fill()
	if removed, err := EmptyGateTemp(dir, os.Getpid(), func(string, int) ([]int, error) { return []int{42}, nil }); removed != 0 || err != nil {
		t.Fatalf("with a process using the folder, %d entries went (%v), want none", removed, err)
	}
	if removed, err := EmptyGateTemp(dir, os.Getpid(), func(string, int) ([]int, error) { return nil, errors.New("no process list") }); removed != 0 || err == nil {
		t.Fatalf("with the users unread, %d entries went (%v), want none and the error", removed, err)
	}
	if removed, err := EmptyGateTemp(dir, os.Getpid(), func(string, int) ([]int, error) { return nil, nil }); removed != 2 || err != nil {
		t.Fatalf("with no process using the folder, %d entries went (%v), want both", removed, err)
	}
	if left := testcheck.Must(os.ReadDir(dir))(t); len(left) != 0 {
		t.Fatalf("the emptied folder holds %v", left)
	}

	user := exec.CommandContext(t.Context(), os.Args[0], "-test.run=^TestGateTempUserFixture$")
	user.Env = append(os.Environ(), gateTempUserFixture+"=1", "TMPDIR="+dir)
	input := testcheck.Must(user.StdinPipe())(t)
	output := testcheck.Must(user.StdoutPipe())(t)
	testcheck.NoError(t, user.Start())
	if lines := bufio.NewScanner(output); !lines.Scan() || lines.Text() != "running" {
		t.Fatalf("the fixture process ended, %v, before it ran", user.Wait())
	}
	users, err := GateTempUsers(dir, os.Getpid())
	testcheck.NoError(t, input.Close())
	_ = user.Wait()
	if err != nil || !slices.Contains(users, user.Process.Pid) {
		t.Fatalf("the folder's users read %v (%v), want the process started with it as its TMPDIR, %d", users, err, user.Process.Pid)
	}
}
