package planverify

import (
	"errors"
	"os"
	"testing"

	"overgo/internal/testcheck"
)

// TestHostSmokeStopsAMixedVerifier holds a check that chains a host test, a model test and gap reads, the shape of
// heldout-images' check, to reading the host test's result before anything after it starts. Handed whole to one shell,
// a host test that matched nothing or skipped left the shell with nothing wrong, so the model test took the card and
// the gap reads ran before the check was refused for the first test's missing evidence. Whether the host test names no
// test, skips or fails, nothing after it starts and no turn of the card is asked. Where it passes, each command runs
// once and in order, the model test alone holds the card, the gap reads run together in one shell with their quoting
// kept, and a check that sequences with ; stays the shell's own, running what follows a skipped test as it wrote it.
func TestHostSmokeStopsAMixedVerifier(t *testing.T) {
	t.Parallel()
	directory, log, written := checkModule(t)
	turns, began := 0, 0
	check := Verifier{
		Began: func() { began++ },
		CUDA: func(run func() error) error {
			turns++
			testcheck.NoError(t, os.WriteFile(log, []byte(written()+"[\n"), 0o600))
			err := run()
			testcheck.NoError(t, os.WriteFile(log, []byte(written()+"]\n"), 0o600))
			return err
		},
	}
	host := func(name string) string { return "go test . -count=1 -run '^" + name + "$'" }
	const later = " && go test -tags=modeltest . -count=1 -run '^TestModel$' && go run ./gap 'first && kept' && go run ./gap second"
	environment := []string{"SMOKE_LOG=" + log}
	for name, want := range map[string]error{"TestMissing": ErrVacuous, "TestSkipped": ErrVacuous, "TestFailing": ErrAssertion} {
		_, err := check.Execute(t.Context(), directory, host(name)+later, environment)
		if !errors.Is(err, want) || written() != "" || turns != 0 {
			t.Fatalf("a check whose host test is %s: %v, having run %q in %d turns of the card; want %v and nothing after the host test", name, err, written(), turns, want)
		}
	}
	began = 0
	if _, err := check.Execute(t.Context(), directory, host("TestHost")+later, environment); err != nil {
		t.Fatal(err)
	}
	if got, want := written(), "host\n[\nmodel\n]\ngap first && kept\ngap second\n"; got != want || turns != 1 || began != 3 {
		t.Fatalf("a passing check ran %q in %d turns of the card and began %d times; want %q in one turn, begun once a test binary and once for its gap reads together", got, turns, began, want)
	}
	testcheck.NoError(t, os.Remove(log))
	_, err := check.Execute(t.Context(), directory, host("TestSkipped")+"; go run ./gap sequenced", environment)
	if !errors.Is(err, ErrVacuous) || written() != "gap sequenced\n" {
		t.Fatalf("a check sequenced with ; after a skipped test: %v, having run %q; want it refused as vacuous with the shell having run the whole", err, written())
	}
}
