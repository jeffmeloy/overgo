package dataroot

import (
	"slices"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

func TestResolvedEnvironment(t *testing.T) {
	base := makeDataRoot(t)
	t.Setenv(Env, base)
	want, bindings, err := ResolveEnvironment()
	testcheck.NoError(t, err)
	if !slices.Equal(bindings, []string{Env + "=" + base}) {
		t.Fatalf("bindings = %v, want [%s=%s]", bindings, Env, base)
	}
	name, value, ok := strings.Cut(bindings[0], "=")
	if !ok {
		t.Fatalf("invalid environment binding %q", bindings[0])
	}
	t.Setenv(name, value)
	got, rebound, err := ResolveEnvironment()
	if err != nil || got != want || !slices.Equal(rebound, bindings) {
		t.Fatalf("rebound environment = (%+v, %v, %v), want (%+v, %v)", got, rebound, err, want, bindings)
	}
	other := makeDataRoot(t)
	t.Setenv(Env, other)
	got, err = Resolve()
	if err != nil || got.Models != ForBase(other).Models {
		t.Fatalf("explicit override ignored: %+v %v", got, err)
	}
}
