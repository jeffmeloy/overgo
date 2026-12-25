package server

import (
	"testing"

	"overgo/internal/modelapi"
	"overgo/internal/testcheck"
)

// continuousFactoryGenerator is a model that makes a ContinuousGenerator, itself the same fake, and counts its closes.
type continuousFactoryGenerator struct {
	*fakeGenerator
	options modelapi.ContinuousGeneratorOptions
	created *continuousFactoryGenerator
	closes  int
}

func (f *continuousFactoryGenerator) NewContinuousGenerator(
	options modelapi.ContinuousGeneratorOptions,
) (modelapi.Generator, error) {
	f.options = options
	f.created = &continuousFactoryGenerator{fakeGenerator: f.fakeGenerator}
	return f.created, nil
}

func (f *continuousFactoryGenerator) Close() error {
	f.closes++
	return nil
}

// TestServerUsesModelSessionDirectorAsSoleSessionAuthority: the director admits the generation requests run on, the
// ContinuousGenerator made over the model where MaxConcurrent > 1. The handler's Close closes that generator once and
// never the model, which its caller owns, nor the model where requests run on it directly.
func TestServerUsesModelSessionDirectorAsSoleSessionAuthority(t *testing.T) {
	t.Parallel()
	factory := &continuousFactoryGenerator{fakeGenerator: &fakeGenerator{}}
	handler := testcheck.Must(New(Config{MaxConcurrent: 3, ContextShift: true}, factory))(t)
	if factory.options.MaxSequences != 3 || !factory.options.ContextShift {
		t.Fatalf("scheduler options = %+v", factory.options)
	}
	lease, ok := handler.sessions.TryLease(-1)
	if !ok || lease.Model().Generator != factory.created || lease.Model().model != factory {
		t.Fatal("director did not admit the compiled generation session")
	}
	lease.Release()
	testcheck.NoError(t, handler.Close())
	if factory.closes != 0 || factory.created.closes != 1 {
		t.Fatalf("closes: model %d, its continuous generator %d, want 0 and 1", factory.closes, factory.created.closes)
	}
	direct := &continuousFactoryGenerator{fakeGenerator: &fakeGenerator{}}
	testcheck.NoError(t, testcheck.Must(New(Config{MaxConcurrent: 1}, direct))(t).Close())
	if direct.closes != 0 || direct.created != nil {
		t.Fatalf("a model served directly was closed %d times (continuous generator %v), want its caller to close it", direct.closes, direct.created)
	}
}
