package server

import (
	"testing"

	"overgo/internal/inference"
	"overgo/internal/modelapi"
	"overgo/internal/testcheck"
)

type continuousFactoryGenerator struct {
	*fakeGenerator
	options modelapi.ContinuousGeneratorOptions
	created *inference.ContinuousGenerator
}

func (f *continuousFactoryGenerator) NewContinuousGenerator(
	options modelapi.ContinuousGeneratorOptions,
) (modelapi.Generator, error) {
	f.options = options
	f.created = &inference.ContinuousGenerator{}
	return f.created, nil
}

func TestServerUsesModelSessionDirectorAsSoleSessionAuthority(t *testing.T) {
	t.Parallel()
	factory := &continuousFactoryGenerator{fakeGenerator: &fakeGenerator{}}
	handler := testcheck.Must(New(Config{MaxConcurrent: 3, ContextShift: true}, factory))(t)
	defer handler.Close()
	if factory.options.MaxSequences != 3 || !factory.options.ContextShift {
		t.Fatalf("scheduler options = %+v", factory.options)
	}
	lease, ok := handler.sessions.TryLease(-1)
	if !ok || lease.Model().Generator != factory.created || lease.Model().model != factory {
		t.Fatal("director did not admit the compiled generation session")
	}
	lease.Release()
}
