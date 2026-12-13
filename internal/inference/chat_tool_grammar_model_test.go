//go:build modeltest

package inference

import (
	"testing"

	"overgo/internal/modelapi"
	"overgo/internal/modeltest"
	"overgo/internal/testcheck"
)

func TestNativeToolGrammarsCompileForLocalTemplateFamilies(t *testing.T) {
	for _, fixture := range []struct {
		name  string
		model string
	}{
		{name: "qwen35-hermes", model: qwen35Fixture},
		{name: "bonsai-hermes", model: bonsaiFixture},
	} {
		t.Run(fixture.name, func(t *testing.T) {
			runner := testcheck.Must(openFixtureRunner(t, modeltest.Directory(t, fixture.model), 0))(t)
			defer runner.Close()
			source, root, patterns, err := runner.ChatToolGrammar(
				[]modelapi.ChatTool{toolWeatherDefinition()},
				false,
				true,
				true,
			)
			testcheck.NoError(t, err)
			if _, err := runner.CompileLazyGBNF(
				source,
				root,
				patterns,
				nil,
			); err != nil {
				t.Fatal(err)
			}
			source, root, patterns, err = runner.ChatToolGrammar(
				[]modelapi.ChatTool{toolWeatherDefinition()},
				true,
				true,
				true,
			)
			testcheck.NoError(t, err)
			if len(patterns) != 0 {
				t.Fatalf("required grammar triggers = %q", patterns)
			}
			if _, err := runner.CompileGBNF(source, root); err != nil {
				t.Fatal(err)
			}
		})
	}
}
