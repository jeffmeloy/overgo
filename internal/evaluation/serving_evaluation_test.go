// Package evaluation_test verifies compiled serving against external evidence.
package evaluation_test

import (
	"os"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/evaluation"
	"overgo/internal/strictjson"
	"overgo/internal/testcheck"
)

type servingGoldenCase struct {
	Name, Model, Fixture, Schema string
	ModelIdentity, Evidence      string
}

var servingGoldenCases = []servingGoldenCase{
	{Name: "Carbon", Model: "Carbon-500M-f16-ropefix.gguf", Fixture: "fixtures/carbon_serving_golden.json", Schema: "carbon_serving_golden/v1",
		ModelIdentity: "model:sha256:08d12f90b68fe93f3c39da1bb9f4592a13085c2740716166d2baab708793d3e8", Evidence: "evidence:sha256:2a7b3a0e163f79b6ffc9cd5d7ea36801caf196118ede870dff6220e6be12fb41"},
	{Name: "MiniCPM5", Model: "MiniCPM5-1B-f16.gguf", Fixture: "fixtures/minicpm5_serving_golden.json", Schema: "minicpm5_serving_golden/v1",
		ModelIdentity: "model:sha256:e37577c45aec2255ac437ae6e86518ea99745d6616dd8c59b1fe7e26a04606f7", Evidence: "evidence:sha256:d03ab478b299e2a6ef6c985ca7bcb747b3b5ebca4e75ddea6f542a17391c46ce"},
	{Name: "Qwen2.5", Model: "Qwen2.5-0.5B-f16.gguf", Fixture: "fixtures/qwen25_serving_golden.json", Schema: "qwen25_serving_golden/v1",
		ModelIdentity: "model:sha256:764daf929f9d93ae9b2ffe886e6bb5871dd5cb85ebb5e0d94700c2158931e471", Evidence: "evidence:sha256:b6d7d8c8f35aa9dce6ada81aca2ddafbdeefba5ff25305312c57d1fac9f02a1e"},
}

func TestServingGoldenEvidenceCatalog(t *testing.T) {
	t.Parallel()
	for _, test := range servingGoldenCases {
		t.Run(test.Name, func(t *testing.T) {
			readServingGolden(t, test)
		})
	}
}

func readServingGolden(t testing.TB, test servingGoldenCase) (evaluation.ExactSuite, []byte) {
	t.Helper()
	path := testcheck.FixturePath(t, test.Fixture)
	requireServingFileIdentity(t, path, artifact.KindEvidence, test.Evidence)
	suite := testcheck.Must(os.ReadFile(path))(t)
	var golden evaluation.ExactSuite
	testcheck.NoError(t, strictjson.DecodeBytes(suite, &golden))
	if golden.Schema != test.Schema || len(golden.Cases) == 0 {
		t.Fatalf("invalid serving evidence: schema=%q cases=%d", golden.Schema, len(golden.Cases))
	}
	return golden, suite
}

func requireServingFileIdentity(t testing.TB, path string, kind artifact.Kind, want string) {
	t.Helper()
	file := testcheck.Must(os.Open(path))(t)
	defer file.Close()
	identity, _, err := artifact.Identify(kind, file)
	testcheck.NoError(t, err)
	if identity.String() != want {
		t.Fatalf("%s identity = %s, want %s", path, identity, want)
	}
}
