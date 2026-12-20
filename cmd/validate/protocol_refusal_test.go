package main

import (
	"bytes"
	"errors"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/evaluation"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestAProtocolTheModelCannotServeMeasuresNothing holds a benchmark cell whose evaluator refuses its protocol to a cell
// that measures nothing and fails nothing (ocr-domains): an evaluator that writes its refusal to the file the run names
// (evaluation.RefusalEnvironment) and ends is reported as a protocol the model's output cannot serve, with the
// refusal's words, while one that ends without writing one is a failure as before. Unlimited-OCR's chat-template
// mmlu-pro had failed every fill at 3a7b3877d, the OCR decoder answering " 1. The answer to the question".
func TestAProtocolTheModelCannotServeMeasuresNothing(t *testing.T) {
	t.Parallel()
	standIn := t.TempDir()
	testcheck.WriteTextFile(t, standIn, "go.mod", "module standin\n\ngo 1.26\n", 0o600)
	testcheck.WriteTextFile(t, standIn, "cmd/evaluate/main.go", `package main
import "os"
func main() {
    if len(os.Args)==3 {
        if os.WriteFile(os.Getenv("`+evaluation.RecordsEnvironment+`"),[]byte(os.Args[2]),0o600)==nil{return}
    }
    if len(os.Args)==2 {
        _ = os.WriteFile(os.Getenv("`+evaluation.RefusalEnvironment+`"), []byte(os.Args[1]),0o600)
    }
    os.Exit(1)
}
`, 0o600)
	refusal := "evaluation: chat-template protocol refused: none of the first 8 generated answers named a candidate"
	var output bytes.Buffer
	_, err := acquireEvaluation(t.Context(), &output, standIn, "go", []string{"run", "./cmd/evaluate", refusal})
	if !errors.Is(err, errProtocolCannotServe) || !strings.Contains(err.Error(), refusal) {
		t.Errorf("an evaluator that refused its protocol is reported as %v; want a protocol the model's output cannot serve, with its words", err)
	}
	if _, err := acquireEvaluation(t.Context(), &output, standIn, "go", []string{"run", "./cmd/evaluate"}); err == nil || errors.Is(err, errProtocolCannotServe) {
		t.Errorf("an evaluator that ended without a refusal is reported as %v; want a failure", err)
	}
	id := testutil.ArtifactID(t, artifact.KindEvaluation, "scored")
	got, err := acquireEvaluation(t.Context(), &output, standIn, "go", []string{"run", "./cmd/evaluate", "success", `["` + id.String() + `"]`})
	if err != nil || len(got) != 1 || got[0] != id {
		t.Fatalf("worker returned %v, %v, want %s", got, err, id)
	}
}
