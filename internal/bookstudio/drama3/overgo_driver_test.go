package drama3

import (
	"context"
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestOvergoBackboneDriverParsesLiveSemanticTokens(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/completions" {
			http.NotFound(w, r)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"text":"<|semantic:42|><|semantic:128|><|semantic:999|><|semantic:2048|>"}]}`))
	}))
	defer srv.Close()

	drv := NewOvergoBackboneDriver(srv.URL, "", "drama3-4bpw-k256.gguf")
	drv.Fallback = nil
	frames, err := drv.GenerateSemanticFrames(context.Background(), "<|speaker:0|> [tense] Hark at the wind!", 16, 4096, 8)
	if err != nil {
		t.Fatalf("GenerateSemanticFrames: %v", err)
	}
	if len(frames) != 4 || frames[0].SemanticCode != 42 || frames[3].SemanticCode != 2048 || len(frames[0].BackboneHidden) != 16 {
		t.Fatalf("unexpected frames: %+v", frames)
	}
}
