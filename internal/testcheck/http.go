package testcheck

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"net/http"
)

// HubModelInfo serves the hub's information for model acme/tiny at revision rev0: one file named filename whose large
// file holds weights.
func HubModelInfo(filename string, weights []byte) http.HandlerFunc {
	digest := sha256.Sum256(weights)
	return func(response http.ResponseWriter, _ *http.Request) {
		_ = json.NewEncoder(response).Encode(map[string]any{
			"id": "acme/tiny", "sha": "rev0",
			"siblings": []map[string]any{{"rfilename": filename, "lfs": map[string]any{
				"sha256": hex.EncodeToString(digest[:]), "size": len(weights),
			}}},
		})
	}
}
