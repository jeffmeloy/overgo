package plan

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"path"
	"path/filepath"
	"strings"

	"overgo/internal/worklease"
)

// ClosingBaseline is the published scorecard a campaign's close is judged against (validate -check-cycle, loop
// -check-campaign): its file name, the commit whose cycle published it and the SHA-256 of its bytes. The plan holds
// it, so pointing the close at another publication is a plan-only landing, which moves nothing a cycle measures; a
// constant in the measured commands would void the publication it named.
type ClosingBaseline struct {
	Name   string `json:"name"`
	Commit string `json:"commit"`
	Digest string `json:"digest"`
}

// validClosingBaseline refuses a closing baseline that names no file, a commit that is no full commit id, or a digest
// that is no SHA-256 in lower-case hex; a plan may name none.
func validClosingBaseline(baseline *ClosingBaseline) error {
	if baseline == nil {
		return nil
	}
	_, decodeErr := hex.DecodeString(baseline.Digest)
	if baseline.Name == "" || path.Base(baseline.Name) != baseline.Name || strings.TrimSpace(baseline.Name) != baseline.Name ||
		!worklease.ValidCommit(baseline.Commit) || decodeErr != nil || len(baseline.Digest) != hex.EncodedLen(sha256.Size) ||
		strings.ToLower(baseline.Digest) != baseline.Digest {
		return errors.Join(decodeErr, fmt.Errorf("plan: the closing baseline %+v names no scorecard file, full commit and lower-case SHA-256", *baseline))
	}
	return nil
}

// ErrNoClosingBaseline is a plan that names no closing baseline, which a campaign's close cannot be judged without.
var ErrNoClosingBaseline = errors.New("plan: no closing baseline is named (closing_baseline)")

// Closing is the closing baseline the plan names, refused where it names none or one that is not well formed.
func (document Plan) Closing() (ClosingBaseline, error) {
	if document.ClosingBaseline == nil {
		return ClosingBaseline{}, ErrNoClosingBaseline
	}
	if err := validClosingBaseline(document.ClosingBaseline); err != nil {
		return ClosingBaseline{}, err
	}
	return *document.ClosingBaseline, nil
}

// ReadClosingBaseline reads the closing baseline of the plan at path (Path when empty) (Plan.Closing).
func ReadClosingBaseline(path string) (ClosingBaseline, error) {
	document, err := Load(path)
	if err != nil {
		return ClosingBaseline{}, err
	}
	if document.ClosingBaseline == nil {
		if path == "" {
			path = Path
		}
		v, err := Standing(context.Background(), filepath.Dir(filepath.Dir(path)), "HEAD")
		if err != nil {
			return ClosingBaseline{}, err
		}
		document = v.Apply(document)
	}
	return document.Closing()
}
