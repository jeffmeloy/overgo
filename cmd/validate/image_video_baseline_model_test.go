//go:build modeltest

package main

import (
	"overgo/internal/artifact"
)

// The completed acquisition is frozen before the decoder migration.
const imageVideoBaselineSHA256 = "d652708aa03884476c4cdc8a7e37d56780394bc001db90eeb5150397a5a0e124"

// imageVideoAcquiredResourceProtocolSHA256 is the identity of the resource protocol the loader baseline and the cost profile were acquired under.
//   - a record of an acquisition names the protocol it was acquired under, and a later correction of the protocol's text never moves it
const imageVideoAcquiredResourceProtocolSHA256 = "2e7b7bfb8e8d308a498ea5b54572b0dedf3dccfa9ec12731f31758775cc7cc02"

type mediaLoaderBaseline struct {
	Version         uint16                   `json:"version"`
	Source          string                   `json:"source"`
	Model           artifact.ID              `json:"model"`
	Recipe          artifact.ID              `json:"recipe"`
	Quality         string                   `json:"quality_protocol_sha256"`
	Resources       string                   `json:"resource_protocol_sha256"`
	Sources         map[string]string        `json:"source_sha256"`
	Harness         artifact.ID              `json:"harness"`
	Acceptance      artifact.ID              `json:"acceptance"`
	Environment     artifact.ID              `json:"environment"`
	QualityEvidence artifact.ID              `json:"quality_evidence"`
	Prior           []artifact.ID            `json:"prior_attempts"`
	Scope           string                   `json:"scope"`
	Limitations     string                   `json:"limitations"`
	Acquisitions    []mediaLoaderAcquisition `json:"acquisitions"`
}
