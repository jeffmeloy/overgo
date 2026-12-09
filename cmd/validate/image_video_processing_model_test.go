//go:build modeltest

package main

import (
	"overgo/internal/artifact"
)

const imageVideoProcessingSHA256 = "d0bd66db0cf42b56093f12d55c2423bcdf57bfb0c5e84025d623a5a927a52b02"

type mediaProcessingLimits struct {
	ExtraBytes uint64 `json:"extra_allocated_bytes"`
	ExtraCalls uint64 `json:"extra_allocation_calls"`
	Available  uint64 `json:"available_host_bytes"`
	Harness    string `json:"harness_sha256"`
}

type mediaProcessingComparison struct {
	Version      uint16                                  `json:"version"`
	Decision     string                                  `json:"decision"`
	Rationale    string                                  `json:"rationale"`
	Protocol     artifact.ID                             `json:"protocol"`
	Harness      artifact.ID                             `json:"harness"`
	Sources      map[string]artifact.ID                  `json:"sources"`
	Acquisitions map[string]artifact.ID                  `json:"acquisitions"`
	Observations map[string][]mediaProcessingObservation `json:"observations"`
	Quality      []mediaSharedCheck                      `json:"quality"`
}

type mediaProcessingObservation struct {
	Variant   string            `json:"variant"`
	State     string            `json:"state"`
	Head      artifact.CommitID `json:"store_head"`
	Sequence  uint64            `json:"store_sequence"`
	Wall      uint64            `json:"wall_ns"`
	Allocated uint64            `json:"allocated_bytes"`
	Calls     uint64            `json:"allocation_calls"`
	Peak      uint64            `json:"peak_host_bytes"`
	Report    string            `json:"report_sha256"`
	Samples   map[string]string `json:"samples"`
}
