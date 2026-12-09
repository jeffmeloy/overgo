package main

import (
	"overgo/internal/artifact"
)

const miniIFEvalProfile = "evidence:sha256:c6ed7ddf243dcf1aa9a8f8ccffda40d2a5d31ccd3162baad7fa60ea7af400daa"
const miniIFEvalPrior = "evidence:sha256:59f9c13f5b2a01b391d0bc68090067e714b32f16b319add9d4194a8cd9bd2745"
const miniIFEvalDataset = "dataset:sha256:2823ef0130090d2c7f7b8c9f6a57963f8486dfa492c4f301cf9155ca8e4d7cd4"
const miniIFEvalPublisher = "evidence:sha256:cac0cc28fd3404c8f99a98165c2e422eef7aaf47fb6564639827eacec00d95b4"

type ifevalCell struct {
	Name        string      `json:"name"`
	Output      artifact.ID `json:"output"`
	ReusedPrior bool        `json:"reused_prior"`
}

type miniIFEvalNativeRow struct {
	Name   string `json:"name"`
	Strict []bool `json:"strict"`
	Loose  []bool `json:"loose"`
}
