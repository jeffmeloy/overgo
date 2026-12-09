package main

import (
	"overgo/internal/artifact"
	"overgo/internal/recipe"
)

// Preserve the historical declaration without activating retired task kinds.
const imageVideoInventorySHA256 = "6e9a3eed18b36574393ef1264d64adbff9b94fae5b34c0f9117a17d37e88e205"

type imageVideoInventory struct {
	Version  uint16                    `json:"version"`
	Census   artifact.ID               `json:"census"`
	Tasks    []recipe.Task             `json:"tasks"`
	Cells    []imageVideoInventoryCell `json:"cells"`
	Inactive []imageVideoInactive      `json:"inactive"`
}

type imageVideoInventoryCell struct {
	Name        string                `json:"name"`
	Model       artifact.ID           `json:"model"`
	Task        recipe.Task           `json:"task"`
	Recipe      artifact.ID           `json:"recipe"`
	References  []imageVideoReference `json:"references"`
	Limitations []string              `json:"limitations"`
}

type imageVideoReference struct {
	Path   string `json:"path"`
	SHA256 string `json:"sha256"`
}

type imageVideoInactive struct {
	Recipe artifact.ID   `json:"recipe"`
	Status recipe.Status `json:"status"`
}

// frozenMediaReferenceFixtures maps the three frozen historical Windows-host
// sample paths in docs/image_video_inventory.json onto their identical
// repository fixture copies so verification never depends on host mount guesses.
var frozenMediaReferenceFixtures = map[string]string{
	"docs/image_gen_samples/un0_direct_seed42.png":                "fixtures/un0/un0_direct_seed42.png",
	"docs/image_gen_samples/un0_video_direct_seed202_frames6.gif": "fixtures/un0/un0_video_direct_seed202_frames6.gif",
	"docs/image_gen_samples/uvit_direct_seed7_steps2_64.png":      "fixtures/simplediffusion/uvit_direct_seed7_steps2_64.png",
}
