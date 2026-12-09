//go:build modeltest

package main

import ()

// generatedVideoSource is the suite a text-to-video model's held-out quality is read on.
const generatedVideoSource = "vidgen-1m/generated-video-caption-matching"

// verdictTail is the one-sided tail at which the paired comparison of the student with its base states a difference.
const verdictTail = 0.05

// drawnAt is the size, frames and format a clip was drawn at, as the request that drew it records them: a request that
// names no format drew a GIF.
type drawnAt struct {
	Frames int    `json:"frames"`
	Width  int    `json:"width"`
	Height int    `json:"height"`
	Format string `json:"format"`
}
