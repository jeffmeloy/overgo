package runrecord

import (
	"overgo/internal/artifact"
	"overgo/internal/processmeasure"
)

// SampleHostPeak reads the recipe process through its first request, including
// startup and load. Its environment names the OS and architecture. Bind the
// exact input and generation limit without retaining the input. An unavailable
// counter leaves only this reading unknown.
func (resources *ServingResources) SampleHostPeak(input string, maxTokens int) error {
	peak, err := processmeasure.SelfPeakWorkingSet()
	if err != nil || peak == 0 {
		return err
	}
	request, err := artifact.JSONID(artifact.KindProfile, struct {
		Input     string
		MaxTokens int
	}{input, maxTokens})
	if err != nil {
		return err
	}
	resources.PeakHostBytes = peak
	resources.HostPeakMethod = "recipe through first request, " + processmeasure.SelfPeakMethod
	resources.HostPeakRequest = request
	return nil
}
