package scorecard

import "overgo/internal/artifact"

const userSizeHostPeak = "peak host memory, at the size a person asks for"

func hostPeaks(observed *servingSummary) []Cell {
	peaks := []Cell{observed.hostPeak("peak host memory")}
	if observed != nil && observed.userSize != nil {
		peaks = append(peaks, observed.userSize.hostPeak(userSizeHostPeak))
	}
	return peaks
}

// The serving window already matches recipe, environment (including platform),
// policy, load start and preset. Only the host reading additionally requires
// the same process accounting and exact request. An older counter cannot
// fill in for an absent or unqualified one on the newest attempt.
func (summary *servingSummary) hostPeak(name string) Cell {
	if summary == nil || len(summary.window) == 0 {
		return gap("no serving attempt measured peak host memory")
	}
	newest := summary.window[0]
	if newest.hostBytes == 0 || newest.hostMethod == "" || newest.hostRequest.Kind() != artifact.KindProfile {
		cell := summary.cell(artifact.ID{}, 0, "bytes", name, "")
		cell.Reason = "unknown peak host memory or measurement protocol"
		return cell
	}
	cell := summary.readRun(func(sample servingSample) (float64, float64) {
		if sample.hostMethod != newest.hostMethod || sample.hostRequest != newest.hostRequest {
			return 0, 0
		}
		return float64(sample.hostBytes), 0
	}, newestOfRun, "bytes", name, newest.hostMethod)
	cell.Contract.Protocol, cell.Contract.Comparison = newest.hostMethod, newest.hostRequest
	cell.Start = summary.start
	return cell
}
