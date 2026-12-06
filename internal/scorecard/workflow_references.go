package scorecard

import (
	"crypto/sha256"
	_ "embed"
	"encoding/hex"
	"fmt"
	"math"
	"strings"

	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/scorecard/metric"
	"overgo/internal/strictjson"
)

// workflowReferencesJSON holds external reference ceilings recorded on this
// machine for user-size workflows (such as ComfyUI 0.46.0 on the four official
// Wan 2.1 1.3B workflows). Every entry is checked against the underlying
// fixture recordings by workflow_references_test.go so the two never drift.
//
//go:embed workflow_references.json
var workflowReferencesJSON []byte

// WorkflowReference is one declared external reference for a served model and
// task at user size: the warm whole-output wall time in milliseconds and peak
// device memory in bytes recorded by Reference on Variant.
type WorkflowReference struct {
	Model         string      `json:"model"`
	Task          recipe.Task `json:"task"`
	Variant       string      `json:"variant"`
	Reference     string      `json:"reference"`
	WarmMs        float64     `json:"warm_ms"`
	PeakCardBytes uint64      `json:"peak_card_bytes"`
}

// workflowReferenceKeyPrefix begins the key of a gap filed when a user-size
// workflow exceeds its external reference ceiling.
const workflowReferenceKeyPrefix = gapKeyPrefix + "-reference-"

const bytesPerGiB = 1024 * 1024 * 1024

func (ref WorkflowReference) key(metricName string) string {
	sum := sha256.Sum256(fmt.Appendf(nil, "%s|%s|%s|%s", ref.Model, ref.Task, ref.Variant, metricName))
	return workflowReferenceKeyPrefix + hex.EncodeToString(sum[:])[:regressionDigits]
}

// parseWorkflowReferences reads and validates a workflow references document.
func parseWorkflowReferences(data []byte) ([]WorkflowReference, error) {
	var document struct {
		References []WorkflowReference `json:"references"`
	}
	if err := strictjson.DecodeBytes(data, &document); err != nil {
		return nil, fmt.Errorf("scorecard: workflow references: %w", err)
	}
	seen := map[string]bool{}
	for _, ref := range document.References {
		pair := ref.Model + "\n" + string(ref.Task)
		if strings.TrimSpace(ref.Model) == "" || !ref.Task.Valid() || strings.TrimSpace(ref.Variant) == "" ||
			strings.TrimSpace(ref.Reference) == "" || !(ref.WarmMs > 0) || math.IsInf(ref.WarmMs, 0) ||
			ref.PeakCardBytes == 0 || seen[pair] {
			return nil, fmt.Errorf("scorecard: workflow reference for %q %s is repeated or incomplete", ref.Model, ref.Task)
		}
		seen[pair] = true
	}
	return document.References, nil
}

// declaredWorkflowReferences are the external workflow references Gaps reads.
var declaredWorkflowReferences = func() []WorkflowReference {
	refs, err := parseWorkflowReferences(workflowReferencesJSON)
	if err != nil {
		panic(err)
	}
	return refs
}()

// workflowReferenceGaps files one gap per user-size wall time or peak device
// memory cell that exceeds its declared external reference ceiling.
func (record Record) workflowReferenceGaps(references []WorkflowReference) []Gap {
	var gaps []Gap
	for _, ref := range references {
		for _, row := range record.Rows {
			if row.Name != ref.Model || row.Task != ref.Task {
				continue
			}
			for _, cell := range row.Warm {
				if !cell.Measured() {
					continue
				}
				switch cell.Contract.Metric {
				case userSizeTimeMetric:
					if worse(runrecord.DirectionMinimize, cell.Value, ref.WarmMs, 0) {
						gaps = append(gaps, Gap{
							Key:    ref.key(userSizeTimeMetric),
							kind:   gapReference,
							Target: ref.WarmMs,
							Title:  fmt.Sprintf("Match %s wall time on %s (%.1fs vs %.1fs)", ref.Reference, ref.Model, cell.Value/1000, ref.WarmMs/1000),
							Detail: fmt.Sprintf("- %s %s (%s): %.1f ms exceeds %s reference %.1f ms (%.2fx)\n",
								ref.Model, userSizeTimeMetric, ref.Variant, cell.Value, ref.Reference, ref.WarmMs, cell.Value/ref.WarmMs),
						})
					}
				case userSizeMemoryMetric:
					limit := float64(ref.PeakCardBytes)
					if worse(runrecord.DirectionMinimize, cell.Value, limit, 0) {
						gaps = append(gaps, Gap{
							Key:    ref.key(userSizeMemoryMetric),
							kind:   gapReference,
							Target: limit,
							Title:  fmt.Sprintf("Match %s peak memory on %s (%.2f GiB vs %.2f GiB)", ref.Reference, ref.Model, cell.Value/bytesPerGiB, limit/bytesPerGiB),
							Detail: fmt.Sprintf("- %s %s (%s): %.2f GiB exceeds %s reference %.2f GiB (%.2fx)\n",
								ref.Model, userSizeMemoryMetric, ref.Variant, cell.Value/bytesPerGiB, ref.Reference, limit/bytesPerGiB, cell.Value/limit),
						})
					}
				}
			}
		}
	}
	return gaps
}

// WorkflowParityTable renders a Markdown comparison table between each declared
// external workflow reference (workflow_references.json, such as ComfyUI 0.46.0
// on the four official Wan 2.1 1.3B workflows) and this record's measured warm
// user-size wall time and peak device memory.
func (record Record) WorkflowParityTable() string {
	var lines strings.Builder
	for _, ref := range declaredWorkflowReferences {
		warmTime, warmMem := unreadSpeed, unreadSpeed
		for _, row := range record.Rows {
			if row.Name != ref.Model || row.Task != ref.Task || row.Stale != "" {
				continue
			}
			for _, cell := range row.Warm {
				if !cell.Measured() {
					continue
				}
				switch cell.Contract.Metric {
				case userSizeTimeMetric:
					warmTime = fmt.Sprintf("%.1f s (%.2fx)", cell.Value/1000, cell.Value/ref.WarmMs)
				case userSizeMemoryMetric:
					limit := float64(ref.PeakCardBytes)
					warmMem = fmt.Sprintf("%.1f GiB (%.2fx)", cell.Value/bytesPerGiB, cell.Value/limit)
				}
			}
			if warmMem == unreadSpeed {
				if peak := row.Cells[metric.PeakMemory]; peak.Measured() && peak.Value > 0 {
					limit := float64(ref.PeakCardBytes)
					warmMem = fmt.Sprintf("%.1f GiB (%.2fx)", peak.Value/bytesPerGiB, peak.Value/limit)
				}
			}
		}
		fmt.Fprintf(&lines, "| %s | `%s` | %s | %s | %.1f s | %s | %.1f GiB |\n",
			ref.Model, ref.Variant, ref.Reference, warmTime, ref.WarmMs/1000, warmMem, float64(ref.PeakCardBytes)/bytesPerGiB)
	}
	if lines.Len() == 0 {
		return ""
	}
	return "| Model | Workflow | Reference | Overgo warm time | Reference warm time | Overgo peak memory | Reference peak memory |\n" +
		"| --- | --- | --- | --- | --- | --- | --- |\n" + lines.String()
}
