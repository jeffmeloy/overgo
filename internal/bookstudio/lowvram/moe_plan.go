package lowvram

// MoEScalingPlan derives the expert residency capacity and estimated per-token H2D transfer
// time for a sparse MoE model (e.g. Drama 3 35B-A3B or Qwen4 35B-A3B) under a VRAM budget.
// Actual runtime expert caching lives in Overgo's internal/modeldevice/expert_residency.go.
type MoEScalingPlan struct {
	TotalExperts        int     `json:"total_experts"`
	ResidentExpertSlots int     `json:"resident_expert_slots"`
	FullyResident       bool    `json:"fully_resident"`
	ExpertSizeMiB       float64 `json:"expert_size_mib"`
	CacheBudgetGB       float64 `json:"cache_budget_gb"`
	EstimatedMissMS     float64 `json:"estimated_miss_ms"`
}

// DeriveMoEScalingPlan computes how many routed experts fit in VRAM after reserving
// shared/attention/codec/activation memory, plus per-expert transfer time at h2dGBs.
func DeriveMoEScalingPlan(
	vramBudgetGB float64,
	fixedResidentGB float64,
	layers int,
	expertsPerLayer int,
	expertSizeMiB float64,
	h2dGBs float64,
) MoEScalingPlan {
	if h2dGBs <= 0 {
		h2dGBs = 11.5
	}
	totalExperts := layers * expertsPerLayer
	availGB := vramBudgetGB*0.90 - fixedResidentGB
	if availGB < 0.25 {
		availGB = 0.25
	}
	slots := int((availGB * 1024.0) / expertSizeMiB)
	if slots < 8 {
		slots = 8
	}
	full := slots >= totalExperts
	if full {
		slots = totalExperts
	}
	missMS := (expertSizeMiB / 1024.0) / h2dGBs * 1000.0
	return MoEScalingPlan{
		TotalExperts:        totalExperts,
		ResidentExpertSlots: slots,
		FullyResident:       full,
		ExpertSizeMiB:       expertSizeMiB,
		CacheBudgetGB:       availGB,
		EstimatedMissMS:     missMS,
	}
}
