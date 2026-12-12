// Command bookstudio-bench benchmarks real CUDA pinned-memory double-buffered
// block streaming across consumer/Colab L4 VRAM budgets (8 / 12 / 16 / 24 GB).
package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"strconv"
	"strings"

	"overgo/internal/bookstudio/cudastream"
)

func main() {
	dev := flag.Int("device", 0, "CUDA device index")
	blocks := flag.Int("blocks", 40, "Total transformer blocks to stream (MiniMax H3 pruned DiT = 40)")
	blockMiB := flag.Int("block-mib", 128, "Size of each block in MiB (e.g. 128 MiB = 5 GiB smoke, 300 MiB = 12 GiB Q4 H3)")
	budgetsStr := flag.String("budgets", "2,4,6,8", "Comma-separated weight VRAM budgets in GiB to benchmark")
	asJSON := flag.Bool("json", false, "Output JSON report")
	flag.Parse()

	var budgets []float64
	for _, tok := range strings.Split(*budgetsStr, ",") {
		tok = strings.TrimSpace(tok)
		if tok == "" {
			continue
		}
		v, err := strconv.ParseFloat(tok, 64)
		if err != nil || v <= 0 {
			log.Fatalf("invalid budget %q", tok)
		}
		budgets = append(budgets, v)
	}

	results, err := cudastream.RunBenchmark(context.Background(), *dev, *blocks, *blockMiB, budgets)
	if err != nil {
		log.Fatalf("bookstudio-bench: %v", err)
	}
	if *asJSON {
		b, _ := json.MarshalIndent(results, "", "  ")
		fmt.Println(string(b))
		return
	}
	for _, r := range results {
		fmt.Printf("GPU=%s | budget=%.1f GiB | resident=%d/%d | streamed=%.2f GiB | peak=%.2f GiB | prep=%.1f ms | pass=%.1f ms | H2D=%.2f GB/s\n",
			r.GPUName, r.BudgetGB, r.Plan.ResidentBlocks, r.Plan.TotalBlocks,
			r.StreamedGB, float64(r.PeakDeviceBytes)/float64(1<<30),
			r.PrepareMS, r.PassMS, r.EffectiveH2DGBs)
	}
}
