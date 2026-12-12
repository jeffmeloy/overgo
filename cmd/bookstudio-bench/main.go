// Command bookstudio-bench benchmarks real CUDA pinned-memory double-buffered
// block streaming across consumer/Colab L4 VRAM budgets (8 / 12 / 16 / 24 GB)
// and verifies real Drama 3 GGUF inspection + Codebook-MTP / ModifiedDAC 44.1 kHz vocoding.
package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"os"
	"strconv"
	"strings"
	"time"

	"overgo/internal/bookstudio/cudastream"
	"overgo/internal/bookstudio/drama3"
	"overgo/internal/dataroot"
	"overgo/internal/modelrecipetest"
	"overgo/internal/overgodb"
)

func main() {
	dev := flag.Int("device", 0, "CUDA device index")
	blocks := flag.Int("blocks", 40, "Total transformer blocks to stream (MiniMax H3 pruned DiT = 40)")
	blockMiB := flag.Int("block-mib", 128, "Size of each block in MiB (e.g. 128 MiB = 5 GiB smoke, 300 MiB = 12 GiB Q4 H3)")
	budgetsStr := flag.String("budgets", "2,4,6,8", "Comma-separated weight VRAM budgets in GiB to benchmark")
	dramaBackbone := flag.String("drama3-backbone", "", "Optional path to drama3-*.gguf to inspect")
	dramaMMProj := flag.String("drama3-mmproj", "", "Optional path to mmproj-drama3-*.gguf to inspect / smoke-vocode")
	dramaWavOut := flag.String("drama3-wav-out", "", "If set with -drama3-mmproj, runs real Codebook-MTP + ModifiedDAC 44.1 kHz synthesis and writes a smoke WAV")
	dramaFrames := flag.Int("drama3-frames", 4, "Number of 21.53 Hz frames (~46.4 ms each) to synthesize in Drama 3 vocoder smoke")
	seedStore := flag.Bool("seed-overgodb", false, "Publish Overgo's built-in architecture profiles into OVERGO_DATA_ROOT/overgodb-store")
	asJSON := flag.Bool("json", false, "Output JSON report")
	flag.Parse()

	if *seedStore {
		seedOvergoDBProfiles()
		return
	}

	if *dramaBackbone != "" || *dramaMMProj != "" {
		runDrama3Check(*dramaBackbone, *dramaMMProj, *dramaWavOut, *dramaFrames)
		return
	}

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

func runDrama3Check(backbonePath, mmprojPath, wavOut string, frames int) {
	t0 := time.Now()
	rep, err := drama3.InspectGGUF(backbonePath, mmprojPath)
	if err != nil {
		log.Fatalf("drama3 inspect: %v", err)
	}
	b, _ := json.MarshalIndent(rep, "", "  ")
	fmt.Printf("Drama 3 GGUF Inspection (%s):\n%s\n", time.Since(t0).Round(time.Millisecond), string(b))
	if !rep.ReadyForOvergo {
		log.Fatalf("drama3 GGUF failed readiness check: %v", rep.Notes)
	}
	if wavOut == "" || mmprojPath == "" {
		return
	}
	if frames <= 0 {
		frames = 4
	}
	tLoad := time.Now()
	bundle, err := drama3.LoadMMProj(mmprojPath, true, true)
	if err != nil {
		log.Fatalf("drama3 LoadMMProj: %v", err)
	}
	fmt.Printf("Loaded real Drama 3 MMProj (%d MTP layers, %d pre-tfm, %d up, %d DAC stages) in %s\n",
		len(bundle.CodebookMTP.Blocks), len(bundle.Vocoder.PreTfmBlocks), len(bundle.Vocoder.UpBlocks), len(bundle.Vocoder.Stages),
		time.Since(tLoad).Round(time.Millisecond))

	tMTP := time.Now()
	st := bundle.CodebookMTP.NewState()
	hidden := make([]float32, bundle.CodebookMTP.Cfg.Dim)
	for i := range hidden {
		hidden[i] = float32((i%17)-8) * 0.02
	}
	codes := make([][drama3.NumCodebooks]int, frames)
	for f := 0; f < frames; f++ {
		c, err := st.Step(hidden, (128+f*37)%bundle.CodebookMTP.Cfg.VocabSize)
		if err != nil {
			log.Fatalf("drama3 MTP frame %d: %v", f, err)
		}
		codes[f] = c
	}
	fmt.Printf("Codebook-MTP predicted %d frames in %s (frame0=%v)\n", frames, time.Since(tMTP).Round(time.Millisecond), codes[0])

	tVoc := time.Now()
	pcm, err := bundle.Vocoder.DecodeFramesToPCM(codes)
	if err != nil {
		log.Fatalf("drama3 DAC vocode: %v", err)
	}
	wav := drama3.EncodeMonoWAV(pcm, drama3.SampleRateHz)
	if err := os.WriteFile(wavOut, wav, 0o644); err != nil {
		log.Fatalf("write wav: %v", err)
	}
	fmt.Printf("ModifiedDAC decoded %d frames -> %d samples (%.3fs @ 44.1 kHz) in %s -> %s (%d bytes)\n",
		frames, len(pcm), float64(len(pcm))/float64(drama3.SampleRateHz), time.Since(tVoc).Round(time.Millisecond), wavOut, len(wav))
}

func seedOvergoDBProfiles() {
	roots, err := dataroot.Resolve()
	if err != nil {
		log.Fatalf("seed-overgodb: %v", err)
	}
	store, err := overgodb.Create(roots.Store)
	if err != nil {
		log.Fatalf("seed-overgodb: open store %s: %v", roots.Store, err)
	}
	defer store.Close()
	pub, err := modelrecipetest.PublishArchitectureProfileCatalog(context.Background(), store)
	if err != nil {
		log.Fatalf("seed-overgodb: publish architecture profiles: %v", err)
	}
	fmt.Printf("OvergoDB architecture profiles ready in %s: %d/%d published (changed=%v)\n",
		roots.Store, pub.Coverage.Published, pub.Coverage.Registered, pub.Changed)
}
