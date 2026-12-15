// Command bookstudio serves the automated Book-to-Video Studio HTML UI and
// stage-batched Overgo production pipeline controller, and provides headless Go CLI
// modes for OvergoDB record migration, pre-render gating, and golden release verification.
package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"net/http"
	"os"
	"path/filepath"

	"overgo/internal/bookstudio"
)

func main() {
	listen := flag.String("listen", "127.0.0.1:8090", "HTTP address to bind BookStudio UI & API")
	overgoURL := flag.String("overgo", "http://127.0.0.1:8080", "Base URL of running overgo-swap or overgo-server")
	comfyURL := flag.String("comfy", "", "Optional ComfyUI MiniMax H3 worker URL (e.g. http://127.0.0.1:8188)")
	dataDir := flag.String("data", defaultDataDir(), "Directory for BookStudio projects and artifacts")
	vramGB := flag.Float64("vram-gb", 0, "Override GPU VRAM budget in GB (0 = auto-detect via nvidia-smi, fallback 24 GB)")
	hostRAMGB := flag.Float64("host-ram-gb", 53.0, "Available host RAM in GB for block streaming calculations")
	live := flag.Bool("live", false, "Default new projects to live Overgo HTTP mode instead of dry-run mode")
	verifyGolden := flag.String("verify-golden", "", "Verify a pinned BookStudio golden manifest JSON and exit")
	goldenRoot := flag.String("golden-root", "", "Optional base directory for -verify-golden relative paths (defaults to manifest directory)")
	migrateJSON := flag.String("migrate-records", "", "Migrate a legacy project.json into OvergoDB content-addressed records and exit")
	preRenderGateID := flag.String("pre-render-gate", "", "Run the pre-GPU screenplay continuity & table-read gate on a project ID and exit")
	compositeCinemaID := flag.String("composite-cinema", "", "Composite a complete cinema master MP4/SRT (with Act title cards, 48kHz loudnorm, and ffprobe A/V parity) for a project ID and exit")
	outMP4 := flag.String("out-mp4", "", "Output MP4 path for -composite-cinema")
	outSRT := flag.String("out-srt", "", "Output SRT path for -composite-cinema")
	titlePreset := flag.String("title-preset", "victorian_gothic", "Title/intertitle card preset (victorian_gothic, noir, editorial)")
	includeCards := flag.Bool("title-cards", true, "Include zero-GPU Opening, Act I/II/III intertitle, and End Credits cards in -composite-cinema")
	loudnorm := flag.Bool("loudnorm", true, "Apply global EBU R128 loudnorm in -composite-cinema")
	teaserGIF := flag.String("teaser-gif", "", "Optional capped GIF share teaser output path for -composite-cinema")
	teaserWebP := flag.String("teaser-webp", "", "Optional capped WebP share teaser output path for -composite-cinema")
	flag.Parse()

	if *verifyGolden != "" {
		root := *goldenRoot
		var (
			reader *bookstudio.GoldenReleaseReader
			err    error
		)
		if root != "" {
			reader, err = bookstudio.OpenGoldenReleaseWithRoot(*verifyGolden, root)
		} else {
			reader, err = bookstudio.OpenGoldenRelease(*verifyGolden)
		}
		if err != nil {
			log.Fatalf("open golden release: %v", err)
		}
		if err := reader.VerifyAll(); err != nil {
			log.Fatalf("golden release verification failed: %v", err)
		}
		m := reader.Manifest()
		fmt.Printf("GOLDEN PASS: release=%s project=%s fixtures=%d machine=%s\n", m.ReleaseID, m.ProjectID, len(m.Fixtures), m.Machine)
		return
	}

	if *migrateJSON != "" {
		recStore, err := bookstudio.OpenRecordStore(filepath.Join(*dataDir, "overgodb"))
		if err != nil {
			log.Fatalf("open overgodb record store: %v", err)
		}
		defer recStore.Close()
		receipt, err := recStore.MigrateLegacyJSONProject(context.Background(), *migrateJSON)
		if err != nil {
			log.Fatalf("migrate project records: %v", err)
		}
		out, _ := json.MarshalIndent(receipt, "", "  ")
		fmt.Println(string(out))
		return
	}

	store, err := bookstudio.NewStore(*dataDir)
	if err != nil {
		log.Fatalf("bookstudio store: %v", err)
	}
	if *preRenderGateID != "" {
		p, err := store.Load(*preRenderGateID)
		if err != nil {
			log.Fatalf("load project %s: %v", *preRenderGateID, err)
		}
		gate, gateErr := bookstudio.RunPreRenderGate(p)
		out, _ := json.MarshalIndent(gate, "", "  ")
		fmt.Println(string(out))
		if gateErr != nil {
			log.Fatalf("%v", gateErr)
		}
		return
	}
	if *compositeCinemaID != "" {
		rep, err := bookstudio.CompositeCinemaProject(context.Background(), store, *compositeCinemaID, bookstudio.CinemaCompositeOptions{
			OutMP4:         *outMP4,
			OutSRT:         *outSRT,
			TeaserGIFPath:  *teaserGIF,
			TeaserWebPPath: *teaserWebP,
			TitlePreset:    *titlePreset,
			IncludeCards:   *includeCards,
			NormalizeAudio: *loudnorm,
		})
		if err != nil {
			log.Fatalf("composite cinema %s: %v", *compositeCinemaID, err)
		}
		out, _ := json.MarshalIndent(rep, "", "  ")
		fmt.Println(string(out))
		return
	}

	cfg := bookstudio.DefaultConfig()
	cfg.OvergoURL = *overgoURL
	cfg.ComfyURL = *comfyURL
	cfg.DryRun = !*live
	cfg.HostRAMGB = *hostRAMGB
	if *vramGB > 0 {
		cfg.VRAMBudgetGB = *vramGB
	}

	runner := bookstudio.NewRunner(store)
	srv := bookstudio.NewServer(store, runner, cfg)

	fmt.Printf("Overgo BookStudio listening on http://%s\n", *listen)
	fmt.Printf("  Data dir:   %s\n", store.Root())
	fmt.Printf("  Overgo URL: %s (default dry_run=%v)\n", cfg.OvergoURL, cfg.DryRun)
	if err := http.ListenAndServe(*listen, srv); err != nil {
		log.Fatalf("bookstudio listen: %v", err)
	}
}

func defaultDataDir() string {
	if root := os.Getenv("OVERGO_DATA_ROOT"); root != "" {
		return filepath.Join(root, "bookstudio")
	}
	return filepath.Join(".", ".bookstudio-data")
}
