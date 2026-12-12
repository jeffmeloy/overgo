// Command bookstudio serves the automated Book-to-Video Studio HTML UI and
// stage-batched Overgo production pipeline controller.
package main

import (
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
	flag.Parse()

	store, err := bookstudio.NewStore(*dataDir)
	if err != nil {
		log.Fatalf("bookstudio store: %v", err)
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
