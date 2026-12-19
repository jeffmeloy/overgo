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
	overgoOnly := flag.Bool("overgo-only", false, "Force 100% Overgo-native serving (/v1/*) and disable any ComfyUI fallback")
	dataDir := flag.String("data", defaultDataDir(), "Directory for BookStudio projects and artifacts")
	vramGB := flag.Float64("vram-gb", 0, "Override GPU VRAM budget in GB (0 = auto-detect via nvidia-smi, fallback 24 GB)")
	hostRAMGB := flag.Float64("host-ram-gb", 53.0, "Available host RAM in GB for block streaming calculations")
	live := flag.Bool("live", false, "Default new projects to live Overgo HTTP mode instead of dry-run mode")
	verifyGolden := flag.String("verify-golden", "", "Verify a pinned BookStudio golden manifest JSON and exit")
	freezeGoldenID := flag.String("freeze-golden", "", "Export a SHA-256 verified Golden Bundle (screenplay, assets, clips, master MP4/SRT, audit sheets) for a project ID and exit")
	goldenOutDir := flag.String("golden-out", "", "Output directory for -freeze-golden")
	goldenReleaseID := flag.String("golden-release-id", "", "Release ID for -freeze-golden manifest")
	goldenProvenance := flag.String("golden-provenance", "colab-l4", "Hardware provenance tag for -freeze-golden (e.g. colab-l4, local-rtx4090d)")
	goldenRoot := flag.String("golden-root", "", "Optional base directory for -verify-golden / -verify-parity relative paths (defaults to manifest directory)")
	verifyParity := flag.String("verify-parity", "", "Verify stage-by-stage Overgo parity of -parity-project against a pinned golden manifest JSON and exit")
	parityProjectID := flag.String("parity-project", "", "Candidate BookStudio project ID for -verify-parity")
	parityMasterMP4 := flag.String("parity-master-mp4", "", "Optional explicit candidate master MP4 path for -verify-parity")
	migrateJSON := flag.String("migrate-records", "", "Migrate a legacy project.json into OvergoDB content-addressed records and exit")
	preRenderGateID := flag.String("pre-render-gate", "", "Run the pre-GPU screenplay continuity & table-read gate on a project ID and exit")
	compositeCinemaID := flag.String("composite-cinema", "", "Composite a complete cinema master MP4/SRT (with Act title cards, 48kHz loudnorm, and ffprobe A/V parity) for a project ID and exit")
	outMP4 := flag.String("out-mp4", "", "Output MP4 path for -composite-cinema")
	outSRT := flag.String("out-srt", "", "Output SRT path for -composite-cinema")
	titlePreset := flag.String("title-preset", "victorian_gothic", "Title/intertitle card preset (victorian_gothic, noir, editorial)")
	displayTitle := flag.String("display-title", "", "Optional clean title override for opening/credits cards (auto-strips technical suffixes when omitted)")
	titleFont := flag.String("title-font", "", "Optional serif TrueType font path for title/intertitle cards (auto-resolves system serif TTF when omitted)")
	includeCards := flag.Bool("title-cards", true, "Include zero-GPU Opening, Act I/II/III intertitle, and End Credits cards in -composite-cinema")
	loudnorm := flag.Bool("loudnorm", true, "Apply global EBU R128 loudnorm in -composite-cinema")
	teaserGIF := flag.String("teaser-gif", "", "Optional capped GIF share teaser output path for -composite-cinema")
	teaserWebP := flag.String("teaser-webp", "", "Optional capped WebP share teaser output path for -composite-cinema")
	exportNLEID := flag.String("export-nle", "", "Export a project timeline to FCPXML 1.10, FCP 7 XML, and/or CMX3600 EDL and exit")
	nleFormat := flag.String("nle-format", "all", "NLE interchange format for -export-nle (all, fcpxml, fcp7xml, edl)")
	nleDir := flag.String("nle-dir", "", "Output directory for -export-nle")
	dailiesID := flag.String("dailies", "", "Build a batch dailies review reel MP4 and prioritized notes.md for a project ID and exit")
	dailiesMP4 := flag.String("dailies-mp4", "", "Output MP4 path for -dailies")
	dailiesNotes := flag.String("dailies-notes", "", "Output notes.md path for -dailies")
	auditProjectID := flag.String("audit-project", "", "Generate full-span 6-frame clip contact grids, full audio WAVs, volumedetect checks, and side-by-side seam-pair sheets for a project ID and exit")
	auditDir := flag.String("audit-dir", "", "Output directory for -audit-project (defaults to <project>/audit)")
	screenplayReviewID := flag.String("screenplay-review", "", "Print/write a human-readable screenplay & timing review sheet for a project ID and exit")
	screenplayReviewOut := flag.String("screenplay-review-out", "", "Optional Markdown file path for -screenplay-review or -import-master")
	importMasterPath := flag.String("import-master", "", "Import an explicit-attribute Master Screenplay JSON into the BookStudio store, validate continuity, and exit")
	useMotionContext := flag.Bool("motion-context", false, "Enable single-pass zero-VAE ComfyUI-H3-Motion-Context (opt-in; 2-pass 1344x768 cinema defaults to 50% pinned overlap)")
	mcpMode := flag.Bool("mcp", false, "Run BookStudio as a stdio MCP JSON-RPC 2.0 server for coding agents")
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
	if *importMasterPath != "" {
		cfg := bookstudio.DefaultConfig()
		cfg.VideoEngine = bookstudio.EngineMiniMaxH3Ref2VA
		cfg.UseSparseAttention = true
		cfg.UseMotionContext = *useMotionContext
		cfg.ContinuationOverlapRatio = 0 // standard compact 5-frame (0.21s) closed-lip anchor (22f when -motion-context is set)
		cfg.HostRAMGB = *hostRAMGB
		if *vramGB > 0 {
			cfg.VRAMBudgetGB = *vramGB
		}
		p, compRep, contRep, err := bookstudio.ImportMasterScreenplay(store, *importMasterPath, cfg)
		if err != nil {
			log.Fatalf("import master %s: %v", *importMasterPath, err)
		}
		if *screenplayReviewOut != "" {
			md := bookstudio.FormatScreenplayReviewMarkdown(p, contRep)
			if err := os.WriteFile(*screenplayReviewOut, []byte(md), 0o644); err != nil {
				log.Fatalf("write screenplay review: %v", err)
			}
		}
		out, _ := json.MarshalIndent(map[string]any{
			"project_id": p.ID,
			"title":      p.Title,
			"compile":    compRep,
			"continuity": contRep,
		}, "", "  ")
		fmt.Println(string(out))
		if !contRep.Pass {
			os.Exit(1)
		}
		return
	}
	if *screenplayReviewID != "" {
		p, err := store.Load(*screenplayReviewID)
		if err != nil {
			log.Fatalf("load project %s: %v", *screenplayReviewID, err)
		}
		rep := bookstudio.ValidateScreenplayContinuity(p)
		md := bookstudio.FormatScreenplayReviewMarkdown(p, rep)
		if *screenplayReviewOut != "" {
			if err := os.WriteFile(*screenplayReviewOut, []byte(md), 0o644); err != nil {
				log.Fatalf("write screenplay review: %v", err)
			}
		}
		fmt.Print(md)
		return
	}
	if *verifyParity != "" {
		if *parityProjectID == "" {
			log.Fatalf("-parity-project is required with -verify-parity")
		}
		var (
			reader *bookstudio.GoldenReleaseReader
			rErr   error
		)
		if *goldenRoot != "" {
			reader, rErr = bookstudio.OpenGoldenReleaseWithRoot(*verifyParity, *goldenRoot)
		} else {
			reader, rErr = bookstudio.OpenGoldenRelease(*verifyParity)
		}
		if rErr != nil {
			log.Fatalf("open golden manifest: %v", rErr)
		}
		cand, lErr := store.Load(*parityProjectID)
		if lErr != nil {
			log.Fatalf("load candidate project %s: %v", *parityProjectID, lErr)
		}
		rep, pErr := bookstudio.VerifyOvergoStageParity(context.Background(), reader, store, cand, bookstudio.ParityOptions{
			CandidateMasterMP4: *parityMasterMP4,
		})
		if pErr != nil {
			log.Fatalf("verify parity: %v", pErr)
		}
		out, _ := json.MarshalIndent(rep, "", "  ")
		fmt.Println(string(out))
		if !rep.Pass {
			os.Exit(1)
		}
		return
	}
	if *freezeGoldenID != "" {
		manifest, manifestPath, err := bookstudio.FreezeProjectGoldenBundle(store, *freezeGoldenID, bookstudio.GoldenFreezeOptions{
			ReleaseID:  *goldenReleaseID,
			Provenance: *goldenProvenance,
			MasterMP4:  *outMP4,
			MasterSRT:  *outSRT,
			AuditDir:   *auditDir,
			OutDir:     *goldenOutDir,
		})
		if err != nil {
			log.Fatalf("freeze golden %s: %v", *freezeGoldenID, err)
		}
		out, _ := json.MarshalIndent(map[string]any{
			"release_id":    manifest.ReleaseID,
			"project_id":    manifest.ProjectID,
			"provenance":    manifest.Provenance,
			"machine":       manifest.Machine,
			"fixtures":      len(manifest.Fixtures),
			"manifest_path": manifestPath,
		}, "", "  ")
		fmt.Println(string(out))
		return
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
			DisplayTitle:   *displayTitle,
			TitleFontFile:  *titleFont,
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
	if *exportNLEID != "" {
		rep, err := bookstudio.ExportProjectInterchange(store, *exportNLEID, *nleDir, *nleFormat)
		if err != nil {
			log.Fatalf("export NLE %s: %v", *exportNLEID, err)
		}
		out, _ := json.MarshalIndent(rep, "", "  ")
		fmt.Println(string(out))
		return
	}
	if *dailiesID != "" {
		rep, err := bookstudio.BuildDailiesReel(context.Background(), store, *dailiesID, bookstudio.DailiesOptions{
			OutMP4:      *dailiesMP4,
			OutNotesMD:  *dailiesNotes,
			TitlePreset: *titlePreset,
		})
		if err != nil {
			log.Fatalf("build dailies %s: %v", *dailiesID, err)
		}
		out, _ := json.MarshalIndent(rep, "", "  ")
		fmt.Println(string(out))
		return
	}
	if *auditProjectID != "" {
		rep, err := bookstudio.BuildProjectAuditSheets(context.Background(), store, *auditProjectID, *auditDir)
		if err != nil {
			log.Fatalf("audit project %s: %v", *auditProjectID, err)
		}
		out, _ := json.MarshalIndent(rep, "", "  ")
		fmt.Println(string(out))
		if !rep.Pass {
			os.Exit(1)
		}
		return
	}
	if *mcpMode {
		runner := bookstudio.NewRunner(store)
		mcpSrv := bookstudio.NewMCPServer(store, runner)
		if err := mcpSrv.ServeStdio(context.Background(), os.Stdin, os.Stdout); err != nil {
			log.Fatalf("bookstudio mcp: %v", err)
		}
		return
	}

	cfg := bookstudio.DefaultConfig()
	cfg.OvergoURL = *overgoURL
	if *overgoOnly {
		cfg.ComfyURL = ""
		cfg.HybridFallback = false
	} else {
		cfg.ComfyURL = *comfyURL
	}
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
