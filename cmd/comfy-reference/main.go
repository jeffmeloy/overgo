// Command comfy-reference keeps a ComfyUI workflow and the API requests ComfyUI's own page exports for its sections as a
// fixture, prints a section's request, and records a section run in ComfyUI.
//
// ComfyUI runs as a separate process; this command reads only the files its page saves and the answers of its HTTP API
// and websocket.
//
//	comfy-reference -import-workflow MOSS_IMAGE_ULTRA_WORKFLOW.json -import-object-info object_info.json -import-saved <user>/default
//	comfy-reference -section "TEXT TO IMAGE"
//	comfy-reference -record "TEXT TO IMAGE" -install <portable>/ComfyUI -out <folder> [-recipe <recipe>] [-set node.input=<JSON>] [-save-latent node]
package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"

	"cmp"
	"overgo/internal/clioptions"
	"overgo/internal/dataroot"
	"overgo/internal/modelartifact"
)

func main() {
	clioptions.Main(run)
}

func run() error {
	fixture := flag.String("fixture", ultraFixture, "the fixture folder the workflow, its hash, the node definitions, the sections and ComfyUI's requests are kept in")
	workflow := flag.String("import-workflow", "", "a workflow as ComfyUI's page saves it, copied into the fixture with its hash")
	objectInfo := flag.String("import-object-info", "", "ComfyUI's /object_info answer, kept for the node types the workflow uses")
	saved := flag.String("import-saved", "", "the folder ComfyUI's page saved sections.json and api_prompt_<section>.json to")
	section := flag.String("section", "", "print the API request of this section of the fixture's workflow")
	record := flag.String("record", "", "run this section of the fixture's workflow in the ComfyUI at -server, and keep its recording and files in -out")
	recordWan := flag.Bool("record-wan", false, "record all four official Wan 2.1 workflows, ablations, warm repeats, second seeds, and DiT block captures in one ComfyUI sitting")
	wanFilter := flag.String("wan-variants", "", "with -record-wan: optional comma-separated subset of variant names to record")
	checkPaths := flag.Bool("check-paths", false, "verify the resolved ComfyUI install's extra_model_paths.yaml maps overgo's data root models directory")
	smoke := flag.Bool("smoke", false, "verify a live ComfyUI at -server reports a GPU, git commits, every node class in -fixture's workflows, and every model in -recipe")
	server := flag.String("server", "http://127.0.0.1:8189", "with -record or -smoke: the ComfyUI listening on the machine only")
	install := flag.String("install", "", "with -record or -check-paths: that ComfyUI's folder (defaults to OVERGO_COMFYUI_DIR or ~/ComfyUI)")
	out := flag.String("out", "", "with -record: the folder the recording and its files are kept in")
	recipe := flag.String("recipe", filepath.Join("internal", "modelrecipe", "moss_ultra_import.json"), "with -record: the import recipe pinning the model files the workflow loads, which the recording names by their SHA-256")
	var set, latents []string
	flag.Func("set", "with -record: an input given over the section's own, node.input=<JSON value>; repeatable", func(value string) error {
		set = append(set, value)
		return nil
	})
	flag.Func("save-latent", "with -record: a node whose first output, a latent, is saved beside the images; repeatable", func(node string) error {
		latents = append(latents, node)
		return nil
	})
	flag.Parse()
	if *checkPaths {
		installDir, err := resolveInstallDir(*install)
		if err != nil {
			return err
		}
		roots, err := dataroot.Resolve()
		if err != nil {
			return err
		}
		return validateExtraModelPaths(installDir, roots.Models)
	}
	if *smoke {
		installDir, err := resolveInstallDir(*install)
		if err != nil {
			return err
		}
		pinned, err := modelartifact.ReadLocalImport(*recipe)
		if err != nil {
			return err
		}
		workflows, err := filepath.Glob(filepath.Join(*fixture, "*.json"))
		if err != nil {
			return err
		}
		report, err := smokeCheck(context.Background(), *server, installDir, workflows, pinned)
		if err != nil {
			return err
		}
		_, err = fmt.Printf("comfy-reference: smoke ok ComfyUI %s (%d GiB VRAM, %d classes, %d nodes, %d models)\n",
			report.Version, report.DeviceVRAM>>30, report.ObjectClasses, report.CheckedNodes, report.CheckedModels)
		return err
	}
	if *recordWan {
		installDir, err := resolveInstallDir(*install)
		if err != nil {
			return err
		}
		roots, err := dataroot.Resolve()
		if err != nil {
			return err
		}
		// A cold run drops the files ComfyUI loads, which are these only where the install maps them.
		if err := validateExtraModelPaths(installDir, roots.Models); err != nil {
			return err
		}
		dataOut := cmp.Or(*out, filepath.Join(roots.RoleRoot(dataroot.RoleReferences), "comfy", "wan-official"))
		pinned, err := modelartifact.ReadLocalImport(*recipe)
		if err != nil {
			return err
		}
		var filter []string
		for name := range strings.SplitSeq(*wanFilter, ",") {
			if trimmed := strings.TrimSpace(name); trimmed != "" {
				filter = append(filter, trimmed)
			}
		}
		return recordWanSitting(context.Background(), *fixture, dataOut, roots.Models, *server, installDir, pinned, filter, os.Stdout)
	}
	if *record == "" {
		return act(*fixture, *workflow, *objectInfo, *saved, *section)
	}
	installDir, err := resolveInstallDir(*install)
	if err != nil {
		return err
	}
	if *out == "" {
		return errors.New("comfy-reference: -record needs -out")
	}
	ultra, err := readFixture(*fixture)
	if err != nil {
		return err
	}
	pinned, err := modelartifact.ReadLocalImport(*recipe)
	if err != nil {
		return err
	}
	taken, err := recorder{ultra: ultra, recipe: pinned, server: *server, install: installDir, out: *out, set: set, latents: latents, poll: time.Second}.record(context.Background(), *record)
	if err != nil {
		return err
	}
	_, err = fmt.Printf("comfy-reference: recorded %q (%s) at %s\n", taken.Section, taken.summary(), filepath.Join(*out, slug(taken.Section)+".json"))
	return err
}

func act(fixture, workflow, objectInfo, saved, section string) error {
	if workflow != "" {
		if err := importFixture(fixture, workflow, objectInfo, saved); err != nil {
			return err
		}
		fmt.Println("comfy-reference: kept", workflow, "and ComfyUI's requests for its sections in", fixture)
	}
	if section == "" {
		return nil
	}
	ultra, err := readFixture(fixture)
	if err != nil {
		return err
	}
	request, err := ultra.request(section)
	if err != nil {
		return err
	}
	encoded, err := json.MarshalIndent(request, "", " ")
	if err != nil {
		return err
	}
	_, err = fmt.Println(string(encoded))
	return err
}
