package main

import (
	"errors"
	"os"
	"path/filepath"

	"overgo/internal/artifact"
	"overgo/internal/composition"
	"overgo/internal/dataroot"
	"overgo/internal/evaluation"
	"overgo/internal/latentimage"
	"overgo/internal/modelartifact"
	"overgo/internal/tensor/dtype"
)

func readPair(path, site string) (artifact.ID, composition.ThinMap, error) {
	id, down, up, err := latentimage.ReadAdapterPair(path, site)
	if err != nil {
		return id, composition.ThinMap{}, err
	}
	m := composition.ThinMap{Left: down, Right: up, SourceCenter: make([]float64, len(down[0])), TargetCenter: make([]float64, len(up[0])), Values: make([]float64, len(down))}
	for i := range m.Values {
		m.Values[i] = 1
	}
	return id, m, nil
}

// pilotTeacher admits only the pinned local control adapter. The native
// generator and the teacher are separate imports.
func pilotTeacher(roots dataroot.Roots, site, model string) (evaluation.WeightTeacher, error) {
	declaration, err := modelartifact.ReadLocalImport(filepath.Join("internal", "modelrecipe", "moss_ultra_import.json"))
	if err != nil {
		return evaluation.WeightTeacher{}, err
	}
	for _, f := range declaration.Files {
		if f.Path != "adapters/moss-control.safetensors" || f.Role != "adapter" || f.License != "Apache-2.0" {
			continue
		}
		path := filepath.Join(roots.Models, declaration.Name, filepath.FromSlash(f.Path))
		id, m, err := readPair(path, site)
		if err != nil || id.DigestHex() != f.SHA256 {
			return evaluation.WeightTeacher{}, errors.Join(err, errors.New("evaluate: changed teacher adapter"))
		}
		write := func(candidate composition.ThinMap) ([]byte, composition.ThinMap, error) {
			data, loaded, err := exportPair(roots.Scratch(), site, candidate)
			current, check := artifact.IdentifyFile(artifact.KindFile, path)
			if check != nil || current != id {
				return nil, loaded, errors.Join(check, errors.New("evaluate: changed teacher or site during export"))
			}
			return data, loaded, err
		}
		assemble := func(patch artifact.Content) (out evaluation.WeightPackage, err error) {
			dir, err := os.MkdirTemp(roots.Scratch(), "pilot-package-")
			if err != nil {
				return out, err
			}
			defer func() { err = errors.Join(err, os.RemoveAll(dir)) }()
			file := filepath.Join(dir, "projection.safetensors")
			if err := os.WriteFile(file, patch.Data, 0o600); err != nil {
				return out, err
			}
			assembled, err := latentimage.ReplaceAdapterPair(model, path, file, site, filepath.Join(dir, "adapters"), id, patch.Descriptor.ID)
			if err != nil {
				return out, err
			}
			return evaluation.WeightPackage{Adapter: assembled.ID, Unchanged: assembled.Unchanged, Graph: assembled.Graph, Channels: assembled.Channels}, nil
		}
		return evaluation.WeightTeacher{ID: id, Factors: m, Export: write, Assemble: assemble}, nil
	}
	return evaluation.WeightTeacher{}, errors.New("evaluate: no declared control teacher")
}

// exportPair checks the exact BF16 factors through the serving adapter reader.
// Only this projection goes in the export. It never replaces a model file.
func exportPair(scratch, site string, m composition.ThinMap) (data []byte, reloaded composition.ThinMap, err error) {
	dir, err := os.MkdirTemp(scratch, "pilot-patch-")
	if err != nil {
		return nil, reloaded, err
	}
	defer func() { err = errors.Join(err, os.RemoveAll(dir)) }()
	path := filepath.Join(dir, "projection.safetensors")
	if err = latentimage.SaveAdapterPair(path, site, m.Left, m.Right); err != nil {
		return nil, reloaded, err
	}
	id, reloaded, err := readPair(path, site)
	if err != nil {
		return nil, reloaded, err
	}
	same := func(a, b [][]float64) bool {
		if len(a) != len(b) {
			return false
		}
		for i, row := range a {
			if len(row) != len(b[i]) {
				return false
			}
			for j, v := range row {
				if float64(dtype.RoundBF16(float32(v))) != b[i][j] {
					return false
				}
			}
		}
		return true
	}
	data, err = os.ReadFile(path)
	if err != nil || id.DigestHex() != artifact.SHA256Hex(data) || !same(m.Left, reloaded.Left) || !same(m.Right, reloaded.Right) {
		return nil, reloaded, errors.Join(err, errors.New("evaluate: changed serialized projection"))
	}
	return data, reloaded, nil
}
