package main

import (
	"context"
	"errors"
	"os"
	"path/filepath"

	"overgo/internal/artifact"
	"overgo/internal/composition"
	"overgo/internal/dataroot"
	"overgo/internal/latentimage"
	"overgo/internal/media"
	"overgo/internal/modelartifact"
	"overgo/internal/pilot"
	"overgo/internal/strictjson"
	"overgo/internal/tensor/dtype"
	"overgo/internal/vitencoder"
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

// pilotAdapter locates the declared control teacher shared by fitting and replay.
func pilotAdapter(roots dataroot.Roots) (string, string, error) {
	declaration, err := modelartifact.ReadLocalImport(filepath.Join("internal", "modelrecipe", "moss_ultra_import.json"))
	if err != nil {
		return "", "", err
	}
	for _, f := range declaration.Files {
		if f.Path != "adapters/moss-control.safetensors" || f.Role != "adapter" || f.License != "Apache-2.0" {
			continue
		}
		return filepath.Join(roots.Models, declaration.Name, filepath.FromSlash(f.Path)), f.SHA256, nil
	}
	return "", "", errors.New("evaluate: no declared control teacher")
}

// pilotTeacher admits only the pinned local control adapter. The native
// generator and the teacher are separate imports.
func pilotTeacher(roots dataroot.Roots, site, model string) (pilot.WeightTeacher, error) {
	path, digest, err := pilotAdapter(roots)
	if err != nil {
		return pilot.WeightTeacher{}, err
	}
	id, m, err := readPair(path, site)
	if err != nil || id.DigestHex() != digest {
		return pilot.WeightTeacher{}, errors.Join(err, errors.New("evaluate: changed teacher adapter"))
	}
	write := func(candidate composition.ThinMap) ([]byte, composition.ThinMap, error) {
		data, loaded, err := exportPair(roots.Scratch(), site, candidate)
		current, check := artifact.IdentifyFile(artifact.KindFile, path)
		if check != nil || current != id {
			return nil, loaded, errors.Join(check, errors.New("evaluate: changed teacher or site during export"))
		}
		return data, loaded, err
	}

	assemble := func(patch artifact.Content) (out pilot.WeightPackage, err error) {
		dir, err := os.MkdirTemp(roots.Scratch(), "pilot-package-")
		if err != nil {
			return out, err
		}
		defer func() { err = errors.Join(err, os.RemoveAll(dir)) }()
		return assembleWeight(model, path, site, dir, id, patch)
	}
	return pilot.WeightTeacher{ID: id, Factors: m, Export: write, Assemble: assemble}, nil
}

func assembleWeight(model, path, site, dir string, id artifact.ID, patch artifact.Content) (out pilot.WeightPackage, err error) {
	file := filepath.Join(dir, "projection.safetensors")
	if err := os.WriteFile(file, patch.Data, 0o600); err != nil {
		return out, err
	}
	assembled, err := latentimage.ReplaceAdapterPair(model, path, file, site, filepath.Join(dir, "adapters"), id, patch.Descriptor.ID)
	if err != nil {
		return out, err
	}
	return pilot.WeightPackage{Adapter: assembled.ID, Unchanged: assembled.Unchanged, Graph: assembled.Graph, Channels: assembled.Channels}, nil
}

type weightInputs struct {
	Model   artifact.ID       `json:"model"`
	Weight  pilot.PilotWeight `json:"weight"`
	Depth   artifact.ID       `json:"depth"`
	Witness artifact.ID       `json:"development_image"`
}

// linkInput links a declared file into a fresh private tree. Never replace
// an existing component, even when it would contain identical bytes.
func linkInput(source, destination string) error {
	if err := os.MkdirAll(filepath.Dir(destination), 0o700); err != nil {
		return err
	}
	return os.Link(source, destination)
}

// withWeightInputs stages the native inventory without adding anything to
// either import. Only the named adapter differs between the two requests.
func withWeightInputs(ctx context.Context, roots dataroot.Roots, model string, manifest artifact.Manifest, weight pilot.PilotWeight, patch artifact.Content, raw []byte, image artifact.ID, use func(string, weightInputs) error) (err error) {
	teacher, digest, err := pilotAdapter(roots)
	p := weight.Package
	if err != nil || p == nil || weight.Teacher.DigestHex() != digest || weight.Patch != patch.Descriptor.ID || weight.Site != latentimage.RotaryAttentionProjection {
		return errors.Join(err, errors.New("evaluate: incompatible teacher or patch"))
	}
	var request latentimage.Request
	if err := strictjson.DecodeBytes(raw, &request); err != nil || request.Control != nil || request.Adapter != "" || request.Adapters != nil || request.AdapterStrength != nil || request.Preset != "" || image.Kind() != artifact.KindOutput {
		return errors.Join(err, errors.New("evaluate: expected unmodified native development request"))
	}
	dir, err := os.MkdirTemp(roots.Scratch(), "weight-inputs-")
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, os.RemoveAll(dir)) }()
	root := filepath.Join(dir, "native")
	for _, component := range manifest.Components {
		name, err := filepath.Localize(component.Name)
		if err != nil {
			return err
		}
		if err := linkInput(filepath.Join(model, name), filepath.Join(root, name)); err != nil {
			return err
		}
	}
	staged, err := modelartifact.FromHFPathContext(ctx, root, nil)
	if err != nil || staged.Manifest.ID != manifest.ID {
		return errors.Join(err, errors.New("evaluate: private generator differs from the native model"))
	}
	actual, err := assembleWeight(root, teacher, weight.Site, dir, weight.Teacher, patch)
	if err != nil || actual.Adapter != p.Adapter || actual.Graph != p.Graph || actual.Channels != p.Channels || actual.Unchanged != p.Unchanged {
		return errors.Join(err, errors.New("evaluate: frozen control adapter did not replay"))
	}
	// depth-anything/Depth-Anything-V2-Small 03876f8651c73a60fe4c2c48294e09fcb6838fcf, Apache-2.0.
	const depthDigest = "715fade13be8f229f8a70cc02066f656f2423a59effd0579197bbf57860e1378"
	catalog := latentimage.CatalogIn(root)
	var estimator string
	for _, arm := range []struct {
		name, path string
		id         artifact.ID
		rank       int
	}{
		{"moss-control", teacher, weight.Teacher, weight.TeacherRank},
		{"compiled", filepath.Join(dir, "adapters", filepath.Base(teacher)), p.Adapter, weight.Rank},
	} {
		request.Adapter, request.Control = arm.name, nil
		if err := latentimage.Admit(request); err != nil {
			return err
		}
		plain, err := request.Beside(root, catalog)
		if err != nil || len(plain) != 1 {
			return errors.Join(err, errors.New("evaluate: unexpected retention inputs"))
		}
		if err := linkInput(arm.path, plain[0]); err != nil {
			return err
		}
		id, down, _, err := latentimage.ReadAdapterPair(plain[0], weight.Site)
		if err != nil || id != arm.id || len(down) != arm.rank {
			return errors.Join(err, errors.New("evaluate: unexpected adapter or rank"))
		}
		request.Control = &latentimage.DepthControl{Picture: image.String()}
		if err := latentimage.Admit(request); err != nil {
			return err
		}
		depth, err := request.Beside(root, catalog)
		if err != nil || len(depth) != 2 || depth[0] != plain[0] || estimator != "" && estimator != depth[1] {
			return errors.Join(err, errors.New("evaluate: different depth inputs"))
		}
		estimator = depth[1]
	}
	if err := linkInput(filepath.Join(roots.Models, "depth-anything-v2-small", filepath.Base(estimator)), estimator); err != nil {
		return err
	}
	depth, err := artifact.IdentifyFile(artifact.KindFile, estimator)
	if err != nil || depth.DigestHex() != depthDigest {
		return errors.Join(err, errors.New("evaluate: changed depth estimator"))
	}
	if _, err := vitencoder.LoadDepthAnything(estimator); err != nil {
		return err
	}
	return use(root, weightInputs{manifest.ID, weight, depth, image})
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
	data, err = os.ReadFile(dataroot.ReadPath(path))
	if err != nil || id.DigestHex() != artifact.SHA256Hex(data) || !same(m.Left, reloaded.Left) || !same(m.Right, reloaded.Right) {
		return nil, reloaded, errors.Join(err, errors.New("evaluate: changed serialized projection"))
	}
	return data, reloaded, nil
}

// weightPreview asks the same preview entry as serving to estimate the
// picture stored by a verified render. A supplied map could bypass it.
func (o pilotOptions) weightPreview(ctx context.Context, store artifact.Reader, raw []byte, preview func(string, latentimage.Request) (latentimage.EncodedImage, error)) (artifact.Content, error) {
	var request latentimage.Request
	if err := strictjson.DecodeBytes(raw, &request); err != nil {
		return artifact.Content{}, err
	}
	if request.Control == nil || request.Control.Map != "" {
		return artifact.Content{}, errors.New("evaluate: expected one depth source")
	}
	id, err := artifact.ParseID(request.Control.Picture)
	if err != nil || id.Kind() != artifact.KindOutput {
		return artifact.Content{}, errors.New("evaluate: expected stored depth source")
	}
	request, err = request.ReadPictures(ctx, store)
	if err != nil {
		return artifact.Content{}, err
	}
	image, err := preview(o.model, request)
	if err != nil || image.Width != request.Width || image.Height != request.Height || image.MediaType != media.PNGMediaType || image.Channels != 1 {
		return artifact.Content{}, errors.Join(err, errors.New("evaluate: wrong depth preview"))
	}
	schema := artifact.DocumentContract{Kind: artifact.KindOutput, MediaType: media.PNGMediaType, Schema: "overgo/weight-depth-preview/v1"}
	return schema.OwnedContentBytes(image.Data)
}
