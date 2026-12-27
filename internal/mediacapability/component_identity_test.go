package mediacapability

import (
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/modelartifact"
	"overgo/internal/modelrecipe"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

func TestImageComponentIdentityExcludesSiblingLayout(t *testing.T) {
	var members []artifact.Component
	for ordinal, directory := range []string{"text_encoder", "transformer", "vae"} {
		for _, role := range []artifact.ComponentRole{artifact.ComponentConfig, artifact.ComponentWeights} {
			name := directory + "/" + role.String()
			kind := artifact.KindFile
			if role == artifact.ComponentWeights {
				kind = artifact.KindTensorSet
			}
			members = append(members, artifact.Component{Role: role, Ordinal: uint32(ordinal), Name: name, Artifact: testutil.ArtifactID(t, kind, name)})
		}
	}
	source := modelrecipe.GenerationSourceProfile{Prepare: modelrecipe.ModuleLatentImagePrepare}
	decoder := func(components []artifact.Component) artifact.ID {
		t.Helper()
		parent := testcheck.Must(artifact.NewManifest(artifact.KindModel, components))(t)
		before := slices.Clone(parent.Components)
		bindings, _, err := latentImageComponentBindings(source, modelartifact.Inventory{Manifest: parent})
		testcheck.NoError(t, err)
		if !slices.Equal(parent.Components, before) {
			t.Fatal("binding changed the parent manifest")
		}
		for _, binding := range bindings {
			if binding.Node == "decode" {
				return binding.Model
			}
		}
		t.Fatal("missing decoder binding")
		return artifact.ID{}
	}
	first := decoder(members)
	moved := slices.Clone(members)
	for i := range moved {
		if moved[i].Name == "vae/config" {
			moved[i].Ordinal++
		}
	}
	moved = append(moved, artifact.Component{Role: artifact.ComponentConfig, Ordinal: 2, Name: "transformer/extra-policy", Artifact: testutil.ArtifactID(t, artifact.KindFile, "other component policy")})
	if second := decoder(moved); second != first {
		t.Fatalf("unchanged decoder inherited sibling layout: %s != %s", first, second)
	}
	slices.Reverse(moved)
	if decoder(moved) != first {
		t.Fatal("component enumeration changed decoder identity")
	}
	for i := range moved {
		if moved[i].Name == "vae/config" {
			moved[i].Artifact = testutil.ArtifactID(t, artifact.KindFile, "changed decoder policy")
		}
	}
	if decoder(moved) == first {
		t.Fatal("decoder policy change retained the component identity")
	}
}

// ACE-Step stores a PyTorch tensor beside its safetensors denoiser.
// Both must contribute to that stage's identity alone.
func TestACEStepSilenceBelongsToDenoiser(t *testing.T) {
	t.Parallel()
	var members []artifact.Component
	for i, dir := range []string{"acestep-5Hz-lm-1.7B", "Qwen3-Embedding-0.6B", "acestep-v15-turbo", "vae", "acestep-v15-turbo"} {
		file := dir + "/model.safetensors"
		if i == 4 {
			file = dir + "/silence_latent.pt"
		}
		members = append(members, artifact.Component{Name: file, Role: artifact.ComponentWeights, Ordinal: uint32(i), Artifact: testutil.ArtifactID(t, artifact.KindTensorSet, file)})
	}
	bind := func() []artifact.Manifest {
		inv := modelartifact.Inventory{Manifest: testcheck.Must(artifact.NewManifest(artifact.KindModel, members))(t)}
		inv.TensorInventory.Format = modelartifact.TensorFormatMixed
		source := testcheck.Must(bindACEStepStages(inv))(t)
		if len(source.Manifests) != 4 || len(source.Manifests[2].Components) != 2 {
			t.Fatal("missing ACE-Step stage inputs")
		}
		return source.Manifests
	}
	first := bind()
	members[4].Artifact = testutil.ArtifactID(t, artifact.KindTensorSet, "new silence")
	for i, m := range bind() {
		if (first[i].ID != m.ID) != (i == 2) {
			t.Fatalf("silence changed the wrong stage %d", i)
		}
	}
}
