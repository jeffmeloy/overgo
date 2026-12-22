//go:build modeltest

package mediacapability

import (
	"bytes"
	"testing"

	"overgo/internal/dataroot"
	"overgo/internal/discovery"
	"overgo/internal/latentimage"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
)

// The Z-Image resident and offloaded launches use the same weights and
// eight Euler steps. Placement and measured memory are separate claims.
func TestInstalledStillProfiles(t *testing.T) {
	roots := testcheck.Must(dataroot.Resolve())(t)
	db := overgodbtest.Open(t, t.TempDir())
	var sources []Source
	var profiles []latentimage.Profile
	for _, tc := range []struct {
		dir, scheduler, digest string
		steps                  int
	}{
		{roots.References("flux2-klein-4b", "004c5cd45fc1b6f0"), "Flux2Scheduler", "eb690433b002da8365a67c59292f7d951912efda5ec61ef5c9918741f5bfd4f8", 4},
		{roots.References("z-image-turbo", "f3474f68ad26d594"), "DiscreteFlow", "17f8d1242357a4d62f04804c2184c42543a4588356d60554304a0501ac838658", 8},
		{roots.References("bookstudio"), "Simple", "511dd41ea8765f1482180b631cd1ca753a9e2b6c8c1402ce6096127f8b4548dc", 8},
	} {
		source := testcheck.Must(discovery.Identified(t.Context(), db, tc.dir, Catalog()[recipe.TaskImageGen].Resolve))(t)
		def, _, err := source.Define(source.Inventory.Manifest.ID)
		testcheck.NoError(t, err)
		program := testcheck.Must(modelrecipe.CompileCapability(def))(t)
		_, p, err := latentimage.ResolvePackedFiles(tc.dir)
		testcheck.NoError(t, err)
		if program.Definition().ID.DigestHex() != tc.digest || p.Classes.Scheduler != tc.scheduler || p.Sampling.DefaultSteps != tc.steps {
			t.Fatalf("%s: wrong installed recipe %s", tc.dir, def.ID)
		}
		if p.Packed != nil {
			// This is the recipe used by the paired Fantasi HTTP run at b1be892e0.
			sage := testcheck.Must(discovery.Identified(t.Context(), db, tc.dir, ResolveSageImage))(t)
			fast, _, err := sage.Define(sage.Inventory.Manifest.ID)
			testcheck.NoError(t, err)
			if fast.ID.DigestHex() != "e50385bc4d3c7d271da8a0f3538caa16c97ef0b5f0ff44a2943a88eb162e0e7b" || sage.Inventory.Manifest.ID != source.Inventory.Manifest.ID {
				t.Fatal("SageAttention no longer selects the measured Klein recipe")
			}
			// Reconstruct the draft by changing only its profile dependency.
			// This checks every stage, edge, slot and installed component digest.
			body := testcheck.Must(def.ArtifactContent())(t)
			draft := bytes.Replace(body.Data, []byte(p.ID.DigestHex()), []byte("f61fc6884ae099a3f7ede0eb13628c65647ddba1e29c3998dcdf4305449ad133"), 1)
			if testcheck.Must(recipe.ParseDefinition(draft))(t).ID.DigestHex() != "506161659e8ed585ce7cbbf8c9416c773be86528ffc81724f9653ec0ccbc1ca7" {
				t.Fatal("Klein bindings differ from the draft")
			}
		}
		sources = append(sources, source)
		profiles = append(profiles, p)
	}
	for i, source := range sources {
		for j, profile := range profiles {
			if i != j {
				if _, err := PackedSource(source.Inventory, profile); err == nil {
					t.Errorf("accepted %s weights with %s profile", profiles[i].Classes.Scheduler, profile.Classes.Scheduler)
				}
			}
		}
	}
}
