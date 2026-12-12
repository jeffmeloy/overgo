package action3d

import (
	"os"
	"strings"
	"testing"
)

func TestBuildDefaultSceneAndBakeMultiPassPNGs(t *testing.T) {
	scene := BuildDefaultScene(
		"ch1-sc1-sh01",
		"Mr. White and Herbert sit at the chess board by the roaring fireplace.",
		"wide establishing push-in, 35mm",
		[]string{"char-1", "char-2"},
		[]string{"Mr. White", "Herbert White"},
		"char-1",
		320, 180, 24, 49,
	)
	if len(scene.Actors) != 2 || scene.Actors[0].Action != "seated" {
		t.Fatalf("unexpected actors: %+v", scene.Actors)
	}
	desc := scene.DescribeBlocking()
	if !strings.Contains(desc, "Mr. White") || !strings.Contains(desc, "dolly push-in") {
		t.Fatalf("unexpected blocking description: %q", desc)
	}

	outDir := t.TempDir()
	passes, err := BakePasses(scene, outDir, "sh01")
	if err != nil {
		t.Fatalf("BakePasses: %v", err)
	}
	for _, p := range []string{passes.PosePath, passes.DepthPath, passes.ShadedPath, passes.EndKeyframePath} {
		st, err := os.Stat(p)
		if err != nil || st.Size() < 256 {
			t.Fatalf("expected non-empty baked pass %s: err=%v size=%v", p, err, st)
		}
	}
}
