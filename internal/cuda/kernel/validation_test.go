package kernel

import (
	"bytes"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

func TestValidateAssets(t *testing.T) {
	testcheck.NoError(t, ValidateAssets())
	for _, arch := range []string{"", "sm80"} {
		t.Setenv("OVERGO_PTX_ARCH", arch)
		for _, asset := range bundleAssets {
			name := filepath.Join(arch, asset.name)
			want := testcheck.Must(os.ReadFile(name))(t)
			got := testcheck.Must(SelectPTX(nil, asset.data))(t)
			if !bytes.Equal(got, want) {
				t.Errorf("selected PTX differs from %s", name)
			}
		}
	}
}

func TestValidateAssetsRejectsChangedAmpereModule(t *testing.T) {
	asset := &bundleAssets[0]
	saved := asset.sm80
	defer func() { asset.sm80 = saved }()
	asset.sm80 = asset.data
	if err := ValidateAssets(); err == nil || !strings.Contains(err.Error(), "sm80/"+asset.name) {
		t.Fatalf("Ampere module replaced with the primary PTX: %v", err)
	}
}

func TestValidateAssetRejectsDifferentContent(t *testing.T) {
	err := validateAsset("changed.ptx", []byte("changed"), strings.Repeat("0", 64))
	if err == nil {
		t.Fatal("changed kernel asset was accepted")
	}
	if !strings.Contains(err.Error(), fmt.Sprintf("ABI v%d", BundleABIVersion)) ||
		!strings.Contains(err.Error(), BundleTarget) {
		t.Fatalf("error lacks bundle identity: %v", err)
	}
}
