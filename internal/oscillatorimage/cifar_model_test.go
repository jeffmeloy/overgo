//go:build modeltest

package oscillatorimage

import (
	"fmt"
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/media"
	"overgo/internal/roundoff"
	"overgo/internal/testcheck"
)

// TestCIFAR10N1024 checks both ends of the class table with the same starting phases.
// The fixture holds two CHW images from independent PyTorch 2.14.1 CPU math
// (one thread) following unconv-ai/Un-0@75243cab846c092527734925c2433b556f5e5ee7
// un0/model.py. Each starts with torch.rand((1,1032)) at seed 42, then Euler
// on torch.arange(11)*0.1, mean-relative sin/cos, nearest resize, conv2d,
// leaky_relu and tanh. Compare before byte truncation because the Go solver
// and convolutions sum in float64 and Torch sums in float32.
func TestCIFAR10N1024(t *testing.T) {
	roots := testcheck.Must(dataroot.Resolve())(t)
	dir := roots.ResolveModelPath("Un-0-cifar10-n1024")
	file := filepath.Join(dir, "cifar10_n1024.pt")
	id := testcheck.Must(artifact.IdentifyFile(artifact.KindFile, file))(t)
	if id.DigestHex() != "c334c3ceeefba2ed19e17fd9111699d65cb06a9a3296acbf42f17fea5cd28530" {
		t.Fatalf("unexpected CIFAR-10 checkpoint %s", id)
	}
	m := testcheck.Must(Load(dir))(t)
	if m.Cfg.OutH() != 32 || m.Cfg.OutW() != 32 || m.Cfg.OutChannels != 3 || m.Cfg.NumSteps != 10 {
		t.Fatalf("unexpected CIFAR-10 configuration %+v", m.Cfg)
	}
	data := testcheck.Must(os.ReadFile(testcheck.FixturePath(t, "fixtures/un0/cifar10_n1024_seed42.f32le")))(t)
	if artifact.SHA256Hex(data) != "42e8bba2d5ec86d18c4f0c0333b19785a13890e8b9a3d2c3e99875b03625e2cb" {
		t.Fatal("CIFAR-10 reference changed")
	}
	want := testcheck.Must(media.DecodeFloat32LE(data))(t)
	const size = 3 * 32 * 32
	// Allow one float32 roundoff per term of a dense coupling row on the unit tanh scale.
	tolerance := float64(m.Cfg.N) * roundoff.F32
	for i, class := range []int{0, 9} {
		got := testcheck.Must(generatePlanar(t, m, Request{Class: class, Seed: 42}))(t)
		testcheck.RequireWithin(t, fmt.Sprintf("class=%d seed=42 32x32 RGB", class), got, want[i*size:(i+1)*size], tolerance)
	}
}
