package nvvfx

import (
	"fmt"
	"slices"

	"overgo/internal/media"
)

// runtimeFiles are the runtime's libraries in the order NVIDIA's binding loads them on Linux (nvidia-vfx 0.1.0.1,
// _lib_loader.py): each part before the libraries that ask for it by its SONAME, so a name asked for is a library
// already loaded.
var runtimeFiles = []string{
	"libnppc.so.12", "libnppial.so.12", "libnppicc.so.12", "libnppidei.so.12", "libnppif.so.12", "libnppig.so.12",
	"libnppim.so.12", "libnppist.so.12", "libnppitc.so.12", "libcudnn.so.9", "libnvinfer.so.10", "libnvinfer_plugin.so.10",
	"libnvonnxparser.so.10", imageLibrary, "libnvngxruntime.so", "libVideoFXLocal.so", effectsLibrary,
	"libnvVFXVideoSuperRes.so", "libnvidia-ngx-vsr.so.1.8.2",
}

// The two libraries whose entry points overgo calls.
const (
	imageLibrary   = "libNVCVImage.so"
	effectsLibrary = "libVideoFX.so"
)

// Found is the directory the runtime is loaded from, the one the data root's record or NVIDIA's installer names, that
// holds every library of it, or why there is none (media.EffectsRuntime).
func Found() (string, error) {
	directory, err := media.EffectsRuntime(runtimeFiles)
	if err != nil {
		return "", fmt.Errorf("nvvfx: %w", err)
	}
	return directory, nil
}

// Files are the runtime's libraries, which a directory recorded as the runtime's holds.
func Files() []string { return slices.Clone(runtimeFiles) }
