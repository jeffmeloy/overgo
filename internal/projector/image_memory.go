package projector

import (
	"context"
	"crypto/sha256"
	"image"
	"slices"
	"sync"

	"overgo/internal/media"
	"overgo/internal/tensor/dtype"
)

// Each compiled encoder owns its pictures. A different model or preprocessing
// profile compiles a different encoder, so only the pixels vary within one.
type imageMemory struct {
	mu                       sync.Mutex
	encode                   imagePromptEncoder
	kept                     []rememberedImage
	values, hits, generation uint64
}

type rememberedImage struct {
	pixels [sha256.Size]byte
	item   imagePromptItem
	values uint64
}

// ImageMemory reports the host bytes held in picture rows and cumulative
// hits. Release drops the rows, including any still being encoded when it
// was requested. A caller already reading the rows keeps its own reference.
func (s *compiledSession) ImageMemory(release bool) (bytes, hits uint64) {
	m := s.prompt.memory
	if m == nil {
		return 0, 0
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	size, _ := dtype.F32.ScalarBytes()
	bytes, hits = m.values*size, m.hits
	if release {
		m.kept = nil
		m.values = 0
		m.generation++
	}
	return bytes, hits
}

func (m *imageMemory) lookup(pixels [sha256.Size]byte) (imagePromptItem, bool) {
	for i, entry := range m.kept {
		if entry.pixels == pixels {
			m.kept = append(slices.Delete(m.kept, i, i+1), entry)
			return entry.item, true
		}
	}
	return imagePromptItem{}, false
}

func (m *imageMemory) image(ctx context.Context, source image.Image) (imagePromptItem, error) {
	if err := ctx.Err(); err != nil {
		return imagePromptItem{}, err
	}
	pixels := media.PixelDigest(source)
	m.mu.Lock()
	if err := ctx.Err(); err != nil {
		m.mu.Unlock()
		return imagePromptItem{}, err
	}
	generation := m.generation
	if item, ok := m.lookup(pixels); ok {
		m.hits++
		m.mu.Unlock()
		return item, nil
	}
	m.mu.Unlock()

	item, err := m.encode(ctx, source)
	if err != nil {
		return imagePromptItem{}, err
	}
	// A float32 takes the space of one RGBA8 pixel. Keep at most one
	// decoded request's worth of rows, including spare slice capacity.
	values := uint64(cap(item.Embeddings))
	for _, stream := range item.Deepstack {
		values += uint64(cap(stream))
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if err := ctx.Err(); err != nil {
		return imagePromptItem{}, err
	}
	if generation != m.generation || values > media.MaxPromptImagePixels {
		return item, nil
	}
	if other, ok := m.lookup(pixels); ok {
		return other, nil // Another request finished the same picture.
	}
	for len(m.kept) == media.MaxPromptItems || m.values+values > media.MaxPromptImagePixels {
		m.values -= m.kept[0].values
		m.kept = slices.Delete(m.kept, 0, 1)
	}
	m.kept = append(m.kept, rememberedImage{pixels: pixels, item: item, values: values})
	m.values += values
	return item, nil
}
