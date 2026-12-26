package projector

import (
	"context"
	"crypto/sha256"
	"image"
	"slices"
	"sync"

	"overgo/internal/media"
)

// rememberedImages is how many encoded pictures a projector session keeps: a chat sends its pictures again with every
// turn, and a picture sent again is encoded once.
const rememberedImages = 4

// rememberedImage is one encoded picture, found by the digest of its pixels.
type rememberedImage struct {
	pixels [sha256.Size]byte
	item   imagePromptItem
}

// rememberImages keeps what encode made of the last pictures it was given, found by their pixels, so a picture sent
// again is not read, resized or encoded again. An item is shared, which its readers copy and never change.
func rememberImages(encode imagePromptEncoder) imagePromptEncoder {
	if encode == nil {
		return nil
	}
	var mu sync.Mutex
	var kept []rememberedImage
	return func(ctx context.Context, source image.Image) (imagePromptItem, error) {
		pixels := media.PixelDigest(source)
		mu.Lock()
		for index, entry := range kept {
			if entry.pixels == pixels {
				// The picture asked for last is the last to go; Delete clears the slot it leaves.
				kept = append(slices.Delete(kept, index, index+1), entry)
				mu.Unlock()
				return entry.item, nil
			}
		}
		mu.Unlock()
		item, err := encode(ctx, source)
		if err != nil {
			return item, err
		}
		mu.Lock()
		defer mu.Unlock()
		// The oldest goes first, and its rows with it, so the kept slice reuses its storage.
		if len(kept) == rememberedImages {
			kept = slices.Delete(kept, 0, 1)
		}
		kept = append(kept, rememberedImage{pixels: pixels, item: item})
		return item, nil
	}
}
