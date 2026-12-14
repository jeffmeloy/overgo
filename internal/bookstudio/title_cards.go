package bookstudio

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"image"
	"image/color"
	"image/png"
	"math"
	"os"
	"path/filepath"
	"strings"
)

// TitleStylePreset defines a deterministic, zero-GPU cinema title/intertitle/credit card theme.
type TitleStylePreset struct {
	ID         string     `json:"id"`
	Label      string     `json:"label"`
	BGTop      color.RGBA `json:"bg_top"`
	BGBottom   color.RGBA `json:"bg_bottom"`
	Accent     color.RGBA `json:"accent"`
	TitleColor color.RGBA `json:"title_color"`
	SubColor   color.RGBA `json:"sub_color"`
	Vignette   float64    `json:"vignette"`
}

// TitleCardSpec describes one deterministic opening title, act intertitle, or end credit card.
type TitleCardSpec struct {
	Kind     string   `json:"kind"` // "opening", "act", "credits"
	PresetID string   `json:"preset_id,omitempty"`
	Kicker   string   `json:"kicker,omitempty"`
	Title    string   `json:"title"`
	Subtitle string   `json:"subtitle,omitempty"`
	Lines    []string `json:"lines,omitempty"`
	Width    int      `json:"width"`
	Height   int      `json:"height"`
	Duration float64  `json:"duration_sec,omitempty"`
}

// BuiltinTitlePresets returns the curated zero-GPU title/intertitle visual presets.
func BuiltinTitlePresets() map[string]TitleStylePreset {
	return map[string]TitleStylePreset{
		"victorian_gothic": {
			ID:         "victorian_gothic",
			Label:      "Victorian Gothic",
			BGTop:      color.RGBA{R: 16, G: 13, B: 18, A: 255},
			BGBottom:   color.RGBA{R: 7, G: 6, B: 9, A: 255},
			Accent:     color.RGBA{R: 196, G: 154, B: 92, A: 255},
			TitleColor: color.RGBA{R: 242, G: 234, B: 216, A: 255},
			SubColor:   color.RGBA{R: 184, G: 170, B: 148, A: 255},
			Vignette:   0.52,
		},
		"noir": {
			ID:         "noir",
			Label:      "Silver Noir",
			BGTop:      color.RGBA{R: 18, G: 20, B: 24, A: 255},
			BGBottom:   color.RGBA{R: 6, G: 7, B: 9, A: 255},
			Accent:     color.RGBA{R: 176, G: 186, B: 202, A: 255},
			TitleColor: color.RGBA{R: 244, G: 246, B: 250, A: 255},
			SubColor:   color.RGBA{R: 168, G: 176, B: 188, A: 255},
			Vignette:   0.60,
		},
		"editorial": {
			ID:         "editorial",
			Label:      "Editorial Slate",
			BGTop:      color.RGBA{R: 12, G: 18, B: 20, A: 255},
			BGBottom:   color.RGBA{R: 8, G: 12, B: 14, A: 255},
			Accent:     color.RGBA{R: 20, G: 184, B: 166, A: 255},
			TitleColor: color.RGBA{R: 240, G: 248, B: 248, A: 255},
			SubColor:   color.RGBA{R: 156, G: 184, B: 184, A: 255},
			Vignette:   0.40,
		},
	}
}

// RenderTitleCardImage renders a deterministic RGBA cinema title/intertitle/credits card
// with smooth vertical gradient, subtle radial vignette, hairline rules, and crisp pure-stdlib
// bitmap typography. Identical specs always produce bit-identical pixels across platforms.
func RenderTitleCardImage(spec TitleCardSpec) (*image.RGBA, string) {
	w := spec.Width
	h := spec.Height
	if w <= 0 {
		w = 1344
	}
	if h <= 0 {
		h = 768
	}
	presets := BuiltinTitlePresets()
	preset, ok := presets[strings.ToLower(strings.TrimSpace(spec.PresetID))]
	if !ok {
		preset = presets["victorian_gothic"]
	}

	img := image.NewRGBA(image.Rect(0, 0, w, h))
	cx := float64(w) * 0.5
	cy := float64(h) * 0.5
	maxDist := math.Hypot(cx, cy)

	for y := 0; y < h; y++ {
		t := float64(y) / float64(maxInt(1, h-1))
		baseR := float64(preset.BGTop.R)*(1-t) + float64(preset.BGBottom.R)*t
		baseG := float64(preset.BGTop.G)*(1-t) + float64(preset.BGBottom.G)*t
		baseB := float64(preset.BGTop.B)*(1-t) + float64(preset.BGBottom.B)*t
		dy := float64(y) - cy
		for x := 0; x < w; x++ {
			dx := float64(x) - cx
			d := math.Hypot(dx, dy) / maxDist
			vig := 1.0 - preset.Vignette*d*d
			if vig < 0.2 {
				vig = 0.2
			}
			img.SetRGBA(x, y, color.RGBA{
				R: clampByte(baseR * vig),
				G: clampByte(baseG * vig),
				B: clampByte(baseB * vig),
				A: 255,
			})
		}
	}

	// Safe-zone aligned architectural inset border (5% margin).
	marginX := maxInt(24, w/20)
	marginY := maxInt(24, h/20)
	frameCol := color.RGBA{R: preset.Accent.R, G: preset.Accent.G, B: preset.Accent.B, A: 96}
	drawRectStroke(img, marginX, marginY, w-marginX, h-marginY, frameCol)

	scaleBase := math.Max(1.0, float64(h)/768.0)
	titleScale := maxInt(4, int(math.Round(6.0*scaleBase)))
	kickerScale := maxInt(2, int(math.Round(3.0*scaleBase)))
	subScale := maxInt(2, int(math.Round(3.0*scaleBase)))

	titleLines := wrapTextRunes(strings.ToUpper(strings.TrimSpace(spec.Title)), 26)
	subLines := wrapTextRunes(strings.ToUpper(strings.TrimSpace(spec.Subtitle)), 48)
	extraLines := make([]string, 0, len(spec.Lines))
	for _, ln := range spec.Lines {
		if s := strings.TrimSpace(ln); s != "" {
			extraLines = append(extraLines, wrapTextRunes(strings.ToUpper(s), 52)...)
		}
	}

	kickerH := 0
	if strings.TrimSpace(spec.Kicker) != "" {
		kickerH = 7*kickerScale + int(22*scaleBase)
	}
	titleLineH := 7*titleScale + int(16*scaleBase)
	titleH := len(titleLines) * titleLineH
	ruleGap := int(28 * scaleBase)
	subLineH := 7*subScale + int(12*scaleBase)
	subH := len(subLines) * subLineH
	extraH := len(extraLines) * subLineH
	totalH := kickerH + titleH + ruleGap + subH + extraH

	yCur := (h - totalH) / 2
	if yCur < marginY+24 {
		yCur = marginY + 24
	}

	if k := strings.ToUpper(strings.TrimSpace(spec.Kicker)); k != "" {
		drawCenteredBitmapText(img, k, yCur, kickerScale, preset.Accent, 2)
		yCur += kickerH
	}
	for _, tl := range titleLines {
		drawCenteredBitmapText(img, tl, yCur, titleScale, preset.TitleColor, 1)
		yCur += titleLineH
	}

	ruleW := minInt(w-2*marginX-80, maxInt(180, w/4))
	ruleY := yCur + ruleGap/3
	for rx := (w - ruleW) / 2; rx < (w+ruleW)/2; rx++ {
		img.SetRGBA(rx, ruleY, preset.Accent)
		img.SetRGBA(rx, ruleY+1, preset.Accent)
	}
	yCur += ruleGap

	for _, sl := range subLines {
		drawCenteredBitmapText(img, sl, yCur, subScale, preset.SubColor, 1)
		yCur += subLineH
	}
	if len(extraLines) > 0 {
		yCur += int(12 * scaleBase)
		for _, el := range extraLines {
			drawCenteredBitmapText(img, el, yCur, subScale, preset.SubColor, 1)
			yCur += subLineH
		}
	}

	sum := sha256.Sum256(img.Pix)
	return img, hex.EncodeToString(sum[:16])
}

// RenderTitleCardPNG renders a deterministic cinema title card to outPNG and returns its pixel SHA-256 digest.
func RenderTitleCardPNG(spec TitleCardSpec, outPNG string) (string, error) {
	img, digest := RenderTitleCardImage(spec)
	if err := os.MkdirAll(filepath.Dir(outPNG), 0o755); err != nil {
		return "", err
	}
	f, err := os.Create(outPNG)
	if err != nil {
		return "", err
	}
	encErr := png.Encode(f, img)
	closeErr := f.Close()
	if encErr != nil {
		return "", encErr
	}
	if closeErr != nil {
		return "", closeErr
	}
	return digest, nil
}

// RenderTitleCardClip encodes a deterministic zero-GPU title/intertitle card PNG into a fade-in/fade-out
// MP4 matching the unified BookStudio EncodeProfile (48 kHz stereo silent bed + faststart).
func RenderTitleCardClip(ctx context.Context, ffmpegPath string, spec TitleCardSpec, fps int, profile EncodeProfile, outMP4 string) (string, error) {
	if fps <= 0 {
		fps = 24
	}
	dur := spec.Duration
	if dur <= 0 {
		dur = 3.2
	}
	tmpPNG := outMP4 + ".card.png"
	digest, err := RenderTitleCardPNG(spec, tmpPNG)
	if err != nil {
		return "", err
	}
	defer os.Remove(tmpPNG)

	fadeD := math.Min(0.65, dur*0.25)
	fadeOutStart := math.Max(0.1, dur-fadeD)
	vf := fmt.Sprintf("fps=%d,fade=t=in:st=0:d=%.3f,fade=t=out:st=%.3f:d=%.3f,format=yuv420p", fps, fadeD, fadeOutStart, fadeD)
	args := []string{
		"-y",
		"-loop", "1", "-i", tmpPNG,
		"-f", "lavfi", "-i", fmt.Sprintf("anullsrc=channel_layout=stereo:sample_rate=%d", profile.AudioSampleRate),
		"-map", "0:v:0", "-map", "1:a:0",
		"-vf", vf,
		"-t", fmt.Sprintf("%.3f", dur),
		"-c:v", "libx264", "-preset", profile.VideoPreset, "-crf", fmt.Sprintf("%d", profile.VideoCRF),
		"-profile:v", profile.VideoProfile, "-pix_fmt", "yuv420p",
		"-c:a", "aac", "-ar", fmt.Sprintf("%d", profile.AudioSampleRate), "-ac", "2", "-b:a", profile.AudioBitrate,
		"-movflags", "+faststart",
		outMP4,
	}
	if out, err := runToolCombined(ctx, ffmpegPath, args...); err != nil {
		return "", fmt.Errorf("ffmpeg title card encode: %v (%s)", err, truncateText(string(out), 280))
	}
	return digest, nil
}

// font5x7 holds a compact deterministic 5x7 uppercase/digits/punctuation cinema glyph table.
var font5x7 = map[rune][7]uint8{
	'A':  {0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11},
	'B':  {0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E},
	'C':  {0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E},
	'D':  {0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C},
	'E':  {0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F},
	'F':  {0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10},
	'G':  {0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F},
	'H':  {0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11},
	'I':  {0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E},
	'J':  {0x07, 0x02, 0x02, 0x02, 0x12, 0x12, 0x0C},
	'K':  {0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11},
	'L':  {0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F},
	'M':  {0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11},
	'N':  {0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11},
	'O':  {0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E},
	'P':  {0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10},
	'Q':  {0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D},
	'R':  {0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11},
	'S':  {0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E},
	'T':  {0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04},
	'U':  {0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E},
	'V':  {0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04},
	'W':  {0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11},
	'X':  {0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11},
	'Y':  {0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04},
	'Z':  {0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F},
	'0':  {0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E},
	'1':  {0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E},
	'2':  {0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F},
	'3':  {0x1E, 0x01, 0x01, 0x0E, 0x01, 0x01, 0x1E},
	'4':  {0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02},
	'5':  {0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E},
	'6':  {0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E},
	'7':  {0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08},
	'8':  {0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E},
	'9':  {0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C},
	'.':  {0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C},
	',':  {0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0x08},
	':':  {0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00},
	'-':  {0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00},
	'\'': {0x04, 0x04, 0x08, 0x00, 0x00, 0x00, 0x00},
	'!':  {0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04},
	'?':  {0x0E, 0x11, 0x01, 0x06, 0x04, 0x00, 0x04},
	'/':  {0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10},
	'&':  {0x0C, 0x12, 0x14, 0x08, 0x15, 0x12, 0x0D},
	'(':  {0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02},
	')':  {0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08},
	' ':  {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00},
}

func drawCenteredBitmapText(dst *image.RGBA, text string, topY, scale int, col color.RGBA, tracking int) {
	if text == "" || scale <= 0 {
		return
	}
	runes := []rune(text)
	glyphW := 5
	step := glyphW + 1 + tracking
	rawW := len(runes)*step - (1 + tracking)
	if rawW <= 0 {
		return
	}
	scaledW := rawW * scale
	startX := (dst.Bounds().Dx() - scaledW) / 2
	for i, r := range runes {
		if r == '—' || r == '–' {
			r = '-'
		} else if r == '’' || r == '‘' {
			r = '\''
		}
		g, ok := font5x7[r]
		if !ok {
			g = font5x7[' ']
		}
		baseX := startX + i*step*scale
		for gy := 0; gy < 7; gy++ {
			row := g[gy]
			for gx := 0; gx < 5; gx++ {
				if (row & (1 << uint(4-gx))) == 0 {
					continue
				}
				for sy := 0; sy < scale; sy++ {
					py := topY + gy*scale + sy
					if py < 0 || py >= dst.Bounds().Dy() {
						continue
					}
					for sx := 0; sx < scale; sx++ {
						px := baseX + gx*scale + sx
						if px >= 0 && px < dst.Bounds().Dx() {
							dst.SetRGBA(px, py, col)
						}
					}
				}
			}
		}
	}
}

func drawRectStroke(dst *image.RGBA, x0, y0, x1, y1 int, col color.RGBA) {
	blend := func(x, y int) {
		if x < 0 || y < 0 || x >= dst.Bounds().Dx() || y >= dst.Bounds().Dy() {
			return
		}
		bg := dst.RGBAAt(x, y)
		a := float64(col.A) / 255.0
		dst.SetRGBA(x, y, color.RGBA{
			R: clampByte(float64(col.R)*a + float64(bg.R)*(1-a)),
			G: clampByte(float64(col.G)*a + float64(bg.G)*(1-a)),
			B: clampByte(float64(col.B)*a + float64(bg.B)*(1-a)),
			A: 255,
		})
	}
	for x := x0; x <= x1; x++ {
		blend(x, y0)
		blend(x, y1)
	}
	for y := y0; y <= y1; y++ {
		blend(x0, y)
		blend(x1, y)
	}
}

func wrapTextRunes(text string, maxCols int) []string {
	words := strings.Fields(text)
	if len(words) == 0 {
		return nil
	}
	var lines []string
	cur := words[0]
	for _, w := range words[1:] {
		if len([]rune(cur))+1+len([]rune(w)) <= maxCols {
			cur += " " + w
		} else {
			lines = append(lines, cur)
			cur = w
		}
	}
	lines = append(lines, cur)
	return lines
}

func clampByte(v float64) uint8 {
	if v <= 0 {
		return 0
	}
	if v >= 255 {
		return 255
	}
	return uint8(math.Round(v))
}
