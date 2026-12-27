package main

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"image"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"

	"overgo/internal/composition"
	"overgo/internal/dataroot"
	"overgo/internal/evaluation"
	"overgo/internal/inferencesurface"
	"overgo/internal/jsonfile"
	"overgo/internal/latentvideo"
	"overgo/internal/media"
	"overgo/internal/modelartifact"
	"overgo/internal/overgodb"
	"overgo/internal/rae"
	"overgo/internal/recipecontract"
	"overgo/internal/tensor"
	"overgo/internal/trainingdata"
	"overgo/internal/trainingworkflow"
	"overgo/internal/vitencoder"
)

const (
	// bridgeFrameFPS is the rate a clip is sampled at for its first frame, the rate the
	// reconstruction suites cut at, so a frame here is the frame a suite would show.
	bridgeFrameFPS = 16
	// bridgeCacheMode and bridgeCacheFileMode keep a run's cached tokens to its owner.
	bridgeCacheMode     = 0o700
	bridgeCacheFileMode = 0o600
	// bridgeClipExtension is the file extension of a clip in a clip directory.
	bridgeClipExtension = ".mp4"
)

// bridgeFrame is one picture, channel-first in [0, 1], with the tokens the two encoders
// give for it: the source encoder's, which a bridge maps, and the decoder's own
// encoder's, which it is fitted to.
type bridgeFrame struct {
	picture []float32
	source  []float32
	target  []float32
}

// bridgeFit is a bridge fitted in closed form: the best affine map from the source
// tokens to the target tokens of the frames it was given, the share of the target it
// leaves unexplained on those frames, and the adapter rung that share admits.
type bridgeFit struct {
	Bridge   rae.EncoderBridge
	Residual float64
	Rung     composition.AdapterRung
}

// bridgeVerdict is a bridge judged on frames it was not fitted to: the mean squared level
// error, where lower is better, of what the decoder draws from its own encoder's tokens and
// from the bridged ones, the mean of the bridged less the own frame by frame with its
// standard error, and the share of the target tokens the bridge leaves unexplained.
type bridgeVerdict struct {
	Frames          int     `json:"frames"`
	OwnEncoderError float64 `json:"own_encoder_mean_squared_level_error"`
	BridgedError    float64 `json:"bridged_mean_squared_level_error"`
	Difference      float64 `json:"bridged_less_own_level_error"`
	DifferenceError float64 `json:"bridged_less_own_standard_error"`
	FeatureResidual float64 `json:"feature_residual"`
}

// fitEncoderBridge fits the affine bridge over every token of the frames: the seam
// alignment's closed-form linear map, with a constant beside each source token so the
// map carries an offset. It refuses frames too few to determine the map.
func fitEncoderBridge(frames []bridgeFrame, sourceWidth, targetWidth int) (bridgeFit, error) {
	var sourceRows, targetRows [][]float64
	for _, frame := range frames {
		if len(frame.source)%sourceWidth != 0 || len(frame.target)%targetWidth != 0 || len(frame.source)/sourceWidth != len(frame.target)/targetWidth {
			return bridgeFit{}, errors.New("encoder bridge: a frame's two token grids differ")
		}
		for token := range len(frame.source) / sourceWidth {
			row := make([]float64, sourceWidth+tensor.SingletonExtent)
			for at, value := range frame.source[token*sourceWidth:][:sourceWidth] {
				row[at] = float64(value)
			}
			row[sourceWidth] = tensor.SingletonExtent
			want := make([]float64, targetWidth)
			for at, value := range frame.target[token*targetWidth:][:targetWidth] {
				want[at] = float64(value)
			}
			sourceRows, targetRows = append(sourceRows, row), append(targetRows, want)
		}
	}
	if len(sourceRows) <= sourceWidth+tensor.SingletonExtent {
		return bridgeFit{}, fmt.Errorf("encoder bridge: %d tokens cannot determine a map %d wide", len(sourceRows), sourceWidth+tensor.SingletonExtent)
	}
	// An encoder's tokens leave its final norm, which fixes a sum over their channels, so
	// the tokens and the constant beside them are exactly dependent in one direction and
	// the plain fit is undetermined there. The tokens are single-precision: a direction
	// whose energy is under their rounding floor carries rounding and nothing else. Each
	// source direction is therefore given that floor of energy mapped to nothing, which
	// settles such a direction at no weight and leaves every measured direction alone.
	var scale float64
	for column := range sourceWidth + tensor.SingletonExtent {
		var energy float64
		for _, row := range sourceRows {
			energy += row[column] * row[column]
		}
		scale = max(scale, energy)
	}
	floor := math.Sqrt(scale * float64(math.Nextafter32(tensor.SingletonExtent, tensor.PairedExtent)-tensor.SingletonExtent))
	for column := range sourceWidth + tensor.SingletonExtent {
		row := make([]float64, sourceWidth+tensor.SingletonExtent)
		row[column] = floor
		sourceRows, targetRows = append(sourceRows, row), append(targetRows, make([]float64, targetWidth))
	}
	adapter, residual, err := composition.AlignSeamAdapter(sourceRows, targetRows)
	if err != nil {
		return bridgeFit{}, err
	}
	// The adapter holds a row of target weights for each source channel and, last, the
	// offsets; a bridge holds a row of source weights for each target channel.
	bridge := rae.EncoderBridge{Weight: make([]float32, targetWidth*sourceWidth), Bias: make([]float32, targetWidth)}
	for channel := range targetWidth {
		for at := range sourceWidth {
			bridge.Weight[channel*sourceWidth+at] = float32(adapter[at][channel])
		}
		bridge.Bias[channel] = float32(adapter[sourceWidth][channel])
	}
	return bridgeFit{Bridge: bridge, Residual: residual, Rung: composition.AdapterRungFor(residual)}, nil
}

// judgeEncoderBridge has decode, the pair's decoder, draw each frame twice, from its own
// encoder's tokens and from the source encoder's tokens through the bridge, and scores
// both by their level error against the frame: a side that drew it exactly scores zero.
func judgeEncoderBridge(ctx context.Context, decode func(context.Context, []float32) ([]float32, error), bridge rae.EncoderBridge, frames []bridgeFrame) (bridgeVerdict, error) {
	if len(frames) == 0 {
		return bridgeVerdict{}, errors.New("encoder bridge: no frames to judge on")
	}
	verdict := bridgeVerdict{Frames: len(frames)}
	differences := make([]float64, len(frames))
	var featureError, featureEnergy float64
	for index, frame := range frames {
		mapped, err := bridge.Apply(frame.source)
		if err != nil {
			return bridgeVerdict{}, err
		}
		for at, value := range frame.target {
			difference := float64(mapped[at]) - float64(value)
			featureError += difference * difference
			featureEnergy += float64(value) * float64(value)
		}
		var levelErrors [tensor.PairedExtent]float64
		for side, tokens := range [tensor.PairedExtent][]float32{frame.target, mapped} {
			drawn, err := decode(ctx, tokens)
			if err != nil {
				return bridgeVerdict{}, err
			}
			if levelErrors[side], err = evaluation.MeanSquaredLevelError(signedUnit(frame.picture), signedUnit(drawn)); err != nil {
				return bridgeVerdict{}, err
			}
		}
		verdict.OwnEncoderError += levelErrors[0] / float64(len(frames))
		verdict.BridgedError += levelErrors[1] / float64(len(frames))
		differences[index] = levelErrors[1] - levelErrors[0]
		verdict.Difference += differences[index] / float64(len(frames))
	}
	var spread float64
	for _, difference := range differences {
		spread += (difference - verdict.Difference) * (difference - verdict.Difference)
	}
	if len(frames) > tensor.SingletonExtent {
		verdict.DifferenceError = math.Sqrt(spread / float64(len(frames)-tensor.SingletonExtent) / float64(len(frames)))
	}
	verdict.FeatureResidual = math.Sqrt(featureError / featureEnergy)
	return verdict, nil
}

// signedUnit maps values in [0, 1] to the [-1, 1] the judge's level error reads.
func signedUnit(unit []float32) []float32 {
	signed := make([]float32, len(unit))
	for index, value := range unit {
		signed[index] = tensor.PairedExtent*value - tensor.SingletonExtent
	}
	return signed
}

// frameItems checks the container across decode and the pixels actually
// supplied to the encoder. A second encoding can still be the same frame.
func frameItems(path string, clip trainingworkflow.TrainingItem, picture []float32, side int) ([]trainingworkflow.TrainingItem, error) {
	if err := checkClip(path, clip); err != nil {
		return nil, err
	}
	frame, err := trainingworkflow.MediaItem(clip.Name, trainingdata.Value{Modality: recipecontract.ModalityImage, Encoding: trainingdata.EncodingFloat32LE, Shape: []int{3, side, side}, Data: tokenBytes(signedUnit(picture))})
	if err != nil {
		return nil, err
	}
	return []trainingworkflow.TrainingItem{clip, frame}, nil
}

func checkClip(path string, clip trainingworkflow.TrainingItem) error {
	raw, err := os.ReadFile(dataroot.ReadPath(path))
	if err != nil {
		return err
	}
	if trainingworkflow.BytesItem(clip.Name, raw).Digest != clip.Digest {
		return fmt.Errorf("training input: clip %s changed during decode", clip.Name)
	}
	return nil
}

// bridgeTokens computes one picture's two token grids.
func bridgeTokens(ctx context.Context, pair *rae.Autoencoder, source *vitencoder.Encoder, picture []float32) (bridgeFrame, error) {
	pixels, err := pair.EncoderInput(ctx, picture)
	if err != nil {
		return bridgeFrame{}, err
	}
	target, err := pair.Tokens(pixels)
	if err != nil {
		return bridgeFrame{}, err
	}
	sourceTokens, err := rae.BridgeSourceTokens(source, picture, pair.Side())
	if err != nil {
		return bridgeFrame{}, err
	}
	return bridgeFrame{picture: picture, source: sourceTokens, target: target}, nil
}

// clipFirstFrame cuts a clip's first frame to a square of side, keeping its proportions.
func clipFirstFrame(ctx context.Context, clip string, side int) (image.Image, error) {
	frames, err := media.DecodeVideoFileCovering(ctx, clip, "", bridgeFrameFPS, tensor.SingletonExtent, side, side)
	if err != nil || len(frames) != tensor.SingletonExtent {
		return nil, fmt.Errorf("encoder bridge: %s gave %d frames: %w", clip, len(frames), err)
	}
	return frames[0], nil
}

// unitPicture lays one decoded picture out channel-first in [0, 1], as a pair takes it.
func unitPicture(decoded image.Image) ([]float32, error) {
	video, err := latentvideo.SourceVideoFromFrames([]image.Image{decoded})
	if err != nil {
		return nil, err
	}
	picture := make([]float32, len(video.Pixels))
	for index, value := range video.Pixels {
		picture[index] = (value + tensor.SingletonExtent) / tensor.PairedExtent
	}
	return picture, nil
}

// clipBridgeFrame cuts a clip's first frame to the pair's size, keeping its proportions,
// and computes its tokens, or reads them from the cache when a run before this one
// computed them for the same cut.
func clipBridgeFrame(ctx context.Context, pair *rae.Autoencoder, source *vitencoder.Encoder, clip, cache string) (bridgeFrame, error) {
	cut, err := clipFirstFrame(ctx, clip, pair.Side())
	if err != nil {
		return bridgeFrame{}, err
	}
	picture, err := unitPicture(cut)
	if err != nil {
		return bridgeFrame{}, err
	}
	_, sourceGrid, sourceWidth := source.Shape()
	targetWidth, targetGrid := pair.Latent()
	sourceValues, targetValues := sourceGrid*sourceGrid*sourceWidth, targetGrid*targetGrid*targetWidth
	cached := pictureDigest(picture) + ".tokens"
	if values, kept := readTokens(cache, cached, sourceValues+targetValues); kept {
		return bridgeFrame{picture: picture, source: values[:sourceValues], target: values[sourceValues:]}, nil
	}
	frame, err := bridgeTokens(ctx, pair, source, picture)
	if err != nil {
		return bridgeFrame{}, err
	}
	return frame, writeTokens(cache, cached, slices.Concat(frame.source, frame.target))
}

// tokenCache names persisted tokens by their producing implementation and encoder bytes.
//   - unknown producer => no persistent cache
//   - encoder relocation preserves the identity
func tokenCache(cache, producer string, encoders ...string) (string, error) {
	if producer == "" {
		return "", nil
	}
	cache = filepath.Join(cache, producer)
	for _, encoder := range encoders {
		inventory, err := modelartifact.FromHFPath(encoder)
		if err != nil {
			return "", err
		}
		cache = filepath.Join(cache, inventory.Manifest.ID.DigestHex())
	}
	return cache, os.MkdirAll(cache, bridgeCacheMode)
}

// pictureDigest names the tokens kept for a picture by the picture's values:
// tokens answer for the cut an encoder was shown, not for the file it was cut
// from.
func pictureDigest(picture []float32) string {
	sum := sha256.Sum256(tokenBytes(picture))
	return hex.EncodeToString(sum[:])
}

// readTokens reads exactly count values from a qualified cache.
//   - absent cache or file or another count => miss
func readTokens(cache, name string, count int) (values []float32, kept bool) {
	if cache == "" {
		return nil, false
	}
	raw, err := os.ReadFile(dataroot.ReadPath(filepath.Join(cache, name)))
	if err != nil || len(raw) != count*binary.Size(float32(0)) {
		return nil, false
	}
	values = make([]float32, count)
	for index := range values {
		values[index] = math.Float32frombits(binary.LittleEndian.Uint32(raw[index*binary.Size(float32(0)):]))
	}
	return values, true
}

// tokenBytes are values as a cache keeps and names them.
func tokenBytes(values []float32) []byte {
	raw := make([]byte, 0, len(values)*binary.Size(float32(0)))
	for _, value := range values {
		raw = binary.LittleEndian.AppendUint32(raw, math.Float32bits(value))
	}
	return raw
}

// writeTokens persists values only in a qualified cache.
func writeTokens(cache, name string, values []float32) error {
	if cache == "" {
		return nil
	}
	return os.WriteFile(filepath.Join(cache, name), tokenBytes(values), bridgeCacheFileMode)
}

// trainEncoderBridge is the encoder-bridge route: it fits the affine map that lets one
// encoder's tokens feed a representation autoencoder's decoder, judges it on frames the
// fit never saw by what the decoder then draws, beside the decoder's own encoder, and
// writes the bridge as a pair of its own.
func trainEncoderBridge(ctx context.Context, flags *flag.FlagSet, args []string) error {
	sourceDir := flags.String("source", "", "the encoder to bridge: a checkpoint directory beside the collection")
	collectionDir := flags.String("collection", "", "the representation autoencoder's collection, whose decoder reads the bridged tokens")
	clips := flags.String("clips", "", "directory of clips whose first frames the bridge is fitted and judged on")
	exclude := flags.String("exclude", "", "a reconstruction suite whose clips are kept out of the fit and of the judging here, so the suite stays held out")
	fitFrames := flags.Int("fit-frames", 0, "frames the bridge is fitted on")
	judgeFrames := flags.Int("judge-frames", 0, "other frames the fitted bridge is judged on")
	seed := flags.Uint64("seed", 0, "the seed that picks the frames")
	cache := flags.String("cache", "", "directory that keeps each frame's tokens between runs")
	out := flags.String("out", "", "the bridged pair's directory, beside the source encoder and the collection")
	if err := flags.Parse(args); err != nil {
		return err
	}
	if *sourceDir == "" || *collectionDir == "" || *clips == "" || *cache == "" || *out == "" || *fitFrames <= 0 || *judgeFrames <= 0 {
		return fmt.Errorf("%s: source, collection, clips, cache, out, and positive fit-frames and judge-frames required", flags.Name())
	}
	sibling := func(directory string) string { return filepath.Dir(filepath.Clean(directory)) }
	if sibling(*sourceDir) != sibling(*collectionDir) || sibling(*out) != sibling(*collectionDir) {
		return fmt.Errorf("%s: the source encoder, the collection and the bridged pair sit beside each other", flags.Name())
	}
	held := map[string]bool{}
	var excluded []trainingworkflow.TrainingItem
	if *exclude != "" {
		var suite evaluation.ReconstructionSuite
		if err := jsonfile.DecodeStrict(dataroot.ReadPath(*exclude), &suite); err != nil {
			return err
		}
		for _, testCase := range suite.Cases {
			held[testCase.Clip] = true
			excluded = append(excluded, trainingworkflow.TrainingItem{Name: testCase.Clip, Digest: testCase.SHA256})
		}
	}
	entries, err := os.ReadDir(dataroot.ReadPath(*clips))
	if err != nil {
		return err
	}
	var names []string
	for _, entry := range entries {
		if strings.HasSuffix(entry.Name(), bridgeClipExtension) && !held[entry.Name()] {
			names = append(names, entry.Name())
		}
	}
	slices.Sort(names)
	if len(names) < *fitFrames+*judgeFrames {
		return fmt.Errorf("%s: %s holds %d clips outside the excluded suite, fewer than the %d asked", flags.Name(), *clips, len(names), *fitFrames+*judgeFrames)
	}
	rng := rand.New(rand.NewPCG(*seed, *seed))
	rng.Shuffle(len(names), func(left, right int) { names[left], names[right] = names[right], names[left] })
	pair, err := rae.LoadAutoencoder(*collectionDir)
	if err != nil {
		return err
	}
	source, err := vitencoder.Load(*sourceDir)
	if err != nil {
		return err
	}
	// The pair loaded, so the collection resolves; its tokens are its own
	// encoder's.
	collection, _, err := rae.ResolveCollection(*collectionDir)
	if err != nil {
		return err
	}
	producer, _ := inferencesurface.Execution(reflect.TypeFor[rae.Autoencoder]().PkgPath())
	cacheDirectory, err := tokenCache(*cache, producer, *sourceDir, collection.EncoderDirectory())
	if err != nil {
		return err
	}
	frames := make([]bridgeFrame, *fitFrames+*judgeFrames)
	var fitItems, judgeItems []trainingworkflow.TrainingItem
	for index := range frames {
		path := filepath.Join(*clips, names[index])
		raw, err := os.ReadFile(dataroot.ReadPath(path))
		if err != nil {
			return err
		}
		clip := trainingworkflow.BytesItem(names[index], raw)
		if frames[index], err = clipBridgeFrame(ctx, pair, source, path, cacheDirectory); err != nil {
			return err
		}
		items, err := frameItems(path, clip, frames[index].picture, pair.Side())
		if err != nil {
			return err
		}
		items = append(items, trainingworkflow.BytesItem(names[index], tokenBytes(frames[index].source)), trainingworkflow.BytesItem(names[index], tokenBytes(frames[index].target)))
		if index < *fitFrames {
			fitItems = append(fitItems, items...)
		} else {
			judgeItems = append(judgeItems, items...)
		}
		fmt.Fprintf(os.Stderr, "  tokens %d/%d\n", index+tensor.SingletonExtent, len(frames))
	}
	roots, err := dataroot.Resolve()
	if err != nil {
		return err
	}
	store, err := overgodb.OpenReadOnly(roots.Store)
	if err != nil {
		return err
	}
	defer store.Close()
	selection, err := (trainingworkflow.SessionAuthority{}).CheckSelection(ctx, store, fitItems, append(judgeItems, excluded...))
	if err != nil {
		return err
	}
	_, _, sourceWidth := source.Shape()
	targetWidth, _ := pair.Latent()
	fit, err := fitEncoderBridge(frames[:*fitFrames], sourceWidth, targetWidth)
	if err != nil {
		return err
	}
	verdict, err := judgeEncoderBridge(ctx, pair.Decode, fit.Bridge, frames[*fitFrames:])
	if err != nil {
		return err
	}
	if err := rae.SaveEncoderBridge(*out, fit.Bridge, filepath.Base(filepath.Clean(*sourceDir)), filepath.Base(filepath.Clean(*collectionDir))); err != nil {
		return err
	}
	return json.NewEncoder(os.Stdout).Encode(struct {
		Selection   string                          `json:"selection"`
		Fit         []trainingworkflow.TrainingItem `json:"fit_inputs"`
		Judge       []trainingworkflow.TrainingItem `json:"judge_inputs"`
		Shared      int                             `json:"shared"`
		FitFrames   int                             `json:"fit_frames"`
		FitResidual float64                         `json:"fit_residual"`
		Rung        composition.AdapterRung         `json:"rung"`
		Judged      bridgeVerdict                   `json:"judged"`
		Out         string                          `json:"out"`
	}{Selection: selection.String(), Fit: fitItems, Judge: judgeItems, FitFrames: *fitFrames, FitResidual: fit.Residual, Rung: fit.Rung, Judged: verdict, Out: *out})
}
