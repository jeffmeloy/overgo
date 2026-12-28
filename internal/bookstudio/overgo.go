package bookstudio

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	"io"
	"net/http"
	"net/url"
	"sync"
	"sync/atomic"

	"overgo/internal/artifact"
	"overgo/internal/media"
	"overgo/internal/processcontrol"
)

// Studio makes films with the models that an Overgo server runs.
type Studio struct {
	Store  Store
	Client *http.Client
	Server string // the server's address
	Key    string // its key, when it asks for one
	Folder string // where finished films are kept
	// Changed is called after a film changed or its run said something, nil for nobody.
	Changed     func()
	Resources   func(context.Context, RenderWork) RenderResources
	FinishStill media.StillFinisher
	FinishClip  media.ClipFinisher
	StillDepth  func(image.Image) ([]float32, error)
	depth       depthPlane

	changing sync.Mutex // held while a film's record is read, changed and kept
	cast     atomic.Pointer[castIndex]
	running  sync.Mutex // held while a run is read or told of
	runs     map[string]*run
	closed   bool
	making   sync.WaitGroup // the runs that have not ended
}

// post asks the server for something. What it says when it refuses is the error.
func (st *Studio) post(ctx context.Context, path string, body any) ([]byte, http.Header, error) {
	sent, err := json.Marshal(body)
	if err != nil {
		return nil, nil, err
	}
	return st.send(ctx, path, "application/json", bytes.NewReader(sent))
}

// Only transient failures can use a continuation's retry allowance.
type transientFailure struct{ error }

func (st *Studio) send(ctx context.Context, path, contentType string, body io.Reader) ([]byte, http.Header, error) {
	method := http.MethodPost
	if body == nil {
		method = http.MethodGet
	}
	request, err := http.NewRequestWithContext(ctx, method, st.Server+path, body)
	if err != nil {
		return nil, nil, err
	}
	request.Header.Set("Content-Type", contentType)
	if st.Key != "" {
		request.Header.Set("Authorization", "Bearer "+st.Key)
	}
	response, err := st.Client.Do(request)
	if err != nil {
		return nil, nil, err
	}
	raw, err := io.ReadAll(io.LimitReader(response.Body, artifact.MaxContentBytes+1))
	if err := errors.Join(err, response.Body.Close()); err != nil {
		return nil, nil, err
	}
	if len(raw) > artifact.MaxContentBytes {
		return nil, nil, errors.New("server response exceeds the artifact limit")
	}
	if response.StatusCode != http.StatusOK {
		err := fmt.Errorf("%s answered %s: %s", path, response.Status, raw)
		if response.StatusCode >= http.StatusInternalServerError || response.StatusCode == http.StatusTooManyRequests || response.StatusCode == http.StatusRequestTimeout {
			err = transientFailure{err}
		}
		return nil, nil, err
	}
	return raw, response.Header, nil
}

// reference names a stored file in a request.
type reference struct {
	Role   string `json:"role"`
	Label  string `json:"label"`
	SHA256 string `json:"sha256"`
}

type pictureRequest struct {
	Preset  string            `json:"preset,omitzero"`
	Image   artifact.ID       `json:"image,omitzero"`
	Denoise float64           `json:"denoise,omitzero"`
	Sharpen *media.Sharpening `json:"sharpen,omitzero"`
	Model   string            `json:"model"`
	Prompt  string            `json:"prompt"`
	Width   int               `json:"width"`
	Height  int               `json:"height"`
	Seed    int64             `json:"seed"`
	From    []reference       `json:"reference_images,omitzero"`
}

type speechRequest struct {
	Model string      `json:"model"`
	Text  string      `json:"text"`
	Voice string      `json:"voice,omitzero"`
	As    artifact.ID `json:"reference_audio,omitzero"`
	Said  string      `json:"reference_text,omitzero"` // what that recording says, word for word
	Seed  int64       `json:"seed"`
}

type shotRequest struct {
	Video        artifact.ID `json:"reference_video,omitzero"`
	Preset       string      `json:"preset,omitzero"`
	Model        string      `json:"model,omitzero"`
	Engine       string      `json:"engine"`
	Mode         string      `json:"mode"`
	Prompt       string      `json:"prompt"`
	Width        int         `json:"width"`
	Height       int         `json:"height"`
	RefineWidth  int         `json:"refine_width"`
	RefineHeight int         `json:"refine_height"`
	Frames       int         `json:"frames,omitzero"`
	DrivingAudio artifact.ID `json:"driving_audio,omitzero"`
	Portrait     artifact.ID `json:"reference_1,omitzero"`
	FPS          int         `json:"fps"`
	Seed         int64       `json:"seed"`
	Format       string      `json:"format"`
	Pictures     []reference `json:"reference_images"`
	Voices       []reference `json:"reference_audios,omitzero"`
	PlatosKey    bool        `json:"platos_key"` // the text encoder that BookStudio's v14 draws its films through
	// The full MP4 supplies both picture and sound on a return to a place.
	LocationReference artifact.ID `json:"location_reference,omitzero"`
	// A shot that another goes on from saves its end, and one that goes on from another is drawn from that end, repeats
	// its last frames, and is held to the colours of the first shot of the take.
	SaveTail bool        `json:"save_tail,omitzero"`
	Tail     artifact.ID `json:"continuation_latent_id,omitzero"`
	Overlap  int         `json:"overlap_frames,omitzero"`
	Drift    [][]float64 `json:"drift_stats,omitzero"`
}

// generated is a picture or a clip that was drawn, by its name in the store. A shot that saves its end names that too, and
// the first of a take gives the numbers that the rest of it is held to.
type generated struct {
	id     artifact.ID
	recipe string
	URL    string      `json:"url"`
	Tail   artifact.ID `json:"tail_latent_id"`
	Drift  [][]float64 `json:"drift_stats"`
}

// generate has a picture or a clip drawn.
func (st *Studio) generate(ctx context.Context, path string, request any) (generated, error) {
	raw, headers, err := st.post(ctx, path, request)
	if err != nil {
		return generated{}, err
	}
	var answer struct {
		Data []generated `json:"data"`
	}
	if err := json.Unmarshal(raw, &answer); err != nil {
		return generated{}, fmt.Errorf("the answer of %s: %w", path, err)
	}
	if len(answer.Data) != 1 {
		return generated{}, fmt.Errorf("%s made %d files where one was asked for", path, len(answer.Data))
	}
	made := answer.Data[0]
	made.recipe = headers.Get("X-Overgo-Recipe")
	at, err := url.Parse(made.URL)
	if err != nil {
		return generated{}, fmt.Errorf("the answer of %s: %w", path, err)
	}
	made.id, err = artifact.ParseID(at.Query().Get("id"))
	return made, err
}

// draw has a picture drawn and keeps it as a file, which is what a later request can name.
func (st *Studio) draw(ctx context.Context, request pictureRequest) (Made, error) {
	made, err := st.generate(ctx, "/v1/images/generations", request)
	if err != nil {
		return Made{}, err
	}
	data, mediaType, err := st.file(ctx, made.id)
	if err != nil {
		return Made{}, err
	}
	file, err := st.keepFile(ctx, data, mediaType)
	return Made{File: file}, err
}

// speak has a text recorded.
func (st *Studio) speak(ctx context.Context, request speechRequest) (Made, error) {
	if request.As.Valid() {
		sent, err := st.voice(ctx, request.As.DigestHex())
		if err != nil {
			return Made{}, err
		}
		request.As = sent
	}
	data, header, err := st.post(ctx, "/v1/audio/speech", request)
	if err != nil {
		return Made{}, err
	}
	runs, err := seconds(ctx, data)
	if err != nil {
		return Made{}, err
	}
	file, err := st.keepFile(ctx, data, header.Get("Content-Type"))
	return Made{File: file, Seconds: runs}, err
}

// seconds is how long a WAV or FLAC file runs.
func seconds(ctx context.Context, recording []byte) (float64, error) {
	sound, _, err := media.DecodeAudio(ctx, recording, artifact.MaxContentBytes)
	if err != nil {
		return 0, err
	}
	return float64(len(sound.Samples)) / float64(sound.Format.SampleRate) / float64(sound.Format.Channels), nil
}

func dataURL(mediaType string, data []byte) string {
	return "data:" + mediaType + ";base64," + base64.StdEncoding.EncodeToString(data)
}

// ffmpeg runs FFmpeg in a folder, and gives its log.
func ffmpeg(ctx context.Context, folder string, args ...string) (string, error) {
	return ffmpegInput(ctx, folder, nil, args...)
}

func ffmpegInput(ctx context.Context, folder string, input io.Reader, args ...string) (string, error) {
	path, err := media.FFmpeg()
	if err != nil {
		return "", err
	}
	said, err := processcontrol.CombinedOutput(ctx, processcontrol.Command{Path: path, Dir: folder, Stdin: input, Args: append([]string{"-nostdin", "-hide_banner", "-nostats", "-y"}, args...)})
	if err != nil {
		tail := said[max(0, len(said)-processcontrol.DiagnosticTailBytes):]
		return "", fmt.Errorf("ffmpeg: %w: %s", err, tail)
	}
	return string(said), nil
}
