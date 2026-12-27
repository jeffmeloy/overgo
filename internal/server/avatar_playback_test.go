package server

import (
	"context"
	"encoding/json"
	"fmt"
	"image/color"
	"math"
	"net/http/httptest"
	"slices"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/binaryschema"
	"overgo/internal/media"
	"overgo/internal/operation"
	"overgo/internal/scorecard/publication"
	"overgo/internal/testcheck"
)

// Observe the client's own two-buffer player and live canvas. Keep the same
// monitor (and therefore session) through cancellation and the next turn.
// Map the Web Audio output clock to local wall microseconds once a complete
// buffer has reached output. currentTime alone runs ahead by the output
// latency. Retain the scheduling clock separately to detect underruns.
const observeAvatarPlayback = `(async () => {
  const {avatarMonitor} = await import("/avatar.js");
  const monitor = avatarMonitor(overgo), canvas = monitor.canvas;
  document.body.prepend(canvas);
  const brush = canvas.getContext("2d"), paint = brush.putImageData.bind(brush);
  const now = () => Math.round((performance.timeOrigin + performance.now()) * 1000);
  const digest = async bytes => Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256", bytes)),
    b => b.toString(16).padStart(2, "0")).join("");
  let stale = 0, active, painting;
  const events = overgo.sseEvents;
  overgo.sseEvents = async function* (response) {
    for await (const item of events(response)) {
      if ((item.event === "created" || item.event === "pending") && item.data.turn_id) {
        active.timeline = item.data;
        active.pending = item.event === "pending";
      }
      if (item.event === "duration") { Object.assign(active.timeline, item.data); active.pending = false; }
      if (item.event === "frame") {
        active.arrived = item.data.index + 1;
        active.received ??= now();
        active.last = now();
        active.backlog = Math.max(active.backlog || 0, active.arrived-active.audio.length);
      }
      yield item;
    }
  };
  const player = overgo.speechPlayer;
  overgo.speechPlayer = signal => {
    const p = player(signal), append = p.append.bind(p);
    p.append = (chunk, draw) => append(chunk, () => {
      if (signal.aborted) stale++;
      painting = chunk.index;
      draw();
    });
    return p;
  };
  window.AudioContext = class extends AudioContext {
    createBufferSource() {
      const s = super.createBufferSource(), run = active;
      const start = s.start.bind(s), stop = s.stop.bind(s), disconnect = s.disconnect.bind(s);
      s.start = at => {
        if (run.signal.aborted || run !== active) stale++;
        start(at);
        const b = s.buffer;
        run.peak = Math.max(run.peak, ++run.live);
        const entry = {at, rate:b.sampleRate, samples:b.length, depth:at+b.duration-this.currentTime};
        run.audio.push(entry);
        run.hashes.push(digest(b.getChannelData(0)).then(hash => entry.hash = hash));
        if (!run.first) { run.first = now(); run.preload = run.arrived; }
      };
      s.stop = () => { run.stops++; stop(); };
      s.disconnect = () => { run.live--; disconnect(); };
      return s;
    }
    constructor() { super(); active.context = this; active.opened = now(); }
    close() {
      active.outputEnd = this.getOutputTimestamp().contextTime;
      return super.close();
    }
  };
  brush.putImageData = (image, ...where) => {
    const r = active;
    paint(image, ...where);
    const output = r.context.getOutputTimestamp();
    const frame = {index:painting, wall:now(), clock:r.context.currentTime};
    const first = r.audio[0];
    if (output.performanceTime > 0 && output.contextTime >= first.at + first.samples/first.rate) {
      frame.origin = Math.round((performance.timeOrigin + output.performanceTime - output.contextTime*1000)*1000);
      r.origin ??= frame.origin;
    }
    r.pictures.push(frame);
    r.hashes.push(digest(image.data).then(hash => frame.hash = hash));
    if (r.interrupt && r.pictures.length >= 2 && (r.origin || painting === r.timeline.frames-1)) {
      r.cut = now();
      r.controller.abort();
      monitor.clear();
      r.silent = now();
      r.held = r.live;
    }
  };
  window.playTurn = async (model, portrait, sound, interrupt, preview) => {
    const controller = new AbortController(), signal = controller.signal, note = {};
    const r = active = {controller, signal, interrupt, pictures:[], audio:[], hashes:[], live:0, peak:0, stops:0};
    try {
      await monitor.play(model, portrait, sound, signal, false, note, preview);
      if (note.textContent) throw Error(note.textContent);
    } catch (e) { if (!signal.aborted || e.name !== "AbortError") throw e; }
    r.done = now();
    await Promise.all(r.hashes);
    return {browser:navigator.userAgent, opened:r.opened, received:r.received, last:r.last, preload:r.preload, backlog:r.backlog, timeline:r.timeline, pending:r.pending, audio:r.audio, pictures:r.pictures, first:r.first, origin:r.origin, done:r.done, stale, live:r.live, peak:r.peak,
            outputEnd:r.outputEnd, cut:r.cut, silent:r.silent, held:r.held, stops:r.stops, hidden:canvas.hidden,
            closed:r.context.state === "closed", width:canvas.width, height:canvas.height};
  };
  return true;
})()`

type playedAudio struct {
	At, Depth     float64
	Rate, Samples int
	Hash          string
}

type playedPicture struct {
	Index  int
	Wall   int64
	Clock  float64
	Hash   string
	Origin int64
}

type playedAvatar struct {
	preview                                                         bool
	Browser                                                         string
	Timeline                                                        avatarTimeline
	Audio                                                           []playedAudio
	Pictures                                                        []playedPicture
	Opened, Received, Last, First, Origin, Done, Cut, Silent        int64
	OutputEnd                                                       float64
	Preload, Backlog, Width, Height, Live, Peak, Held, Stops, Stale int
	Hidden, Closed, Pending                                         bool
}

// On a synthetic stream, advance the device and producer on one timeline.
// Pause while reading HTTP so host scheduling cannot stretch a decoder window.
// Run one event per task so promises (including the two-buffer backpressure)
// settle before advancing again. Model trials use the real device and timers.
const avatarFixtureClock = `(() => {
  const events = overgo.sseEvents, queue = new Map();
  let ms = 1000, serial = 0, paused = true, pending = false, turn = 0;
  let stall = 0;
  performance.now = () => ms;
  function pump() {
    if (pending || paused || !queue.size) return;
    pending = true;
    scheduler.postTask(() => {
      pending = false;
      if (paused || !queue.size) return;
      let next;
      for (const event of queue.values()) if (!next || event.at < next.at) next = event;
      queue.delete(next.id);
      // Advance past rounding at an exact boundary. One specified turn
      // holds all callbacks while the first two pictures become due.
      ms = Math.max(ms + 0.00001, next.at) + stall;
      stall = 0;
      next.run();
      pump();
    });
  }
  window.setTimeout = (run, delay = 0, ...args) => {
    const id = ++serial;
    queue.set(id, {id, at:ms + delay, run:() => run(...args)});
    pump();
    return id;
  };
  window.clearTimeout = id => queue.delete(id);
  window.AudioContext = class {
    start = ms;
    stalled = false;
    state = "running";
    get currentTime() { return (ms - this.start) / 1000; }
    getOutputTimestamp() { return {contextTime:this.currentTime, performanceTime:ms}; }
    async resume() {}
    async close() { this.state = "closed"; }
    createBuffer(numberOfChannels, length, sampleRate) {
      return new AudioBuffer({numberOfChannels, length, sampleRate});
    }
    createBufferSource() {
      const context = this;
      let end;
      return {
        connect() {}, disconnect() {},
        start(at) {
          if (turn === %d && !context.stalled) {
            context.stalled = true;
            stall = this.buffer.duration * 1500;
          }
          end = setTimeout(() => this.onended(), (at + this.buffer.duration - context.currentTime) * 1000);
        },
        stop() { clearTimeout(end); }
      };
    }
  };
  overgo.sseEvents = async function* (response) {
    const start = ms, paced = ++turn === %d;
    let frames;
    for await (const item of events(response)) {
      if (item.event === "created") frames = item.data.frames;
      paused = false;
      pump();
      if (paced && item.event === "frame") {
        const at = start + Math.floor(item.data.index / %d) * %g;
        if (at > ms) await new Promise(resolve => setTimeout(resolve, at - ms));
      }
      // An interruptible producer can hold the HTTP response open
      // after sending its last frame until the canvas cancels it.
      yield item;
      paused = item.event !== "frame" || item.data.index + 1 !== frames;
    }
  };
  return true;
})()`

func openAvatarPlayback(t *testing.T, h *Handler, recipe, portrait artifact.ID, preview bool, clock string) func(any, bool) playedAvatar {
	t.Helper()
	server := httptest.NewServer(h)
	t.Cleanup(server.Close)
	ctx, browser, check, settle := openBrowserLeg(t, server.URL)
	t.Cleanup(func() { testcheck.NoError(t, browser.Close()) })
	// The player and event reader can load before workflow.js installs
	// the activity tracker used at the start of every playback.
	settle(`!!window.overgo?.speechPlayer && !!overgo.sseEvents && !!overgo.awaited && !!overgo.api?.stream && !!overgo.decodeBase64`)
	pressKey(t, ctx, browser, "a", 65)
	if clock != "" {
		check(clock)
	}
	check(observeAvatarPlayback)
	return func(sound any, interrupt bool) playedAvatar {
		t.Helper()
		var p playedAvatar
		testcheck.NoError(t, browser.Evaluate(ctx, fmt.Sprintf("playTurn(%q,%q,%s,%t,%t)", recipe, portrait, testcheck.Must(json.Marshal(sound))(t), interrupt, preview), &p))
		p.preview = preview
		state := testcheck.Must(h.operations.Wait(ctx, p.Timeline.Turn))(t)
		if interrupt && (state.State != operation.StateCancelled || len(state.Outputs) != 0) || !interrupt && state.State != operation.StateCompleted {
			t.Fatalf("interrupted=%t, operation %+v", interrupt, state)
		}
		return p
	}
}

const liveFPS = 24

type playbackStats struct {
	Unique, Gaps, Missed                       int
	PeakBuffer, ScheduleSkew, WorstSync, Drift time.Duration
	Late, Span                                 time.Duration
	FPS, EffectiveFPS                          float64
}

// Charge initial silence to reply latency. The source is the PCM16 recording
// that went to the browser, so the first nonzero sample is unambiguous.
func (p playedAvatar) audible(line media.DecodedAudio) time.Time {
	onset := slices.IndexFunc(line.Samples, func(x float32) bool { return x != 0 })
	if onset >= 0 {
		for _, b := range p.Audio {
			if onset < b.Samples && b.Rate > 0 {
				return time.UnixMicro(p.Origin).Add(time.Duration(b.At*1e9) + time.Duration(onset)*time.Second/time.Duration(b.Rate))
			}
			onset -= b.Samples
		}
	}
	return time.Time{}
}

// Live conversation and the controlled clock must meet the same one-frame
// deadlines. Qualification counts every slot, including the last one. The
// observed rate counts only intervals between actual presentations.
func (p playedAvatar) measure(line media.DecodedAudio, interrupt bool) (playbackStats, error) {
	s, err := p.playback(line, interrupt)
	if err == nil && (s.WorstSync > time.Second/liveFPS || s.Drift > time.Second/liveFPS || s.EffectiveFPS < liveFPS) {
		return s, fmt.Errorf("missed %d unique fps or playback deadline: %+v", liveFPS, s)
	}
	return s, err
}

// Each distinct picture must occupy its own slot on the audio clock.
// A short final buffer cannot buy an extra frame per second.
func (p playedAvatar) playback(line media.DecodedAudio, interrupt bool) (s playbackStats, err error) {
	rate := int(line.Format.SampleRate)
	w, h := 288, 384
	if p.preview {
		w, h = 192, 256
	}
	n := len(line.Samples)
	// An interrupted live producer may never announce its final duration.
	// Its initial reservation must match the protocol. Bound every played
	// interval below against the independent, completed recording.
	announced := n
	if p.Pending {
		if !interrupt || !p.preview || n > media.AvatarSpeechSeconds*rate {
			return s, fmt.Errorf("unfinished live timeline")
		}
		announced = media.AvatarSpeechSeconds * rate
	}
	if line.Format.Channels != 1 || rate < liveFPS || n < rate || p.Width != w || p.Height != h || len(p.Audio) == 0 ||
		p.Timeline.FPS != liveFPS || p.Timeline.SampleRate != rate || p.Timeline.Channels != 1 || p.Timeline.Samples != announced ||
		p.Live != 0 || !p.Closed || p.Stale != 0 || p.First <= 0 || p.Done <= p.First || p.Origin <= 0 {
		return s, fmt.Errorf("invalid playback: %dx%d %d samples at %d Hz, live=%d closed=%t stale=%d", p.Width, p.Height, n, rate, p.Live, p.Closed, p.Stale)
	}
	want := (n*liveFPS + rate - 1) / rate
	if frames := (announced*liveFPS + rate - 1) / rate; p.Timeline.Frames != frames {
		return s, fmt.Errorf("announced %d frames for %d samples, want %d", p.Timeline.Frames, announced, frames)
	}
	if interrupt {
		if p.Cut <= p.First || p.Silent < p.Cut || p.Done < p.Silent || p.Held != 0 || p.Stops == 0 || !p.Hidden {
			return s, fmt.Errorf("interruption left media: cut=%d silent=%d held=%d stops=%d hidden=%t", p.Cut, p.Silent, p.Held, p.Stops, p.Hidden)
		}
		if len(p.Pictures) < 2 || len(p.Pictures) >= want || len(p.Audio) > want {
			return s, fmt.Errorf("interruption outside playback")
		}
		want = len(p.Pictures)
	}
	// Rendered buffers can still be in the device queue when we interrupt.
	// Bound live sources directly and allow only one future start on the
	// rendering clock, independently of how many pictures have reached output.
	if len(p.Audio) < want || len(p.Audio) > p.Timeline.Frames || p.Peak < 1 || p.Peak > 2 ||
		interrupt && p.Audio[len(p.Audio)-2].At > p.Pictures[want-1].Clock || !interrupt && p.Hidden {
		return s, fmt.Errorf("played %d pictures and scheduled %d buffers (peak %d), want %d", len(p.Pictures), len(p.Audio), p.Peak, want)
	}
	last := p.Audio[len(p.Audio)-1]
	if !interrupt && p.OutputEnd < last.At+float64(last.Samples)/float64(rate) {
		return s, fmt.Errorf("closed before the final sample reached output at %f", p.OutputEnd)
	}
	seen := make(map[string]bool)
	first := p.Audio[0].At
	for i, a := range p.Audio {
		start, end := i*rate/liveFPS, min(n, (i+1)*rate/liveFPS)
		if a.Rate != rate || a.Samples != end-start || a.Hash != artifact.SHA256Hex(binaryschema.LittleEndian.Float32s(line.Samples[start:end])) {
			return s, fmt.Errorf("stale or incorrect PCM at frame %d", i)
		}
		s.PeakBuffer = max(s.PeakBuffer, time.Duration(a.Depth*1e9))
		if i > 0 && math.Round((a.At-p.Audio[i-1].At)*float64(rate)) != float64(p.Audio[i-1].Samples) {
			s.Gaps++
		}
	}
	for i, f := range p.Pictures {
		if f.Index < i || f.Index >= want || f.Hash == "" || f.Wall < p.First || f.Wall > p.Done ||
			i > 0 && (f.Index <= p.Pictures[i-1].Index || f.Wall <= p.Pictures[i-1].Wall) || interrupt && f.Wall > p.Cut {
			return s, fmt.Errorf("stale or out-of-order picture at frame %d", i)
		}
		a := p.Audio[f.Index]
		seen[f.Hash] = true
		origin := f.Origin
		if origin == 0 {
			origin = p.Origin
		}
		s.ScheduleSkew = max(s.ScheduleSkew, time.Duration(math.Abs(f.Clock-a.At)*1e9))
		offset := time.Duration(f.Wall-origin)*time.Microsecond - time.Duration(a.At*1e9)
		s.WorstSync = max(s.WorstSync, offset.Abs())
		s.Late = max(s.Late, offset)
		if offset > time.Second/liveFPS {
			s.Missed++
		}
		late := time.Duration(f.Wall-p.Pictures[0].Wall)*time.Microsecond - time.Duration(f.Index)*time.Second/liveFPS
		s.Drift = max(s.Drift, late)
	}
	s.Unique = len(seen)
	if len(p.Pictures) > 1 {
		s.Span = time.Duration(p.Pictures[len(p.Pictures)-1].Wall-p.Pictures[0].Wall) * time.Microsecond
		s.FPS = float64(s.Unique-1) / s.Span.Seconds()
	}
	// Measure on the original sample grid so a floating-point addition in
	// AudioBufferSourceNode.start cannot turn a full second into a miss.
	span := math.Round((p.Audio[want-1].At-first)*float64(rate)) + float64(rate)/liveFPS
	wall := float64(s.Span.Microseconds()) * float64(rate) / 1e6
	s.EffectiveFPS = float64(s.Unique*rate) / max(span, wall)
	if s.Unique != want || s.Gaps != 0 || float64(s.Unique*rate)/span < liveFPS {
		return s, fmt.Errorf("expected %d unique frames at %d fps on the audio clock: %+v", want, liveFPS, s)
	}
	return s, nil
}

func avatarPlaybackFixture(t *testing.T) (*Handler, *WorkflowCapability, artifact.ID) {
	t.Helper()
	h, _ := videoOutputFixture(t, media.MP4MediaType, []byte("offline"))
	c := &h.config.Workflows.(*nativeMediaWorkspace).capabilities[0]
	bindAvatarFixture(t, h, c)
	portrait := shotAttachment(t, h, media.PNGMediaType, syntheticSolidPNG(t, 32, 32, color.RGBA{R: 75, A: 255}))
	return h, c, portrait
}

func avatarPlaybackLine(t *testing.T, h *Handler, frames int) (artifact.ID, media.DecodedAudio) {
	t.Helper()
	const rate = 24000
	pcm := make([]float32, frames*rate/liveFPS)
	for i := range pcm {
		pcm[i] = float32(i%47) / 128
	}
	wave := testcheck.Must(media.EncodeWAVPCM16(pcm, rate))(t)
	line, _, err := media.DecodeAudio(t.Context(), wave, uint64(len(wave)))
	testcheck.NoError(t, err)
	return shotAttachment(t, h, media.WAVMediaType, wave), line
}

// The host control uses the same browser, HTTP stream and player as the
// model trial. Require a clean interruption and restart, then repeat one
// RGB picture to prove counting callbacks alone cannot pass.
func TestWebUIBrowserAvatarPlaybackClock(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "observes the live player's canvas and Web Audio clock")
	h, c, portrait := avatarPlaybackFixture(t)
	sound, line := avatarPlaybackLine(t, h, liveFPS)
	c.avatar.Stream = func(ctx context.Context, _ string, r media.AvatarRequest, send func(media.AvatarFrame) error) error {
		clock, err := c.avatar.Plan(r)
		if err != nil {
			return err
		}
		turn := len(h.operations.List())
		pixels := make([]float32, r.Width*r.Height*3)
		for i := range clock.VisibleFrames {
			if turn != 3 || i != clock.VisibleFrames-1 {
				pixels[0] = float32(i) / 96
			}
			if err := send(media.AvatarFrame{Index: i, SampleStart: clock.SampleAt(i), SampleEnd: clock.SampleAt(i + 1), RGB: pixels}); err != nil {
				return err
			}
		}
		if turn == 1 {
			<-ctx.Done()
			return ctx.Err()
		}
		return nil
	}
	// Deliver the fourth turn in half-second bursts separated by the
	// duration of 17 frames, as in a slow Realita decoder.
	play := openAvatarPlayback(t, h, c.Recipe, portrait, false, fmt.Sprintf(avatarFixtureClock, 5, 4, liveFPS/2, 17000.0/liveFPS))
	stop := play(sound, true)
	stats, err := stop.measure(line, true)
	t.Logf("interrupted after %d pictures, %d buffers scheduled, peak %d live: %+v", len(stop.Pictures), len(stop.Audio), stop.Peak, stats)
	if err != nil {
		t.Error(err)
	}
	restart := play(sound, false)
	stats, err = restart.measure(line, false)
	t.Logf("host playback %+v", stats)
	testcheck.NoError(t, err)
	stats, err = play(sound, false).measure(line, false)
	if err == nil || stats.Unique != liveFPS-1 || stats.FPS >= liveFPS {
		t.Fatalf("one repeated frame: %+v, %v", stats, err)
	}
	long, longLine := avatarPlaybackLine(t, h, 3*liveFPS)
	bursts := play(long, false)
	stats = testcheck.Must(bursts.measure(longLine, false))(t)
	if bursts.Preload <= liveFPS/2 || bursts.Preload >= bursts.Timeline.Frames || bursts.Backlog > 3*liveFPS {
		t.Fatalf("burst playback %+v, started at %d of %d, peak queued %d", stats, bursts.Preload, bursts.Timeline.Frames, bursts.Backlog)
	}
	// Miss the first refresh. Both buffers already went to the device.
	// Present only the newer picture and keep all PCM on its original grid.
	late := play(sound, false)
	stats, err = late.measure(line, false)
	if err == nil || stats.Gaps != 0 || stats.Unique != liveFPS-1 || len(late.Pictures) != liveFPS-1 {
		t.Fatalf("late presentation: %+v, %v", stats, err)
	}
	for i, f := range late.Pictures {
		if f.Index != i+1 || f.Hash != restart.Pictures[i+1].Hash {
			t.Fatalf("after stall, picture %d has index %d or wrong pixels", i, f.Index)
		}
	}
}

func TestWebUIBrowserLongAvatarPlayback(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "measures buffered playback of a slow native avatar stream")
	h, c, portrait := avatarPlaybackFixture(t)
	// Twelve decoder windows take 8.5 s to play. At ten frames/s the
	// producer cannot finish in time from a three-second head start.
	const window, producerFPS = 17, 10
	const frames = 12 * window
	sound, line := avatarPlaybackLine(t, h, frames)
	c.avatar.Stream = func(ctx context.Context, _ string, r media.AvatarRequest, send func(media.AvatarFrame) error) error {
		clock, err := c.avatar.Plan(r)
		if err != nil {
			return err
		}
		pixels := make([]float32, r.Width*r.Height*3)
		for i := range clock.VisibleFrames {
			pixels[0] = media.U8ToSignedUnitF32(uint8(i))
			if err := send(media.AvatarFrame{Index: i, SampleStart: clock.SampleAt(i), SampleEnd: clock.SampleAt(i + 1), RGB: pixels}); err != nil {
				return err
			}
		}
		return nil
	}
	play := openAvatarPlayback(t, h, c.Recipe, portrait, false, fmt.Sprintf(avatarFixtureClock, 0, 1, window, 1000.0*window/producerFPS))
	p := play(sound, false)
	stats, err := p.measure(line, false)
	t.Logf("producer %d fps, first to last received %s, scheduled after %s, read ahead %d, peak backlog %d, buffered playback %+v",
		producerFPS, time.Duration(p.Last-p.Received)*time.Microsecond, time.Duration(p.First-p.Received)*time.Microsecond, p.Preload, p.Backlog, stats)
	testcheck.NoError(t, err)
	visible := p.Pictures[0].Wall
	t.Logf("first received to visible %s", time.Duration(visible-p.Received)*time.Microsecond)
	// The deficit is 119 frames. Allow one burst of safety and one
	// burst of rounding, but never wait for the entire performance.
	const deficit = frames * (liveFPS - producerFPS) / liveFPS
	if p.Preload < deficit || p.Backlog > deficit+2*window || visible >= p.Last {
		t.Fatalf("expected playback during rendering, preload=%d backlog=%d visible=%d last=%d", p.Preload, p.Backlog, visible, p.Last)
	}
	// The same long line delivered at full speed must still apply
	// backpressure after three seconds, even while audio starts up.
	fast := play(sound, false)
	stats = testcheck.Must(fast.measure(line, false))(t)
	t.Logf("unpaced source, scheduled after %s, read ahead %d, peak backlog %d, playback %+v",
		time.Duration(fast.First-fast.Received)*time.Microsecond, fast.Preload, fast.Backlog, stats)
	if fast.Backlog > 3*liveFPS || fast.Pictures[0].Wall >= fast.Last {
		t.Fatalf("excess read-ahead for a fast producer: %d of %d", fast.Backlog, frames)
	}
}

// A known second on the output clock isolates individual failures, even
// when the host browser has more than one frame of device latency.
func TestAvatarPlaybackDeadlines(t *testing.T) {
	t.Parallel()
	const rate = 24000
	wave := testcheck.Must(media.EncodeWAVPCM16(make([]float32, rate), rate))(t)
	line, _, err := media.DecodeAudio(t.Context(), wave, uint64(len(wave)))
	testcheck.NoError(t, err)
	p := playedAvatar{
		Timeline: avatarTimeline{FPS: liveFPS, Frames: liveFPS, Channels: 1, SampleRate: rate, Samples: rate},
		Width:    288, Height: 384, Closed: true, Origin: 1e6, First: 1e6, Done: 2e6, Peak: 2, OutputEnd: 1,
	}
	for i := range liveFPS {
		at := float64(i) / liveFPS
		p.Audio = append(p.Audio, playedAudio{At: at, Rate: rate, Samples: rate / liveFPS, Hash: artifact.SHA256Hex(make([]byte, 4*rate/liveFPS))})
		p.Pictures = append(p.Pictures, playedPicture{Index: i, Clock: at, Wall: p.First + int64(at*1e6), Hash: fmt.Sprint(i)})
	}
	s := testcheck.Must(p.measure(line, false))(t)
	if s.EffectiveFPS != liveFPS || s.Unique != liveFPS || s.Missed != 0 {
		t.Fatalf("one second: %+v", s)
	}
	// A 20 ms slip fits inside the live deadline. It still slows the
	// canvas even though Web Audio has exactly a second of scheduled PCM.
	slow := p
	slow.Pictures = slices.Clone(p.Pictures)
	slow.Pictures[liveFPS-1].Wall += (20 * time.Millisecond).Microseconds()
	delivered := testcheck.Must(slow.measure(line, false))(t)
	elapsed := time.Duration(slow.Pictures[liveFPS-1].Wall-slow.Pictures[0].Wall) * time.Microsecond
	if want := float64(liveFPS-1) / elapsed.Seconds(); delivered.FPS != want || delivered.EffectiveFPS != liveFPS || delivered.Missed != 0 {
		t.Errorf("slower canvas delivered %v fps, reported %+v", want, delivered)
	}
	// A refused turn still reports what reached the canvas.
	missing := slow
	missing.Pictures = slices.Delete(slices.Clone(slow.Pictures), 1, 2)
	lost, err := missing.measure(line, false)
	if err == nil || lost.FPS != float64(liveFPS-2)/elapsed.Seconds() {
		t.Errorf("missing picture: %+v, %v", lost, err)
	}
	slow.Done += 1e6
	slow.Pictures[liveFPS-1].Wall += 1e6
	late, err := slow.measure(line, false)
	if err == nil || late.Late != delivered.Late+time.Second || late.Missed != 1 || late.EffectiveFPS >= liveFPS {
		t.Fatalf("missed deadline: %+v, %v", late, err)
	}
	// The published scorecard must accept observed cadence and late
	// deadlines separately from the rate used to qualify a live turn.
	raw := fmt.Sprintf(`{"avatar_playback":[{"turns":[{"fps":%g,"effective_fps":%g,"late_ns":%d,"missed":%d}]}]}`,
		late.FPS, late.EffectiveFPS, late.Late, late.Missed)
	_ = testcheck.Must(publication.Decode[json.RawMessage]("playback", []byte(raw)))(t)
	partial := p
	partial.preview, partial.Pending, partial.Hidden = true, true, true
	partial.Width, partial.Height = 192, 256
	partial.Timeline.Samples, partial.Timeline.Frames = media.AvatarSpeechSeconds*rate, media.AvatarSpeechSeconds*liveFPS
	partial.Pictures, partial.Audio = p.Pictures[:2], p.Audio[:3]
	partial.Cut, partial.Silent, partial.Stops = p.Pictures[1].Wall, p.Pictures[1].Wall, 1
	_ = testcheck.Must(partial.measure(line, true))(t)
	if _, err := partial.measure(line, false); err == nil {
		t.Error("accepted a provisional clock for a completed reply")
	}
	partial.Timeline.Samples--
	if _, err := partial.measure(line, true); err == nil {
		t.Error("accepted a different reservation for a live interruption")
	}
	for name, breakIt := range map[string]func(*playedAvatar){
		"duplicate":   func(p *playedAvatar) { p.Pictures[1].Hash = p.Pictures[0].Hash },
		"stall":       func(p *playedAvatar) { p.Audio[1].At += 1.0 / rate },
		"output skew": func(p *playedAvatar) { p.Origin += int64(1e6)/liveFPS + 1 },
		"late paint": func(p *playedAvatar) {
			p.Done += 1e6
			p.Pictures[liveFPS-1].Wall += 2 * int64(1e6) / liveFPS
		},
		"wrong index":    func(p *playedAvatar) { p.Pictures[1].Index = 0 },
		"stale PCM":      func(p *playedAvatar) { p.Audio[0].Hash = "stale" },
		"stale callback": func(p *playedAvatar) { p.Stale++ },
		"missing tail":   func(p *playedAvatar) { p.Pictures = p.Pictures[:liveFPS-1] },
		"early close":    func(p *playedAvatar) { p.OutputEnd -= 1.0 / rate },
		"excess sources": func(p *playedAvatar) { p.Peak++ },
	} {
		bad := p
		bad.Audio = slices.Clone(p.Audio)
		bad.Pictures = slices.Clone(p.Pictures)
		breakIt(&bad)
		wallOnly := name == "output skew" || name == "late paint"
		if _, err := bad.playback(line, false); (err == nil) != wallOnly {
			t.Errorf("audio clock check for %s: %v", name, err)
		}
		if _, err := bad.measure(line, false); err == nil {
			t.Errorf("accepted %s", name)
		}
	}
}
