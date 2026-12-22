package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"

	"overgo/internal/dataroot"
	"overgo/internal/media"
	"overgo/internal/processcontrol"
)

type spliceFormat struct {
	Width, Height int
	Pixel         string `json:"pix_fmt"`
	Space         string `json:"color_space"`
	Range         string `json:"color_range"`
	Clock         string `json:"time_base"`
	Start         int    `json:"start_pts"`
}

// Check presentation order, not H.264 packet order. Restrict this edit to
// the 24 fps H3 shot grid. Master timelines can have held frames and offsets.
func spliceInput(ctx context.Context, file string, replacement bool) (spliceFormat, int, error) {
	var probe struct {
		Streams []spliceFormat
		Packets []struct {
			PTS      *int
			Duration int
		}
	}
	raw, err := processcontrol.Output(ctx, processcontrol.Command{Path: "ffprobe", Args: []string{
		"-v", "error", "-protocol_whitelist", "file", "-f", "mov", "-select_streams", "v:0", "-show_entries",
		"stream=width,height,time_base,start_pts,pix_fmt,color_space,color_range:packet=pts,duration", "-of", "json", "-i", file,
	}})
	if err != nil {
		return spliceFormat{}, 0, err
	}
	if err := json.Unmarshal(raw, &probe); err != nil {
		return spliceFormat{}, 0, err
	}
	if len(probe.Streams) != 1 || len(probe.Packets) == 0 || probe.Streams[0].Pixel != "yuv420p" {
		return spliceFormat{}, 0, errors.New("expected a YUV 4:2:0 MP4 shot")
	}
	v := probe.Streams[0]
	ticks, err := strconv.Atoi(strings.TrimPrefix(v.Clock, "1/"))
	if err != nil || !strings.HasPrefix(v.Clock, "1/") || ticks <= 0 || ticks%24 != 0 {
		return spliceFormat{}, 0, errors.Join(err, errors.New("invalid shot time base"))
	}
	step := ticks / 24
	// A silent native MP4 starts at the H.264 reorder delay. Only
	// replacement pictures are addressed relative to their first PTS.
	if v.Start < 0 || !replacement && v.Start != 0 {
		return spliceFormat{}, 0, errors.New("expected a zero-based source clock")
	}
	seen := make([]bool, len(probe.Packets))
	for _, p := range probe.Packets {
		if p.PTS == nil || *p.PTS < v.Start || p.Duration != step {
			return spliceFormat{}, 0, errors.New("invalid shot timestamp")
		}
		pts := *p.PTS - v.Start
		if pts%step != 0 || pts/step >= len(seen) || seen[pts/step] {
			return spliceFormat{}, 0, errors.New("expected contiguous 24 fps shot frames")
		}
		seen[pts/step] = true
	}
	v.Clock, v.Start = "", 0
	return v, len(seen), nil
}

// HCS can return an entire regenerated take, including drift on locked
// frames. Use only the requested interval from the edit. Lossless x264
// keeps the outer YUV planes exact and packet copy preserves the source mix.
func spliceBookStudio(ctx context.Context, source, patch, destination, span string) error {
	left, right, _ := strings.Cut(span, ":")
	first, startErr := strconv.Atoi(left)
	end, endErr := strconv.Atoi(right)
	if startErr != nil || endErr != nil || first < 0 || end <= first {
		return errors.Join(startErr, endErr, errors.New("expected a nonempty half-open frame range"))
	}
	if _, err := os.Lstat(destination); !errors.Is(err, os.ErrNotExist) {
		return errors.New("expected a new output path")
	}
	source, patch = dataroot.ReadPath(source), dataroot.ReadPath(patch)
	base, total, err := spliceInput(ctx, source, false)
	if err != nil {
		return err
	}
	edit, count, err := spliceInput(ctx, patch, true)
	if err != nil {
		return err
	}
	if base != edit || end > total || count != total && count != end-first {
		return errors.New("incompatible edit length, format or shot range")
	}
	var pieces []string
	var inputs strings.Builder
	part := func(input, start, stop int) {
		if stop > start {
			label := fmt.Sprintf("[p%d]", len(pieces))
			inputs.WriteString(label)
			pieces = append(pieces, fmt.Sprintf("[%d:v:0]trim=start_frame=%d:end_frame=%d,setpts=PTS-STARTPTS%s", input, start, stop, label))
		}
	}
	part(0, 0, first)
	if count == total {
		part(1, first, end)
	} else {
		part(1, 0, count)
	}
	part(0, end, total)
	graph := strings.Join(pieces, ";") + ";" + inputs.String() + fmt.Sprintf("concat=n=%d:v=1:a=0,setpts=N/(24*TB)[out]", len(pieces))
	tool, err := media.ResolveFFmpeg("", "libx264")
	if err != nil {
		return err
	}
	dir, err := os.MkdirTemp(filepath.Dir(destination), ".splice-")
	if err != nil {
		return err
	}
	defer os.RemoveAll(dir)
	tmp := filepath.Join(dir, "take.mp4")
	input := func(path string) []string {
		return []string{"-protocol_whitelist", "file", "-f", "mov", "-noautorotate", "-i", path}
	}
	args := slices.Concat([]string{"-nostdin", "-v", "error", "-xerror"}, input(source), input(patch), []string{
		"-filter_complex", graph, "-map", "[out]", "-map", "0:a:0?", "-c:a", "copy", "-c:v", "libx264", "-qp", "0", "-threads", "1", "-r", "24", "-fps_mode", "cfr", "-movflags", "+faststart", tmp,
	})
	if _, err := processcontrol.Output(ctx, processcontrol.Command{Path: tool, Args: args}); err != nil {
		return err
	}
	got, n, err := spliceInput(ctx, tmp, false)
	if err != nil {
		return err
	}
	if got != base || n != total {
		return errors.New("splice changed the shot format or clock")
	}
	return os.Link(tmp, destination)
}
