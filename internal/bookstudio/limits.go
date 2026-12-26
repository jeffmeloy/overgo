package bookstudio

import (
	_ "embed"
	"fmt"
	"math"
	"sync"

	"overgo/internal/strictjson"
)

//go:embed limits.json
var limitsRecord []byte

// limit is a number that was measured or decided, with what it comes from.
type limit struct {
	Value float64 `json:"value"`
	Why   string  `json:"why"`
}

func (l limit) count() int { return int(l.Value) }

// limits are the numbers a film is written, drawn and put together by.
type limits struct {
	FramesPerSecond        limit `json:"frames_per_second"`
	LongestClipFrames      limit `json:"longest_clip_frames"`
	ShortestClipFrames     limit `json:"shortest_clip_frames"`
	ClipFramesBase         limit `json:"clip_frames_base"`
	ClipFramesStep         limit `json:"clip_frames_step"`
	FirstWidth             limit `json:"first_width"`
	FirstHeight            limit `json:"first_height"`
	Width                  limit `json:"width"`
	Height                 limit `json:"height"`
	HeldFrames             limit `json:"held_frames"`
	Pictures               limit `json:"pictures"`
	Voices                 limit `json:"voices"`
	PlannedSeconds         limit `json:"planned_seconds"`
	SecondsPerEvent        limit `json:"seconds_per_event"`
	SpokenWordsPerSecond   limit `json:"spoken_words_per_second"`
	NarratedWordsPerSecond limit `json:"narrated_words_per_second"`
	WordsAskedFor          limit `json:"words_asked_for"`
	SecondsBeforeLine      limit `json:"seconds_before_line"`
	SecondsAfterLines      limit `json:"seconds_after_lines"`
	WordsPerShot           limit `json:"words_per_shot"`
	WordsPerSpokenWord     limit `json:"words_per_spoken_word"`
	PriceOfACut            limit `json:"price_of_a_cut"`
	ShotsPerScene          limit `json:"shots_per_scene"`
	PointsAtOnce           limit `json:"points_at_once"`
	WordsReadAtOnce        limit `json:"words_read_at_once"`
	NamedOften             limit `json:"named_often"`
	NamesAtOnce            limit `json:"names_at_once"`
	ReplyTokens            limit `json:"reply_tokens"`
	Answers                limit `json:"answers"`
	JumpPicture            limit `json:"jump_picture"`
	JumpLight              limit `json:"jump_light"`
	JumpTimes              limit `json:"jump_times"`
	JumpAround             limit `json:"jump_around"`
	StillPicture           limit `json:"still_picture"`
	StillShare             limit `json:"still_share"`
	WatchedWidth           limit `json:"watched_width"`
	WatchedHeight          limit `json:"watched_height"`
	LookEverySeconds       limit `json:"look_every_seconds"`
	AskedPictures          limit `json:"asked_pictures"`
	LookedWidth            limit `json:"looked_width"`
	LookedHeight           limit `json:"looked_height"`
	ReferenceRate          limit `json:"reference_rate"`
	VoiceSeconds           limit `json:"voice_seconds"`
	ListenedRate           limit `json:"listened_rate"`
	WordsHeard             limit `json:"words_heard"`
	WordsOfTheBook         limit `json:"words_of_the_book"`
	DissolveSeconds        limit `json:"dissolve_seconds"`
	FadeSeconds            limit `json:"fade_seconds"`
	LongestOverlap         limit `json:"longest_overlap"`
	TitleSeconds           limit `json:"title_seconds"`
	TitleHeight            limit `json:"title_height"`
	Loudness               limit `json:"loudness"`
	LoudestPeak            limit `json:"loudest_peak"`
	EdgeSeconds            limit `json:"edge_seconds"`
	SubtitleSeconds        limit `json:"subtitle_seconds"`
}

var limitsNow = sync.OnceValue(func() limits {
	var read limits
	if err := strictjson.DecodeBytes(limitsRecord, &read); err != nil {
		panic(fmt.Errorf("limits.json, built into this program: %w", err))
	}
	return read
})

// frames is the length in frames of the shortest clip H3 draws that holds this much new picture.
func (l limits) frames(seconds float64) int {
	needed := math.Round(seconds * l.FramesPerSecond.Value)
	base, step := l.ClipFramesBase.Value, l.ClipFramesStep.Value
	return int(base + step*math.Ceil((needed-base)/step))
}

// held is how many seconds of the shot before it a continuation repeats.
func (l limits) held() float64 { return l.HeldFrames.Value / l.FramesPerSecond.Value }

// room is how many seconds of new picture one shot can have.
func (l limits) room(continues bool) float64 {
	longest := l.LongestClipFrames.Value / l.FramesPerSecond.Value
	if continues {
		longest -= l.held()
	}
	return longest
}

// talkSeconds is how long the lines of a shot that continues a take can be.
func (l limits) talkSeconds() float64 {
	return l.room(true) - l.SecondsBeforeLine.Value - l.SecondsAfterLines.Value
}

// lineSeconds is how long a shot's lines take, with the quiet around them.
func (l limits) lineSeconds(spoken, narrated int) float64 {
	if spoken+narrated == 0 {
		return 0
	}
	return float64(spoken)/l.SpokenWordsPerSecond.Value + float64(narrated)/l.NarratedWordsPerSecond.Value + l.SecondsBeforeLine.Value + l.SecondsAfterLines.Value
}

// planned is how long to make a shot with these events and lines, in half seconds.
func (l limits) planned(events, spoken, narrated int, continues bool) float64 {
	seconds := max(l.PlannedSeconds.Value, float64(events)*l.SecondsPerEvent.Value, l.lineSeconds(spoken, narrated))
	return min(math.Ceil(seconds*2)/2, l.room(continues))
}
