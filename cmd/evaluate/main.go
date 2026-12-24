// Command evaluate runs benchmark suites against local models: a
// hand-written manifest names models and suite files, or -all derives
// both sides from the store -- the servable model listing and the
// suites compiled from the active benchmark catalog -- and campaigns
// each model in its own worker process.
package main

import (
	"cmp"
	"context"
	"errors"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"runtime/pprof"
	"slices"
	"strconv"
	"strings"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/checked"
	"overgo/internal/clioptions"
	"overgo/internal/curation"
	"overgo/internal/dataroot"
	"overgo/internal/dataset"
	"overgo/internal/discovery"
	"overgo/internal/evaluation"
	"overgo/internal/gitauthority"
	"overgo/internal/gosource"
	"overgo/internal/jsonfile"
	"overgo/internal/landing"
	"overgo/internal/latentvideo"
	"overgo/internal/overgodb"
	"overgo/internal/pathidentity"
	"overgo/internal/pilot"
	"overgo/internal/processcontrol"
	"overgo/internal/quietmachine"
	"overgo/internal/runrecord"
	"overgo/internal/strictjson"
	"overgo/internal/trainingworkflow"
)

type manifest struct {
	Repository string         `json:"repository"`
	Catalog    string         `json:"catalog"`
	CodeCommit string         `json:"code_commit"`
	Device     int            `json:"device"`
	Models     []modelRequest `json:"models"`
	// Protocol names how each model is asked (evaluation.PromptingNamed),
	// raw completion when empty.
	//   - raw completion = the recorded anchor because template presence does not distinguish base from instruct artifacts
	Protocol string `json:"protocol,omitzero"`
	// Research says what a research arm's device work changes and keeps; such a manifest runs only as one (-research).
	Research *researchBinding `json:"research,omitempty"`
}

type modelRequest struct {
	// Recipe selects an inactive or active speech recipe for isolated evaluation without activation.
	Recipe *artifact.ID `json:"recipe,omitempty"`
	Path   string       `json:"path"`
	Suites []string     `json:"suites"`
	// Judge names the speech recognizer directory that listens to a speech model's
	// recordings and writes down what it heard.
	Judge string `json:"judge,omitempty"`
	// Task names the capability a model evaluates under when its path alone
	// does not: seq2seq opens an encoder-decoder model under its active
	// seq2seq recipe.
	Task string `json:"task,omitempty"`
	// Projector evaluates the model under its active projection recipe with
	// this multimodal projector, its cases asking about videos of MediaRoot.
	Projector string `json:"projector,omitempty"`
	MediaRoot string `json:"media_root,omitempty"`
	// Encoder evaluates the model through its active composition with this image encoder, the composition's bridge
	// carrying each picture's tokens to the placeholder token Placeholder names.
	Encoder     string `json:"encoder,omitempty"`
	Placeholder string `json:"placeholder,omitempty"`
	// Bridge, with Encoder, reads a candidate composite before any recipe promotes it: this bridge file's affine map in
	// place of the active composition's.
	Bridge string `json:"bridge,omitempty"`
	// Family campaigns the store's derived suites of this family after the request's suites, as -all -family does,
	// through the model's session: a composite's reads its text model's text suites as it serves them.
	Family string `json:"family,omitempty"`
}

type workerLauncher func(context.Context, int) error

func main() {
	clioptions.Main(quietmachine.Workload("evaluate", os.Stderr, run))
}

func run() error {
	return (&evaluationOptions{}).run()
}

func (o *evaluationOptions) run() error {
	// One signal context ends the evaluation as SIGTERM or an interrupt asks, each worker asked to end and waited for
	// while it keeps what it measured (a run a signal ended asks its children to end, processcontrol.SignalContext), where SIGTERM had ended the parent and its workers
	// been killed with it (SQA-728).
	ctx, stop := processcontrol.SignalContext(context.Background())
	defer stop()
	o.flags()
	execute := o.evaluate
	clioptions.AddModeFlags(flag.CommandLine, os.Args[1:], o.benchmarkFlags, func(flags *flag.FlagSet) {
		execute = o.toolFlags(flags)
	})
	if err := flag.CommandLine.Parse(os.Args[1:]); err != nil {
		return err
	}
	return execute(ctx)
}

// evaluationOptions holds manifest, catalog and speech evaluation inputs.
type evaluationOptions struct {
	referenceBase                                                         string // Only offline comparisons supply a historical producer.
	manifestPath, modelPath, protocol, family, transcriptionManifest      string
	alignmentManifest, diarizationManifest, transcriptionResourceManifest string
	cpuProfile, research                                                  string
	worker, allModels                                                     bool
	modelIndex, device, catalogLimit                                      int
	budget                                                                time.Duration

	// These options also participate in speech manifest exclusions and dispatch order.
	importCache, declareDomains, declareReferences, importDNA, promptCases string
	listSuites                                                             bool
}

func (o *evaluationOptions) flags() {
	flag.StringVar(&o.modelPath, "model-path", "", "worker model path for -all (the parent lists the catalog once and hands each worker its model), or the image model -render-tifa draws with")
	flag.DurationVar(&o.budget, "budget", 0, "a limit you set on one -all pass, shared as equal slices across the models still to run (a model cut at its slice is recorded budget-exceeded), or on one speech or transcription evaluation; none by default")
	flag.StringVar(&o.protocol, "protocol", evaluation.PromptingRawCompletion.Label(), "how each model is asked: raw-completion scores the plain prompt's options by likelihood and stays the recorded anchor; chat-template asks a multiple-choice question through the model's declared chat template for its letter at once; exploratory-reasoning asks it there with thinking on and a long sampled answer, and publishes every question it asks as development evidence")
	flag.IntVar(&o.device, "device", 0, "CUDA device ordinal for -all, -screen, -frame-similarity, -build-judge-calibration and -read-upscale-levels")
	flag.StringVar(&o.transcriptionManifest, "transcription-manifest", "", "score stored transcription runs from separate suite and prediction files")
	flag.StringVar(&o.alignmentManifest, "alignment-manifest", "", "execute and score explicitly conditioned CPU CTC word alignment")
	flag.StringVar(&o.diarizationManifest, "diarization-manifest", "", "execute CPU speaker attribution and score every declared source interval")
	flag.StringVar(&o.transcriptionResourceManifest, "transcription-resource-manifest", "", "execute a pinned native speech or projected transcription corpus from clean source")
	flag.StringVar(&o.cpuProfile, "cpuprofile", "", "write a Go CPU profile of this process to the file (the host side of a pass; a worker's file is its own)")
}

// benchmarkFlags binds the catalog and manifest worker options.
func (o *evaluationOptions) benchmarkFlags(flags *flag.FlagSet) {
	flags.StringVar(&o.manifestPath, "manifest", "", "evaluation manifest")
	flags.BoolVar(&o.worker, "worker", false, "run one model worker")
	flags.IntVar(&o.modelIndex, "model-index", -1, "worker model index")
	flags.BoolVar(&o.allModels, "all", false, "evaluate every servable local model against the store's derived suites")
	flags.StringVar(&o.family, "family", "", "restrict -all and -list-derived-suites to one derived suite family (e.g. mmlu); only that family's records are read and compiled. A family a measurement run scores a part of, mmlu-pro, bbh and ifeval, is that part; append /whole for every case of it (mmlu-pro/whole), or /N for N of its cases taken evenly through the whole (mmlu-pro/40)")
	flags.IntVar(&o.catalogLimit, "catalog-limit", discovery.CatalogBound, "servable model listing bound for -all")
	flags.StringVar(&o.research, "research", "", "with -manifest, run the manifest as the device work of the admitted research arm whose admission ID this is: the admission is checked again first and the manifest held to it, its recipe, commit, cases, the scope and bounds it says under research, and -budget, so one that runs anything else starts nothing")
}

// evaluationTools adds the options for preparing data, rendering and offline analysis.
type evaluationTools struct {
	auditPower       bool
	auditTask        string
	auditEffect      float64
	refImages        []string
	refAudio         []string
	initImage        string
	flowSage         bool
	bookStudioZ      bool
	recordBookStudio bool
	ref2vaUpscale    string
	ref2vaSample     string
	ref2vaDecode     string
	*evaluationOptions
	workerPresence                                                           bool
	checkBookStudio, bookStudioRelease, spliceBookStudio, subtitleBookStudio string
	exportPath, probeProjection, repairs, replayRepairs, admitArms           string
	dnaLimit                                                                 int

	shuffleSources, captionClips, captionSource, framesOut, speechParquet      string
	transcriptionParquet, speechJudge, tifaQuestions, heldoutTIFA, weightPanel string
	development, vidgenCaptions, editClips, renderPreset, renderNegative       string
	klein, zImage, h3Image, fluxDev, renderSet, mediaOut, suiteOut             string
	captionCases                                                               int
	captionSeed                                                                uint64
	editOneThing, drawnText                                                    bool

	admitPreset, referenceRender, presetEvaluation, referenceEvaluation       string
	pairwisePreset, pairwiseEvaluation, judgeCalibration, judgeProjector      string
	readingRoom, readText, readSuitePath, readerModel, readerProjector        string
	motionSuite, motionMedia, motionSources, screenCandidate, screenReference string
	screenReseeded, screenEncoder, readingsPath                               string
	upscaleReading                                                            bool

	matchingClips, matchingRecordings, sceneClips, reconstructionClips       string
	speechVoice, functionCalls, seriesCSV, passagesParquet, documentsParquet string
	tabularParquet, requestsOut                                              string
	sceneDistractors, reconstructionFrames, reconstructionWidth              int
	reconstructionHeight, seriesContext, seriesHorizon                       int
	reconstructionCrop                                                       bool

	bridgePath, fitOut, sealPath, controlMembership, contextMeasure string
	qualifyRelease, memoryLayout, memoryResults, panelPath          string
	releaseRetrieval, publishRelease                                bool

	bindPilots, pilotBaseline, pilotDonor, solvePilots, valuePilots            string
	conditionPilots, replayTemplate, templatePilots, drawTemplate              string
	judgeTemplate, calibratePilots, packagePilots, replayWeights, weightInputs string
	compilePilots, judgePilots, searchPilots, comparePilots, replayComparison  string
}

// toolFlags binds the additional options and selects their dispatcher for mixed requests.
func (o *evaluationOptions) toolFlags(flags *flag.FlagSet) func(context.Context) error {
	tools := &evaluationTools{evaluationOptions: o}
	flags.StringVar(&tools.importCache, "import-hf-cache", "", "scan a HuggingFace dataset cache root, import every recognized benchmark, and publish the active catalog")
	flags.BoolVar(&tools.listSuites, "list-derived-suites", false, "compile the store's benchmark catalog into suites and list their descriptors")
	flags.StringVar(&tools.declareDomains, "declare-domain", "", "comma-separated eval domains to declare for the positional model path (e.g. dna)")
	flags.StringVar(&tools.declareReferences, "declare-references", "", "JSON spec of published or externally measured reference scores per model location ({declarations:[{model, references:[{suite, metric, value, protocol, source}]}]})")
	flags.StringVar(&tools.importDNA, "import-dna-corpus", "", "import a bounded slice of every parquet subset under this corpus root and merge the entries into the active benchmark catalog")
	flags.IntVar(&tools.dnaLimit, "dna-limit", 16, "sequences imported per corpus subset for -import-dna-corpus")
	flags.StringVar(&tools.promptCases, "read-prompts", "", "print, as JSON, each multiple-choice case of this file as the model file -model-path names is given it, read from that file's chat template and vocabulary without loading the model: under -protocol chat-template the question as one user turn with the answer opened, and the tokens a generation starts from; else the prompt's tokens and each candidate's continuation, as raw completion scores them; a case that is a bare sequence, as a sequence-scoring suite holds, is read whole after the prefix the vocabulary declares")
	flags.StringVar(&tools.exportPath, "replay-exports", "", "print offline counts and token boundaries for a request naming four pinned M6 manifests, a template and a tokenizer, without training")
	flags.StringVar(&tools.checkBookStudio, "check-bookstudio", "", "check a compiled BookStudio screenplay, project file or stored replay evidence ID before rendering")
	flags.BoolVar(&tools.recordBookStudio, "record-bookstudio", false, "with -replay-bookstudio, archive project lineage and the full timeline audit in OvergoDB without promoting the release")
	flags.StringVar(&tools.bookStudioRelease, "replay-bookstudio", "", "read a stored replay evidence ID, or decode the release under -reference-render pinned by manifest SHA-256")
	flags.StringVar(&tools.subtitleBookStudio, "subtitle-bookstudio", "", "write cinema SRT to stdout from the screenplay and cut audit under -reference-render, pinned by manifest SHA-256")
	flags.StringVar(&tools.spliceBookStudio, "splice-bookstudio", "", "replace frames [in,out) of -reference-render with the full take or window in -media, keeping source audio in a new -media-out MP4")
	flags.StringVar(&tools.probeProjection, "probe-projection", "", "with -model-path, read a positive text projection for one JSON request and optional edit, printing its tensors and completed PNG")
	flags.BoolVar(&tools.workerPresence, "worker-presence", false, "calibrate on twelve spent repairs once and export the receipt (append original for the first spent set, and output or tests to widen what the judge shows the worker); fresh freezes the 24 fresh repairs and prints them, fresh1 or fresh2 with tests scores a frozen stage")
	flags.StringVar(&tools.repairs, "repair-panel", "", "freeze chronological repair waves through this full history commit from local gate records without invoking any model")
	flags.StringVar(&tools.replayRepairs, "replay-repairs", "", "reconstruct a frozen repair panel from its evidence ID and immutable history")
	flags.StringVar(&tools.admitArms, "admit-research", "", "screen the research arms a declaration file names against the store on the host, recording each as admitted, pending or denied; it runs no model")

	flags.StringVar(&tools.shuffleSources, "shuffle-sources", "", "write this description-matching suite to -suite-out with each case asking about the next case's media, its question, candidates and answer kept: the shuffled-source control of a composite's promotion")
	flags.StringVar(&tools.captionClips, "build-caption-matching", "", "write the video caption-matching suite of the clips in this directory to -suite-out: each case asks which of four captions describes a clip")
	flags.StringVar(&tools.captionSource, "captions", "", "with -build-caption-matching: the caption file; empty takes the one the clip directory holds")
	flags.IntVar(&tools.captionCases, "cases", defaultCaptionCases, "with -build-caption-matching: clips the suite asks about")
	flags.Uint64Var(&tools.captionSeed, "seed", defaultCaptionSeed, "with -build-caption-matching: the seed that picks the clips and the distractors")
	flags.StringVar(&tools.framesOut, "frames-out", "", "with -build-caption-matching: cut each case's clip to its middle frame in this directory and ask for a description of the frame, for a model that reads one image and describes it")
	flags.StringVar(&tools.speechParquet, "build-speech-round-trip", "", "write the speech round-trip suite of this LibriSpeech parquet file's transcripts to -suite-out: -cases of them, read aloud and judged by the recognizer -judge names")
	flags.StringVar(&tools.transcriptionParquet, "build-transcription", "", "write the transcription resource manifest of this LibriSpeech parquet file's recordings to -suite-out, its suite beside it: the recordings of the -cases texts -build-speech-round-trip picks by the same -seed, counted as that suite is, for -transcription-resource-manifest to run with the recognizer -model-path names")
	flags.StringVar(&tools.speechJudge, "judge", "", "with -build-speech-round-trip, -render-tifa or -render-vidgen: the model that judges, a speech recognizer directory that listens or a vision-language model file that looks")
	flags.StringVar(&tools.h3Image, "render-h3", "", "draw a MiniMax-H3-Image still at BookStudio settings, with up to six ordered -ref-image PNGs")
	flags.StringVar(&tools.h3Image, "condition-ref2va", "", "export MiniMax H3 Ref2VA conditioning for -sample-ref2va: 32B prompt states with up to nine ordered -ref-image PNGs and up to three -ref-audio waveforms as the latents the transformer pins, or -render-set width=960,height=544,audio=0 (0-3 audio labels without waveforms)")
	flags.StringVar(&tools.h3Image, "render-ref2va", "", "draw BookStudio's two-pass MiniMax H3 Ref2VA shot for this prompt from -model-path fileset into -media-out new directory: -condition-ref2va's references, -seed N and -render-set width=960,height=544,frames=22,refine_width=1344,refine_height=768")
	flags.StringVar(&tools.ref2vaSample, "sample-ref2va", "", "sample one MiniMax H3 Ref2VA pass from this condition file with -model-path transformer.safetensors -render-set width=960,height=544,frames=22,steps=8[,denoise=0.45] -seed N -media-out new.safetensors [-init-image clip.safetensors]")
	flags.StringVar(&tools.ref2vaDecode, "decode-ref2va", "", "decode an H3 audio/video latent to an MP4 with the two VAEs under -model-path fileset -media-out new.mp4 [-init-image clip.safetensors whose audio is decoded in its place]")
	flags.StringVar(&tools.ref2vaUpscale, "upscale-ref2va", "", "resize an H3 audio/video latent with -model-path upscaler.safetensors -render-set width=1344,height=768 -media-out new.safetensors")
	flags.StringVar(&tools.fluxDev, "render-flux-dev", "", "draw BookStudio Krea-dev (1024x1024) or Kontext-dev with one -ref-image (768x1024)")
	flags.StringVar(&tools.zImage, "render-z-image", "", "draw this prompt with the native Z-Image Turbo candidate at -model-path into -media-out, or check a saved -reference-render")
	flags.BoolVar(&tools.bookStudioZ, "bookstudio-z", false, "with -render-z-image, use BookStudio's mixed Qwen3 and Euler/simple schedule, default 1344x768")
	flags.BoolVar(&tools.flowSage, "flow-sage", false, "use the separate SageAttention candidate for -render-klein, -render-flux-dev or -render-z-image")
	flags.StringVar(&tools.initImage, "init-image", "", "with -render-z-image, start from one prepared Fantasi PNG at strength 0.7; with -sample-ref2va, refine this audio/video latent; with -decode-ref2va, decode this latent's audio")
	addReference := func(path string) error {
		tools.refImages = append(tools.refImages, path)
		return nil
	}
	flags.Func("ref-image", "supply a prepared reference PNG in order", addReference)
	flags.Func("ref-audio", "with -condition-ref2va, supply a 32 kHz reference WAV or FLAC in order", func(path string) error {
		tools.refAudio = append(tools.refAudio, path)
		return nil
	})
	flags.Func("from", "with -render-klein, prepare one to four ordered PNGs at Fantasi dimensions", addReference)
	flags.StringVar(&tools.klein, "render-klein", "", "draw this prompt with the native Klein candidate at -model-path into -media-out, or check a saved -reference-render without drawing")
	flags.StringVar(&tools.tifaQuestions, "render-tifa", "", "draw a picture of each of -cases TIFA captions with the image model -model-path names, and write the suite that asks the judge about them to -suite-out, the pictures to -media-out: the argument is TIFA's question-answer file")
	flags.BoolVar(&tools.auditPower, "audit-power", false, "report scorecard power and confirmed sealed family counts without opening an audit")
	flags.StringVar(&tools.auditTask, "audit-task", "", "with -audit-power, check this task's sealed supply for -cases independent families")
	flags.Float64Var(&tools.auditEffect, "audit-effect", 0, "predeclared excess probability of a strict paired win above 0.5")
	flags.StringVar(&tools.heldoutTIFA, "heldout-tifa", "", "with -render-tifa, prepare prints the sample identity and coverage. Pass its selection ID and -audit-effect for a fresh draw. klein-power reports the quality limit for -cases families without selecting or drawing them")
	flags.StringVar(&tools.weightPanel, "weight-panel", "", "with -render-tifa and -heldout-tifa <selection>, freeze separate depth and retention requests for this assembled weight package without rendering")
	flags.StringVar(&tools.development, "moss-development", "", "check the pinned TIFA file and write the native development panel to -suite-out. With -model-path, -media-out and -judge, draw the matched pairs and write their question suite instead. With -model-path, -reference-render and -reference-evaluation, verify the answers against the draws and publish the native receipt")
	flags.StringVar(&tools.vidgenCaptions, "render-vidgen", "", "draw a clip of each of -cases VidGen captions with the video model -model-path names, and write the suite that asks the judge which of four captions each shows to -suite-out, the clips to -media-out: the argument is VidGen's caption file")
	flags.StringVar(&tools.editClips, "render-edits", "", "change each of -cases captioned clips of this directory with the video editor -model-path names, by an instruction from a fixed list, and write the suite that asks the judge one question about each edited clip, whether it shows what it showed with the change made, to -suite-out, the edited clips to -media-out; -captions names the caption file")
	flags.BoolVar(&tools.editOneThing, "one-thing", false, "with -render-edits: tell the editor to change the colour of one worn thing each clip's caption names, and nothing else, where the fixed list changes the whole clip; a clip whose caption names no such thing is passed over")
	flags.BoolVar(&tools.drawnText, "render-drawn-text", false, "draw an infographic from each of -cases briefs of a fixed list with the image model -model-path names, each asked to hold a title, three lines with a figure and a line of small print, and write the suite that asks the judge which of four texts each picture holds to -suite-out, the pictures to -media-out")
	flags.StringVar(&tools.renderPreset, "render-preset", "", "with -render-tifa, -render-drawn-text or -render-vidgen: the preset of the model's profile to draw with, none for its reference (the authors' recipe); its media go into a directory of their own")
	flags.StringVar(&tools.renderNegative, "render-negative", "", "with -render-preset: the negative prompt each request of the preset's arm asks with, beside a preset that guides away from one (NAG); a reading pairs its draws with the reference's alike but the preset and it")
	flags.StringVar(&tools.renderSet, "render-set", "", "with -render-tifa, -render-drawn-text or -render-vidgen: comma-separated name=number settings that replace fields of the request the model's verification ran, such as width=416,height=240")
	flags.StringVar(&tools.mediaOut, "media-out", "", "with -render-tifa, -render-vidgen, -build-scene-retrieval or -build-judge-calibration: the directory the pictures, clips or frames are written to, with the render manifest of a generator or the judge's calibration suites")
	flags.StringVar(&tools.suiteOut, "suite-out", "", "with a -build- flag or -replay-bridges: the suite or report file to write")

	flags.StringVar(&tools.admitPreset, "admit-preset", "", "a preset's render directory, read against -reference-render, its model's reference, on their judged evaluations -preset-evaluation and -reference-evaluation, at the size a person asks for from the page of the model -model-path: prints whether the preset is admitted")
	flags.StringVar(&tools.referenceRender, "reference-render", "", "with -admit-preset: the render directory of the model's reference. With -heldout-tifa: reuse these pictures and permute choices without rendering")
	flags.StringVar(&tools.presetEvaluation, "preset-evaluation", "", "with -admit-preset: the judged evaluation record of the preset's suite")
	flags.StringVar(&tools.referenceEvaluation, "reference-evaluation", "", "with -admit-preset: the judged evaluation record of the reference's suite")
	flags.StringVar(&tools.pairwisePreset, "pairwise-preset", "", "a preset's picture render directory, read pairwise against -reference-render: with -media-out and -suite-out, each request both drew is set side by side in each order and the suite asks which picture better shows its prompt, for the judge to answer as itself (a manifest naming the judge with its projector over -media-out); with -pairwise-evaluation, the judged record of that suite is read as the preset's verdict")
	flags.StringVar(&tools.pairwiseEvaluation, "pairwise-evaluation", "", "with -pairwise-preset: the judged evaluation record of the pairwise suite")
	flags.StringVar(&tools.judgeCalibration, "build-judge-calibration", "", "the judge's model file: each suite of the data root a judge is calibrated on (evaluation.JudgeCalibrations), the one a suite names as its judge or a second judge beside it, has its outputs written again unchanged, blurred, noised, frozen (a clip) and swapped for another prompt's, with the suites that ask every version its own questions and the fidelity questions, or that set a render's pictures beside each version of themselves pairwise, to -media-out (the data root's scratch, removed after, when none is named); with -projector the judge answers each suite as itself on -device, and each version's reading against the unchanged outputs is recorded with the judged share on the judge's projection row")
	flags.BoolVar(&tools.upscaleReading, "read-upscale-levels", false, "read every upscaling level of RTX Video Super Resolution at two and four times, and its denoise and deblur at every strength, on VidGen source clips with a ground truth by VMAF and PSNR on -device, and write the reading into the data root beside the record of the runtime it reads, the reading the level an upscale naming none runs at is read from (latentvideo.UpscaleReadingPath)")
	flags.StringVar(&tools.judgeProjector, "projector", "", "with -build-judge-calibration: the judge's projector file, which its active projection recipe binds")
	flags.StringVar(&tools.readingRoom, "reading-room", "", "a reference's judged evaluation record: print, as JSON, the room a reading against it has, read from its own answers before any arm is drawn: the media it answers a question wrong about, the best tail a gain could show and the fewest media a preset must turn right (evaluation.ReadingRoom)")
	flags.StringVar(&tools.readText, "read-text", "", "read the text of each picture of this directory with the OCR model -reader names through its projector -reader-projector on -device, and print each reading, row by row with its box and the reader's model, recipe and projection, as a line of JSON")
	flags.StringVar(&tools.readSuitePath, "read-suite", "", "read each picture of this drawn-text suite, from -media, with the OCR model -reader names, and write the suite with its readings to -suite-out: a judged reading of the suite records the share of the characters each picture was asked to hold that the reader read back")
	flags.StringVar(&tools.readerModel, "reader", "", "with -read-text or -read-suite: the OCR model file, Unlimited-OCR; with -render-drawn-text, the pictures drawn are read with it as -read-suite reads them")
	flags.StringVar(&tools.readerProjector, "reader-projector", "", "with -reader: the OCR model's projector file")
	flags.StringVar(&tools.motionSuite, "frame-similarity", "", "measure how the clips of this suite move and write it with their motion to -suite-out: each clip in -media is read at 16 frames a second and each frame embedded with the image encoder -encoder names on -device, and the source clip each case describes is read from -sources by its name where one is there; a judged reading of the suite records the clips' mean and lowest similarity of a frame to the next and the share whose lowest falls below their source's")
	flags.StringVar(&tools.motionMedia, "media", "", "with -frame-similarity or -read-suite: the directory the suite's clips or pictures are in")
	flags.StringVar(&tools.motionSources, "sources", "", "with -frame-similarity: the directory of the source clips the suite's cases describe, each named by the caption or clip it is")
	flags.StringVar(&tools.screenCandidate, "screen", "", "screen a candidate path's render directory against the reference path's, -reference, at the same prompts and seeds: each output is embedded with the image encoder -encoder names on -device, and the cases where the candidate lies farther from the reference than the reference path's output at another seed of the prompt, -reseeded, are printed with their counts: a diagnostic, which refuses no candidate")
	flags.StringVar(&tools.screenReference, "reference", "", "with -screen: the reference path's render directory")
	flags.StringVar(&tools.screenReseeded, "reseeded", "", "with -screen: the reference path's render directory at another seed of each prompt")
	flags.StringVar(&tools.screenEncoder, "encoder", "", "with -screen or -frame-similarity: the image encoder's directory, webssl-dino300m; with -render-vidgen or -render-edits, the clips drawn are measured with it as -frame-similarity measures them, against their source clips")
	flags.StringVar(&tools.readingsPath, "readings", "", "run the preset-readings campaign this file declares (guidance-ops/preset-readings): each model's reference and each preset drawn at a person's size, judged once, and each preset read against the reference, every step a process of this build; its records, verdicts and logs go to the campaign's out directory, from which a run again resumes")

	flags.StringVar(&tools.matchingClips, "build-media-matching", "", "write the matching suites of the clips in this directory that ask about a picture, about two pictures in order, and about a picture with a recording of the LibriSpeech file -recordings names, to image-, images- and mixed-suite.json of the directory -media-out names, their frames and recordings beside them: -cases of each, picked by -seed")
	flags.StringVar(&tools.matchingRecordings, "recordings", "", "with -build-media-matching: the LibriSpeech test-clean parquet file the recordings come from")
	flags.StringVar(&tools.sceneClips, "build-scene-retrieval", "", "write the scene-retrieval suite of the clips in this directory to -suite-out, the frames to -media-out: a frame of every clip with a sibling scene of its source video, and of -distractors clips with none")
	flags.IntVar(&tools.sceneDistractors, "distractors", defaultSceneDistractors, "with -build-scene-retrieval: clips of a source video with no other scene to add to the gallery")
	flags.StringVar(&tools.reconstructionClips, "build-reconstruction", "", "write the reconstruction suite of the clips in this directory to -suite-out: -cases clips, picked by -seed and bound to the digest of their files, each cut to -frames frames for an autoencoder to take into its latent and give back")
	flags.IntVar(&tools.reconstructionFrames, "frames", defaultReconstructionFrames, "with -build-reconstruction: frames of each clip the autoencoder is given; 1 is a picture")
	flags.IntVar(&tools.reconstructionWidth, "width", defaultReconstructionWidth, "with -build-reconstruction: the width each frame is cut to")
	flags.IntVar(&tools.reconstructionHeight, "height", defaultReconstructionHeight, "with -build-reconstruction: the height each frame is cut to")
	flags.BoolVar(&tools.reconstructionCrop, "crop", false, "with -build-reconstruction: keep each frame's proportions, scaling it until it covers -width by -height and taking its middle, rather than scaling it to that size as it is")
	flags.StringVar(&tools.speechVoice, "voice", defaultSpeechVoice, "with -build-speech-round-trip: the voice that reads")
	flags.StringVar(&tools.functionCalls, "build-function-calls", "", "write the function-call suite of the Berkeley Function-Calling Leaderboard's simple category held in this directory to -suite-out")
	flags.StringVar(&tools.seriesCSV, "build-series-forecast", "", "write the series-forecast suite of this ETT file's oil temperature to -suite-out: consecutive windows that show -context readings and ask for the -horizon after them")
	flags.IntVar(&tools.seriesContext, "context", defaultSeriesContext, "with -build-series-forecast: readings each window shows")
	flags.IntVar(&tools.seriesHorizon, "horizon", defaultSeriesHorizon, "with -build-series-forecast: readings each window asks for")
	flags.StringVar(&tools.passagesParquet, "build-passages", "", "write the held-out likelihood suite of this WikiText-2 test parquet file to -suite-out: passages evenly spaced through the split, each starting on a line and ending on a word")
	flags.StringVar(&tools.documentsParquet, "build-carried-documents", "", "write the carried-continuation suite of this WikiText-2 test parquet file to -suite-out: the start of every article long enough for a model to write four chunks into its memory and be asked, shown nothing, for the opening of the fifth")
	flags.StringVar(&tools.tabularParquet, "build-tabular-requests", "", "write the held-out classification requests of this credit-g parquet table to the directory -requests-out names: disjoint requests of context rows with their classes and query rows to answer; with -suite-out instead, the one suite that asks a tabular model for the class of each of those query rows")
	flags.StringVar(&tools.requestsOut, "requests-out", "", "with -build-tabular-requests: the directory the request files are written to")

	flags.StringVar(&tools.bridgePath, "replay-bridges", "", "replay paired development scores and charged attempts on a frozen control slice, writing the offline report to -suite-out")
	flags.StringVar(&tools.fitOut, "fit-out", "", "with -build-panel: write one private generation of the verified fit membership below this directory and bind it in the panel report")
	flags.StringVar(&tools.sealPath, "seal-panel", "", "derive an unpublished candidate split from the pinned text sources and exclusions in this JSON file, writing identities and counts to -suite-out")
	flags.StringVar(&tools.controlMembership, "context-membership", "", "with -seal-panel, write the matched lookup questions of this exact development membership to -suite-out")
	flags.StringVar(&tools.contextMeasure, "context-measure", "", "with -context-membership, write continuation, greedy, retrieval, recall or attribution controls for the same development questions. Attribution names the activations each answer rests on. Recall ranks whole answers with and without supplied facts. With -qualify-release, memory freezes the target at -model-path with the released donor")
	flags.BoolVar(&tools.releaseRetrieval, "release-retrieval", false, "with -seal-panel and -context-membership, measure native text and image retrieval against the exact judged development inputs without activation")
	flags.StringVar(&tools.qualifyRelease, "qualify-release", "", "check a mixed release request against its stored native and text runs, printing immutable proof IDs")
	flags.StringVar(&tools.memoryLayout, "memory-layout", "", "with -qualify-release, measure shared memory addresses on the current fit and development views using this layout JSON")
	flags.StringVar(&tools.memoryResults, "memory-results", "", "with -qualify-release, score the frozen memory profile and two evaluation IDs in this JSON file")
	flags.BoolVar(&tools.publishRelease, "publish-release", false, "with -qualify-release, atomically publish both qualified composition aliases")
	flags.StringVar(&tools.panelPath, "build-panel", "", "select a family sample or diversity panel from the development membership and frozen vectors or recorded source calls in a panel request JSON file, writing the selection to -suite-out")

	flags.StringVar(&tools.bindPilots, "bind-pilots", "", "with -qualify-release and -model-path, freeze the current handoff ID and local generator for composition")
	flags.StringVar(&tools.pilotBaseline, "pilot-baseline", "", "with -bind-pilots, require the exact previously frozen profile ID")
	flags.StringVar(&tools.pilotDonor, "pilot-donor", "", "with -pilot-baseline, pair open prompts with the local donor's token sequences")
	flags.StringVar(&tools.solvePilots, "solve-pilots", "", "with -pilot-donor, freeze the control pool on the host from the recorded pair of conditioning captures")
	flags.StringVar(&tools.valuePilots, "pilot-values", "", "with -pilot-donor, measure native and donor value reconstruction on the host from a frozen pool input ID")
	flags.StringVar(&tools.conditionPilots, "condition-pilots", "", "with -pilot-donor, prepare complete development matrices from the frozen pool input ID")
	flags.StringVar(&tools.replayTemplate, "replay-pilot-calibration", "", "with -pilot-donor, replay a calibration result from its stored draws and answers without a live judge")
	flags.StringVar(&tools.templatePilots, "prepare-pilot-calibration", "", "with -pilot-donor, prepare controls from a search, match donors from a calibration or cross frozen keys from a repeated panel result")
	flags.StringVar(&tools.drawTemplate, "draw-pilot-calibration", "", "with -pilot-donor, draw a prepared calibration receipt on the original development requests")
	flags.StringVar(&tools.judgeTemplate, "judge-pilot-calibration", "", "with -pilot-donor, -judge and -projector, judge the recorded calibration draws")
	flags.StringVar(&tools.calibratePilots, "calibrate-pilots", "", "with -pilot-donor, recheck all development matrices and freeze the native fallback if no bridge qualified")
	flags.StringVar(&tools.packagePilots, "package-pilots", "", "with -pilot-donor, verify and assemble the complete control adapter from a frozen weight fit receipt")
	flags.StringVar(&tools.replayWeights, "replay-weights", "", "with -check-weight-inputs, replay a weight judgment receipt on the host")
	flags.StringVar(&tools.weightInputs, "check-weight-inputs", "", "with -pilot-baseline, verify a frozen adapter package, its parent and depth estimator on the native layout without rendering")
	flags.StringVar(&tools.compilePilots, "compile-pilots", "", "with -pilot-donor, compile the local control teacher's attention patch from a development probe receipt")
	flags.StringVar(&tools.judgePilots, "judge-pilots", "", "with -pilot-donor and -search-pilots, the recorded development draws whose judgments are replayed")
	flags.StringVar(&tools.searchPilots, "search-pilots", "", "with -judge-pilots, replay the recorded judgments on the host and freeze both search choices")
	flags.StringVar(&tools.comparePilots, "compare-pilots", "", "with -pilot-donor, bind fresh paired comparison inputs to a frozen search receipt")
	flags.StringVar(&tools.replayComparison, "replay-comparison", "", "with -pilot-donor, rebuild the comparison receipt from immutable draws and judgments without loading either model")
	return tools.evaluate
}

// evaluate dispatches offline requests before resolving the local store.
func (o *evaluationTools) evaluate(ctx context.Context) error {
	given := clioptions.ExplicitOverrides(flag.CommandLine)
	if given.Has("upscale-ref2va") {
		if len(given) != 4 || flag.NArg() != 0 || o.ref2vaUpscale == "" || o.modelPath == "" || o.mediaOut == "" || !given.Has("render-set") {
			return errors.New("usage: evaluate -upscale-ref2va clip.safetensors -model-path upscaler.safetensors -media-out new.safetensors -render-set width=1344,height=768")
		}
		settings, err := parseSettings(o.renderSet)
		if err != nil {
			return err
		}
		w, h := settings["width"], settings["height"]
		if len(settings) != 2 || w != float64(int(w)) || h != float64(int(h)) {
			return errors.New("upscale-ref2va needs integer width and height")
		}
		return latentvideo.UpscaleRef2VA(ctx, o.modelPath, o.ref2vaUpscale, o.mediaOut, int(w), int(h))
	}
	if given.Has("sample-ref2va") {
		settings, err := parseSettings(o.renderSet)
		if err != nil {
			return err
		}
		// ComfyUI's BasicScheduler samples the whole schedule, denoise 1, where none is given.
		s := latentvideo.Ref2VASample{Condition: o.ref2vaSample, Start: o.initImage, Denoise: 1, Seed: int64(o.captionSeed)}
		options := len([]string{"sample-ref2va", "model-path", "media-out", "render-set", "seed"})
		if given.Has("init-image") {
			options++
		}
		for name, into := range map[string]*int{"width": &s.Width, "height": &s.Height, "frames": &s.Frames, "steps": &s.Steps} {
			*into = int(settings[name])
			if settings[name] != float64(*into) {
				return fmt.Errorf("sample-ref2va needs an integer %s", name)
			}
			delete(settings, name)
		}
		if denoise, ok := settings["denoise"]; ok {
			s.Denoise = denoise
			delete(settings, "denoise")
		}
		if len(given) != options || flag.NArg() != 0 || len(settings) != 0 || o.ref2vaSample == "" || o.modelPath == "" || o.mediaOut == "" || !given.Has("render-set") || !given.Has("seed") || s.Seed < 0 {
			return errors.New("usage: evaluate -sample-ref2va condition.safetensors -model-path transformer.safetensors -media-out new.safetensors -render-set width=960,height=544,frames=22,steps=8[,denoise=0.45] -seed N [-init-image clip.safetensors]")
		}
		return latentvideo.SampleRef2VA(ctx, o.modelPath, o.mediaOut, s)
	}
	if given.Has("decode-ref2va") {
		options := len([]string{"decode-ref2va", "model-path", "media-out"})
		if given.Has("init-image") {
			options++
		}
		if len(given) != options || flag.NArg() != 0 || o.ref2vaDecode == "" || o.modelPath == "" || o.mediaOut == "" {
			return errors.New("usage: evaluate -decode-ref2va clip.safetensors -model-path fileset -media-out new.mp4 [-init-image clip.safetensors]")
		}
		return latentvideo.DecodeRef2VA(ctx, o.modelPath, o.ref2vaDecode, o.initImage, o.mediaOut)
	}
	if given.Has("subtitle-bookstudio") {
		if len(given) != 2 || !given.Has("reference-render") || flag.NArg() != 0 {
			return errors.New("usage: evaluate -subtitle-bookstudio <manifest SHA-256> -reference-render <release directory>")
		}
		_, err := readBookStudio(ctx, o.referenceRender, o.subtitleBookStudio, os.Stdout)
		return err
	}
	if given.Has("splice-bookstudio") {
		if len(given) != 4 || flag.NArg() != 0 || o.referenceRender == "" || o.motionMedia == "" || o.mediaOut == "" {
			return errors.New("usage: evaluate -splice-bookstudio in:out -reference-render source.mp4 -media patch.mp4 -media-out new.mp4")
		}
		return spliceBookStudio(ctx, o.referenceRender, o.motionMedia, o.mediaOut, o.spliceBookStudio)
	}
	if given.Has("check-bookstudio") {
		if len(given) != 1 || flag.NArg() != 0 || o.checkBookStudio == "" {
			return errors.New("usage: evaluate -check-bookstudio <screenplay file, project file or replay evidence ID>")
		}
		var raw []byte
		var err error
		if strings.HasPrefix(o.checkBookStudio, "evidence:") {
			report, readErr := storedBookStudio(ctx, o.checkBookStudio)
			if readErr != nil {
				return readErr
			}
			raw = report.project
		} else {
			raw, err = artifact.ReadContentFile(o.checkBookStudio)
		}
		if err != nil {
			return err
		}
		issues, err := evaluation.CheckBookStudioScreenplay(raw)
		return errors.Join(err, clioptions.WriteJSON(os.Stdout, issues))
	}
	if given.Has("replay-bookstudio") && len(given) == 1 && flag.NArg() == 0 && strings.HasPrefix(o.bookStudioRelease, "evidence:") {
		report, err := storedBookStudio(ctx, o.bookStudioRelease)
		if err != nil {
			return err
		}
		return clioptions.WriteJSON(os.Stdout, report)
	}
	if given.Has("replay-bookstudio") || given.Has("record-bookstudio") {
		count := 2
		if given.Has("record-bookstudio") {
			count++
		}
		if len(given) != count || !given.Has("replay-bookstudio") || !given.Has("reference-render") || flag.NArg() != 0 {
			return errors.New("usage: evaluate -replay-bookstudio <evidence ID> or -replay-bookstudio <manifest SHA-256> -reference-render <release directory> [-record-bookstudio]")
		}
		report, err := readBookStudio(ctx, o.referenceRender, o.bookStudioRelease, nil)
		if err != nil {
			return err
		}
		if o.recordBookStudio {
			return report.record(ctx)
		}
		return clioptions.WriteJSON(os.Stdout, report)
	}
	if given.Has("audit-power") || given.Has("audit-task") || given.Has("audit-effect") && !given.Has("heldout-tifa") {
		return o.audit(ctx, given)
	}
	if given.Has("heldout-tifa") || given.Has("weight-panel") {
		return runHeldoutImages(ctx, given, o.tifaQuestions, o.heldoutTIFA, o.captionCases, o.captionSeed, o.modelPath, o.speechJudge, o.mediaOut, o.suiteOut, o.weightPanel, o.referenceRender, o.auditEffect)
	}
	if given.Has("condition-ref2va") || given.Has("render-ref2va") || given.Has("render-h3") || given.Has("render-klein") || given.Has("render-z-image") || given.Has("render-flux-dev") || given.Has("init-image") || given.Has("ref-image") || given.Has("ref-audio") || given.Has("from") || given.Has("flow-sage") || given.Has("bookstudio-z") {
		return o.renderFlow(ctx, given)
	}
	if path := strings.TrimSpace(o.admitArms); path != "" {
		return o.admit(ctx, path)
	}
	if o.research != "" {
		if err := o.checkResearch(); err != nil {
			return err
		}
	}
	if o.workerPresence || o.repairs != "" || o.replayRepairs != "" {
		return o.repair(ctx)
	}
	if o.probeProjection != "" {
		return o.projection(ctx)
	}
	if o.exportPath != "" {
		return replayExports(ctx, o.exportPath)
	}

	roots, err := dataroot.Resolve()
	if err != nil {
		return err
	}
	return o.prepare(ctx, roots)
}

// evaluate runs manifest and catalog requests without constructing the offline tools.
func (o *evaluationOptions) evaluate(ctx context.Context) error {
	if o.research != "" {
		if err := o.checkResearch(); err != nil {
			return err
		}
	}
	roots, err := dataroot.Resolve()
	if err != nil {
		return err
	}
	return o.score(ctx, roots, o.benchmark)
}

// checkResearch checks that an admitted arm names its manifest.
func (o *evaluationOptions) checkResearch() error {
	if strings.TrimSpace(o.research) != "" && strings.TrimSpace(o.manifestPath) == "" {
		return errors.New("usage: evaluate -manifest manifest.json -research <admission id> -budget <a limit within the arm's ceiling>")
	}
	return nil
}

// admit checks the standalone research declaration.
func (o *evaluationTools) admit(ctx context.Context, path string) error {
	if flag.NFlag() != 1 || flag.NArg() != 0 {
		return errors.New("usage: evaluate -admit-research <declaration.json>")
	}
	roots, err := dataroot.Resolve()
	if err != nil {
		return err
	}
	return admitResearch(ctx, roots.Store, path)
}

// repair checks a repair panel request.
func (o *evaluationTools) repair(ctx context.Context) error {
	if o.workerPresence {
		// The first spent set and an information level are each named at most once.
		original, shows, misused := false, "", flag.NFlag() != 2 || o.budget <= 0
		if !misused && slices.Equal(flag.Args(), []string{"fresh"}) {
			return freezeFreshRepairs(ctx, o.budget)
		}
		if !misused && slices.Equal(flag.Args(), []string{"panel"}) {
			return freezePanel(ctx, o.budget)
		}
		if !misused && slices.Equal(flag.Args(), []string{"panel2"}) {
			return sealPanel(ctx, o.budget)
		}
		if !misused && slices.Equal(flag.Args(), []string{"scope"}) {
			return readScopes(ctx)
		}
		if !misused && slices.Equal(flag.Args(), []string{"lessons"}) {
			return distillLessons(ctx)
		}
		if !misused && slices.Equal(flag.Args(), []string{"reach"}) {
			return readReach(ctx)
		}
		fresh, forfeit, search, scoped := 0, false, false, ""
		for _, arg := range flag.Args() {
			_, level := presenceInformation[arg]
			switch {
			case arg == "original" && !original:
				original = true
			case (arg == "fresh1" || arg == "fresh2") && fresh == 0:
				fresh = int(arg[len(arg)-1] - '0')
			case arg == "forfeit" && !forfeit:
				forfeit = true
			case arg == "search" && !search:
				search = true
			case (arg == "scoped" || arg == "named") && scoped == "":
				scoped = arg
			case level && shows == "":
				shows = arg
			default:
				misused = true
			}
		}
		if misused {
			return errors.New("usage: evaluate -worker-presence -budget 3m [original] [output|tests] | fresh | panel | panel2 | scope | reach | lessons | fresh1 tests | fresh2 tests | search tests | scoped tests | named tests (per task); forfeit charges a dead run's attempt as interrupted")
		}
		return workerPresence(ctx, o.budget, original, fresh, search, scoped, shows, forfeit, func() (context.Context, context.CancelFunc) {
			return clioptions.Limited(ctx, o.budget, errors.New("worker attempt exhausted its budget"))
		})
	}
	if flag.NFlag() != 1 || flag.NArg() != 0 {
		return errors.New("usage: evaluate -repair-panel <commit> | -replay-repairs <evidence>")
	}
	return repairPanel(ctx, o.repairs, o.replayRepairs)
}

// projection runs a single projection probe.
func (o *evaluationTools) projection(ctx context.Context) error {
	if o.modelPath == "" || flag.NFlag() != 2 || flag.NArg() != 0 {
		return errors.New("evaluate: use -probe-projection with -model-path alone")
	}
	return drawProjectionProbe(ctx, o.modelPath, o.probeProjection)
}

// prepare routes frozen controls, releases and development panels.
func (o *evaluationTools) prepare(ctx context.Context, roots dataroot.Roots) error {
	if o.weightInputs != "" || o.replayWeights != "" {
		return o.weights(ctx, roots)
	}
	operation := o.replayTemplate != "" || o.templatePilots != "" || o.drawTemplate != "" || o.judgeTemplate != "" || o.packagePilots != "" || o.compilePilots != "" || o.calibratePilots != "" || o.solvePilots != "" || o.valuePilots != "" || o.conditionPilots != "" || o.judgePilots != "" || o.comparePilots != "" || o.replayComparison != ""
	if o.bindPilots != "" || o.pilotBaseline != "" || o.pilotDonor != "" || operation || o.searchPilots != "" {
		return o.pilots(ctx, roots, operation)
	}
	if o.contextMeasure == "memory" {
		return o.memoryControls(ctx, roots)
	}
	if o.memoryLayout != "" || o.memoryResults != "" {
		return o.memory(ctx, roots)
	}
	if o.qualifyRelease != "" || o.publishRelease {
		return o.release(ctx, roots)
	}
	if o.releaseRetrieval {
		return o.retrieval(ctx, roots)
	}
	if o.development != "" {
		return o.moss(ctx, roots)
	}
	if o.sealPath != "" || o.panelPath != "" || o.bridgePath != "" || o.fitOut != "" || o.controlMembership != "" || o.contextMeasure != "" {
		return writeDevelopmentReport(ctx, roots.Store, o.sealPath, o.panelPath, o.bridgePath, o.suiteOut, o.fitOut, o.controlMembership, o.contextMeasure)
	}
	return o.score(ctx, roots, o.visual)
}

// weights checks the inputs of a frozen weight package.
func (o *evaluationTools) weights(ctx context.Context, roots dataroot.Roots) error {
	count := 5
	if o.replayWeights != "" {
		count++
	}
	if o.weightInputs == "" || o.qualifyRelease == "" || o.modelPath == "" || o.bindPilots == "" || o.pilotBaseline == "" || flag.NArg() != 0 || flag.NFlag() != count {
		return errors.New("usage: evaluate -qualify-release <request.json> -bind-pilots <handoff id> -model-path <native> -pilot-baseline <profile id> -check-weight-inputs <package id> [-replay-weights <receipt id>]")
	}
	options := pilotOptions{bind: o.bindPilots, model: o.modelPath, baseline: o.pilotBaseline, weightInputs: o.weightInputs}
	if o.replayWeights != "" {
		var err error
		options.weightReceipt, err = artifact.ParseID(o.replayWeights)
		if err != nil || options.weightReceipt.Kind() != artifact.KindEvidence {
			return errors.Join(err, errors.New("evaluate: expected a weight judgment receipt"))
		}
	}
	return qualifyReleaseRequest(ctx, roots, o.qualifyRelease, false, options)
}

// pilots checks that a pilot operation names its prerequisites.
func (o *evaluationTools) pilots(ctx context.Context, roots dataroot.Roots, operation bool) error {
	count := 3
	if o.pilotBaseline != "" {
		count++
		if o.pilotDonor != "" {
			count++
			if operation {
				count++
			}
		}
	}
	if o.searchPilots != "" {
		if o.judgePilots == "" || o.speechJudge != "" || o.judgeProjector != "" {
			return errors.New("usage: -search-pilots requires -judge-pilots without a live judge or projector")
		}
		count++
	} else if o.judgePilots != "" {
		return errors.New("usage: -judge-pilots names the recorded draws -search-pilots reads")
	} else if o.judgeTemplate != "" {
		if o.speechJudge == "" || o.judgeProjector == "" {
			return errors.New("usage: judging a calibration requires -judge and -projector")
		}
		count += 2
	}
	if o.qualifyRelease == "" || o.modelPath == "" || o.bindPilots == "" || flag.NArg() != 0 || flag.NFlag() != count {
		return errors.New("usage: evaluate -qualify-release <request.json> -bind-pilots <handoff id> -model-path <native> [-pilot-baseline <profile id> [-pilot-donor <directory> [-solve-pilots <capture.json> | -pilot-values <pool input id> | -condition-pilots <pool input id> | -replay-pilot-calibration <result receipt> | -prepare-pilot-calibration <search, calibration or repeated panel receipt> | -draw-pilot-calibration <calibration receipt> | -judge-pilot-calibration <draws.json> -judge <model> -projector <file> | -calibrate-pilots <search receipt> | -compile-pilots <probe receipt> | -package-pilots <fit receipt> | -judge-pilots <draws.json> -search-pilots <judgments.json> | -compare-pilots <search receipt> | -replay-comparison <comparison receipt>]]]")
	}
	return qualifyReleaseRequest(ctx, roots, o.qualifyRelease, false, pilotOptions{
		bind: o.bindPilots, model: o.modelPath, baseline: o.pilotBaseline, donor: o.pilotDonor,
		solve: o.solvePilots, condition: o.conditionPilots, panel: o.judgePilots,
		judge: o.speechJudge, projector: o.judgeProjector, search: o.searchPilots, compare: o.comparePilots,
		replayComparison: o.replayComparison,
		replayTemplate:   o.replayTemplate, template: o.templatePilots, drawTemplate: o.drawTemplate, judgeTemplate: o.judgeTemplate,
		values: o.valuePilots, calibrate: o.calibratePilots, compile: o.compilePilots, pack: o.packagePilots,
	})
}

// memoryControls checks the target for memory controls.
func (o *evaluationTools) memoryControls(ctx context.Context, roots dataroot.Roots) error {
	if o.qualifyRelease == "" || o.modelPath == "" || flag.NArg() != 0 || flag.NFlag() != 3 {
		return errors.New("usage: evaluate -qualify-release <request.json> -context-measure memory -model-path <target>")
	}
	return qualifyReleaseRequest(ctx, roots, o.qualifyRelease, false, pilotOptions{memoryControls: true, model: o.modelPath})
}

// memory selects one memory layout or result.
func (o *evaluationTools) memory(ctx context.Context, roots dataroot.Roots) error {
	if o.qualifyRelease == "" || flag.NArg() != 0 || flag.NFlag() != 2 {
		return errors.New("usage: evaluate -qualify-release <request.json> (-memory-layout <layout.json> | -memory-results <records.json>)")
	}
	return qualifyReleaseRequest(ctx, roots, o.qualifyRelease, false, pilotOptions{memory: o.memoryLayout, memoryResults: o.memoryResults})
}

// release qualifies or publishes a mixed release.
func (o *evaluationTools) release(ctx context.Context, roots dataroot.Roots) error {
	if o.qualifyRelease == "" || flag.NArg() != 0 || (!o.publishRelease && flag.NFlag() != 1) || (o.publishRelease && flag.NFlag() != 2) {
		return errors.New("usage: evaluate -qualify-release <request.json> [-publish-release]")
	}
	return qualifyReleaseRequest(ctx, roots, o.qualifyRelease, o.publishRelease, pilotOptions{})
}

// retrieval checks membership for native retrieval.
func (o *evaluationTools) retrieval(ctx context.Context, roots dataroot.Roots) error {
	if o.sealPath == "" || o.controlMembership == "" || flag.NFlag() != 3 || flag.NArg() != 0 {
		return errors.New("usage: evaluate -release-retrieval -seal-panel <sources.json> -context-membership <development id>")
	}
	return runReleaseRetrieval(ctx, roots, o.sealPath, o.controlMembership)
}

// moss records or draws the development panel.
func (o *evaluationTools) moss(ctx context.Context, roots dataroot.Roots) error {
	if o.referenceRender != "" && o.referenceEvaluation != "" && o.modelPath != "" && flag.NFlag() == 4 && flag.NArg() == 0 {
		return recordMOSSDevelopment(ctx, roots, o.development, o.modelPath, o.referenceRender, o.referenceEvaluation)
	}
	draw := o.modelPath != "" && o.mediaOut != "" && o.speechJudge != ""
	if o.suiteOut == "" || flag.NArg() != 0 || draw && flag.NFlag() != 5 || !draw && flag.NFlag() != 2 {
		return errors.New("usage: evaluate -moss-development <TIFA questions> -suite-out <output> [-model-path <native> -media-out <directory> -judge <model>]")
	}
	return writeMOSSDevelopment(ctx, roots, o.development, o.suiteOut, o.modelPath, o.mediaOut, o.speechJudge)
}

// score keeps profiling active for the whole selected request.
func (o *evaluationOptions) score(ctx context.Context, roots dataroot.Roots, next func(context.Context, dataroot.Roots) error) error {
	repository := roots.Store
	asked, err := evaluation.PromptingNamed(o.protocol)
	if err != nil {
		return err
	}
	analysisPath := cmp.Or(strings.TrimSpace(o.alignmentManifest), strings.TrimSpace(o.diarizationManifest))
	if path := analysisPath; path != "" {
		return o.analyzeSpeech(ctx, repository, path)
	}
	if err := transcriptionFlagsRefused(o.transcriptionManifest, o.transcriptionResourceManifest, o.cpuProfile); err != nil {
		return err
	}
	if o.cpuProfile != "" {
		profile, err := os.Create(o.cpuProfile)
		if err != nil {
			return err
		}
		defer profile.Close()
		if err := pprof.StartCPUProfile(profile); err != nil {
			return err
		}
		defer pprof.StopCPUProfile()
	}
	if path := strings.TrimSpace(o.transcriptionManifest); path != "" {
		return o.transcription(ctx, repository, path)
	}
	if cases := strings.TrimSpace(o.promptCases); cases != "" {
		return o.prompts(cases, asked == evaluation.PromptingReasoning, asked == evaluation.PromptingChatTemplate)
	}
	if path := strings.TrimSpace(o.transcriptionResourceManifest); path != "" {
		return o.transcriptionCorpus(ctx, repository, path)
	}
	return next(ctx, roots)
}

// analyzeSpeech runs one speech analysis within the requested budget.
func (o *evaluationOptions) analyzeSpeech(ctx context.Context, repository, path string) error {
	if flag.NArg() != 0 || o.worker || o.allModels || o.manifestPath != "" || o.transcriptionManifest != "" || o.transcriptionResourceManifest != "" || o.cpuProfile != "" || o.importCache != "" || o.listSuites || o.importDNA != "" || o.declareDomains != "" || o.declareReferences != "" {
		return errors.New("usage: evaluate -alignment-manifest or -diarization-manifest <manifest.json> [-budget <duration>]")
	}
	if o.alignmentManifest != "" && o.diarizationManifest != "" {
		return errors.New("evaluate: select one speech analysis manifest")
	}
	ctx, cancel := clioptions.Limited(ctx, o.budget, errors.New("speech analysis evaluation budget exhausted"))
	defer cancel()
	if o.diarizationManifest != "" {
		return evaluateDiarizationManifest(ctx, repository, path)
	}
	return evaluateAlignmentManifest(ctx, repository, path)
}

// transcription scores a stored transcription.
func (o *evaluationOptions) transcription(ctx context.Context, repository, path string) error {
	if flag.NArg() != 0 || o.worker || strings.TrimSpace(o.manifestPath) != "" || o.allModels {
		return errors.New("usage: evaluate -transcription-manifest <manifest.json>")
	}
	return evaluateTranscriptionManifest(ctx, repository, path)
}

// prompts prints the requested prompts.
func (o *evaluationOptions) prompts(cases string, reasoning, chat bool) error {
	if flag.NArg() != 0 || o.worker || o.allModels || strings.TrimSpace(o.modelPath) == "" || reasoning {
		return errors.New("usage: evaluate -read-prompts <cases.json> -model-path <model.gguf> [-protocol raw-completion|chat-template]")
	}
	return writePrompts(strings.TrimSpace(o.modelPath), cases, chat)
}

// transcriptionCorpus limits a native transcription to its budget.
func (o *evaluationOptions) transcriptionCorpus(ctx context.Context, repository, path string) error {
	if flag.NArg() != 0 || o.worker || strings.TrimSpace(o.manifestPath) != "" || o.allModels {
		return errors.New("usage: evaluate -transcription-resource-manifest <manifest.json> [-model-path <recognizer directory> for a manifest that names no model]")
	}
	ctx, cancel := clioptions.Limited(ctx, o.budget, errors.New("transcription evaluation budget exhausted"))
	defer cancel()
	return evaluateTranscriptionResourceManifest(ctx, repository, path, strings.TrimSpace(o.modelPath), o.device)
}

// visual routes screening, optical character recognition and clip suites.
func (o *evaluationTools) visual(ctx context.Context, roots dataroot.Roots) error {
	if candidate := strings.TrimSpace(o.screenCandidate); candidate != "" {
		return o.screen(ctx, candidate)
	}
	if suite := strings.TrimSpace(o.motionSuite); suite != "" {
		return o.motion(ctx, suite)
	}
	if pictures := strings.TrimSpace(o.readText); pictures != "" {
		return o.readPictures(ctx, roots.Store, pictures)
	}
	if suite := strings.TrimSpace(o.readSuitePath); suite != "" {
		return o.readSuite(ctx, roots.Store, suite)
	}
	if clips := strings.TrimSpace(o.matchingClips); clips != "" {
		return o.matchMedia(ctx, clips)
	}
	if clips := strings.TrimSpace(o.sceneClips); clips != "" {
		return o.scenes(ctx, clips)
	}
	if clips := strings.TrimSpace(o.reconstructionClips); clips != "" {
		return o.reconstruct(clips)
	}
	if clips := strings.TrimSpace(o.editClips); clips != "" {
		return o.edit(ctx, roots.Store, clips)
	}
	return o.presets(ctx, roots)
}

// screen compares a render to both reference seeds.
func (o *evaluationTools) screen(ctx context.Context, candidate string) error {
	reference, reseeded, encoder := strings.TrimSpace(o.screenReference), strings.TrimSpace(o.screenReseeded), strings.TrimSpace(o.screenEncoder)
	if flag.NArg() != 0 || reference == "" || reseeded == "" || encoder == "" {
		return errors.New("usage: evaluate -screen <candidate render directory> -reference <render directory> -reseeded <render directory> -encoder <image encoder directory> [-device N]")
	}
	return runScreen(ctx, encoder, o.device, candidate, reference, reseeded)
}

// motion measures motion from the selected clips.
func (o *evaluationTools) motion(ctx context.Context, suite string) error {
	clips, encoder, out := strings.TrimSpace(o.motionMedia), strings.TrimSpace(o.screenEncoder), strings.TrimSpace(o.suiteOut)
	if flag.NArg() != 0 || clips == "" || encoder == "" || out == "" {
		return errors.New("usage: evaluate -frame-similarity <suite.json> -media <clip directory> -encoder <image encoder directory> -suite-out <suite.json> [-sources <source clip directory>] [-device N]")
	}
	return writeMotion(ctx, suite, clips, strings.TrimSpace(o.motionSources), encoder, o.device, out)
}

// readPictures reads a directory of pictures.
func (o *evaluationTools) readPictures(ctx context.Context, repository, pictures string) error {
	model, projectorPath := strings.TrimSpace(o.readerModel), strings.TrimSpace(o.readerProjector)
	if flag.NArg() != 0 || model == "" || projectorPath == "" {
		return errors.New("usage: evaluate -read-text <picture directory> -reader <OCR model file> -reader-projector <projector file> [-device N]")
	}
	return writeReadings(ctx, repository, pictures, model, projectorPath, o.device)
}

// readSuite records readings for a drawn text suite.
func (o *evaluationTools) readSuite(ctx context.Context, repository, suite string) error {
	model, projectorPath, pictures, out := strings.TrimSpace(o.readerModel), strings.TrimSpace(o.readerProjector), strings.TrimSpace(o.motionMedia), strings.TrimSpace(o.suiteOut)
	if flag.NArg() != 0 || model == "" || projectorPath == "" || pictures == "" || out == "" {
		return errors.New("usage: evaluate -read-suite <suite.json> -media <picture directory> -reader <OCR model file> -reader-projector <projector file> -suite-out <suite.json> [-device N]")
	}
	return writeSuiteReadings(ctx, repository, suite, pictures, model, projectorPath, o.device, out)
}

// matchMedia pairs media with captions and recordings.
func (o *evaluationTools) matchMedia(ctx context.Context, clips string) error {
	if flag.NArg() != 0 || strings.TrimSpace(o.matchingRecordings) == "" || strings.TrimSpace(o.mediaOut) == "" {
		return errors.New("usage: evaluate -build-media-matching <clip directory> -recordings <LibriSpeech parquet> -media-out <directory> [-captions <file>] [-cases N] [-seed N]")
	}
	spec := evaluation.CaptionMatchingSpec{Clips: clips, Captions: cmp.Or(strings.TrimSpace(o.captionSource), filepath.Join(clips, captionFile)), Cases: o.captionCases, Seed: o.captionSeed}
	return writeMediaMatching(ctx, spec, strings.TrimSpace(o.matchingRecordings), strings.TrimSpace(o.mediaOut))
}

// scenes builds the scene retrieval suite.
func (o *evaluationTools) scenes(ctx context.Context, clips string) error {
	if flag.NArg() != 0 || strings.TrimSpace(o.suiteOut) == "" || strings.TrimSpace(o.mediaOut) == "" {
		return errors.New("usage: evaluate -build-scene-retrieval <clip directory> -media-out <frames directory> -suite-out <suite.json> [-distractors N] [-seed N]")
	}
	return writeSceneRetrieval(ctx, clips, strings.TrimSpace(o.mediaOut), strings.TrimSpace(o.suiteOut), o.sceneDistractors, o.captionSeed)
}

// reconstruct writes the clip reconstruction suite.
func (o *evaluationTools) reconstruct(clips string) error {
	if flag.NArg() != 0 || strings.TrimSpace(o.suiteOut) == "" {
		return errors.New("usage: evaluate -build-reconstruction <clip directory> -suite-out <suite.json> [-frames N] [-width N] [-height N] [-crop] [-cases N] [-seed N]")
	}
	return writeClipReconstruction(clips, strings.TrimSpace(o.suiteOut), o.captionCases, o.reconstructionFrames, o.reconstructionWidth, o.reconstructionHeight, o.reconstructionCrop, o.captionSeed)
}

// edit edits clips and optionally measures their motion.
func (o *evaluationTools) edit(ctx context.Context, repository, clips string) error {
	if flag.NArg() != 0 || strings.TrimSpace(o.suiteOut) == "" || strings.TrimSpace(o.mediaOut) == "" || strings.TrimSpace(o.speechJudge) == "" || strings.TrimSpace(o.modelPath) == "" {
		return errors.New("usage: evaluate -render-edits <clip directory> -model-path <editor directory> -judge <vision-language model> -media-out <directory> -suite-out <suite.json> [-one-thing] [-captions <file>] [-cases N] [-seed N]")
	}
	if err := writeVideoEdits(ctx, clips, strings.TrimSpace(o.captionSource), strings.TrimSpace(o.modelPath), repository, strings.TrimSpace(o.speechJudge), strings.TrimSpace(o.mediaOut), strings.TrimSpace(o.suiteOut), o.editOneThing, o.captionCases, o.captionSeed); err != nil || strings.TrimSpace(o.screenEncoder) == "" {
		return err
	}
	// An edited clip moves as the clip it edits does, read from the directory it was cut from.
	return writeMotion(ctx, strings.TrimSpace(o.suiteOut), strings.TrimSpace(o.mediaOut), clips, strings.TrimSpace(o.screenEncoder), o.device, strings.TrimSpace(o.suiteOut))
}

// presets routes preset readings and rendering.
func (o *evaluationTools) presets(ctx context.Context, roots dataroot.Roots) error {
	repository := roots.Store
	if path := strings.TrimSpace(o.readingsPath); path != "" {
		return o.readings(ctx, path)
	}
	if o.admitPreset != "" {
		return o.admitReading(ctx, repository)
	}
	if record := strings.TrimSpace(o.readingRoom); record != "" {
		return printReadingRoom(ctx, repository, record, os.Stdout)
	}
	if o.upscaleReading {
		return o.upscale(ctx, roots)
	}
	if judge := strings.TrimSpace(o.judgeCalibration); judge != "" {
		return o.calibrate(ctx, roots, judge)
	}
	if preset := strings.TrimSpace(o.pairwisePreset); preset != "" {
		return o.pairwise(ctx, repository, preset)
	}
	if o.drawnText {
		return o.drawText(ctx, repository)
	}
	if source := cmp.Or(strings.TrimSpace(o.tifaQuestions), strings.TrimSpace(o.vidgenCaptions)); source != "" {
		return o.render(ctx, repository, source)
	}
	return o.suites(ctx, repository)
}

// readings runs a campaign on the current executable.
func (o *evaluationTools) readings(ctx context.Context, path string) error {
	if flag.NArg() != 0 {
		return errors.New("usage: evaluate -readings <campaign.json>")
	}
	commit, err := runrecord.ExecutableCodeCommit(".")
	if err != nil {
		return err
	}
	executable, err := os.Executable()
	if err != nil {
		return err
	}
	return runReadings(ctx, path, processReadings(executable), commit, time.Now)
}

// admitReading checks a preset against its reference.
func (o *evaluationTools) admitReading(ctx context.Context, repository string) error {
	if strings.TrimSpace(o.referenceRender) == "" || strings.TrimSpace(o.presetEvaluation) == "" || strings.TrimSpace(o.referenceEvaluation) == "" || strings.TrimSpace(o.modelPath) == "" {
		return errors.New("usage: evaluate -admit-preset <preset render directory> -reference-render <directory> -preset-evaluation <record> -reference-evaluation <record> -model-path <generator directory>")
	}
	return admitPresetReading(ctx, repository, strings.TrimSpace(o.modelPath), strings.TrimSpace(o.referenceRender), strings.TrimSpace(o.admitPreset),
		strings.TrimSpace(o.referenceEvaluation), strings.TrimSpace(o.presetEvaluation), os.Stdout)
}

// upscale measures the device upscaling levels.
func (o *evaluationTools) upscale(ctx context.Context, roots dataroot.Roots) error {
	if flag.NArg() != 0 {
		return errors.New("usage: " + latentvideo.ReadUpscaleLevelsCommand + " [-device N]")
	}
	return readUpscaleLevels(ctx, roots, o.device)
}

// calibrate builds a judge calibration.
func (o *evaluationTools) calibrate(ctx context.Context, roots dataroot.Roots, judge string) error {
	if flag.NArg() != 0 || strings.TrimSpace(o.judgeProjector) == "" && strings.TrimSpace(o.mediaOut) == "" {
		return errors.New("usage: evaluate -build-judge-calibration <judge model file> -projector <projector file> [-media-out <directory>] [-device N], or -build-judge-calibration <judge model file> -media-out <directory>")
	}
	return calibrateJudge(ctx, roots, judge, strings.TrimSpace(o.judgeProjector), strings.TrimSpace(o.mediaOut), o.device)
}

// pairwise reads or creates a pairwise suite.
func (o *evaluationTools) pairwise(ctx context.Context, repository, preset string) error {
	if record := strings.TrimSpace(o.pairwiseEvaluation); record != "" {
		return readPairwiseVerdict(ctx, repository, preset, record, os.Stdout)
	}
	if strings.TrimSpace(o.referenceRender) == "" || strings.TrimSpace(o.mediaOut) == "" || strings.TrimSpace(o.suiteOut) == "" {
		return errors.New("usage: evaluate -pairwise-preset <preset render directory> -reference-render <directory> -media-out <directory> -suite-out <suite.json>, or -pairwise-preset <directory> -pairwise-evaluation <record>")
	}
	return writePairwise(strings.TrimSpace(o.referenceRender), preset, strings.TrimSpace(o.mediaOut), strings.TrimSpace(o.suiteOut))
}

// drawText renders drawn text and reads the result when requested.
func (o *evaluationTools) drawText(ctx context.Context, repository string) error {
	arm := renderArm{preset: strings.TrimSpace(o.renderPreset), negative: strings.TrimSpace(o.renderNegative)}
	if flag.NArg() != 0 || strings.TrimSpace(o.suiteOut) == "" || strings.TrimSpace(o.mediaOut) == "" || strings.TrimSpace(o.speechJudge) == "" || strings.TrimSpace(o.modelPath) == "" ||
		strings.TrimSpace(o.tifaQuestions) != "" || strings.TrimSpace(o.vidgenCaptions) != "" {
		return errors.New("usage: evaluate -render-drawn-text -model-path <generator directory> -judge <vision-language model> -media-out <directory> -suite-out <suite.json> [-render-set name=number,...] [-cases N] [-seed N]")
	}
	if err := writeDrawnText(ctx, strings.TrimSpace(o.modelPath), repository, strings.TrimSpace(o.speechJudge), strings.TrimSpace(o.mediaOut), strings.TrimSpace(o.suiteOut), strings.TrimSpace(o.renderSet), arm, o.captionCases, o.captionSeed); err != nil ||
		strings.TrimSpace(o.readerModel) == "" {
		return err
	}
	return writeSuiteReadings(ctx, repository, strings.TrimSpace(o.suiteOut), strings.TrimSpace(o.mediaOut), strings.TrimSpace(o.readerModel), strings.TrimSpace(o.readerProjector), o.device, strings.TrimSpace(o.suiteOut))
}

// render renders TIFA images or VidGen clips.
func (o *evaluationTools) render(ctx context.Context, repository, source string) error {
	arm := renderArm{preset: strings.TrimSpace(o.renderPreset), negative: strings.TrimSpace(o.renderNegative)}
	if flag.NArg() != 0 || strings.TrimSpace(o.suiteOut) == "" || strings.TrimSpace(o.mediaOut) == "" || strings.TrimSpace(o.speechJudge) == "" || strings.TrimSpace(o.modelPath) == "" ||
		strings.TrimSpace(o.tifaQuestions) != "" && strings.TrimSpace(o.vidgenCaptions) != "" {
		return errors.New("usage: evaluate -render-tifa <tifa_v1.0_question_answers.json> | -render-vidgen <VidGen_1M_video_caption.json> -model-path <generator directory> -judge <vision-language model> -media-out <directory> -suite-out <suite.json> [-render-set name=number,...] [-cases N] [-seed N]")
	}
	draw := writeTIFAImages
	if strings.TrimSpace(o.vidgenCaptions) != "" {
		draw = writeVidGenClips
	}
	if err := draw(ctx, source, strings.TrimSpace(o.modelPath), repository, strings.TrimSpace(o.speechJudge), strings.TrimSpace(o.mediaOut), strings.TrimSpace(o.suiteOut), strings.TrimSpace(o.renderSet), arm, o.captionCases, o.captionSeed); err != nil ||
		strings.TrimSpace(o.vidgenCaptions) == "" || strings.TrimSpace(o.screenEncoder) == "" {
		return err
	}
	// VidGen's source clips lie beside its caption file, each named by its caption's identity.
	return writeMotion(ctx, strings.TrimSpace(o.suiteOut), strings.TrimSpace(o.mediaOut), filepath.Dir(source), strings.TrimSpace(o.screenEncoder), o.device, strings.TrimSpace(o.suiteOut))
}

// suites builds data suites and imports catalog sources.
func (o *evaluationTools) suites(ctx context.Context, repository string) error {
	if parquet := strings.TrimSpace(o.transcriptionParquet); parquet != "" {
		if flag.NArg() != 0 || strings.TrimSpace(o.suiteOut) == "" {
			return errors.New("usage: evaluate -build-transcription <test.parquet> -suite-out <manifest.json> [-cases N] [-seed N]")
		}
		return writeTranscriptionCorpus(ctx, repository, parquet, strings.TrimSpace(o.suiteOut), o.captionCases, o.captionSeed)
	}
	if parquet := strings.TrimSpace(o.speechParquet); parquet != "" {
		if flag.NArg() != 0 || strings.TrimSpace(o.suiteOut) == "" || strings.TrimSpace(o.speechJudge) == "" {
			return errors.New("usage: evaluate -build-speech-round-trip <test.parquet> -judge <recognizer directory> -suite-out <suite.json> [-voice name] [-cases N] [-seed N]")
		}
		return writeSpeechRoundTrip(ctx, parquet, strings.TrimSpace(o.speechJudge), strings.TrimSpace(o.speechVoice), strings.TrimSpace(o.suiteOut), o.captionCases, o.captionSeed)
	}
	if csv := strings.TrimSpace(o.seriesCSV); csv != "" {
		if flag.NArg() != 0 || strings.TrimSpace(o.suiteOut) == "" {
			return errors.New("usage: evaluate -build-series-forecast <ETTh1.csv> -suite-out <suite.json> [-context N] [-horizon N]")
		}
		return writeSeriesForecast(csv, strings.TrimSpace(o.suiteOut), o.seriesContext, o.seriesHorizon)
	}
	if directory := strings.TrimSpace(o.functionCalls); directory != "" {
		if flag.NArg() != 0 || strings.TrimSpace(o.suiteOut) == "" {
			return errors.New("usage: evaluate -build-function-calls <leaderboard directory> -suite-out <suite.json>")
		}
		return writeFunctionCalls(directory, strings.TrimSpace(o.suiteOut))
	}
	if parquet := strings.TrimSpace(o.tabularParquet); parquet != "" {
		if flag.NArg() != 0 || (strings.TrimSpace(o.requestsOut) == "") == (strings.TrimSpace(o.suiteOut) == "") {
			return errors.New("usage: evaluate -build-tabular-requests <credit-g dataset.parquet> {-requests-out <directory> | -suite-out <suite.json>}")
		}
		return writeTabularRequests(ctx, parquet, strings.TrimSpace(o.requestsOut), strings.TrimSpace(o.suiteOut))
	}
	if parquet := strings.TrimSpace(o.passagesParquet); parquet != "" {
		if flag.NArg() != 0 || strings.TrimSpace(o.suiteOut) == "" {
			return errors.New("usage: evaluate -build-passages <wikitext test parquet> -suite-out <suite.json>")
		}
		return writeTextSuite(ctx, parquet, strings.TrimSpace(o.suiteOut), "passages", evaluation.BuildWikiTextPassages)
	}
	if parquet := strings.TrimSpace(o.documentsParquet); parquet != "" {
		if flag.NArg() != 0 || strings.TrimSpace(o.suiteOut) == "" {
			return errors.New("usage: evaluate -build-carried-documents <wikitext test parquet> -suite-out <suite.json>")
		}
		return writeTextSuite(ctx, parquet, strings.TrimSpace(o.suiteOut), "carried-continuation", evaluation.BuildWikiTextDocuments)
	}
	if source := strings.TrimSpace(o.shuffleSources); source != "" {
		return o.shuffle(source)
	}
	if clips := strings.TrimSpace(o.captionClips); clips != "" {
		if flag.NArg() != 0 || strings.TrimSpace(o.suiteOut) == "" {
			return errors.New("usage: evaluate -build-caption-matching <clip directory> -suite-out <suite.json> [-captions <file>] [-cases N] [-seed N]")
		}
		return writeCaptionMatching(ctx, clips, strings.TrimSpace(o.captionSource), strings.TrimSpace(o.suiteOut), strings.TrimSpace(o.framesOut), o.captionCases, o.captionSeed)
	}
	if root := strings.TrimSpace(o.importDNA); root != "" {
		return o.dna(ctx, repository, root)
	}
	if spec := strings.TrimSpace(o.declareReferences); spec != "" {
		if flag.NArg() != 0 {
			return errors.New("usage: evaluate -declare-references <spec.json>")
		}
		return declareReferenceScores(ctx, repository, spec, o.catalogLimit)
	}
	if csv := strings.TrimSpace(o.declareDomains); csv != "" {
		if flag.NArg() != 1 {
			return errors.New("usage: evaluate -declare-domain <domains-csv> <model-path>")
		}
		modelPath, _ := checked.First(flag.Args())
		return declareEvalDomain(ctx, repository, modelPath, csv, o.catalogLimit)
	}
	if o.allModels {
		return o.all(ctx, repository)
	}
	if o.listSuites {
		return o.list(ctx, repository)
	}
	if cache := strings.TrimSpace(o.importCache); cache != "" {
		return o.importBenchmarks(ctx, repository, cache)
	}
	return o.manifest(ctx)
}

// shuffle rotates the sources in a matching suite.
func (o *evaluationTools) shuffle(source string) error {
	if flag.NArg() != 0 || strings.TrimSpace(o.suiteOut) == "" {
		return errors.New("usage: evaluate -shuffle-sources <suite.json> -suite-out <suite.json>")
	}
	var suite evaluation.DescriptionMatchingSuite
	if err := jsonfile.DecodeStrict(dataroot.ReadPath(source), &suite); err != nil {
		return err
	}
	shuffled, err := suite.ShuffledSources()
	if err != nil {
		return err
	}
	return writeSuite(strings.TrimSpace(o.suiteOut), shuffled, len(shuffled.Cases), "shuffled-source")
}

// dna imports a bounded DNA corpus.
func (o *evaluationTools) dna(ctx context.Context, repository, root string) error {
	if flag.NArg() != 0 {
		return errors.New("usage: evaluate -import-dna-corpus <root> [-dna-limit N]")
	}
	store, err := overgodb.Open(repository)
	if err != nil {
		return err
	}
	defer store.Close()
	catalog, count, err := evaluation.CatalogDNACorpus(ctx, store, root, o.dnaLimit)
	if err != nil {
		return err
	}
	fmt.Printf("benchmark catalog %s merged %d DNA corpus slice(s)\n", catalog, count)
	return nil
}

// list lists the derived suites and skipped cases.
func (o *evaluationTools) list(ctx context.Context, repository string) error {
	if flag.NArg() != 0 || o.worker || strings.TrimSpace(o.manifestPath) != "" {
		return errors.New("usage: evaluate -list-derived-suites")
	}
	store, err := overgodb.OpenReadOnly(repository)
	if err != nil {
		return err
	}
	defer store.Close()
	// Placeholder authorities admit compilation for listing; running a
	// suite still binds the real model, recipe, and environment.
	suites, skipped, err := evaluation.DeriveStoreSuiteFamily(ctx, store, evaluation.ListingAuthorities(), strings.TrimSpace(o.family))
	if err != nil {
		return err
	}
	for _, suite := range suites {
		descriptor := suite.Descriptor()
		fmt.Printf("%s cases=%d source=%s\n", descriptor.Kind, descriptor.Cases, descriptor.Source)
	}
	for family, dropped := range skipped {
		fmt.Printf("skipped %d %s case(s) outside the exact vocabulary\n", dropped, family)
	}
	return nil
}

// importBenchmarks publishes the catalog from a cache.
func (o *evaluationTools) importBenchmarks(ctx context.Context, repository, cache string) error {
	if flag.NArg() != 0 || o.worker || strings.TrimSpace(o.manifestPath) != "" {
		return errors.New("usage: evaluate -import-hf-cache <root>")
	}
	store, err := overgodb.Open(repository)
	if err != nil {
		return err
	}
	defer store.Close()
	catalog, count, err := evaluation.CatalogHFCacheBenchmarks(ctx, store, cache)
	if err != nil {
		return err
	}
	fmt.Printf("benchmark catalog %s published from %d imported dataset(s)\n", catalog, count)
	return nil
}

// benchmark selects catalog or manifest evaluation.
func (o *evaluationOptions) benchmark(ctx context.Context, roots dataroot.Roots) error {
	if o.allModels {
		return o.all(ctx, roots.Store)
	}
	return o.manifest(ctx)
}

// all dispatches the catalog to its parent or worker.
func (o *evaluationOptions) all(ctx context.Context, repository string) error {
	if strings.TrimSpace(o.manifestPath) != "" {
		return errors.New("usage: evaluate -all [-device N] [-family name]")
	}
	if o.worker {
		return runAllWorker(ctx, repository, o.device, o.family, o.modelPath, o.protocol, o.budget)
	}
	return runAllParent(ctx, repository, o.device, o.family, o.catalogLimit, o.protocol, o.budget)
}

// manifest checks the manifest and launches only the authorized work.
func (o *evaluationOptions) manifest(ctx context.Context) error {
	if strings.TrimSpace(o.manifestPath) == "" || flag.NArg() != 0 {
		return errors.New("usage: evaluate -manifest manifest.json [-research <admission id> -budget <a limit within the arm's ceiling>]")
	}
	compiled, err := readManifest(o.manifestPath)
	if err != nil {
		return err
	}
	// No model of a manifest is loaded before the re-test passed at the newest code landed. A worker runs under the parent
	// that asked, so a landing beside a long evaluation ends none of it.
	if !o.worker {
		commit, err := landing.RequirePassingSweep(ctx, ".")
		if err != nil {
			return err
		}
		if err := requireProducer(compiled.CodeCommit, commit); err != nil {
			return err
		}
	}
	evaluate := func(ctx context.Context) error {
		return evaluateManifest(ctx, compiled, o.worker, o.modelIndex)
	}
	if admission := strings.TrimSpace(o.research); admission != "" {
		return launchResearch(ctx, admission, compiled, o.budget, requestRecipe, func(ctx context.Context) error {
			ctx, cancel := clioptions.Limited(ctx, o.budget, errors.New("the research arm's run reached the limit -budget set"))
			defer cancel()
			return evaluate(ctx)
		})
	}
	// The parent launched under an admission starts the workers: one runs no manifest the launch did not hold.
	if compiled.Research != nil && !o.worker {
		return errors.New("evaluate: this manifest is a research arm's device work: run it with -research <admission id> -budget <a limit within the arm's ceiling>")
	}
	return evaluate(ctx)
}

// withEvaluationWorkers builds one worker in a detached copy of the swept
// revision. Neither the launcher's executable path nor its checkout is stable
// across landings. The whole group shares this binary and checkout.
func withEvaluationWorkers(ctx context.Context, commit string, run func(processcontrol.Command) error) (err error) {
	scratch, err := os.MkdirTemp("", "overgo-evaluation-")
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, os.RemoveAll(scratch)) }()
	tree := filepath.Join(scratch, "source")
	remove, err := gitauthority.DetachedCheckout(ctx, ".", tree, commit)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, remove()) }()
	var build gosource.Binaries
	defer func() { err = errors.Join(err, build.Remove()) }()
	binary, err := build.Binary(ctx, tree, nil, "./cmd/evaluate")
	if err != nil {
		return err
	}
	return run(processcontrol.Command{Path: binary, Dir: tree, Stdout: os.Stdout, Stderr: os.Stderr})
}

// workerManifest pins the compiled request and its tracked inputs.
// A data root, store or generated file outside Git keeps its own location.
func workerManifest(value *manifest, tree string) (string, error) {
	root, err := os.Getwd()
	if err != nil {
		return "", err
	}
	inputs := []*string{&value.Catalog}
	value.Models = slices.Clone(value.Models)
	for i := range value.Models {
		m := &value.Models[i]
		inputs = append(inputs, &m.Path, &m.Judge, &m.Projector, &m.MediaRoot, &m.Bridge, &m.Encoder)
		m.Suites = slices.Clone(m.Suites)
		for n := range m.Suites {
			inputs = append(inputs, &m.Suites[n])
		}
	}
	for _, name := range inputs {
		if *name == "" {
			continue
		}
		absolute, err := filepath.Abs(*name)
		if err != nil {
			return "", err
		}
		if rel, local := pathidentity.Relative(root, absolute); local {
			pinned := filepath.Join(tree, rel)
			if _, err := os.Stat(pinned); err == nil {
				*name = pinned
				continue
			} else if !os.IsNotExist(err) {
				return "", err
			}
		}
		// Preserve non-file model names. A relative path that does exist
		// must still resolve from the new working directory.
		if !filepath.IsAbs(*name) {
			if _, err := os.Stat(absolute); err == nil {
				*name = absolute
			} else if !os.IsNotExist(err) {
				return "", err
			}
		}
	}
	path := filepath.Join(filepath.Dir(tree), "manifest.json")
	return path, jsonfile.Write(path, value, clioptions.PrivateFileMode)
}

// workerRevision checks direct invocations too. A worker has no parent-set
// flag or environment variable that can confer a clean revision.
func workerRevision(ctx context.Context) (string, error) {
	commit, err := runrecord.VerifyingCommitContext(ctx, ".")
	if err != nil {
		return "", err
	}
	executable, err := runrecord.EmbeddedCommit()
	if err != nil {
		return "", err
	}
	return commit, requireProducer(commit, cmp.Or(executable, commit))
}

// evaluateManifest runs the compiled request under the single admitted revision.
func evaluateManifest(ctx context.Context, compiled manifest, worker bool, index int) error {
	if worker {
		commit, err := workerRevision(ctx)
		if err != nil {
			return err
		}
		if err := requireProducer(compiled.CodeCommit, commit); err != nil {
			return err
		}
		if index < 0 || index >= len(compiled.Models) {
			return errors.New("evaluate: worker model index is invalid")
		}
		return executeModel(ctx, compiled, compiled.Models[index], openEvaluationSession)
	}
	return withEvaluationWorkers(ctx, compiled.CodeCommit, func(command processcontrol.Command) error {
		path, err := workerManifest(&compiled, command.Dir)
		if err != nil {
			return err
		}
		if err := catalogBenchmarks(ctx, compiled); err != nil {
			return err
		}
		if err := currentJudges(ctx, compiled.Models, judgeState(compiled.Repository), reverifyJudge(compiled.Repository)); err != nil {
			return err
		}
		return runParent(ctx, compiled, func(ctx context.Context, index int) error {
			command.Args = []string{"-worker", "-manifest", path, "-model-index", strconv.Itoa(index)}
			receipt, err := processcontrol.Run(ctx, command)
			if err != nil {
				return err
			}
			if receipt.ExitCode != 0 {
				return fmt.Errorf("evaluate: isolated worker exited with status %d", receipt.ExitCode)
			}
			return nil
		})
	})
}

func replayExports(ctx context.Context, exportPath string) error {
	if flag.NArg() != 0 || flag.NFlag() != 1 {
		return errors.New("usage: evaluate -replay-exports <request.json>")
	}
	var request trainingworkflow.ExportReplay
	if err := jsonfile.DecodeStrict(dataroot.ReadPath(exportPath), &request); err != nil {
		return err
	}
	report, err := request.Read(ctx, filepath.Dir(exportPath))
	if err != nil {
		return err
	}
	return clioptions.WriteJSON(os.Stdout, report)
}

func protectPanelSource(root, path, suiteOut string) error {
	same, err := pathidentity.Same(filepath.Join(root, path), suiteOut)
	if err != nil && !errors.Is(err, os.ErrNotExist) {
		return err
	}
	if same {
		return errors.New("evaluate: output would overwrite a panel source")
	}
	return nil
}

func writeDevelopmentReport(ctx context.Context, repository, sealPath, panelPath, bridgePath, suiteOut, fitOut, controlMembership, contextMeasure string) error {
	required := 2
	if contextMeasure != "" {
		if controlMembership == "" {
			return errors.New("evaluate: -context-measure requires -context-membership")
		}
		required++
	}
	if controlMembership != "" {
		if sealPath == "" {
			return errors.New("evaluate: -context-membership requires -seal-panel")
		}
		required++
	}
	if fitOut != "" {
		if panelPath == "" || bridgePath != "" || sealPath != "" {
			return errors.New("evaluate: -fit-out requires -build-panel alone")
		}
		required++
	}
	if flag.NArg() != 0 || flag.NFlag() != required || suiteOut == "" {
		return errors.New("usage: evaluate -seal-panel, -build-panel or -replay-bridges <request.json> -suite-out <report.json>")
	}
	same, err := pathidentity.Same(cmp.Or(sealPath, panelPath, bridgePath), suiteOut)
	if err != nil && !errors.Is(err, os.ErrNotExist) {
		return err
	}
	if same {
		return errors.New("evaluate: report would replace its input")
	}

	if sealPath != "" {
		var request curation.CandidateSources
		if err := jsonfile.DecodeStrict(dataroot.ReadPath(sealPath), &request); err != nil {
			return err
		}
		root := filepath.Dir(sealPath)
		for path := range request.References {
			if err := protectPanelSource(root, path, suiteOut); err != nil {
				return err
			}
		}
		for _, source := range request.Sources {
			if err := protectPanelSource(root, source.Path, suiteOut); err != nil {
				return err
			}
		}
		panel, err := request.Seal(root)
		if err != nil {
			return err
		}
		if controlMembership != "" {
			membership, err := artifact.ParseID(controlMembership)
			if err != nil {
				return err
			}
			controls, err := panel.DevelopmentControls(membership)
			if err != nil {
				return err
			}
			if contextMeasure != "" {
				suite, err := pilot.ContextSuite(controls, contextMeasure)
				if err != nil {
					return err
				}
				return jsonfile.Write(suiteOut, suite, 0600)
			}
			return jsonfile.Write(suiteOut, controls, 0600)
		}
		return jsonfile.Write(suiteOut, panel, 0600)
	}
	if bridgePath != "" {
		var request pilot.BridgeStudy
		if err := jsonfile.DecodeStrict(dataroot.ReadPath(bridgePath), &request); err != nil {
			return err
		}
		report, err := request.ReplayDevelopment()
		if err != nil {
			return err
		}
		return jsonfile.Write(suiteOut, report, 0600)
	}
	var request curation.PanelRequest
	if err := jsonfile.DecodeStrict(dataroot.ReadPath(panelPath), &request); err != nil {
		return err
	}
	store, err := overgodb.OpenReadOnly(repository)
	if err != nil {
		return err
	}
	defer store.Close()
	view, found, err := dataset.LoadMembership(ctx, store, request.Membership)
	if err != nil {
		return err
	}
	if !found {
		return fmt.Errorf("evaluate: unknown membership %s", request.Membership)
	}
	root := filepath.Dir(panelPath)
	if request.Curation != nil {
		if id := request.Curation.FitMembership; id != nil {
			fit, found, err := dataset.LoadMembership(ctx, store, *id)
			if err != nil {
				return err
			}
			if !found || fit.Partition != dataset.SliceViewFit || len(fit.Records) == 0 {
				return fmt.Errorf("evaluate: expected a nonempty fit membership at %s", *id)
			}
			if err := dataset.ValidateSplitIsolation([]dataset.Membership{view, fit}); err != nil {
				return err
			}
		}
		for _, src := range request.Curation.Sources {
			if err := protectPanelSource(root, src.Path, suiteOut); err != nil {
				return err
			}
		}
	}
	if fitOut != "" {
		if err := os.MkdirAll(fitOut, 0700); err != nil {
			return err
		}
		inside, err := pathidentity.Contains(fitOut, suiteOut)
		if err != nil {
			return err
		}
		if inside {
			return errors.New("evaluate: keep the panel report outside the fit generation root")
		}
	}
	panel, err := curation.BuildPanel(ctx, view, request, root, fitOut)
	if err != nil {
		return err
	}
	return jsonfile.Write(suiteOut, panel, 0600)
}

// requireProducer refuses a manifest that names a commit other than the one
// this executable is built from: the commit becomes the producer of every plan
// and run the evaluation records, so a hand-written one would attribute the
// evidence to source that did not produce it.
func requireProducer(claimed, executable string) error {
	if claimed != executable {
		return fmt.Errorf("evaluate: the manifest names commit %.12s as the producer, but this executable is built from %.12s", claimed, executable)
	}
	return nil
}

func readManifest(path string) (manifest, error) {
	data, err := os.ReadFile(dataroot.ReadPath(path))
	if err != nil {
		return manifest{}, err
	}
	var value manifest
	if err := strictjson.DecodeBytes(data, &value); err != nil {
		return manifest{}, fmt.Errorf("evaluate: decode manifest: %w", err)
	}
	base, err := filepath.Abs(filepath.Dir(path))
	if err != nil {
		return manifest{}, err
	}
	if !filepath.IsAbs(value.Repository) {
		value.Repository = filepath.Join(base, value.Repository)
	}
	if !filepath.IsAbs(value.Catalog) {
		value.Catalog = filepath.Join(base, value.Catalog)
	}
	for modelIndex := range value.Models {
		model := &value.Models[modelIndex]
		if !filepath.IsAbs(model.Path) {
			model.Path = filepath.Join(base, model.Path)
		}
		for suiteIndex := range model.Suites {
			if !filepath.IsAbs(model.Suites[suiteIndex]) {
				model.Suites[suiteIndex] = filepath.Join(base, model.Suites[suiteIndex])
			}
		}
	}
	return compileManifest(value)
}

func compileManifest(value manifest) (manifest, error) {
	value.Repository = strings.TrimSpace(value.Repository)
	value.Catalog = filepath.Clean(strings.TrimSpace(value.Catalog))
	value.CodeCommit = strings.TrimSpace(value.CodeCommit)
	if value.Repository == "" || value.Catalog == "." || value.CodeCommit == "" || value.Device < 0 || len(value.Models) == 0 {
		return manifest{}, errors.New("evaluate: incomplete manifest")
	}
	models := make([]modelRequest, 0, len(value.Models))
	indexByPath := make(map[string]int, len(value.Models))
	for _, request := range value.Models {
		request.Path = filepath.Clean(strings.TrimSpace(request.Path))
		if request.Path == "." || len(request.Suites) == 0 && request.Family == "" {
			return manifest{}, errors.New("evaluate: model path, or its suites and derived family, are absent")
		}
		request.Suites = slices.Clone(request.Suites)
		for index := range request.Suites {
			request.Suites[index] = filepath.Clean(strings.TrimSpace(request.Suites[index]))
			if request.Suites[index] == "." {
				return manifest{}, errors.New("evaluate: suite path is absent")
			}
		}
		if index, exists := indexByPath[request.Path]; exists {
			if request.Family != "" {
				return manifest{}, errors.New("evaluate: a model's derived family is named in its first request")
			}
			models[index].Suites = append(models[index].Suites, request.Suites...)
			continue
		}
		indexByPath[request.Path] = len(models)
		models = append(models, request)
	}
	value.Models = models
	return value, nil
}

func catalogBenchmarks(ctx context.Context, value manifest) error {
	store, err := overgodb.Open(value.Repository)
	if err != nil {
		return err
	}
	if _, err := evaluation.CatalogLocalBenchmarks(ctx, store, value.Catalog); err != nil {
		return errors.Join(err, store.Close())
	}
	return store.Close()
}

// runParent runs each model of the manifest to its end, one worker at a time.
func runParent(ctx context.Context, value manifest, launch workerLauncher) error {
	if ctx == nil || launch == nil || len(value.Models) == 0 {
		return errors.New("evaluate: incomplete parent execution")
	}
	var failures []error
	for index, model := range value.Models {
		if err := ctx.Err(); err != nil {
			return errors.Join(errors.Join(failures...), err)
		}
		if err := launch(ctx, index); err != nil {
			failures = append(failures, fmt.Errorf("model %q: %w", model.Path, err))
		}
	}
	return errors.Join(failures...)
}

// transcriptionFlagsRefused refuses, before any file is made, two transcription manifests at once and a CPU profile of
// a timed transcription evaluation, whose timing the profiler would change.
func transcriptionFlagsRefused(transcription, transcriptionResource, cpuProfile string) error {
	if strings.TrimSpace(transcription) != "" && strings.TrimSpace(transcriptionResource) != "" {
		return errors.New("evaluate: select one transcription manifest")
	}
	if cpuProfile != "" && strings.TrimSpace(transcriptionResource) != "" {
		return errors.New("evaluate: CPU profiling is not allowed during timed transcription evaluation")
	}
	return nil
}

// runHeldoutImages checks the flags for a single held-out image operation.
func runHeldoutImages(ctx context.Context, given clioptions.Overrides, questions, selection string, count int, seed uint64, model, judge, directory, out, weight, reference string, effect float64) error {
	var renderArgs, unrelated bool
	for name := range given {
		switch name {
		case "heldout-tifa", "weight-panel", "render-tifa", "cases", "seed":
		case "audit-effect":
			unrelated = unrelated || selection == "prepare" || selection == "klein-power" || reference != ""
		case "model-path", "media-out", "judge", "suite-out", "reference-render":
			renderArgs = true
		default:
			unrelated = true
		}
	}
	var valid bool
	switch {
	case selection == "klein-power":
		valid = !renderArgs && !given.Has("weight-panel") && !given.Has("seed") && count > 0
	case selection == "prepare":
		valid = !renderArgs && !given.Has("weight-panel")
	case given.Has("weight-panel"):
		valid = !renderArgs && weight != ""
	default:
		valid = judge != "" && out != "" && (reference != "" && model == "" && directory == "" || reference == "" && model != "" && directory != "")
	}
	if !valid || selection == "" || questions == "" || flag.NArg() != 0 || unrelated {
		return errors.New("usage: evaluate -render-tifa <questions> [-cases N] [-seed N] [-audit-effect <excess win probability>] -heldout-tifa prepare | -heldout-tifa klein-power (no seed) | -heldout-tifa <selection ID> {-weight-panel <package ID> | {-model-path <generator> -media-out <directory> | -reference-render <directory>} -judge <model> -suite-out <suite>}")
	}
	roots, err := dataroot.Resolve()
	if err != nil {
		return err
	}
	if selection == "klein-power" {
		return kleinPower(roots, questions, count)
	}
	return heldoutImages(ctx, roots, questions, selection, count, seed, model, judge, directory, out, weight, reference, effect)
}
