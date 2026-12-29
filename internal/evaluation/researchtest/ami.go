// Package researchtest builds the human-labelled inputs shared by the
// research task checks and the paired model experiments.
package researchtest

import (
	"archive/zip"
	"bytes"
	"cmp"
	"crypto/sha256"
	"encoding/binary"
	"encoding/xml"
	"errors"
	"fmt"
	"io/fs"
	"maps"
	"os"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/dataset"
	"overgo/internal/evaluation"
	"overgo/internal/testcheck"
)

// AMI Meeting Corpus and manual annotations, CC BY 4.0.
// https://groups.inf.ed.ac.uk/ami/corpus/license.shtml
// https://groups.inf.ed.ac.uk/ami/AMICorpusAnnotations/ami_public_manual_1.6.2.zip
// https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/<id>/audio/<id>.Mix-Headset.wav
// The mirror's MANIFEST.TXT was empty. These SHA-256s pin the downloads
// after checking the WAV lengths against the mirror's Content-Length.
const (
	annotations    = "b56e5babb2496b8795deeeda7e71178d7fbc9963f94276cf2a3f4b56ebbc9f9d"
	audioDirectory = "ami-research-mix-headset"
	sampleRate     = 16000
)

// Phases a and b of each scenario series with participant summaries in
// AMI's original SC evaluation partition (corpus/datasets.shtml). Six
// meetings are the minimum to reach 0.05/3 in a one-sided grouped sign
// test, even with every group favourable. This says nothing about exposure.
var headset = map[string]string{
	"ES2004a": "3e2560b19bee6952c7c7ce041b0f1ea8a7ea9468044c4eea79d2a2c67e24ab0f",
	"ES2004b": "ad0cf07c42b1694ccf7bea8f1a37348d9cfab194787abc7d050b29ba56e365c8",
	"ES2014a": "9d29e308566b8c7be4c328f4a2998e371e5f506384f111042ec91b465f7f792c",
	"ES2014b": "472969899eb229d56e4c68576dd641afecae1a2300591d3be1c8561f6a41d79d",
	"IS1009a": "6eb5a0ede0d9e72794f976ce7bea5b78133eae969f99b4c5418b43c2468d25b1",
	"IS1009b": "07c2891ae6ad7c507b2a4f15b2dcd0a2343491df9e4e6a58f9db0d0b2c5e1382",
}

type Counts struct {
	Meetings, Overlap, Usable, Selected                         int
	Entities, Unusable, CrossPart, Indexed, Prompted, Questions int
}

type corpus struct {
	testing.TB
	*zip.Reader
}

func (c corpus) contains(name string) bool {
	_, err := fs.Stat(c.Reader, name)
	if errors.Is(err, fs.ErrNotExist) {
		return false
	}
	testcheck.NoError(c.TB, err)
	return true
}

func (c corpus) read(name string, target any) {
	c.Helper()
	data := testcheck.Must(fs.ReadFile(c.Reader, name))(c.TB)
	// The pinned XML bodies are UTF-8, including C2 A0 spaces. Discard
	// the misleading Latin-1 declarations and the XML 1.1 declaration
	// on IS1003a.A (its body is also in the XML 1.0 subset).
	_, body, _ := bytes.Cut(data, []byte("?>"))
	if err := xml.Unmarshal(body, target); err != nil {
		c.Fatalf("decode %s: %v", name, err)
	}
}

func openAMI(t testing.TB, roots dataroot.Roots) corpus {
	data := testcheck.Must(artifact.ReadContentFile(roots.Dataset("ami-annotations", "ami_public_manual_1.6.2.zip")))(t)
	if fmt.Sprintf("%x", sha256.Sum256(data)) != annotations {
		t.Fatal("AMI annotation archive differs")
	}
	return corpus{t, testcheck.Must(zip.NewReader(bytes.NewReader(data), int64(len(data))))(t)}
}

// AMI reads the pin before extracting any labels. The caller supplies the
// protocol's generation and recording budgets. The visitor gets one WAV at
// a time. Only the search documents and individual prompts go to the agent.
func AMI(t testing.TB, roots dataroot.Roots, policy dataset.AudioInspectionPolicy, maxTokens int, visit func(dataset.SearchDocument, []byte)) (evaluation.GeneratedAnswerSuite, Counts) {
	return ami(t, roots, policy, maxTokens, false, visit)
}

// MeetingAudio keeps the original ten-minute eligibility boundaries but
// supplies shorter recordings to listen. The speaker model admits 1500
// frames at 1280 samples each. Reserve one frame for frontend padding,
// and overlap by 59.92s, covering the longest segment (59.358s).
func MeetingAudio(t testing.TB, roots dataroot.Roots, policy dataset.AudioInspectionPolicy, maxTokens int, visit func(dataset.SearchDocument, []byte)) (evaluation.GeneratedAnswerSuite, Counts) {
	return ami(t, roots, policy, maxTokens, true, visit)
}

func ami(t testing.TB, roots dataroot.Roots, policy dataset.AudioInspectionPolicy, maxTokens int, speakers bool, visit func(dataset.SearchDocument, []byte)) (evaluation.GeneratedAnswerSuite, Counts) {
	t.Helper()
	testcheck.NoError(t, policy.Validate())
	if policy.MaximumEncodedBytes <= wavHeader {
		t.Fatal("AMI policy cannot hold a WAV header")
	}
	window := min(policy.MaximumSamples, (policy.MaximumEncodedBytes-wavHeader)/2)
	if ns := policy.Admission.MaximumDurationNanoseconds; ns != 0 {
		window = min(window, ns/(uint64(time.Second)/sampleRate))
	}
	if window == 0 {
		t.Fatal("AMI policy cannot hold a sample")
	}
	length, stride := window, window
	if speakers && window > 1499*1280 {
		length, stride = 1499*1280, 60*sampleRate
	}
	c := openAMI(t, roots)
	var roster struct {
		Meetings []struct {
			ID         string `xml:"observation,attr"`
			Visibility string `xml:"visibility,attr"`
			Speakers   []struct {
				Agent string `xml:"nxt_agent,attr"`
			} `xml:"speaker"`
		} `xml:"meeting"`
	}
	c.read("corpusResources/meetings.xml", &roster)
	var ontology topic
	c.read("ontologies/default-topics.xml", &ontology)
	labels := map[string]string{}
	ontology.names(labels)
	suite := evaluation.GeneratedAnswerSuite{Kind: evaluation.GeneratedAnswerKind, Schema: "overgo/ami-entities/v1",
		Source: "ami/" + annotations, Transforms: []string{evaluation.TransformTrimSpace, "lowercase"}}
	counts := Counts{Meetings: len(roster.Meetings)}
	for _, meeting := range roster.Meetings {
		id := meeting.ID
		paths := testcheck.Must(fs.Glob(c.Reader, "participantSummaries/"+id+".*.summ.xml"))(t)
		topics, summary := "topics/"+id+".topic.xml", "abstractive/"+id+".abssumm.xml"
		if len(paths) == 0 || !c.contains(topics) || !c.contains(summary) {
			continue
		}
		counts.Overlap++
		var abstractive struct {
			Sentences []string `xml:"abstract>sentence"`
		}
		c.read(summary, &abstractive)
		var tree topic
		c.read(topics, &tree)
		names := tree.labels(labels)
		var abstracts []string
		for _, path := range paths {
			var abstract struct {
				Sentences []string `xml:"participant_abstract>sent"`
				Alternate []string `xml:"abstract>sentence"`
			}
			c.read(path, &abstract)
			if text := strings.Join(strings.Fields(strings.Join(append(abstract.Sentences, abstract.Alternate...), " ")), " "); text != "" {
				abstracts = append(abstracts, text)
			}
		}
		if len(abstracts) == 0 || len(names) == 0 || strings.TrimSpace(strings.Join(abstractive.Sentences, "")) == "" {
			continue
		}
		counts.Usable++
		digest, selected := headset[id]
		if !selected {
			continue
		}
		if meeting.Visibility != "unseen" {
			t.Fatalf("AMI %s outside evaluation partition", id)
		}
		audio := testcheck.Must(os.ReadFile(roots.Dataset(audioDirectory, id+".Mix-Headset.wav")))(t)
		if fmt.Sprintf("%x", sha256.Sum256(audio)) != digest {
			t.Fatalf("AMI headset mix differs for %s", id)
		}
		counts.Selected++
		parts := recordings(t, id, audio, length, stride, names, abstracts, visit)
		suite.Research = append(suite.Research, parts...)
		for _, speaker := range meeting.Speakers {
			suite.Cases = append(suite.Cases, c.questions(id, speaker.Agent, parts, window, stride, maxTokens, &counts)...)
		}
	}
	if counts.Selected != len(headset) {
		t.Fatalf("not all pinned meetings eligible: %+v", counts)
	}
	selected := testcheck.Must(suite.Research.Questions(suite.Cases))(t)
	suite.Cases = selected.Cases
	counts.Questions, counts.Indexed, counts.Prompted = len(suite.Cases), selected.Indexed, selected.Prompted
	return suite, counts
}

type topic struct {
	ID       string  `xml:"id,attr"`
	Name     string  `xml:"name,attr"`
	Other    string  `xml:"other_description,attr"`
	Pointer  link    `xml:"pointer"`
	Names    []topic `xml:"topicname"`
	Children []topic `xml:"topic"`
}
type link struct {
	Href string `xml:"href,attr"`
}

func (t topic) names(labels map[string]string) {
	labels["default-topics.xml#id("+t.ID+")"] = t.Name
	for _, child := range t.Names {
		child.names(labels)
	}
}

func (t topic) labels(names map[string]string) []string {
	var out []string
	for _, child := range t.Children {
		label := strings.TrimSpace(child.Other)
		if label == "" {
			label = names[child.Pointer.Href]
		}
		if label != "" && label != "other" {
			out = append(out, label)
		}
		out = append(out, child.labels(names)...)
	}
	return out
}

// A named entity and its enclosing transcriber segment point into the
// same participant's word stream. Resolve the actual NITE IDs, including
// punctuation, disfluency markers and sounds in the coordinate system.
type span struct {
	ID    string `xml:"id,attr"`
	Start string `xml:"transcriber_start,attr"`
	End   string `xml:"transcriber_end,attr"`
	Child link   `xml:"child"`
}

type transcript struct {
	Words []struct {
		XMLName     xml.Name
		Start       string `xml:"starttime,attr"`
		ID          string `xml:"id,attr"`
		Text        string `xml:",chardata"`
		Punctuation bool   `xml:"punc,attr"`
		Truncated   bool   `xml:"trunc,attr"`
	} `xml:",any"`
}

func (c corpus) transcript(stem string) (transcript, func(span) (int, int)) {
	var stream transcript
	c.read("words/"+stem+".words.xml", &stream)
	positions := map[string]int{}
	for i, w := range stream.Words {
		positions[w.ID] = i
	}
	return stream, func(s span) (int, int) {
		ref, local := strings.CutPrefix(s.Child.Href, stem+".words.xml#id(")
		ref, closed := strings.CutSuffix(ref, ")")
		first, last, pair := strings.Cut(ref, ")..id(")
		if !pair {
			last = first
		}
		lo, found := positions[first]
		hi, ok := positions[last]
		if !local || !closed || !found || !ok || hi < lo {
			c.Fatalf("unresolved AMI reference %s", s.Child.Href)
		}
		return lo, hi + 1
	}

}

func (c corpus) questions(id, agent string, parts []dataset.SearchDocument, window, stride uint64, maxTokens int, counts *Counts) []evaluation.GeneratedAnswerCase {
	stem := id + "." + agent
	stream, bounds := c.transcript(stem)
	var segments struct {
		Spans []span `xml:"segment"`
	}
	var entities struct {
		Spans []span `xml:"named-entity"`
	}
	c.read("segments/"+stem+".segments.xml", &segments)
	c.read("namedEntities/"+stem+".ne.xml", &entities)
	owner := make([]int, len(stream.Words))
	for i, seg := range segments.Spans {
		lo, hi := bounds(seg)
		for j := lo; j < hi; j++ {
			owner[j] = i + 1
		}
	}
	var out []evaluation.GeneratedAnswerCase
	counts.Entities += len(entities.Spans)
	sample := func(seconds string) uint64 {
		d := testcheck.Must(time.ParseDuration(seconds + "s"))(c.TB)
		const tick = time.Second / sampleRate
		if d < 0 || d%tick != 0 {
			c.Fatalf("invalid AMI segment time %q", seconds)
		}
		return uint64(d / tick)
	}
	for _, entity := range entities.Spans {
		lo, hi := bounds(entity)
		if owner[lo] == 0 || owner[lo] != owner[hi-1] {
			counts.Unusable++
			continue
		}
		seg := segments.Spans[owner[lo]-1]
		a, b := bounds(seg)
		var answer, cue []string
		for i := a; i < b; i++ {
			w := stream.Words[i]
			if i == lo {
				cue = append(cue, "___")
			}
			if w.XMLName.Local != "w" || w.Punctuation {
				continue
			}
			if i >= lo && i < hi {
				if w.Truncated || strings.Contains(w.Text, "_") {
					answer = nil
					break
				}
				answer = append(answer, w.Text)
			} else {
				cue = append(cue, w.Text)
			}
		}
		if len(cue) == 1 || len(answer) == 0 || seg.Start == "" || seg.End == "" {
			counts.Unusable++
			continue
		}
		start, end := sample(seg.Start), sample(seg.End)
		if end <= start || len(parts) == 0 {
			c.Fatalf("invalid annotated span %s", seg.ID)
		}
		partIndex := min(start/stride, uint64(len(parts)-1))
		part := parts[partIndex]
		base := partIndex * stride
		if end-start+start%window > window {
			counts.CrossPart++
			continue
		}
		if end > base+part.Samples {
			c.Fatalf("recording does not cover %s", seg.ID)
		}
		prompt := fmt.Sprintf("Listen to %s from sample %d to %d (exclusive). What words fill the blank in %q? Reply with only the missing words, spelling out numbers.", part.Name, start-base, end-base, strings.Join(cue, " "))
		out = append(out, evaluation.GeneratedAnswerCase{Name: entity.ID, Group: id, Prompt: prompt, Answers: []string{strings.Join(answer, " ")}, MaxTokens: maxTokens})
	}
	return out
}

// All six pinned WAVs put mono PCM16 directly after a 44-byte header.
// IS1009 adds metadata with a stray byte after the final padded bext chunk.
// Take exactly the declared data, preserving every PCM byte and the originals.
const wavHeader = 44

func recordings(t testing.TB, id string, audio []byte, window, stride uint64, topics, abstracts []string, visit func(dataset.SearchDocument, []byte)) []dataset.SearchDocument {
	le := binary.LittleEndian
	pcm := audio[wavHeader : wavHeader+le.Uint32(audio[40:])]
	var docs []dataset.SearchDocument
	for start := uint64(0); start < uint64(len(pcm)/2); start += stride {
		samples := min(window, uint64(len(pcm)/2)-start)
		wave := make([]byte, wavHeader+2*samples)
		copy(wave, audio[:wavHeader])
		copy(wave[wavHeader:], pcm[2*start:2*(start+samples)])
		le.PutUint32(wave[4:], uint32(len(wave)-8))
		le.PutUint32(wave[40:], uint32(2*samples))
		name := fmt.Sprintf("%s/%d", id, len(docs)+1)
		doc := dataset.SearchDocument{Name: name, Title: name, Samples: samples, Media: testcheck.Must(artifact.IdentifyBytes(artifact.KindFile, wave))(t)}
		// The participant summaries describe the whole meeting. Do not claim
		// inferred timestamps for the passages or index the entity transcripts.
		for _, abstract := range abstracts {
			doc.Passages = append(doc.Passages, dataset.Passage{Label: "abstract", Text: abstract, End: samples})
		}
		doc.Passages = append(doc.Passages, dataset.Passage{Label: "topics", Text: strings.Join(topics, "; "), End: samples})
		visit(doc, wave)
		docs = append(docs, doc)
		if start+samples == uint64(len(pcm)/2) {
			break
		}
	}
	return docs
}

// RetrievalSet holds transcript pages separately from the human summaries
// and their references. Ranking gets only the page text and query.
type RetrievalSet struct {
	Group     string
	Documents []dataset.SearchDocument
	Queries   []string
	IDs       []string
	Relevant  []map[string]bool
}

// RetrievalMeetings fixes the first four independent phase-a teams per
// site outside the listening panel. Never split a team between arms.
func RetrievalMeetings(t testing.TB, roots dataroot.Roots) []RetrievalSet {
	return openAMI(t, roots).teams("ES2002a", "ES2003a", "ES2005a", "ES2006a", "IS1000a", "IS1001a", "IS1003a", "IS1004a", "TS3003a", "TS3004a", "TS3005a", "TS3006a")
}

// RerankMeetings reserves the next four phase-a teams per site for a
// separate comparison with the active first stage.
func RerankMeetings(t testing.TB, roots dataroot.Roots) []RetrievalSet {
	return openAMI(t, roots).teams("ES2007a", "ES2008a", "ES2009a", "ES2010a", "IS1005a", "IS1006a", "IS1007a", "IS1008a", "TS3007a", "TS3008a", "TS3009a", "TS3010a")
}

// TokenMeetings uses the remaining phase-a teams with manual summary
// links, excluding the listening panel and both earlier retrieval trials.
func TokenMeetings(t testing.TB, roots dataroot.Roots) []RetrievalSet {
	return openAMI(t, roots).teams("ES2011a", "ES2012a", "ES2013a", "ES2015a", "ES2016a", "TS3011a", "TS3012a")
}

func (c corpus) teams(ids ...string) []RetrievalSet {
	var sets []RetrievalSet
	for _, id := range ids {
		sets = append(sets, c.retrieval(id))
	}
	return sets
}

func (c corpus) retrieval(id string) RetrievalSet {
	type act struct {
		at          time.Duration
		label, text string
	}
	pages := map[int][]act{}
	locations := map[string]string{}
	for _, speaker := range []string{"A", "B", "C", "D"} {
		stem := id + "." + speaker
		stream, bounds := c.transcript(stem)
		var dialogue struct {
			Acts []span `xml:"dact"`
		}
		c.read("dialogueActs/"+stem+".dialog-act.xml", &dialogue)
		for _, d := range dialogue.Acts {
			lo, hi := bounds(d)
			var words []string
			var at time.Duration
			for _, w := range stream.Words[lo:hi] {
				if w.XMLName.Local != "w" || w.Punctuation || strings.TrimSpace(w.Text) == "" {
					continue
				}
				if len(words) == 0 {
					at = testcheck.Must(time.ParseDuration(w.Start + "s"))(c.TB)
				}
				words = append(words, w.Text)
			}
			if len(words) == 0 {
				continue
			}
			page := int(at/(30*time.Second)) + 1
			pages[page] = append(pages[page], act{at, d.ID, strings.Join(words, " ")})
		}
	}
	set := RetrievalSet{Group: id}
	for _, page := range slices.Sorted(maps.Keys(pages)) {
		items := pages[page]
		slices.SortFunc(items, func(a, b act) int { return cmp.Or(cmp.Compare(a.at, b.at), cmp.Compare(a.label, b.label)) })
		name := fmt.Sprintf("%s/%03d", id, page)
		doc := dataset.SearchDocument{Name: name, Title: "Transcript"}
		for _, item := range items {
			doc.Passages = append(doc.Passages, dataset.Passage{Label: item.label, Text: item.text, Page: uint64(page)})
			locations[item.label] = name
		}
		set.Documents = append(set.Documents, doc)
	}
	var labels struct {
		Links []struct {
			Pointers []struct {
				Role string `xml:"role,attr"`
				Href string `xml:"href,attr"`
			} `xml:"pointer"`
		} `xml:"summlink"`
	}
	c.read("extractive/"+id+".summlink.xml", &labels)
	relevant := map[string]map[string]bool{}
	for _, l := range labels.Links {
		var sentence, page string
		for _, p := range l.Pointers {
			_, key, ok := strings.Cut(p.Href, "#id(")
			if !ok || !strings.HasSuffix(key, ")") {
				c.Fatal("bad summary link", p.Href)
			}
			key = strings.TrimSuffix(key, ")")
			switch p.Role {
			case "extractive":
				page = locations[key]
			case "abstractive":
				sentence = key
			}
		}
		if sentence == "" || page == "" {
			c.Fatalf("unresolved summary %s: %+v", id, l)
		}
		if relevant[sentence] == nil {
			relevant[sentence] = map[string]bool{}
		}
		relevant[sentence][page] = true
	}
	var summary struct {
		Sentences []struct {
			ID   string `xml:"id,attr"`
			Text string `xml:",chardata"`
		} `xml:"abstract>sentence"`
	}
	c.read("abstractive/"+id+".abssumm.xml", &summary)
	for _, s := range summary.Sentences {
		if pages := relevant[s.ID]; len(pages) > 0 {
			set.Queries = append(set.Queries, strings.Join(strings.Fields(s.Text), " "))
			set.IDs = append(set.IDs, s.ID)
			set.Relevant = append(set.Relevant, pages)
		}
	}
	if len(set.Queries) == 0 || len(set.Documents) < 3 {
		c.Fatal("missing retrieval cases", id)
	}
	return set
}

// LinkedMeetings returns every meeting with human links from summaries to
// dialogue, regardless of phase. The same team can recur across meetings.
func LinkedMeetings(t testing.TB, roots dataroot.Roots) ([]RetrievalSet, int) {
	c := openAMI(t, roots)
	transcripts := map[string]bool{}
	for _, name := range testcheck.Must(fs.Glob(c.Reader, "words/*.words.xml"))(t) {
		id, _, _ := strings.Cut(strings.TrimPrefix(name, "words/"), ".")
		transcripts[id] = true
	}
	var sets []RetrievalSet
	for _, name := range testcheck.Must(fs.Glob(c.Reader, "extractive/*.summlink.xml"))(t) {
		id := strings.TrimSuffix(strings.TrimPrefix(name, "extractive/"), ".summlink.xml")
		if !transcripts[id] {
			t.Fatal("missing meeting transcript", id)
		}
		delete(transcripts, id)
		sets = append(sets, c.retrieval(id))
	}
	return sets, len(transcripts)
}
