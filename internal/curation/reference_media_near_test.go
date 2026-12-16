package curation

import (
	"bytes"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"image"
	"image/color"
	"image/png"
	"maps"
	"math"
	"slices"
	"strconv"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataset"
	"overgo/internal/embedding"
	"overgo/internal/testcheck"
)

// stageImages reads the pinned image rows and binds their encoder and vector space to the media evidence.
func stageImages(t *testing.T, vectorsAndEntries map[string][]byte) (embedding.VectorSpace, map[string][]float32, map[string]mediaPrint, []entryRow) {
	t.Helper()
	const root = "fixtures/golden/stages/"
	const vectors = "vectors/files/image-4aab8b99e4ac5503.f32"
	const entry = "entries/029-media-near.jsonl.gz"
	files := readFixtureArchive(t, "testdata/combine_sharegpt_media_near.tar.gz", "77e55a672003f0df28e48f6b75643a91168f71927c107d5bdcde0af5c7991529", pinnedMembers(t, root, vectors, entry))
	cache := nearEntryRows(t, vectorsAndEntries[referenceStageVectors+"caches.jsonl.gz"])
	_, corpus := readReferenceIntake(t)
	images := map[string][]byte{}
	for name, data := range corpus {
		if media := dataset.IdentifiedMedia(data); media.Kind == "image" && len(name) > len(referenceCorpus) && name[:len(referenceCorpus)] == referenceCorpus {
			images[media.SHA256] = data
		}
	}
	var file struct {
		Identity, Model, Kind, Space, File string
		Dimension                          int
	}
	for _, row := range cache {
		if row.Table == "media_embedding_file" {
			var found = file
			testcheck.NoError(t, json.Unmarshal(row.Row, &found))
			if found.Kind == "image" {
				file = found
			}
		}
	}
	if file.Identity == "" || file.Space == "" || file.Dimension <= 0 || "vectors/files/"+file.File != vectors {
		t.Fatalf("missing image cache identity %+v", file)
	}
	matrix := map[string][]float32{}
	prints := map[string]mediaPrint{}
	for _, row := range cache {
		if row.Table != "media_embedding_row" {
			continue
		}
		var r struct {
			Identity, Blob string
			Row            int
		}
		testcheck.NoError(t, json.Unmarshal(row.Row, &r))
		if r.Identity != file.Identity {
			continue
		}
		data := images[r.Blob]
		if len(data) == 0 || matrix[r.Blob] != nil {
			t.Fatalf("missing or duplicate blob %s", r.Blob)
		}
		vec := make([]float32, file.Dimension)
		for i := range vec {
			vec[i] = math.Float32frombits(binary.LittleEndian.Uint32(files[root+vectors][4*(r.Row*file.Dimension+i):]))
		}
		matrix[r.Blob] = vec
		prints[r.Blob] = testcheck.Must(mediaFingerprint(data))(t)
	}
	ids := slices.Sorted(maps.Keys(matrix))
	if len(ids)*file.Dimension*4 != len(files[root+vectors]) {
		t.Fatal("image rows do not cover the vector file")
	}
	space := embedding.VectorSpace{Modality: file.Kind, Model: file.Model, Processor: file.Identity, Template: file.Space, Dimensions: file.Dimension, Numerics: "float32"}
	entries := nearEntryRows(t, files[root+entry])
	return space, matrix, prints, entries
}

func TestMediaCopiesWithDifferentCaptionsShareAVerifiedLink(t *testing.T) {
	t.Parallel()
	space, matrix, prints, entries := stageImages(t, referenceStageVectorsAndEntries(t))
	limits := map[string]float64{}
	for _, row := range entries {
		if row.Table == "threshold" {
			var v struct{ Name, Value, Status string }
			testcheck.NoError(t, json.Unmarshal(row.Row, &v))
			if v.Status != "uncalibrated" {
				t.Fatalf("unexpected media calibration %+v", v)
			}
			limits[v.Name] = testcheck.Must(strconv.ParseFloat(v.Value, 64))(t)
		}
	}
	defaults := testcheck.Must(mediaLimits())(t)
	if len(limits) != 4 || len(defaults) != len(limits) {
		t.Fatal("missing media thresholds")
	}
	for name, value := range defaults {
		if got, ok := limits["media-near."+name]; !ok || got != value {
			t.Fatalf("default %s differs from recorded threshold", name)
		}
	}
	recording := PanelImages{Space: space, Vectors: matrix}
	candidates := testcheck.Must(recording.pairs(t.Context(), prints))(t)
	var got []string
	for _, pair := range candidates {
		want := float64(pair.distance) <= limits["media-near.max_distance"] && pair.aspect <= limits["media-near.max_aspect"] && pair.colour <= limits["media-near.max_colour"]
		if pair.verified != want || pair.similarity < limits["media-near.min_similarity"] {
			t.Fatal("wrong media limits")
		}
		linked := 0
		if pair.verified {
			linked = 1
		}
		got = append(got, dumpRow(map[string]any{"a": pair.a, "b": pair.b, "similarity": decimals(pair.similarity), "aspect": decimals(pair.aspect), "colour": decimals(pair.colour), "distance": pair.distance, "verified": linked}))
	}
	slices.Sort(got)
	requireCloseRows(t, "media_near_pair", got, tableRows(t, entries, "media_near_pair"), declaredTolerance(t, GoldenEntryTolerance))
	for _, row := range entries {
		if row.Table != "media_fingerprint" {
			continue
		}
		var want struct {
			SHA256, Hashes, Colour string
			Version, Width, Height int
		}
		testcheck.NoError(t, json.Unmarshal(row.Row, &want))
		p := prints[want.SHA256]
		var hashes, colour []string
		for _, h := range p.hashes {
			hashes = append(hashes, fmt.Sprintf("%016x", h))
		}
		for _, c := range p.colour {
			colour = append(colour, fmt.Sprintf("%.4f", c))
		}
		if want.Version != 1 || want.Width != p.width || want.Height != p.height || string(testcheck.Must(json.Marshal(hashes))(t)) != want.Hashes || string(testcheck.Must(json.Marshal(colour))(t)) != want.Colour {
			t.Errorf("fingerprint mismatch %s", want.SHA256)
		}
	}
	checkVerifiedCopies(t)
}

// checkVerifiedCopies plants a cropped picture with a different caption and
// an unrelated one with the same colours. Give the shortlist every pair so
// the vector score alone would wrongly join the unrelated picture.
func checkVerifiedCopies(t *testing.T) {
	t.Helper()
	img := image.NewRGBA(image.Rect(0, 0, 100, 100))
	reversed := image.NewRGBA(img.Bounds())
	for y := range 100 {
		for x := range 100 {
			pixel := color.RGBA{uint8((x*x + 3*y) / 10), uint8(5*x + y), uint8(x ^ y), 255}
			img.SetRGBA(x, y, pixel)
			reversed.SetRGBA(99-x, y, pixel)
		}
	}
	encode := func(img image.Image) []byte {
		var data bytes.Buffer
		testcheck.NoError(t, png.Encode(&data, img))
		return data.Bytes()
	}
	whole, crop, other := encode(img), encode(img.SubImage(image.Rect(4, 0, 100, 100))), encode(reversed)
	if _, err := mediaFingerprint(whole[:len(whole)-1]); err == nil {
		t.Fatal("truncated PNG received a link")
	}
	pictures := map[string][]byte{"source A/first caption": whole, "source B/new caption": whole, "source C/cropped": crop, "source A/distinct": other}
	space := embedding.VectorSpace{Modality: "image", Model: "shared", Processor: "fixture", Dimensions: 2, Numerics: "unit f32"}
	recording := PanelImages{Space: space, Vectors: map[string][]float32{}, MaxPixels: 10000}
	conversations := map[string]referenceConversation{}
	for id, data := range pictures {
		blob := artifact.SHA256Hex(data)
		encoded := base64.StdEncoding.EncodeToString(data)
		recording.Vectors[blob] = []float32{1, 0}
		turn := dataset.MediaTurn(dataset.RoleUser, "image", &encoded)
		turn.Payload = testcheck.Must(artifact.EncodeRecordJSON(blob))(t)
		conversations[id] = referenceConversation{cleaned: []dataset.ReferenceTurn{turn}}
	}
	membership, summary, err := recording.imageFamilies(t.Context(), conversations, space)
	testcheck.NoError(t, err)
	if summary.Images != 3 || summary.Candidates != 3 || summary.Verified != 1 {
		t.Fatalf("wrong copy evidence %+v", summary)
	}
	first := membership["source A/first caption"]
	if len(membership) != len(pictures) || first == "" || membership["source B/new caption"] != first || membership["source C/cropped"] != first || membership["source A/distinct"] == first {
		t.Fatalf("wrong media families %+v", membership)
	}
}
