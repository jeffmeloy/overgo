package dataset

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"image"
	"image/color"
	"image/draw"
	_ "image/jpeg"
	"image/png"
	"maps"
	"math"
	"math/bits"
	"slices"
	"strconv"
	"testing"

	"overgo/internal/embedding"
	"overgo/internal/testcheck"
)

// combine_sharegpt/media/near.py, FINGERPRINT_VERSION 1. The first hash is
// the complete picture. A crop can match a whole picture on either side.
type mediaPrint struct {
	width, height int
	hashes        []uint64
	colour        [3]float64
}

func mediaFingerprint(data []byte) (mediaPrint, error) {
	record := identifiedMedia(data)
	if record.Kind != "image" || record.Complete == nil || !*record.Complete {
		return mediaPrint{}, fmt.Errorf("incomplete or unsupported image %s", record.SHA256)
	}
	decoded, _, err := image.Decode(bytes.NewReader(data))
	if err != nil {
		return mediaPrint{}, err
	}
	w, h := decoded.Bounds().Dx(), decoded.Bounds().Dy()
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	draw.Draw(img, img.Bounds(), image.White, image.Point{}, draw.Src)
	draw.Draw(img, img.Bounds(), decoded, decoded.Bounds().Min, draw.Over)
	fp := mediaPrint{width: w, height: h}
	grey := make([]float64, w*h)
	for i := range grey {
		rgb := img.Pix[4*i:][:3]
		for k, c := range rgb {
			fp.colour[k] += float64(c)
		}
		grey[i] = float64(299*int(rgb[0])+587*int(rgb[1])+114*int(rgb[2])) / 1000
	}
	for i, c := range fp.colour {
		fp.colour[i] = math.RoundToEven(c/float64(w*h)/255*1e4) / 1e4
	}
	add := func(top, bottom, left, right int) {
		cut := func(n, m int) int { return (n*m + 50) / 100 }
		box := image.Rect(cut(w, left), cut(h, top), w-cut(w, right), h-cut(h, bottom))
		if box.Empty() {
			box = img.Bounds()
		}
		fp.hashes = append(fp.hashes, cropHash(grey, w, box))
	}
	for _, m := range []int{0, 3, 6, 9} {
		add(m, m, m, m)
	}
	for _, m := range []int{4, 8} {
		add(m, 0, 0, 0)
		add(0, m, 0, 0)
		add(0, 0, m, 0)
		add(0, 0, 0, m)
		add(m, 0, m, 0)
		add(m, 0, 0, m)
		add(0, m, m, 0)
		add(0, m, 0, m)
	}
	return fp, nil
}

// cropHash uses the low 8 by 8 orthonormal DCT coefficients of a 32 by
// 32 area reduction. Round before thresholding so a flat input stays flat.
func cropHash(grey []float64, stride int, box image.Rectangle) uint64 {
	const side = 32
	const low = 8
	var area [side][side]float64
	for y := range side {
		top := box.Min.Y + y*box.Dy()/side
		bottom := max(top+1, box.Min.Y+(y+1)*box.Dy()/side)
		for x := range side {
			left := box.Min.X + x*box.Dx()/side
			right := max(left+1, box.Min.X+(x+1)*box.Dx()/side)
			for j := top; j < bottom; j++ {
				for _, v := range grey[j*stride+left : j*stride+right] {
					area[y][x] += v
				}
			}
			area[y][x] /= float64((bottom - top) * (right - left))
		}
	}
	var basis, rows [low][side]float64
	for k := range low {
		scale := math.Sqrt(2.0 / side)
		if k == 0 {
			scale = math.Sqrt(1.0 / side)
		}
		for n := range side {
			basis[k][n] = scale * math.Cos(math.Pi*float64((2*n+1)*k)/(2*side))
			for x := range side {
				rows[k][x] += basis[k][n] * area[n][x]
			}
		}
	}
	var coeff [low * low]float64
	for y := range low {
		for x := range low {
			var sum float64
			for n := range side {
				sum += rows[y][n] * basis[x][n]
			}
			coeff[y*low+x] = math.RoundToEven(sum * 1e6)
		}
	}
	order := coeff
	slices.Sort(order[:])
	median := (order[len(order)/2] + order[len(order)/2-1]) / 2
	var hash uint64
	for _, value := range coeff {
		hash <<= 1
		if value > median {
			hash++
		}
	}
	return hash
}

// mediaDistance separates the vector shortlist from the three pixel checks.
func mediaDistance(a, b mediaPrint) (int, float64, float64) {
	distance := 64
	for i := range a.hashes {
		distance = min(distance, bits.OnesCount64(a.hashes[0]^b.hashes[i]), bits.OnesCount64(b.hashes[0]^a.hashes[i]))
	}
	ratio := func(p mediaPrint) float64 { return math.Log(float64(p.width) / float64(p.height)) }
	var total float64
	for i, v := range a.colour {
		d := v - b.colour[i]
		total += d * d
	}
	return distance, roundDecimals(math.Abs(ratio(a) - ratio(b))), roundDecimals(math.Sqrt(total))
}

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
		if media := identifiedMedia(data); media.Kind == "image" && len(name) > len(referenceCorpus) && name[:len(referenceCorpus)] == referenceCorpus {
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
	ids := slices.Sorted(maps.Keys(matrix))
	var rows [][]float32
	for _, id := range ids {
		rows = append(rows, matrix[id])
	}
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
	if len(limits) != 4 {
		t.Fatal("missing media thresholds")
	}
	verify := func(distance int, aspect, colour float64) bool {
		return float64(distance) <= limits["media-near.max_distance"] && aspect <= limits["media-near.max_aspect"] && colour <= limits["media-near.max_colour"]
	}
	// The pinned stage requests ten neighbours. Its four images fit in one shortlist.
	candidates := testcheck.Must(nearestPairs(t.Context(), rows, ids, space, 10, limits["media-near.min_similarity"]))(t)
	var got []string
	for pair, score := range candidates {
		a, b := ids[pair[0]], ids[pair[1]]
		distance, aspect, colour := mediaDistance(prints[a], prints[b])
		linked := 0
		if verify(distance, aspect, colour) {
			linked = 1
		}
		got = append(got, dumpRow(map[string]any{"a": a, "b": b, "similarity": decimals(score), "aspect": decimals(aspect), "colour": decimals(colour), "distance": distance, "verified": linked}))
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
	checkVerifiedCopies(t, verify)
}

// checkVerifiedCopies plants a cropped picture with a different caption and
// an unrelated one with the same colours. Give the shortlist every pair so
// the vector score alone would wrongly join the unrelated picture.
func checkVerifiedCopies(t *testing.T, verify func(int, float64, float64) bool) {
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
	byDigest := map[string]mediaPrint{}
	for _, data := range pictures {
		id := identifiedMedia(data).SHA256
		if _, ok := byDigest[id]; !ok {
			byDigest[id] = testcheck.Must(mediaFingerprint(data))(t)
		}
	}
	if len(byDigest) != 3 {
		t.Fatalf("got %d distinct media inputs", len(byDigest))
	}
	links := map[string][]string{}
	ids := slices.Sorted(maps.Keys(byDigest))
	for i, a := range ids {
		for _, b := range ids[i+1:] {
			if verify(mediaDistance(byDigest[a], byDigest[b])) {
				key := "verified:" + a + "/" + b
				links[a] = append(links[a], key)
				links[b] = append(links[b], key)
			}
		}
	}
	var records []RelatedRecord
	for name, data := range pictures {
		digest := identifiedMedia(data).SHA256
		records = append(records, RelatedRecord{ID: name, Keys: append(slices.Clone(links[digest]), "bytes:"+digest)})
	}
	groups := testcheck.Must(GroupRelated(records))(t)
	slices.Reverse(records)
	if !slices.Equal(groups, testcheck.Must(GroupRelated(records))(t)) {
		t.Fatal("ingest order changed the links")
	}
	membership := map[string]string{}
	for _, r := range groups {
		membership[r.ID] = r.Group
	}
	first := membership["source A/first caption"]
	if len(groups) != len(pictures) || first == "" || membership["source B/new caption"] != first || membership["source C/cropped"] != first || membership["source A/distinct"] == first {
		t.Fatalf("wrong media families %+v", membership)
	}
}
