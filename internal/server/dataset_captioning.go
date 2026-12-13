package server

import (
	"errors"
	"fmt"
	"io/fs"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/dataset"
	"overgo/internal/fsatomic"
	"overgo/internal/pathidentity"
)

const (
	// captionManifest is the file of a captioned dataset that names each picture and its caption, a line each with
	// a tab between: the manifest MOSS's adapter training reads (trainingworkflow.PictureManifest).
	captionManifest = "manifest.tsv"
	// captionMaxPictures bounds one request, which reads every picture into memory to write it: a thousand
	// pictures is over three times the set MOSS's recorded adapter run trained on (docs/MOSS_IMAGE.md).
	captionMaxPictures = 1024
	// pictureModality is the modality a captioned dataset is registered as, the one its pictures have.
	pictureModality = "image"
)

// captionedPictureTypes are the pictures a captioned dataset holds, by media type, each with the extension its file
// is written under: the formats the dataset registry reads as pictures.
var captionedPictureTypes = map[string]string{"image/png": ".png", "image/jpeg": ".jpg", "image/gif": ".gif"}

// captionedPicture is one picture of the request: the stored picture's id and the caption settled for it.
type captionedPicture struct {
	Image   string `json:"image"`
	Caption string `json:"caption"`
}

// datasetCaptionsRequest names the dataset to make and its pictures, in the order the manifest lists them.
type datasetCaptionsRequest struct {
	Name     string             `json:"name"`
	Pictures []captionedPicture `json:"pictures"`
}

// captionDataset answers POST /datasets/captions: stored pictures, each with the caption a person settled for it,
// become a dataset in the form MOSS's adapter training reads, a folder of the pictures beside a manifest of a
// picture, a tab and its caption a line. Who wrote a caption is not the route's concern: a model that reads pictures
// drafts them on the page and the person corrects them there. A request that cannot be made whole is refused before
// anything is written, and a name whose folder stands is refused, never written over.
func (h *Handler) captionDataset(response http.ResponseWriter, request *http.Request) {
	var body datasetCaptionsRequest
	if !h.decodeBoundedJSON(response, request, &body) || !requireLibraryStore(response, request, h.repository) {
		return
	}
	root := h.config.LibraryIntake.DatasetRoot
	if root == "" {
		writeError(response, http.StatusNotImplemented, errorCodeUnsupportedOperation, "a captioned dataset needs the data root's datasets directory")
		return
	}
	body.Name = strings.TrimSpace(body.Name)
	files, manifest, err := h.captionedFiles(request, root, body)
	if err != nil {
		writeInvalidRequest(response, err)
		return
	}
	directory, err := fsatomic.PublishDirectory(root, body.Name, fsatomic.DirectoryMode, func(stage string) error {
		for name, data := range files {
			if err := os.WriteFile(filepath.Join(stage, name), data, keptFileMode); err != nil {
				return err
			}
		}
		return os.WriteFile(filepath.Join(stage, captionManifest), manifest, keptFileMode)
	})
	if errors.Is(err, fs.ErrExist) {
		err = fmt.Errorf("dataset %s already exists; make the captioned dataset under another name", body.Name)
	}
	if err != nil {
		writeError(response, http.StatusUnprocessableEntity, "library_refused", err.Error())
		return
	}
	registered, err := dataset.RegisterDirectoryDatasetAs(request.Context(), h.repository, body.Name, directory, pictureModality)
	if err != nil {
		writeError(response, http.StatusUnprocessableEntity, "library_refused", errors.Join(err, os.RemoveAll(directory)).Error())
		return
	}
	writeJSON(response, http.StatusOK, map[string]any{
		"name": body.Name, "dataset": registered.Dataset, "commit": registered.Commit.String(), "files": registered.Files, "bytes": registered.Bytes,
		"pictures": len(body.Pictures), "manifest": filepath.Join(directory, captionManifest),
	})
}

// captionedFiles refuses a request that cannot be made whole and answers the dataset's picture files by name and
// its manifest. A picture is named by its place, so the manifest lists the pictures in the request's order; a
// caption is one line, its runs of white space each one space, since a tab or a line's end would end it in the
// manifest.
func (h *Handler) captionedFiles(request *http.Request, root string, body datasetCaptionsRequest) (map[string][]byte, []byte, error) {
	if err := fsatomic.PathComponent(body.Name); err != nil {
		return nil, nil, fmt.Errorf("dataset name %w", err)
	}
	_, taken, err := pathidentity.PresentLink(filepath.Join(root, body.Name))
	if err != nil {
		return nil, nil, err
	}
	if taken {
		return nil, nil, fmt.Errorf("dataset %s already exists; make the captioned dataset under another name", body.Name)
	}
	if len(body.Pictures) == 0 || len(body.Pictures) > captionMaxPictures {
		return nil, nil, fmt.Errorf("a captioned dataset holds between 1 and %d pictures, and the request names %d", captionMaxPictures, len(body.Pictures))
	}
	files, places := make(map[string][]byte, len(body.Pictures)), map[artifact.ID]int{}
	width := len(strconv.Itoa(len(body.Pictures)))
	var manifest strings.Builder
	for index, picture := range body.Pictures {
		place := index + 1
		id, err := artifact.ParseID(picture.Image)
		if err != nil {
			return nil, nil, fmt.Errorf("picture %d: %w", place, err)
		}
		if earlier, twice := places[id]; twice {
			return nil, nil, fmt.Errorf("picture %d is picture %d again", place, earlier)
		}
		places[id] = place
		content, found, err := artifact.ReadContent(request.Context(), h.repository, id)
		if err != nil || !found {
			return nil, nil, errors.Join(fmt.Errorf("picture %d is not stored", place), err)
		}
		extension, known := captionedPictureTypes[content.Descriptor.MediaType]
		if !known {
			return nil, nil, fmt.Errorf("picture %d is %s; a captioned dataset holds PNG, JPEG and GIF pictures", place, content.Descriptor.MediaType)
		}
		caption := strings.Join(strings.Fields(picture.Caption), " ")
		if caption == "" {
			return nil, nil, fmt.Errorf("picture %d has no caption", place)
		}
		name := fmt.Sprintf("%0*d%s", width, place, extension)
		files[name] = content.Data
		manifest.WriteString(name + "\t" + caption + "\n")
	}
	return files, []byte(manifest.String()), nil
}
