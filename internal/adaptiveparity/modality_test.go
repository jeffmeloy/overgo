package adaptiveparity

import (
	"fmt"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/modelrecipe"
	"overgo/internal/recipe"
	"overgo/internal/recipecontract"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

func TestTypedImageRecipeSelectsRuntimeWithoutPlacement(t *testing.T) {
	t.Parallel()
	modelID := testutil.ArtifactID(t, artifact.KindModel, "typed-image-modality")
	profileID := testutil.ArtifactID(t, artifact.KindProfile, "typed-image-profile")
	tests := []struct {
		prepare recipe.ModuleID
		profile artifact.ID
		want    []recipecontract.Modality
	}{
		{modelrecipe.ModuleLatentImagePrepare, profileID, []recipecontract.Modality{recipecontract.ModalityText}},
		{modelrecipe.ModuleOscillatorImagePrepare, artifact.ID{}, []recipecontract.Modality{recipecontract.ModalityTable}},
		{modelrecipe.ModuleRoutedImagePrepare, profileID, []recipecontract.Modality{recipecontract.ModalityText}},
	}
	for _, test := range tests {
		definition := testcheck.Must(modelrecipe.GenerationDefinition(test.prepare, modelID, test.profile))(t)
		before := testcheck.Must(compileModalitySignature(definition))(t)
		for index := range definition.Nodes {
			definition.Nodes[index].Placement = recipe.PlacementDevice
		}
		after := testcheck.Must(compileModalitySignature(definition))(t)
		if !slices.Equal(before.Inputs, test.want) || !slices.Equal(after.Inputs, test.want) || !slices.Equal(before.Outputs, after.Outputs) {
			t.Fatalf("modality before=%+v after=%+v want inputs=%v", before, after, test.want)
		}
	}
}

func TestTypedVideoRecipeSelectsSemanticsWithoutPlacement(t *testing.T) {
	t.Parallel()
	modelID := testutil.ArtifactID(t, artifact.KindModel, "typed-video-modality")
	profileID := testutil.ArtifactID(t, artifact.KindProfile, "typed-video-profile")
	tests := []struct {
		define func(artifact.ID, artifact.ID) (recipe.Definition, error)
		want   []recipecontract.Modality
	}{
		{func(model, profile artifact.ID) (recipe.Definition, error) {
			return modelrecipe.GenerationDefinition(modelrecipe.ModuleLatentVideoPrepare, model, profile)
		}, []recipecontract.Modality{recipecontract.ModalityText}},
		{modelrecipe.ReferenceVideoEditDefinition, []recipecontract.Modality{recipecontract.ModalityText, recipecontract.ModalityVideo}},
	}
	for _, test := range tests {
		definition := testcheck.Must(test.define(modelID, profileID))(t)
		before := testcheck.Must(compileModalitySignature(definition))(t)
		for index := range definition.Nodes {
			definition.Nodes[index].Placement = recipe.PlacementDevice
		}
		after := testcheck.Must(compileModalitySignature(definition))(t)
		if !slices.Equal(before.Inputs, test.want) || !slices.Equal(after.Inputs, test.want) || !slices.Equal(before.Outputs, []recipecontract.Modality{recipecontract.ModalityVideo}) || !slices.Equal(before.Outputs, after.Outputs) {
			t.Fatalf("modality before=%+v after=%+v want inputs=%v", before, after, test.want)
		}
	}
}

type unlimitedOCRRow struct {
	Kind        string
	Coordinates [4]int
	Text        string
}

func TestUnlimitedOCRLayoutMetrics(t *testing.T) {
	rows := testcheck.Must(parseUnlimitedOCRRows("title [1, 2, 3, 4]alpha\ntext [5, 6, 7, 8]beta"))(t)
	if len(rows) != 2 || rows[1].Kind != "text" || rows[1].Coordinates != [4]int{5, 6, 7, 8} || rows[1].Text != "beta" {
		t.Fatalf("rows = %+v", rows)
	}
	if distance := runeEditDistance("Line 17.", "Line 17"); distance != 1 {
		t.Fatalf("edit distance = %d", distance)
	}
}

func parseUnlimitedOCRRows(text string) ([]unlimitedOCRRow, error) {
	lines := strings.Split(strings.TrimSpace(text), "\n")
	rows := make([]unlimitedOCRRow, len(lines))
	for index, line := range lines {
		head, body, ok := strings.Cut(line, "]")
		if !ok {
			return nil, fmt.Errorf("row %d of Unlimited OCR output lacks coordinates", index)
		}
		row := unlimitedOCRRow{Text: body}
		matched, err := fmt.Sscanf(head, "%s [%d, %d, %d, %d",
			&row.Kind, &row.Coordinates[0], &row.Coordinates[1], &row.Coordinates[2], &row.Coordinates[3])
		if err != nil || matched != 5 {
			return nil, fmt.Errorf("row %d of Unlimited OCR output has an invalid header", index)
		}
		rows[index] = row
	}
	return rows, nil
}

func runeEditDistance(leftText, rightText string) int {
	left, right := []rune(leftText), []rune(rightText)
	row := make([]int, len(right)+1)
	for index := range row {
		row[index] = index
	}
	for leftIndex, leftRune := range left {
		previous := row[0]
		row[0] = leftIndex + 1
		for rightIndex, rightRune := range right {
			above := row[rightIndex+1]
			cost := 0
			if leftRune != rightRune {
				cost = 1
			}
			row[rightIndex+1] = min(row[rightIndex+1]+1, row[rightIndex]+1, previous+cost)
			previous = above
		}
	}
	return row[len(right)]
}
