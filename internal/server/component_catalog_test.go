package server

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"math/rand"
	"net/http"
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/gguf"
	"overgo/internal/modelartifact"
	"overgo/internal/overgodb"
	"overgo/internal/testcheck"
)

// TestSimilarComponentsSpanStoreCatalog pins the component-catalog row: the
// similarity endpoint retrieves from the store's committed cross-model
// measurement catalog -- neighbors span every measured model, labeled and
// inspectable -- and the algorithm is unchanged (rank-footrule over
// distribution-free descriptors). Where several models hold the tensor, the
// served model's is the target.
func TestSimilarComponentsSpanStoreCatalog(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	store := testcheck.Must(overgodb.Create(root))(t)
	ctx := t.Context()
	generator := rand.New(rand.NewSource(11))
	var servedPath, servedModel string
	for index, name := range []string{"catalog-model-alpha", "catalog-model-beta"} {
		path := filepath.Join(t.TempDir(), name+".gguf")
		var tensors []gguf.TensorData
		for _, tensor := range []string{"blk.0.attn_q.weight", "blk.0.ffn_gate.weight", "output_norm.weight"} {
			raw := make([]byte, 64*4)
			for i := range 64 {
				binary.LittleEndian.PutUint32(raw[i*4:], math.Float32bits(float32(generator.NormFloat64())*float32(index+1)))
			}
			tensors = append(tensors, gguf.TensorData{
				Name: tensor, Shape: []uint64{8, 8}, Type: gguf.DTypeF32, Data: bytes.NewReader(raw),
			})
		}
		testcheck.NoError(t, gguf.WriteFileExclusive(path, nil, tensors, gguf.WriteOptions{}))
		file := testcheck.Must(gguf.Open(path))(t)
		inv := testcheck.Must(modelartifact.FromGGUF(file, artifact.KindModel))(t)
		measurement := testcheck.Must(modelartifact.MeasureGGUF(inv.TensorInventory, file, modelartifact.MeasurementPolicy{
			MaxSamplesPerTensor: 64, MaxReadBytes: 1 << 20,
		}))(t)
		testcheck.NoError(t, file.Close())
		modelID := inv.Manifest.ID
		if index == 0 {
			servedPath, servedModel = path, inv.TensorInventory.Owner.String()
		}
		if _, err := store.Commit(ctx, artifact.Batch{
			Key:       fmt.Sprintf("catalog/model/%d", index),
			Artifacts: []artifact.Descriptor{{ID: modelID}},
		}); err != nil {
			t.Fatal(err)
		}
		inventoryContent := testcheck.Must(inv.TensorInventory.Content())(t)
		if _, err := store.Commit(ctx, artifact.Batch{
			Key:      fmt.Sprintf("catalog/inventory/%d", index),
			Contents: []artifact.Content{inventoryContent},
			Lineage: []artifact.Lineage{{
				Child: inv.TensorInventory.ID, Parent: modelID, Relation: artifact.RelationDerivedFrom,
			}},
		}); err != nil {
			t.Fatal(err)
		}
		batch := testcheck.Must(measurement.Batch(fmt.Sprintf("catalog/measurement/%d", index)))(t)
		if _, err := store.Commit(ctx, batch); err != nil {
			t.Fatal(err)
		}
	}
	testcheck.NoError(t, store.Close())

	handler := testcheck.Must(New(Config{ModelID: testModelID, MaxTokens: testMaxTokens, OvergoDBPath: root},
		tensorPathGenerator{fakeGenerator: &fakeGenerator{}, path: servedPath}))(t)
	t.Cleanup(func() { _ = handler.Close() })
	response := serveTestRequest(handler, http.MethodGet, "/analyze/tensors/similar?name=blk.0.attn_q.weight&k=5", "")
	if response.Code != http.StatusOK {
		t.Fatalf("status=%d body=%s", response.Code, response.Body.String())
	}
	var result analyzeTensorsSimilarResponse
	testcheck.NoError(t, json.Unmarshal(response.Body.Bytes(), &result))
	if result.Pool != "store-catalog" {
		t.Fatalf("pool = %q, want store-catalog", result.Pool)
	}
	if result.Metric != "rank-footrule" {
		t.Fatalf("metric = %q; the pool source changes, the algorithm does not", result.Metric)
	}
	if result.Target.Model != servedModel || len(result.Neighbors) != 5 {
		t.Fatalf("target=%+v neighbors=%d", result.Target, len(result.Neighbors))
	}
	models := map[string]bool{}
	for _, neighbor := range result.Neighbors {
		if neighbor.Model == "" {
			t.Fatalf("neighbor %q lacks a model label", neighbor.Name)
		}
		models[neighbor.Model] = true
	}
	if len(models) < 2 {
		t.Fatalf("neighbors span %d model(s), want cross-model retrieval", len(models))
	}
}
