package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/audioparity"
	"overgo/internal/dataroot"
	"overgo/internal/modelartifact"
	"overgo/internal/overgodb"
)

// audioOracleParity is validate -parity audio-oracle: it verifies and
// publishes one immutable external audio-oracle election, or with
// -transducer-capture the native transducer traces of a registered model.
func audioOracleParity(flags *flag.FlagSet, args []string) error {
	recordPath := flags.String("election", "", "canonical election JSON")
	modelRoot := flags.String("model-root", "", "local model Git worktree")
	datasetRoot := flags.String("dataset-root", "", "local dataset Git worktree")
	capturePath := flags.String("capture", "", "optional source-bound encoder capture JSON")
	captureSource := flags.String("capture-source", "", "capture script required with -capture")
	captureTensors := flags.String("capture-tensors", "", "captured Safetensors file required with -capture")
	transducer := flags.Bool("transducer-capture", false, "publish native transducer traces for an already registered model")
	if err := flags.Parse(args); err != nil {
		return err
	}
	if *transducer {
		if flags.NArg() != 0 || *capturePath == "" || *captureSource == "" || *captureTensors == "" || *recordPath != "" || *modelRoot != "" || *datasetRoot != "" {
			return errors.New("validate -parity audio-oracle: transducer capture requires only capture, capture-source and capture-tensors")
		}
		roots, err := dataroot.Resolve()
		if err != nil {
			return err
		}
		store, err := overgodb.Open(roots.Store)
		if err != nil {
			return err
		}
		defer store.Close()
		id, err := audioparity.PublishTransducerCapture(context.Background(), store, *capturePath, *captureSource, *captureTensors)
		if err != nil {
			return err
		}
		fmt.Printf("transducer capture=%s; source/model/tensor identities verified; Go parity, quality evaluation, training and GPU execution did not run\n", id)
		return nil
	}
	if flags.NArg() != 0 || *recordPath == "" || *modelRoot == "" || *datasetRoot == "" {
		return fmt.Errorf("usage: %s -election <json> -model-root <directory> -dataset-root <directory>", flags.Name())
	}
	if (*capturePath == "") != (*captureSource == "") || (*capturePath == "") != (*captureTensors == "") {
		return errors.New("validate -parity audio-oracle: capture requires report, source and tensor paths together")
	}
	roots, err := dataroot.Resolve()
	if err != nil {
		return err
	}
	encoded, err := os.ReadFile(*recordPath)
	if err != nil {
		return err
	}
	if len(encoded) == 0 || len(encoded) > artifact.MaxContentBytes {
		return errors.New("validate -parity audio-oracle: election document size is invalid")
	}
	election, err := audioparity.NormalizeElection(encoded)
	if err != nil {
		return err
	}
	ctx := context.Background()
	if err := election.VerifyInstalled(ctx, *modelRoot, *datasetRoot); err != nil {
		return err
	}
	inventory, err := modelartifact.FromHFPath(*modelRoot)
	if err != nil {
		return err
	}
	qualification, err := audioparity.QualifyAudioArtifact(ctx, election, inventory, *modelRoot)
	if err != nil {
		return err
	}
	if !qualification.Loadable {
		return fmt.Errorf("validate -parity audio-oracle: artifact is not loadable: %s", strings.Join(qualification.Refusals, "; "))
	}
	store, err := overgodb.Open(roots.Store)
	if err != nil {
		return err
	}
	defer store.Close()
	current, found, err := store.ResolveAlias(ctx, audioparity.FirstOfflineASRAlias)
	if err != nil {
		return err
	}
	qualified, qualificationFound, err := store.ResolveAlias(ctx, qualification.Alias())
	if err != nil {
		return err
	}
	if found && current == election.ID && qualificationFound && qualified == qualification.ID {
		if err := publishCapture(ctx, store, election, *capturePath, *captureSource, *captureTensors); err != nil {
			return err
		}
		return writeSummary(election, qualification, true)
	}
	batch, err := election.Batch("audio/oracle/qualification/" + qualification.ID.DigestHex())
	if err != nil {
		return err
	}
	if found {
		batch.Aliases[0] = artifact.AliasMove(batch.Aliases[0].Name, batch.Aliases[0].Target, current)
	}
	locations, err := electionLocations(election, *modelRoot, *datasetRoot)
	if err != nil {
		return err
	}
	batch.Locations = locations
	var previousQualification *artifact.ID
	if qualificationFound {
		previousQualification = &qualified
	}
	if err := qualification.AugmentBatch(&batch, inventory, previousQualification); err != nil {
		return err
	}
	if err := modelartifact.PreserveRawFileDescriptors(ctx, store, &batch); err != nil {
		return err
	}
	if _, err := artifact.CommitBatch(ctx, store, batch); err != nil {
		return err
	}
	if err := publishCapture(ctx, store, election, *capturePath, *captureSource, *captureTensors); err != nil {
		return err
	}
	return writeSummary(election, qualification, false)
}

func publishCapture(ctx context.Context, repository artifact.Repository, election audioparity.Election, report, source, tensors string) error {
	if report == "" {
		return nil
	}
	id, err := audioparity.PublishEncoderCapture(ctx, repository, election, report, source, tensors)
	if err != nil {
		return err
	}
	fmt.Printf("encoder capture=%s; verified source and tensor identities; Go numerical parity, training and device execution did not run\n", id)
	return nil
}

func electionLocations(election audioparity.Election, modelRoot, datasetRoot string) ([]artifact.LocationEvent, error) {
	locations := make([]artifact.LocationEvent, 0, len(election.Files)+2)
	appendLocation := func(id artifact.ID, kind artifact.LocationKind, value string) error {
		location, err := artifact.CanonicalLocalLocation(id, kind, value)
		if err != nil {
			return err
		}
		locations = append(locations, artifact.LocationEvent{Location: location, Action: artifact.LocationAdd})
		return nil
	}
	if err := appendLocation(election.Model.ID, artifact.LocationDirectory, modelRoot); err != nil {
		return nil, err
	}
	for _, file := range election.Files {
		if err := appendLocation(file.Artifact, artifact.LocationFile, filepath.Join(modelRoot, filepath.FromSlash(file.Path))); err != nil {
			return nil, err
		}
	}
	if err := appendLocation(election.Dataset.Artifact, artifact.LocationFile, filepath.Join(datasetRoot, filepath.FromSlash(election.Dataset.Path))); err != nil {
		return nil, err
	}
	return locations, nil
}

func writeSummary(election audioparity.Election, qualification audioparity.AudioArtifactQualification, existing bool) error {
	summary := election.Summary()
	fmt.Printf(
		"audio oracle election=%s qualification=%s model=%s files=%d fixtures=%d standard=%d equivalent=%d cpu_wall_ns=%d existing=%t; audit: every tracked model byte, tensor name and shape, architecture recipe, tokenizer, preprocessing asset, source commit, corpus shard, transcript, runtime, license, and reopen condition is bound\n",
		election.ID, qualification.ID, election.Model.ID, len(election.Files), summary.Fixtures,
		summary.StandardMatches, summary.EquivalentMatches, summary.WallNS, existing,
	)
	return nil
}
