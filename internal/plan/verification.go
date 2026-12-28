package plan

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/gitauthority"
	"overgo/internal/overgodb"
)

// VerificationTrailer pins an immutable OvergoDB document to the history
// that approved it. A write without a successful Git landing grants nothing.
const VerificationTrailer = "Campaign-Evidence"

const verificationSchema = "overgo.campaign-verification.v1"

// Verification holds no executable work. Obligations and paired protocols
// describe the archived campaign only and are never inherited by a new one.
type Verification struct {
	ClosingBaseline *ClosingBaseline     `json:"closing_baseline,omitempty"`
	Replacements    []Replacement        `json:"replacements,omitempty"`
	Obligations     []CampaignObligation `json:"campaign_obligations,omitempty"`
	PairedEvidence  []string             `json:"campaign_paired_evidence,omitempty"`
}

func verificationStore(root string) (string, error) {
	local := filepath.Join(root, "overgodb-store")
	if overgodb.Initialized(local) {
		return local, nil
	}
	roots, err := dataroot.Resolve()
	return roots.Store, err
}

// ReadVerification reads the exact record a landing named, refusing absent
// or corrupt evidence instead of falling back to a different campaign.
func ReadVerification(ctx context.Context, root, name string) (Verification, error) {
	id, err := artifact.ParseID(name)
	if err != nil {
		return Verification{}, err
	}
	path, err := verificationStore(root)
	if err != nil {
		return Verification{}, err
	}
	db, err := overgodb.OpenReadOnly(path)
	if err != nil {
		return Verification{}, err
	}
	v, err := artifact.RequireJSON[Verification](ctx, db, artifact.DocumentContract{Kind: artifact.KindEvidence, MediaType: artifact.JSONMediaType, Schema: verificationSchema}, id)
	return v, errors.Join(err, db.Close())
}

// Standing returns the durable approvals and baseline on revision's first
// parent line. Ordinary dispatch only reads the queue and needs no database.
func Standing(ctx context.Context, root, revision string) (Verification, error) {
	if _, err := os.Stat(filepath.Join(root, ".git")); errors.Is(err, os.ErrNotExist) {
		return Verification{}, nil
	} else if err != nil {
		return Verification{}, err
	}
	raw, err := gitauthority.Query(ctx, root, "log", "--first-parent", "-1", "--grep=^"+VerificationTrailer+": ", "--format=%(trailers:key="+VerificationTrailer+",valueonly)", revision, "--", Path)
	if err != nil {
		return Verification{}, err
	}
	if len(raw) == 0 {
		return Verification{}, nil
	}
	name := strings.TrimSpace(string(raw))
	if name == "" {
		return Verification{}, fmt.Errorf("plan: missing %s identity", VerificationTrailer)
	}
	return ReadVerification(ctx, root, name)
}

// Apply carries approvals only under their original baseline. A newly
// adopted baseline has to establish its own comparisons.
func (v Verification) Apply(d Plan) Plan {
	if d.ClosingBaseline != nil && (v.ClosingBaseline == nil || *v.ClosingBaseline != *d.ClosingBaseline) {
		return d
	}
	d.ClosingBaseline = v.ClosingBaseline
	for _, p := range v.Replacements {
		if !slices.Contains(d.Replacements, p) {
			d.Replacements = append(d.Replacements, p)
		}
	}
	return d
}

// FinishQueue publishes the spent campaign's verification inputs before
// its final step leaves the queue. The Git trailer selects the record even
// after subsequent queue edits. Never clear pending work or decisions.
func FinishQueue(ctx context.Context, root, head string, d Plan) (Plan, string, error) {
	if len(d.Items) != 0 || len(d.Decisions) != 0 || len(d.Answered) != 0 || len(d.Retired) != 0 {
		return d, "", nil
	}
	empty := Plan{Items: []Item{}}
	if d.ClosingBaseline == nil && len(d.Replacements)+len(d.Obligations)+len(d.PairedEvidence) == 0 {
		return empty, "", nil
	}
	prior, err := Standing(ctx, root, head)
	if err != nil {
		return d, "", err
	}
	d = prior.Apply(d)
	if err := Validate(d); err != nil {
		return d, "", err
	}
	record := Verification{d.ClosingBaseline, d.Replacements, d.Obligations, d.PairedEvidence}
	content, err := artifact.JSONContent(artifact.DocumentContract{Kind: artifact.KindEvidence, MediaType: artifact.JSONMediaType, Schema: verificationSchema}, record)
	if err != nil {
		return d, "", err
	}
	evidence, err := publishEvidence(ctx, root, content, VerificationTrailer)
	if err != nil {
		return d, "", err
	}
	return empty, evidence, nil
}

// PublishTrial binds the row verdicts to the exact tree the gate checked.
// A repeat of the same judgment reuses its document. Only the commit
// naming it establishes that an attempt landed.
func PublishTrial(ctx context.Context, root, tree string, results map[string]string) (string, error) {
	record := struct {
		Tree    string            `json:"tree"`
		Results map[string]string `json:"results"`
	}{tree, results}
	content, err := artifact.JSONContent(artifact.DocumentContract{Kind: artifact.KindEvidence, MediaType: artifact.JSONMediaType, Schema: "overgo.trial-outcome.v1"}, record)
	if err != nil {
		return "", err
	}
	return publishEvidence(ctx, root, content, "Trial-Evidence")
}

func publishEvidence(ctx context.Context, root string, content artifact.Content, trailer string) (string, error) {
	id := content.Descriptor.ID.String()
	path, err := verificationStore(root)
	if err != nil {
		return "", err
	}
	db, err := overgodb.Open(path)
	if err != nil {
		return "", err
	}
	_, err = artifact.Publish(ctx, db, artifact.Batch{Key: "campaign/" + id, Contents: []artifact.Content{content}, Artifacts: []artifact.Descriptor{content.Descriptor}})
	if err = errors.Join(err, db.Close()); err != nil {
		return "", err
	}
	return trailer + ": " + id, nil
}
