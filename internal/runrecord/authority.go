package runrecord

import (
	"errors"
	"fmt"
	"strings"
	"sync"

	"overgo/internal/artifact"
)

const (
	AdmissionBindingMediaType = "application/vnd.overgo.admission-binding+json"
	AdmissionBindingSchema    = "overgo/admission-binding/v1"
)

// AuthorityDomain names one independent authority.
type AuthorityDomain struct {
	Name     string      `json:"name"`
	Identity artifact.ID `json:"identity"`
}

// AdmissionBinding binds one generation's proposer, evaluator and decider to
// three distinct authority domains.
type AdmissionBinding struct {
	Version       uint16          `json:"version"`
	Generation    uint32          `json:"generation"`
	Proposer      AuthorityDomain `json:"proposer"`
	Evaluator     AuthorityDomain `json:"evaluator"`
	Decider       AuthorityDomain `json:"decider"`
	SealedInputs  artifact.ID     `json:"sealed_inputs"`
	CleanWorker   artifact.ID     `json:"clean_worker"`
	PriorApproval artifact.ID     `json:"prior_approval,omitzero"`
	ID            artifact.ID     `json:"-"`
}

var admissionBindingCodec = sync.OnceValue(func() artifact.DocumentCodec[AdmissionBinding] {
	return artifact.JSONDocumentCodec(
		"admission binding", artifact.KindEvidence, AdmissionBindingMediaType, AdmissionBindingSchema,
		canonicalizeAdmissionBinding,
		func(value AdmissionBinding) artifact.ID { return value.ID },
		func(value *AdmissionBinding, id artifact.ID) { value.ID = id },
	)
})

func ParseAdmissionBinding(content []byte) (AdmissionBinding, error) {
	return admissionBindingCodec().Parse(content)
}

func canonicalizeAdmissionBinding(value *AdmissionBinding) error {
	if value == nil || value.Version != artifact.InitialDocumentVersion {
		return errors.New("run record: invalid admission binding version")
	}
	domains := []AuthorityDomain{value.Proposer, value.Evaluator, value.Decider}
	for _, domain := range domains {
		if strings.TrimSpace(domain.Name) == "" || domain.Identity.Kind() != artifact.KindEvidence {
			return errors.New("run record: authority domain requires a name and an evidence identity")
		}
	}
	for i := range domains {
		for j := i + 1; j < len(domains); j++ {
			if domains[i].Name == domains[j].Name {
				return fmt.Errorf("run record: authority domains %q are not independent", domains[i].Name)
			}
			if domains[i].Identity == domains[j].Identity {
				return errors.New("run record: authority domains share one identity; distinct artifact IDs are not distinct domains")
			}
		}
	}
	if !value.SealedInputs.Valid() || !value.CleanWorker.Valid() {
		return errors.New("run record: admission requires sealed inputs and a clean re-evaluation worker")
	}
	if value.Generation > 0 && !value.PriorApproval.Valid() {
		return errors.New("run record: generation succession requires the prior generation's approval")
	}
	if value.Generation == 0 && value.PriorApproval.Valid() {
		return errors.New("run record: the bootstrap generation has no prior authority to cite")
	}
	return nil
}
