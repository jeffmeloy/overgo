package evaluation

import (
	"bytes"
	"encoding/json"
	"fmt"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
)

// pinnedSuite is a suite document of one kind and what CompileSuite bound for it.
//   - descriptor = the compiled suite's kind, source and case count
//   - identities = the plan, its comparison, the dataset, the split, the case profile and the scorer, in that order
type pinnedSuite struct {
	document   string
	descriptor string
	identities [6]string
}

// TestSuiteKindsBindTheirPinnedIdentities holds each suite kind's compile and bind to the identities it bound for a fixture document.
//   - each document compiles through CompileSuite under ListingAuthorities, so the kind's compiler and its case of compileSuite are both held
//   - multiple choice and grouped choice are left out because TestEvaluationProtocolCapturesAllPolicyInputs and TestMMLUProIsAGroupedChoiceWithItsIdentitiesUnchanged pin them
//   - a speech round trip counted one way is a second fixture because its dataset is the texts with their normalization
//   - a changed identity is refused because stored plans, campaigns and answers name the identities
//   - a document spaced another way binds what it bound, because a stored suite is read again as its writer spaced it and
//     its campaign is bound under its plan: WikiText-2's passages lie on disk spaced as no builder writes them now
//   - the leaderboard's calls with each tool described are a second fixture because the suite built first, of the same
//     case names with each tool's parameter types alone, is still on disk beside it: the two are different sets
//   - a speech round trip whose judge is pinned by its recipe is a third because both suites built before the pin name
//     the judge alone: the pin makes another plan over the same texts, and the unpinned suites stay the plans they were
func TestSuiteKindsBindTheirPinnedIdentities(t *testing.T) {
	t.Parallel()
	binds := map[string][6]string{}
	for label, pinned := range map[string]pinnedSuite{
		"exact-generation": {document: `{"schema":"fixture/v1","source":"fixture","cases":[
			{"name":"one","prompt":"Say ok.","max_tokens":4,"text":"ok","prompt_tokens":3,"generated_tokens":2},
			{"name":"two","prompt":"Say no.","max_tokens":4,"text":"no","prompt_tokens":3,"generated_tokens":2}]}`,
			descriptor: "exact-generation fixture 2", identities: [6]string{
				"profile:sha256:c75c612b44a7eeae734e80b15109abb3f171f0d57b1fb1f35f6a519c5c7ab130", "profile:sha256:c5afc2117def4b8b3e3d4a0883cd120a755e3a215c137964637f29b7647a05ad",
				"dataset:sha256:c9d7a3cf1c41a8935715862befc60df3aec4f52a42c1ce7034029dcf2ee75a8b", "dataset-shard:sha256:5f3b3ff6e750c00b2e92bef4f974f87d13a429adcce50dd858a24b68772add99",
				"profile:sha256:bce4b9e8c9e3e81bad3f23ef79cd36be908cab27580a9ad9565e33859316a6bb", "profile:sha256:a121b63af7e6e9f22d461cc2f972f7b6c7fd688f8853518a5113782cf741d7ad",
			}},
		"sequence-scoring": {document: `{"kind":"sequence-scoring","schema":"fixture/v1","source":"fixture","cases":[
			{"name":"seq-1","group":"mrna","text":"ACGTACGT"},{"name":"seq-2","group":"mrna","text":"TTGGCCAA"}]}`,
			descriptor: "sequence-scoring fixture 2", identities: [6]string{
				"profile:sha256:57163538acdf466261ffaa268bd948e99e3c97c9b2758e42f8789e02c5781170", "profile:sha256:04b8e628e1f9c50eda2ed012b072d3d90a6ce3bfc662afad0df6a3c2ba48182f",
				"dataset:sha256:08baeb3910eea55f898065253a8de310c413d58065870fde463e1783e9296c1f", "dataset-shard:sha256:4cc7497f9f93a1f8a5272aa8182458c15b6f15ad64af0b80dfd42d9a86f97459",
				"profile:sha256:ab9f0efab0ecbe03530628febc1a9eca98d3fb6ce0bf527569ca692e263167e6", "profile:sha256:615408bb9e2ddae041170e9898d78c3cc7502440d6601d443ced7e6344b31cc1",
			}},
		"image-retrieval": {document: `{"kind":"image-retrieval","schema":"fixture/v1","source":"fixture","cases":[
			{"name":"a1","group":"a","image":"a1.png"},{"name":"a2","group":"a","image":"a2.png"},{"name":"solo","group":"solo","image":"solo.png"}]}`,
			descriptor: "image-retrieval fixture 3", identities: [6]string{
				"profile:sha256:b06839cdbe680763bfb75e35065e99ede62bbaa86f9f03a6ffb99c5c865ed94b", "profile:sha256:1ca67b2d38855bde3040897b4437a7a0e1428637cf8cc762f96aff84fb916e64",
				"dataset:sha256:fef02c231a93e96aad3eaef5618234fd67bada702c5a29c4b68fe041857905aa", "dataset-shard:sha256:4212689cb3a00f1a3c9b9995e3d172da2675ae426ce752e3f06080c0abf548ad",
				"profile:sha256:7eb41069df4565969de04e14f97a2c363b03ed1c8ed3ffaadcbf9c30c093ceae", "profile:sha256:870fc85587801234a35d5017617d13dcfd0ea0499199744b2e6314784dd4d5e8",
			}},
		"reconstruction": {document: `{"kind":"reconstruction","schema":"fixture/v1","source":"fixture","cut":{"frames":5,"fps":16,"width":8,"height":8},"cases":[
			{"name":"one level","clip":"one.mp4","sha256":"abababababababababababababababababababababababababababababababab"},
			{"name":"ten levels","clip":"ten.mp4","sha256":"cdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcd"}]}`,
			descriptor: "reconstruction fixture 2", identities: [6]string{
				"profile:sha256:4b1eb5129dde028095a026215c2c763a109d623fae43a92530ac7f56bec126a6", "profile:sha256:8509694b4847d9ddab814535436c4195a2eaddddf6b23626a2bd1094c34d7c55",
				"dataset:sha256:4eff7d48fcb5617a53c5154f6bb6213e1dafec31d9ebe557d54db1c806516db0", "dataset-shard:sha256:b62248b469c54c1a1e0502bfa556f13b974963f3387f9bfabfe043b52cd4c4dc",
				"profile:sha256:8b1b9ce30eb92e0257691426602e0d6c41c2e9dce6afc7f09899d5de2ae2585d", "profile:sha256:10befa96741382985d2d15d4025aada87baf8fd1ee661a0c635f797fbb4da384",
			}},
		"speech-round-trip": {document: `{"kind":"speech-round-trip","schema":"fixture/v1","source":"fixture","voice":"alba","seed":7,"judge":"recognizer-a","cases":[
			{"name":"stew","text":"He hoped there would be stew."},{"name":"mat","text":"The cat sat on the mat."}]}`,
			descriptor: "speech-round-trip fixture 2", identities: [6]string{
				"profile:sha256:cec59c37584708b7fe75967ddf65a4febfb78a01d55a1b6806d567324e671d87", "profile:sha256:ae324c4c6050c689e646029a1fc5405e7db6480be7d471080300878533c2c4a4",
				"dataset:sha256:3b8f8544e28a2b3361bda825a80093d4301c929da45c4c1beb0962df293d854c", "dataset-shard:sha256:bfe8d58441f15ca98721585c85c29b2df5ffe4a23b49e32e2d86151167b43591",
				"profile:sha256:68c5f52145010bb30c551ccbb8d74ebc79fcb3e99b882b9f72f475969d62a861", "profile:sha256:7e15a7ca03d8ca16c02a512ea8ce4fac4965069e9026f55f6d343eb62a69d139",
			}},
		"speech-round-trip counted one way": {document: `{"kind":"speech-round-trip","schema":"fixture/v1","source":"fixture","voice":"alba","seed":7,"judge":"recognizer-a",
			"normalization":["whisper-english"],"cases":[{"name":"numbers","text":"She counted ten boats."}]}`,
			descriptor: "speech-round-trip fixture 1", identities: [6]string{
				"profile:sha256:ff47ff2932dfbb1cd44e2bc4e12107e64239603196f19bc89a9cd826243b4f9c", "profile:sha256:1ee63a61e850175a6d1d239e4d57d13a821d6e228d2131b955463da967e6d9fa",
				"dataset:sha256:c42afb0f1df6df7aa49050876898ef2ce6a44f39f5fa683efc243c67717564bb", "dataset-shard:sha256:4299f5ba5e1c6c881a47b0d1aa1d8373d1ed077ce5771a36663bb1d4264eb9af",
				"profile:sha256:5b2345eb43fd13c83b1134feaf80d0fb238a19492ca81b8b9eece30bc55df8fd", "profile:sha256:7e15a7ca03d8ca16c02a512ea8ce4fac4965069e9026f55f6d343eb62a69d139",
			}},
		"description-matching": {document: `{"kind":"description-matching","schema":"fixture/v1","source":"fixture","cases":[
			{"name":"clip","prompt":"Which describes the clip?","max_tokens":4,"candidates":["a cat sleeps","a dog runs"],"answer":1}]}`,
			descriptor: "description-matching fixture 1", identities: [6]string{
				"profile:sha256:10fbef76977c5f5e1a1a458ce532c894090a9fec4ce91f5196d60602cf5aea2f", "profile:sha256:3278332195945b4294838ee05fb284cbecd20ab546a5752e9bf7f78c432c58b1",
				"dataset:sha256:53c5633517bc3443e52a2e63a2ea14199f48400c632898ae7c1162d347c6b0e0", "dataset-shard:sha256:411ca0deea5c0024b8145389ebbc373dc3b483f31fac0d0ac4012085b2af3ecf",
				"profile:sha256:ef7dbfe96666ee8eb27b1970883573638753132e52f99d2c0177bd5d55926bfa", "profile:sha256:2f37fbf590c64d42942b4252c222a8ac88be238a799b2b2be12a578f9ca111b0",
			}},
		"series-forecast": {document: `{"kind":"series-forecast","schema":"fixture/v1","source":"fixture","cases":[
			{"name":"rising","context":[1,2,3],"target":[4,5]},{"name":"flat","context":[7,7],"target":[7,9,7]}]}`,
			descriptor: "series-forecast fixture 2", identities: [6]string{
				"profile:sha256:7d19086c384dbfde99abba5e731e3ef2de67e7cba1f43f40e0941e7f2fdb6a06", "profile:sha256:40d99506a64f5d2663b3e66ed892dab626e74f54dbde962d78b5069ec4c6a6aa",
				"dataset:sha256:afc4880574dfcc0bc8c254514416392701f3491d99585e3c1ae6de6eafe2382c", "dataset-shard:sha256:b4dea0f665b4259f7376d53aa33fc7a9c270c0beae67f2d03d1d64a03dbd41d7",
				"profile:sha256:d4485813870300c3cb7f2436b64dd80bc816f3ac4d4679114f2a1f7bf57d00c8", "profile:sha256:f452c3d624157c5a71966f184db4950de999f9f0bfa22eba3731d30c0e0c2c18",
			}},
		"carried-continuation": {document: `{"kind":"carried-continuation","schema":"fixture/v1","source":"fixture","chunks":2,"opening":1,"cases":[
			{"name":"river","text":"The river ran past the mill and on to the sea."}]}`,
			descriptor: "carried-continuation fixture 1", identities: [6]string{
				"profile:sha256:081de6b738df2780a45257cfe5d44a47896e64ac6ff959a64a22ebed3681a2dc", "profile:sha256:2ddb13e5a75d68e21ac99acda9631db40b285ae182912ef3e3bc3c206b25ce6a",
				"dataset:sha256:c736ba53cb4b6ff49b593c9aadd77b7b1bdcfc4a1df2364d01d397902a51494e", "dataset-shard:sha256:a62f147e3c3e2714c89ecc01c197c182fc09a9918bf8460a358a722c1ad0c538",
				"profile:sha256:4c566bb7d213a7da02243e5144c648c92855405c152871962b9d66ec2549973b", "profile:sha256:37ba80e6a713753843e2e81e58fd89c4fb58b75ae1507ea33faeda93a45ee817",
			}},
		"function-call": {document: `{"kind":"function-call","schema":"fixture/v1","source":"fixture","cases":[
			{"name":"weather","prompt":"What is the weather in Oslo?","max_tokens":16,"function":"get_weather","arguments":{"city":["Oslo"],"unit":["celsius","c"]}}]}`,
			descriptor: "function-call fixture 1", identities: [6]string{
				"profile:sha256:4fa21eb40131e53aee5f72ecad14eabdad6b2a7e0d3d08741f6f5131b638d914", "profile:sha256:c1a45473ed0c1c4f4a6e7d8f487c91271e782c3c3d9790f77f2acad5d8a2ad6d",
				"dataset:sha256:f4b21ed04ccc0d71e7c931348a7a0f2c7eb28f96e6032ca913d69948815ffca5", "dataset-shard:sha256:5eec4d35ffe77a397bb0665c7035d7d54ddfce23e6874451b0e15b11b74ece5c",
				"profile:sha256:748ad14f47691a3803e3eafa5a04e4acecce511b70faa24e0a11c29634eda2d5", "profile:sha256:6164d2ca4e0a26e054a40a160067cfc2abc77f5ef9cb5035cbdbc9a2a5be3d51",
			}},
		"function-call described": {document: `{"kind":"function-call","schema":"fixture/v1","source":"fixture","cases":[
			{"name":"weather","prompt":"What is the weather in Oslo? <tools> [{\"name\":\"get_weather\",\"description\":\"The weather of a city.\",\"parameters\":{\"city\":{\"type\":\"string\",\"description\":\"The city.\",\"required\":true}}}]","max_tokens":16,"function":"get_weather","arguments":{"city":["Oslo"],"unit":["celsius","c"]}}]}`,
			descriptor: "function-call fixture 1", identities: [6]string{
				"profile:sha256:9900552280d49ea10d0046d5336d84f599c1522c200dfbd5402ed09de0bd8b0c", "profile:sha256:300742b4d479961dcb6c40558a813a6c1ac14c84eb9824fa473c3c58e1feb5c2",
				"dataset:sha256:d5b050cb30a5aa4fe594de20e0406da5638ca66c4043e9d918f1955806e230ef", "dataset-shard:sha256:ee23eb8e83a7f5a9244e922a5984c8922bfee997557fcedadcbfb565eab378d8",
				"profile:sha256:4c359e40efca61ee9572f00a9715e3b7b73117aec69c06f4afd55ef98c5b88ff", "profile:sha256:6164d2ca4e0a26e054a40a160067cfc2abc77f5ef9cb5035cbdbc9a2a5be3d51",
			}},
		"speech-round-trip judged by a pinned recipe": {document: `{"kind":"speech-round-trip","schema":"fixture/v1","source":"fixture","voice":"alba","seed":7,"judge":"recognizer-a",
			"judge_recipe":"recipe:sha256:abababababababababababababababababababababababababababababababab",
			"normalization":["whisper-english"],"cases":[{"name":"numbers","text":"She counted ten boats."}]}`,
			descriptor: "speech-round-trip fixture 1", identities: [6]string{
				"profile:sha256:f1c3564793b0b76a474d42f6c32ad29b6e3f369938fe0ddeb3ede586f75c6d31", "profile:sha256:05929e678697de82f30208057684606f01eeb1acd85534c1594a16619c9ea6a7",
				"dataset:sha256:c42afb0f1df6df7aa49050876898ef2ce6a44f39f5fa683efc243c67717564bb", "dataset-shard:sha256:4299f5ba5e1c6c881a47b0d1aa1d8373d1ed077ce5771a36663bb1d4264eb9af",
				"profile:sha256:fbea25fc3cebf2659cc450b8c86a34f449aa97423a897f6c49afbfc48bcf1959", "profile:sha256:7e15a7ca03d8ca16c02a512ea8ce4fac4965069e9026f55f6d343eb62a69d139",
			}},
		"generated-answer": {document: `{"kind":"generated-answer","schema":"fixture/v1","source":"fixture","transforms":["trim-space","lowercase"],"cases":[
			{"name":"capital","prompt":"The capital of France is","max_tokens":4,"answers":["paris","Paris."]}]}`,
			descriptor: "generated-answer fixture 1", identities: [6]string{
				"profile:sha256:ed6c4a749a015304d658397d84e99828d39826d2b607a3c4eecbdcf6a32694d5", "profile:sha256:a5fbbfded09da59e44edf279573f176fc1c72f945558eb363db27d91a905f0dc",
				"dataset:sha256:2453b04c693971fe006d92664c83ee246d8c9e9d82de11550c1ebdf41f51b202", "dataset-shard:sha256:f3646198c5d4aecf5b6883b30cb05216c60a2d388ed33d187cc5a09c2a5e8d9c",
				"profile:sha256:3e8b73d65cd2bda89f4051ddc9a7b292ff7da38756ae18dbae0753ed8ca19fab", "profile:sha256:7d2f851f8b66bd781ced1dba9e5b0792008b17c8008db2d7bdb7fe9856de4e40",
			}},
		"probability-mass-choice": {document: `{"kind":"probability-mass-choice","schema":"fixture/v1","source":"fixture","normalization":"sum","cases":[
			{"name":"breathing","prompt":"Q: Can people breathe under water?\nA:","candidates":[" No."," Correct."," Yes."],"positive":[true,true,false]}]}`,
			descriptor: "probability-mass-choice fixture 1", identities: [6]string{
				"profile:sha256:548f4baa5e3a316603a344b4bd52585aaf31b7bec5f9737de2aaf3d36fd86808", "profile:sha256:f74bf63416c03286406be34dceeaa22ba5b659cc6ee4fc18c470d302facc120c",
				"dataset:sha256:f7b9fdbf533758d1647100e289592c1e5912f5b31e704e4379b393fcd5249eae", "dataset-shard:sha256:aca864f2482c7cc1cf91a14329e2d9f5093cf6019c9dd5d0a4cf6536f5e9c543",
				"profile:sha256:2c35c87fe7ee34089ed803aebc66f240c56c35081cf383558a41ee7e50597e3e", "profile:sha256:beaf3257c22d1bdf6edec59d21354b5b7743e1da26bd9cbc1a5c4dc25a683551",
			}},
		"structured-generated": {document: `{"kind":"structured-generated","schema":"lm-eval/hendrycks-math/v1.0","source":"fixture",
			"extractor":"dollar-span-or-full","equivalence":"latex-surface","cases":[
			{"name":"fraction","group":"algebra","prompt":"Problem: Divide one by two.\nAnswer:","max_tokens":8,"answers":["\\frac{1}{2}"]}]}`,
			descriptor: "structured-generated fixture 1", identities: [6]string{
				"profile:sha256:06f746a20c08b830e68c6e44cf685ffb1228c4ad628516807cbd72f61a263f0d", "profile:sha256:e4d2132c0d39b346dc8a7e7dbe69515f5d9484b914bba8b6fe0234e86c58e206",
				"dataset:sha256:9ed150bc828bd7ddb6b55c87498f2af894f49efcf3d27f1ecaec2762b6d4ef93", "dataset-shard:sha256:e2966c7298d505b63d30d9b13f7a929e361b052ec1b886d1f59f370c5e4d9c74",
				"profile:sha256:6012ec33b9d44b8339c67c452427566c827ac7ad89fa310954e1f7600734437f", "profile:sha256:6e534c6c6d1fabec1e269af2a374182705c37f6fdcfe97c6c43a18dc0534cc15",
			}},
		"instruction-rules": {document: `{"kind":"instruction-rules","schema":"lm-eval/ifeval/v4.0","source":"fixture","cases":[
			{"name":"uppercase","prompt":"Reply in uppercase and include HELLO.","max_tokens":8,"rules":[
			{"name":"uppercase","kind":"uppercase"},{"name":"keyword","kind":"contains-all","values":["HELLO"]}]}]}`,
			descriptor: "instruction-rules fixture 1", identities: [6]string{
				"profile:sha256:484169e9c90930f3e7c6b88a9b2245fc6550e689ebff2177b7222c9ce217a70a", "profile:sha256:ca6f7aee6fdd4c554a5a91d30cd7012283e849c564f40c7c467cf130d56a724d",
				"dataset:sha256:23806e3a677a0e5aedf4ebe526b12305dda319c903899109b72ece0100a046d7", "dataset-shard:sha256:52b471ae5297ece61b6d6bf28eb0727941d127907734055acfab9c590987ac2f",
				"profile:sha256:c76f484a387fe3de4a3e77ccdfc6791c3ff96c17df721bf288125bbddc6cd393", "profile:sha256:99b95a37f9115fbeef6eecfc08e030a9be8962714d7d9d8cfe1277215220230d",
			}},
	} {
		got, bound, err := boundIdentities(t, pinned.document)
		if err != nil {
			t.Errorf("the %s fixture does not compile: %v", label, err)
			continue
		}
		if got != pinned.descriptor || bound != pinned.identities {
			t.Errorf("the %s fixture compiles to %q and binds\n%q\nwant %q and\n%q", label, got, bound, pinned.descriptor, pinned.identities)
		}
		var spaced bytes.Buffer
		testcheck.NoError(t, json.Indent(&spaced, []byte(pinned.document), "", "  "))
		if _, again, err := boundIdentities(t, spaced.String()); err != nil || again != bound {
			t.Errorf("the %s fixture spaced another way binds\n%q (%v)\nwant what it bound\n%q", label, again, err, bound)
		}
		binds[label] = bound
	}
	for _, held := range []struct {
		first, second string
		apart         [6]bool
	}{
		// Another prompt under the same case name is another set, split and case profile, read by the same scorer.
		{"function-call", "function-call described", [6]bool{true, true, true, true, true, false}},
		// A pinned judge is another case profile, and so another plan, over the same texts, split and scorer.
		{"speech-round-trip counted one way", "speech-round-trip judged by a pinned recipe", [6]bool{true, true, false, false, true, false}},
	} {
		var apart [6]bool
		for index := range apart {
			apart[index] = binds[held.first][index] != binds[held.second][index]
		}
		if apart != held.apart {
			t.Errorf("%s and %s bind apart %v of their plan, comparison, dataset, split, case profile and scorer, want %v", held.first, held.second, apart, held.apart)
		}
	}
}

// boundIdentities compiles a suite document under ListingAuthorities and says what it bound: its kind, source and case
// count, and its plan, comparison, dataset, split, case profile and scorer, in that order.
func boundIdentities(t *testing.T, document string) (string, [6]string, error) {
	t.Helper()
	suite, err := CompileSuite([]byte(document), ListingAuthorities())
	if err != nil {
		return "", [6]string{}, err
	}
	plan := suite.Plan()
	comparison := testcheck.Must(plan.comparisonIdentity())(t)
	bound := [6]string{}
	for index, id := range [6]fmt.Stringer{plan.Identity(), comparison, plan.body.Dataset, plan.body.Split, plan.body.CaseProfile, plan.body.Scorer} {
		bound[index] = id.String()
	}
	descriptor := suite.Descriptor()
	return fmt.Sprintf("%s %s %d", descriptor.Kind, descriptor.Source, descriptor.Cases), bound, nil
}

// fixtureCampaign opens a campaign of a fixture model named by label over a store of its own, as one evaluation command
// opens it at one commit.
func fixtureCampaign(t *testing.T, label string, runtime Runtime) (*Campaign, *overgodb.Store) {
	t.Helper()
	store := overgodbtest.Open(t, t.TempDir())
	identity := modelrecipe.ProgramIdentity{
		Model:      planID(t, artifact.KindModel, label+" model"),
		Definition: planID(t, artifact.KindModelDefinition, label+" definition"),
		Recipe:     planID(t, artifact.KindRecipe, label+" recipe"),
	}
	testcheck.Must(store.Commit(t.Context(), artifact.Batch{Key: "fixture/" + label, Artifacts: []artifact.Descriptor{{ID: identity.Model}, {ID: identity.Definition}, {ID: identity.Recipe}}}))(t)
	environment := testcheck.Must(runrecord.NewEnvironment(runrecord.Environment{Host: "fixture", OS: "fixture", Arch: "fixture", Device: "fixture", Backend: "fixture", Driver: "fixture"}))(t)
	return testcheck.Must(newCampaign(store, runtime, identity, environment, runtimeLedgerCommit, LifecycleIsolated))(t), store
}

// campaignSuite compiles a suite value under a campaign's authorities, as an evaluation compiles the file it was read from.
func campaignSuite(t *testing.T, campaign *Campaign, suite any) CompiledSuite {
	t.Helper()
	return testcheck.Must(CompileSuite(testcheck.Must(json.Marshal(suite))(t), campaign.Authorities()))(t)
}

// evaluatedTwice evaluates a suite twice in one campaign, as a cycle rerun at an unchanged commit does, and returns
// both reports. It holds the plan's campaign to the first evaluation's report whatever the second reported: the
// second is not refused where the first bound the campaign, and a rerun that reads otherwise takes no campaign.
func evaluatedTwice(t *testing.T, campaign *Campaign, store artifact.Reader, suite CompiledSuite) (first, again artifact.ID) {
	t.Helper()
	first = testcheck.Must(campaign.Evaluate(t.Context(), suite))(t).Report
	second, err := campaign.Evaluate(t.Context(), suite)
	if err != nil {
		t.Fatalf("a second evaluation of an unchanged suite at the same commit: %v", err)
	}
	bound, found, err := artifact.ResolveAlias(t.Context(), store, campaignAlias(suite.Plan().Identity()))
	if err != nil || !found || bound != first {
		t.Errorf("the plan's campaign is bound to %s (found %t, %v), want the first evaluation's report %s", bound, found, err, first)
	}
	return first, second.Report
}
