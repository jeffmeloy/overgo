package parity

const LoopCaptureSHA256 = "5f231ce4535cff1936aa035caeafbd47b851e40a87eede138945621659aefdc9"

// Each digest names a contiguous little-endian f32 blob. States and the
// normalized input and projected output of build_gdp(0) include every prompt
// row, concatenated in prefill order. Conditioning is constant across chunks.
type LoopCapture struct {
	Model    string            `json:"model_sha256"`
	Revision string            `json:"revision"`
	Build    map[string]string `json:"build"`
	Observer string            `json:"observer_sha256"`
	Recorder map[string]string `json:"recorder"`
	CPU      string            `json:"cpu"`
	Threads  int               `json:"threads"`
	Context  int               `json:"context"`
	Chunk    int               `json:"chunk"`
	Date     string            `json:"template_date"`
	Draft    int               `json:"draft_loops"`
	Tokens   int               `json:"max_tokens"`
	Prompts  []LoopPrompt      `json:"prompts"`
}

type LoopPrompt struct {
	Name   string    `json:"name"`
	Prompt string    `json:"prompt"`
	IDs    []uint32  `json:"token_ids"`
	Runs   []LoopRun `json:"runs"`
}

type LoopRun struct {
	Loops        int      `json:"loops"`
	Cache        string   `json:"cache"`
	Debug        string   `json:"debug_record,omitempty"`
	Input        string   `json:"gdp_input"`
	Output       string   `json:"gdp_output"`
	Block        string   `json:"input_block"`
	Conditioning []string `json:"conditioning"`
	State        []string `json:"state"`
	Greedy       []int    `json:"greedy"`
	Logits       string   `json:"greedy_logits"`
	Spec         *struct {
		Draft    []int `json:"draft"`
		Emitted  []int `json:"emitted"`
		Accepted int   `json:"accepted"`
	} `json:"speculation,omitempty"`
	// Path names the count that generated the continuation with per-loop KV.
	Forced []struct {
		Path   int    `json:"path_loops"`
		SHA    string `json:"sha256"`
		Argmax []int  `json:"argmax"`
	} `json:"forced"`
}
