package runrecord

// StrataRoutes records the inputs committed by one request's verify windows.
// TokenIDs starts at FirstPosition in the sequence. It can start with the
// prompt's last token and excludes the final prediction still pending.
// ExpertIDs is [token][layer][rank] in router order. BytesPerToken counts the
// ID payload alone, excluding the fixed header and any encoding overhead.
type StrataRoutes struct {
	FirstPosition int64    `json:"first_position"`
	Layers        int      `json:"layers"`
	TopK          int      `json:"top_k"`
	BytesPerToken int      `json:"bytes_per_token"`
	TokenIDs      []int32  `json:"token_ids"`
	ExpertIDs     []uint16 `json:"expert_ids"`
}
