package plan

// LandedRowTrailer marks the commit that landed a row; the loop confirms a
// landing and reads progress from it.
const LandedRowTrailer = "Landed-Row"

// TrialRowTrailer confirms publication of an attempt without providing
// the Landed-Row evidence used to satisfy absent prerequisites.
const TrialRowTrailer = "Trial-Row"
