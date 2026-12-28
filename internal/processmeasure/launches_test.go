package processmeasure

import (
	"errors"
	"math"
	"testing"
)

func TestLaunchProfileReportsFloors(t *testing.T) {
	ctx, stages := WithStages(t.Context())
	var sums LaunchSums
	stages.Launches = sums.Take
	copyWork := LaunchWork{Bytes: 384, Rows: 32, DType: "f32", Output: "f32"}
	product := LaunchWork{Rows: 32, Columns: 16, Inner: 64, Stride: 32, DType: "bf16", Output: "f32"}
	reads := map[LaunchWork]int{}
	record := Recorder(ctx)
	read := func(work LaunchWork, ms []float64) error {
		reads[work]++
		if len(ms) != 5 {
			t.Fatalf("got %d floor reads", len(ms))
		}
		switch work {
		case copyWork:
			copy(ms, []float64{8, 11, 7, 9, 100}) // distances 3, 4, 2, 91
		case product:
			copy(ms, []float64{1, 1, 1, 1, 1})
		default:
			t.Fatalf("unexpected work %+v", work)
		}
		return nil
	}
	launch := Launch{Device: "gpu-a", Part: "add", Phase: LaunchPhaseKernel, Kernel: "add", Work: copyWork, Launches: 1, Milliseconds: 11}
	record.Add(launch, read)
	record.Add(launch, read)
	launch.Part, launch.Phase, launch.Kernel, launch.Work, launch.Milliseconds = "mul_mat", LaunchPhaseLibrary, "gemm", product, 8
	record.Add(launch, read)
	launch.Device, launch.Milliseconds = "gpu-b", 0.5
	record.Add(launch, read)
	launch.Phase, launch.Milliseconds = LaunchPhaseHostGap, 1000
	record.Add(launch, read)
	got := sums.Sorted()
	if reads[copyWork] != 1 || reads[product] != 2 || len(got) != 4 {
		t.Fatalf("read groups %v, report %+v", reads, got)
	}
	for i, excess := range []float64{7, 4, -0.5} {
		if got[i].Floor == nil || got[i].Floor.ExcessMS != excess || (i != 1 && got[i].Floor.Kind != "tensor-core product") {
			t.Fatalf("rank %d: %+v, want excess %g", i, got[i], excess)
		}
	}
	if add := got[1]; add.Launches != 2 || add.Milliseconds != 22 || add.Floor.Milliseconds != 18 ||
		add.Floor.Kind != "copy" || add.Floor.SpreadMS != 7 || add.Floor.ReadsMS != [5]float64{8, 11, 7, 9, 100} {
		t.Fatalf("sum %+v, floor %+v", add, add.Floor)
	}
	if gap := got[3]; gap.Floor != nil || gap.FloorUnavailable == "" || gap.Milliseconds != 1000 {
		t.Fatalf("gap ranked as work or lost: %+v", gap)
	}
}

func TestIncompleteFloorsStayUnranked(t *testing.T) {
	ctx, stages := WithStages(t.Context())
	var sums LaunchSums
	stages.Launches = sums.Take
	calls := 0
	record := Recorder(ctx)
	read := func(work LaunchWork, ms []float64) error {
		calls++
		if work.DType == "bf16" {
			return errors.New("no matching product")
		}
		ms[0] = math.NaN()
		return nil
	}
	l := Launch{Device: "gpu", Part: "mul_mat", Phase: LaunchPhaseLibrary, Kernel: "gemm", Milliseconds: 7, Launches: 1}
	record.Add(l, read)
	l.Work = LaunchWork{Rows: 8, Columns: 4, Inner: 64, Stride: 8, DType: "bf16", Output: "f32"}
	record.Add(l, read)
	l.Work.DType = "f16"
	record.Add(l, read)
	l.Work.Columns++
	record.Add(l, read)
	l.Work.Inner = 0
	record.Add(l, read)
	if got := sums.Sorted(); len(got) != 5 || calls != 3 {
		t.Fatalf("lost or measured incomplete work: %+v, %d calls", got, calls)
	} else {
		for _, group := range got {
			if group.Floor != nil || group.FloorUnavailable == "" || group.Milliseconds != 7 {
				t.Errorf("incomplete group %+v", group)
			}
		}
	}
}
