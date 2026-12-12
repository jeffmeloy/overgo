package action3d

import (
	"fmt"
	"image"
	"image/color"
	"image/png"
	"math"
	"os"
	"path/filepath"
)

// Standard OpenPose 18-keypoint bone pairs and canonical RGB colors.
type boneDef struct {
	a, b int
	col  color.RGBA
}

var openPoseBones = []boneDef{
	{1, 2, color.RGBA{255, 85, 0, 255}},   // neck -> r_shoulder
	{2, 3, color.RGBA{255, 170, 0, 255}},  // r_shoulder -> r_elbow
	{3, 4, color.RGBA{255, 255, 0, 255}},  // r_elbow -> r_wrist
	{1, 5, color.RGBA{170, 255, 0, 255}},  // neck -> l_shoulder
	{5, 6, color.RGBA{85, 255, 0, 255}},   // l_shoulder -> l_elbow
	{6, 7, color.RGBA{0, 255, 0, 255}},    // l_elbow -> l_wrist
	{1, 8, color.RGBA{0, 255, 85, 255}},   // neck -> r_hip
	{8, 9, color.RGBA{0, 255, 170, 255}},  // r_hip -> r_knee
	{9, 10, color.RGBA{0, 255, 255, 255}}, // r_knee -> r_ankle
	{1, 11, color.RGBA{0, 170, 255, 255}}, // neck -> l_hip
	{11, 12, color.RGBA{0, 85, 255, 255}}, // l_hip -> l_knee
	{12, 13, color.RGBA{0, 0, 255, 255}},  // l_knee -> l_ankle
	{1, 0, color.RGBA{255, 0, 170, 255}},  // neck -> nose
	{0, 14, color.RGBA{170, 0, 255, 255}}, // nose -> r_eye
	{0, 15, color.RGBA{255, 0, 255, 255}}, // nose -> l_eye
	{14, 16, color.RGBA{170, 0, 170, 255}},
	{15, 17, color.RGBA{255, 0, 85, 255}},
}

// BakePasses renders OpenPose skeleton (pose.png), normalized Z-Depth (depth.png),
// 3D clay-shaded blocking (shaded.png at t=0.15), and end-keyframe blocking
// (end_keyframe.png at t=1.0) into outDir with prefix.
func BakePasses(scene *StageScene, outDir, prefix string) (BakedPasses, error) {
	if scene == nil {
		return BakedPasses{}, fmt.Errorf("action3d: nil stage scene")
	}
	if err := os.MkdirAll(outDir, 0o755); err != nil {
		return BakedPasses{}, err
	}
	w, h := scene.Width, scene.Height
	if w <= 0 {
		w = 640
	}
	if h <= 0 {
		h = 360
	}

	poseImg := renderPosePass(scene, w, h, 0.15)
	depthImg := renderDepthPass(scene, w, h, 0.15)
	shadedImg := renderShadedPass(scene, w, h, 0.15)
	endImg := renderShadedPass(scene, w, h, 1.0)

	poseAbs := filepath.Join(outDir, prefix+"_pose.png")
	depthAbs := filepath.Join(outDir, prefix+"_depth.png")
	shadedAbs := filepath.Join(outDir, prefix+"_shaded.png")
	endAbs := filepath.Join(outDir, prefix+"_end_keyframe.png")

	for _, pair := range []struct {
		p   string
		img image.Image
	}{
		{poseAbs, poseImg},
		{depthAbs, depthImg},
		{shadedAbs, shadedImg},
		{endAbs, endImg},
	} {
		if err := writePNG(pair.p, pair.img); err != nil {
			return BakedPasses{}, err
		}
	}

	return BakedPasses{
		PosePath:        poseAbs,
		DepthPath:       depthAbs,
		ShadedPath:      shadedAbs,
		EndKeyframePath: endAbs,
	}, nil
}

type camProj struct {
	pos         Vec3
	right       Vec3
	up          Vec3
	forward     Vec3
	focalPixels float64
	cx, cy      float64
}

func makeCamProj(scene *StageScene, w, h int, t float64) camProj {
	pos, target := scene.Camera.SampleCamera(t)
	fwd := norm3(sub3(target, pos))
	worldUp := Vec3{0, 1, 0}
	right := norm3(cross3(fwd, worldUp))
	if len3(right) < 1e-6 {
		right = Vec3{1, 0, 0}
	}
	up := norm3(cross3(right, fwd))
	fov := scene.Camera.FOVDeg
	if fov <= 10 || fov >= 140 {
		fov = 48
	}
	focal := (float64(h) * 0.5) / math.Tan((fov*math.Pi/180.0)*0.5)
	return camProj{
		pos: pos, right: right, up: up, forward: fwd,
		focalPixels: focal, cx: float64(w) * 0.5, cy: float64(h) * 0.5,
	}
}

func (c camProj) project(p Vec3) (sx, sy, depth float64, ok bool) {
	rel := sub3(p, c.pos)
	z := dot3(rel, c.forward)
	if z <= 0.15 {
		return 0, 0, z, false
	}
	x := dot3(rel, c.right)
	y := dot3(rel, c.up)
	sx = c.cx + (x/z)*c.focalPixels
	sy = c.cy - (y/z)*c.focalPixels
	return sx, sy, z, true
}

// actorJoints computes 18 OpenPose 3D joints in world coordinates for actor at time t.
func actorJoints(a ActorTrack, t float64) [18]Vec3 {
	base := lerpVec3(a.StartPos, a.EndPos, t)
	yaw := a.YawDeg * math.Pi / 180.0
	sinY, cosY := math.Sin(yaw), math.Cos(yaw)
	toWorld := func(lx, ly, lz float64) Vec3 {
		return Vec3{
			X: base.X + lx*cosY + lz*sinY,
			Y: base.Y + ly,
			Z: base.Z - lx*sinY + lz*cosY,
		}
	}

	shoulderW := 0.22
	hipW := 0.12
	heightScale := 1.0
	if a.Gender == "F" {
		shoulderW = 0.18
		hipW = 0.13
		heightScale = 0.94
	}
	y := func(v float64) float64 { return v * heightScale }

	hipY := y(0.95)
	kneeY, kneeZ := y(0.50), 0.02
	ankleY, ankleZ := y(0.05), 0.0
	torsoLeanZ := 0.0
	rArmRaiseY, rArmFwdZ := y(1.12), 0.10
	lArmRaiseY, lArmFwdZ := y(1.12), 0.08

	switch a.Action {
	case "seated":
		hipY = y(0.55)
		kneeY, kneeZ = y(0.52), 0.36
		ankleY, ankleZ = y(0.05), 0.38
		torsoLeanZ = 0.06
		rArmRaiseY, rArmFwdZ = y(0.84), 0.32
		lArmRaiseY, lArmFwdZ = y(0.82), 0.28
	case "reaching":
		torsoLeanZ = 0.12
		rArmRaiseY, rArmFwdZ = y(1.36), 0.50
		lArmRaiseY, lArmFwdZ = y(1.18), 0.22
	case "startled":
		torsoLeanZ = -0.08
		rArmRaiseY, rArmFwdZ = y(1.48), 0.26
		lArmRaiseY, lArmFwdZ = y(1.46), 0.26
	case "walking":
		swing := math.Sin(t*math.Pi*2.0) * 0.22
		kneeZ = swing
		ankleZ = swing * 1.2
		rArmFwdZ = -swing * 0.8
		lArmFwdZ = swing * 0.8
	default: // standing_talk / gesturing
		if a.Speaking {
			rArmRaiseY, rArmFwdZ = y(1.22), 0.28
		}
	}

	neckY := hipY + y(0.52)
	headY := neckY + y(0.16)
	var j [18]Vec3
	j[0] = toWorld(0, headY, torsoLeanZ+0.09)                                   // nose
	j[1] = toWorld(0, neckY, torsoLeanZ)                                        // neck
	j[2] = toWorld(-shoulderW, neckY-0.03, torsoLeanZ)                          // r_shoulder
	j[3] = toWorld(-shoulderW-0.07, (neckY+rArmRaiseY)*0.5, rArmFwdZ*0.55)      // r_elbow
	j[4] = toWorld(-shoulderW*0.65, rArmRaiseY, rArmFwdZ)                       // r_wrist
	j[5] = toWorld(shoulderW, neckY-0.03, torsoLeanZ)                           // l_shoulder
	j[6] = toWorld(shoulderW+0.07, (neckY+lArmRaiseY)*0.5, lArmFwdZ*0.55)       // l_elbow
	j[7] = toWorld(shoulderW*0.65, lArmRaiseY, lArmFwdZ)                        // l_wrist
	j[8] = toWorld(-hipW, hipY, 0)                                              // r_hip
	j[9] = toWorld(-hipW, kneeY, kneeZ)                                         // r_knee
	j[10] = toWorld(-hipW, ankleY, ankleZ)                                      // r_ankle
	j[11] = toWorld(hipW, hipY, 0)                                              // l_hip
	j[12] = toWorld(hipW, kneeY, kneeZ*0.85)                                    // l_knee
	j[13] = toWorld(hipW, ankleY, ankleZ*0.85)                                  // l_ankle
	j[14] = toWorld(-0.04, headY+0.04, torsoLeanZ+0.08)                         // r_eye
	j[15] = toWorld(0.04, headY+0.04, torsoLeanZ+0.08)                          // l_eye
	j[16] = toWorld(-0.08, headY+0.02, torsoLeanZ+0.02)                         // r_ear
	j[17] = toWorld(0.08, headY+0.02, torsoLeanZ+0.02)                          // l_ear
	return j
}

func renderPosePass(scene *StageScene, w, h int, t float64) *image.RGBA {
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	// Pure black background for standard ControlNet OpenPose.
	for i := 0; i < len(img.Pix); i += 4 {
		img.Pix[i+3] = 255
	}
	cam := makeCamProj(scene, w, h, t)
	for _, a := range scene.Actors {
		joints := actorJoints(a, t)
		var pts [18][2]float64
		var ok [18]bool
		for i, j := range joints {
			sx, sy, _, vis := cam.project(j)
			pts[i] = [2]float64{sx, sy}
			ok[i] = vis
		}
		for _, b := range openPoseBones {
			if ok[b.a] && ok[b.b] {
				drawThickLine(img, pts[b.a][0], pts[b.a][1], pts[b.b][0], pts[b.b][1], 3.2, b.col)
			}
		}
		for i := range pts {
			if ok[i] {
				drawCircle(img, pts[i][0], pts[i][1], 4.0, color.RGBA{255, 255, 255, 255})
			}
		}
	}
	return img
}

func renderDepthPass(scene *StageScene, w, h int, t float64) *image.RGBA {
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	zbuf := make([]float64, w*h)
	for i := range zbuf {
		zbuf[i] = scene.DepthFar
	}
	cam := makeCamProj(scene, w, h, t)

	near := math.Max(0.2, scene.DepthNear)
	far := math.Max(near+1.0, scene.DepthFar)

	// Project floor & props into Z-buffer first, then actor body capsules.
	for _, prop := range scene.Props {
		splatBoxDepth(zbuf, w, h, cam, prop.Center, prop.Size)
	}
	for _, a := range scene.Actors {
		joints := actorJoints(a, t)
		// Head sphere
		splatSphereDepth(zbuf, w, h, cam, joints[0], 0.13)
		// Torso & limbs capsules
		for _, b := range openPoseBones[:12] {
			radius := 0.065
			if b.a == 1 && (b.b == 8 || b.b == 11) {
				radius = 0.12
			}
			splatCapsuleDepth(zbuf, w, h, cam, joints[b.a], joints[b.b], radius)
		}
	}

	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			z := zbuf[y*w+x]
			// Near = bright white (255), Far = dark (10) per standard ControlNet Depth.
			norm := 1.0 - clamp01((z-near)/(far-near))
			v := uint8(10 + norm*245)
			img.SetRGBA(x, y, color.RGBA{v, v, v, 255})
		}
	}
	return img
}

func renderShadedPass(scene *StageScene, w, h int, t float64) *image.RGBA {
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	// Dark cinematic studio gradient background.
	warm := clamp01(scene.Lighting.Warmth)
	for y := 0; y < h; y++ {
		gy := float64(y) / float64(maxInt(1, h-1))
		r := uint8(14 + gy*22 + warm*18)
		g := uint8(16 + gy*18 + warm*8)
		b := uint8(24 + gy*24 + (1.0-warm)*22)
		for x := 0; x < w; x++ {
			img.SetRGBA(x, y, color.RGBA{r, g, b, 255})
		}
	}

	cam := makeCamProj(scene, w, h, t)
	// Draw perspective stage floor grid (Y=0).
	gridCol := color.RGBA{60, 74, 96, 255}
	for gx := -3.0; gx <= 3.0; gx += 0.75 {
		x0, y0, _, ok0 := cam.project(Vec3{gx, 0, -3.0})
		x1, y1, _, ok1 := cam.project(Vec3{gx, 0, 2.5})
		if ok0 && ok1 {
			drawThickLine(img, x0, y0, x1, y1, 1.0, gridCol)
		}
	}
	for gz := -3.0; gz <= 2.5; gz += 0.75 {
		x0, y0, _, ok0 := cam.project(Vec3{-3.0, 0, gz})
		x1, y1, _, ok1 := cam.project(Vec3{3.0, 0, gz})
		if ok0 && ok1 {
			drawThickLine(img, x0, y0, x1, y1, 1.0, gridCol)
		}
	}

	// Render environment proxy boxes.
	for _, prop := range scene.Props {
		sx, sy, z, ok := cam.project(prop.Center)
		if !ok {
			continue
		}
		pw := (prop.Size.X / z) * cam.focalPixels
		ph := (prop.Size.Y / z) * cam.focalPixels
		col := color.RGBA{92, 82, 74, 255}
		if prop.Kind == "fireplace" || prop.Kind == "lamp" {
			col = color.RGBA{185, 118, 62, 255}
		}
		fillRect(img, int(sx-pw*0.5), int(sy-ph*0.5), int(sx+pw*0.5), int(sy+ph*0.5), col)
	}

	// Render clay-shaded actors (distinct tint per cast slot).
	castPalette := []color.RGBA{
		{205, 178, 152, 255},
		{158, 188, 214, 255},
		{212, 166, 188, 255},
		{168, 198, 162, 255},
	}
	for idx, a := range scene.Actors {
		baseCol := castPalette[idx%len(castPalette)]
		joints := actorJoints(a, t)
		for _, b := range openPoseBones[:12] {
			x0, y0, z0, ok0 := cam.project(joints[b.a])
			x1, y1, z1, ok1 := cam.project(joints[b.b])
			if !ok0 || !ok1 {
				continue
			}
			avgZ := (z0 + z1) * 0.5
			rWorld := 0.065
			if b.a == 1 && (b.b == 8 || b.b == 11) {
				rWorld = 0.13
			}
			thick := math.Max(3.0, (rWorld/avgZ)*cam.focalPixels*1.8)
			drawThickLine(img, x0, y0, x1, y1, thick, baseCol)
		}
		if hx, hy, hz, ok := cam.project(joints[0]); ok {
			rad := math.Max(6.0, (0.13/hz)*cam.focalPixels)
			drawCircle(img, hx, hy, rad, baseCol)
		}
	}
	return img
}

func splatSphereDepth(zbuf []float64, w, h int, cam camProj, center Vec3, radius float64) {
	sx, sy, z, ok := cam.project(center)
	if !ok {
		return
	}
	rPx := math.Max(2.0, (radius/z)*cam.focalPixels)
	x0, x1 := maxInt(0, int(sx-rPx)), minInt(w-1, int(sx+rPx))
	y0, y1 := maxInt(0, int(sy-rPx)), minInt(h-1, int(sy+rPx))
	for y := y0; y <= y1; y++ {
		dy := float64(y) - sy
		for x := x0; x <= x1; x++ {
			dx := float64(x) - sx
			d2 := dx*dx + dy*dy
			if d2 <= rPx*rPx {
				zSurf := z - radius*math.Sqrt(math.Max(0, 1.0-d2/(rPx*rPx)))
				if zSurf < zbuf[y*w+x] {
					zbuf[y*w+x] = zSurf
				}
			}
		}
	}
}

func splatCapsuleDepth(zbuf []float64, w, h int, cam camProj, a, b Vec3, radius float64) {
	const steps = 6
	for i := 0; i <= steps; i++ {
		p := lerpVec3(a, b, float64(i)/float64(steps))
		splatSphereDepth(zbuf, w, h, cam, p, radius)
	}
}

func splatBoxDepth(zbuf []float64, w, h int, cam camProj, center, size Vec3) {
	sx, sy, z, ok := cam.project(center)
	if !ok {
		return
	}
	pw := (size.X / z) * cam.focalPixels
	ph := (size.Y / z) * cam.focalPixels
	zFront := math.Max(0.2, z-size.Z*0.5)
	x0, x1 := maxInt(0, int(sx-pw*0.5)), minInt(w-1, int(sx+pw*0.5))
	y0, y1 := maxInt(0, int(sy-ph*0.5)), minInt(h-1, int(sy+ph*0.5))
	for y := y0; y <= y1; y++ {
		for x := x0; x <= x1; x++ {
			if zFront < zbuf[y*w+x] {
				zbuf[y*w+x] = zFront
			}
		}
	}
}

func drawCircle(img *image.RGBA, cx, cy, r float64, c color.RGBA) {
	b := img.Bounds()
	x0, x1 := maxInt(b.Min.X, int(cx-r)), minInt(b.Max.X-1, int(cx+r))
	y0, y1 := maxInt(b.Min.Y, int(cy-r)), minInt(b.Max.Y-1, int(cy+r))
	r2 := r * r
	for y := y0; y <= y1; y++ {
		dy := float64(y) - cy
		for x := x0; x <= x1; x++ {
			dx := float64(x) - cx
			if dx*dx+dy*dy <= r2 {
				img.SetRGBA(x, y, c)
			}
		}
	}
}

func drawThickLine(img *image.RGBA, x0, y0, x1, y1, thickness float64, c color.RGBA) {
	dx, dy := x1-x0, y1-y0
	steps := int(math.Ceil(math.Hypot(dx, dy)))
	if steps < 1 {
		steps = 1
	}
	rad := math.Max(0.8, thickness*0.5)
	for i := 0; i <= steps; i++ {
		f := float64(i) / float64(steps)
		drawCircle(img, x0+dx*f, y0+dy*f, rad, c)
	}
}

func fillRect(img *image.RGBA, x0, y0, x1, y1 int, c color.RGBA) {
	b := img.Bounds()
	x0, x1 = maxInt(b.Min.X, x0), minInt(b.Max.X-1, x1)
	y0, y1 = maxInt(b.Min.Y, y0), minInt(b.Max.Y-1, y1)
	for y := y0; y <= y1; y++ {
		for x := x0; x <= x1; x++ {
			img.SetRGBA(x, y, c)
		}
	}
}

func writePNG(path string, img image.Image) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	if err := png.Encode(f, img); err != nil {
		f.Close()
		return err
	}
	return f.Close()
}

func sub3(a, b Vec3) Vec3   { return Vec3{a.X - b.X, a.Y - b.Y, a.Z - b.Z} }
func dot3(a, b Vec3) float64 { return a.X*b.X + a.Y*b.Y + a.Z*b.Z }
func len3(a Vec3) float64    { return math.Sqrt(dot3(a, a)) }
func norm3(a Vec3) Vec3 {
	l := len3(a)
	if l < 1e-9 {
		return Vec3{}
	}
	return Vec3{a.X / l, a.Y / l, a.Z / l}
}
func cross3(a, b Vec3) Vec3 {
	return Vec3{a.Y*b.Z - a.Z*b.Y, a.Z*b.X - a.X*b.Z, a.X*b.Y - a.Y*b.X}
}
func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}
