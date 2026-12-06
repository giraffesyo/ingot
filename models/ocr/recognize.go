package ocr

import (
	"bufio"
	"errors"
	"fmt"
	"image"
	"math"
	"os"
	"runtime"
	"slices"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/giraffesyo/ingot/graph"
	"github.com/giraffesyo/ingot/onnx"
	"github.com/giraffesyo/ingot/tensor"
)

// Recognizer runs a CRNN/SVTR-style text recogniser with CTC decoding.
type Recognizer struct {
	sess    graph.Runner
	inName  string
	outName string
	dict    []string // index i -> character; index 0 is CTC blank
	height  int      // model input height (48 for PP-OCRv4)
	// BeamWidth > 1 selects CTC prefix beam search over greedy decoding
	// (ctcbeam.go). The posterior is near-one-hot on clean text, so the
	// default stays greedy; see docs/PERF.md for the corpus A/B.
	BeamWidth int
	// RTL marks a right-to-left script (set when most of the dictionary is
	// Arabic-script): the model reads left to right, so decoded text is
	// reversed into logical order, keeping embedded Latin/digit runs intact
	// (PaddleOCR's pred_reverse).
	RTL bool
}

// NewRecognizer loads a recognition model and its character dictionary. The
// dictionary file has one character per line; CTC blank is prepended at index 0
// and a space appended, matching PP-OCR's label layout.
func NewRecognizer(modelPath, dictPath string) (*Recognizer, error) {
	return NewRecognizerOn(modelPath, dictPath, "cpu")
}

// NewRecognizerOn loads a recognizer for a device (see graph.CompileOn).
func NewRecognizerOn(modelPath, dictPath, device string) (*Recognizer, error) {
	m, err := onnx.DecodeFile(modelPath)
	if err != nil {
		return nil, err
	}
	g, err := graph.FromONNX(m)
	if err != nil {
		return nil, err
	}
	if len(g.Inputs) == 1 && runtime.GOARCH == "amd64" && (device == "" || device == "cpu") {
		// Typical line-crop extent (48-high, ~320 wide): steers layout
		// placement only; batched and wider runs stay correct. amd64 only —
		// blocked rec measured rec_b8 −15% on Zen 5 but rec_320 +11% on
		// Apple silicon (the blocked-conv advantage is an x86 story; NEON
		// pipeline GEMM wins there).
		_ = g.SetInputShape(g.Inputs[0].Name, 1, 3, 48, 320)
	}
	s, err := graph.CompileOn(g, device)
	if err != nil {
		return nil, err
	}
	dict, err := loadDict(dictPath)
	if err != nil {
		return nil, err
	}
	return &Recognizer{sess: s, inName: g.Inputs[0].Name, outName: g.Outputs[0].Name, dict: dict, height: 48, RTL: rtlDict(dict)}, nil
}

func loadDict(path string) ([]string, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	chars := []string{"<blank>"} // CTC blank at index 0
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1024*1024), 1024*1024)
	for sc.Scan() {
		chars = append(chars, strings.TrimRight(sc.Text(), "\r\n"))
	}
	chars = append(chars, " ") // PP-OCR appends a space class
	return chars, sc.Err()
}

// rtlDict reports whether most of a dictionary's letters are Arabic-script
// (U+0600-06FF, U+0750-077F, U+FB50-FDFF, U+FE70-FEFF).
func rtlDict(dict []string) bool {
	arabic, letters := 0, 0
	for _, s := range dict {
		for _, c := range s {
			if !unicode.IsLetter(c) {
				continue
			}
			letters++
			if c >= 0x600 && c <= 0x6FF || c >= 0x750 && c <= 0x77F || c >= 0xFB50 && c <= 0xFDFF || c >= 0xFE70 && c <= 0xFEFF {
				arabic++
			}
		}
	}
	return letters > 0 && arabic*2 > letters
}

// logicalOrder reverses visually ordered RTL text, keeping runs of Latin
// letters, digits and " :*./%+-" in their own order (PaddleOCR's
// pred_reverse).
func logicalOrder(s string) string {
	keep := func(c rune) bool {
		return c < 128 && (unicode.IsLetter(c) || unicode.IsDigit(c) || strings.ContainsRune(" :*./%+-", c))
	}
	var parts []string
	run := ""
	for _, c := range s {
		if keep(c) {
			run += string(c)
			continue
		}
		if run != "" {
			parts = append(parts, run)
			run = ""
		}
		parts = append(parts, string(c))
	}
	if run != "" {
		parts = append(parts, run)
	}
	slices.Reverse(parts)
	return strings.Join(parts, "")
}

// CropWidth is the model-input width of the box's crop at the model height
// (aspect-preserving; see cropWidth).
func (r *Recognizer) CropWidth(box Box) int { return cropWidth(box, r.height) }

// Recognize crops the box from img, runs recognition, and returns the decoded
// text and mean confidence.
func (r *Recognizer) Recognize(img image.Image, box Box) (string, float64, error) {
	texts, confs, err := r.RecognizeBatch(img, []Box{box})
	if err != nil {
		return "", 0, err
	}
	return texts[0], confs[0], nil
}

// RecognizeBatch recognises several boxes in one forward pass. Each crop is
// resized to the model height at its own aspect ratio; narrower crops are
// right-padded (with the normalised mid-grey value 0, as PP-OCR does) to the
// widest crop in the batch. Callers get the best throughput by grouping boxes
// of similar width (see Pipeline).
func (r *Recognizer) RecognizeBatch(img image.Image, boxes []Box) ([]string, []float64, error) {
	return r.recognizeBatch(img, boxes, nil)
}

// RecognizeBatchCharset is RecognizeBatch with decoding restricted to the
// characters of chars: a class whose dictionary entry is not one of them is
// never emitted (CTC blank always remains). It is meant for fields of known
// form — digits only, a date, an identifier — where the model's best class
// can be a look-alike outside that alphabet ("O" for "0", "l" for "1"); greedy
// and beam decoding are restricted alike. chars selects a subset of the
// recognizer's dictionary; it is not a model alphabet like Parseq's charset.
//
// Confidences come from the posterior as the model produced it, not
// renormalised over chars: greedy reports the mean probability of the emitted
// characters, beam search the label's probability under the unrestricted
// posterior. A character the model ranked below an excluded look-alike keeps
// its low probability, so the restriction changes which label is read but
// never makes it look more certain.
//
// chars must be non-empty and contain only characters of the dictionary;
// anything else is an error rather than a silently empty field. The space
// class is a class like any other: a charset without " " cannot emit word
// gaps, so "12 34" reads "1234". Building the class mask is one pass over the dictionary per call.
func (r *Recognizer) RecognizeBatchCharset(img image.Image, boxes []Box, chars string) ([]string, []float64, error) {
	allow, err := charsetMask(r.dict, chars)
	if err != nil {
		return nil, nil, err
	}
	return r.recognizeBatch(img, boxes, allow)
}

// charsetMask marks the dictionary classes whose entry is a single character
// of chars (index 0, CTC blank, is never marked: decoding always keeps it).
func charsetMask(dict []string, chars string) ([]bool, error) {
	if chars == "" {
		return nil, errors.New("recognizer: empty charset")
	}
	allow := make([]bool, len(dict))
	found := make(map[rune]bool, len(chars))
	for i := 1; i < len(dict); i++ {
		c, n := utf8.DecodeRuneInString(dict[i])
		if n == 0 || n != len(dict[i]) || !strings.ContainsRune(chars, c) {
			continue
		}
		allow[i], found[c] = true, true
	}
	var missing []rune
	for _, c := range chars {
		if !found[c] && !slices.Contains(missing, c) {
			missing = append(missing, c)
		}
	}
	if len(missing) > 0 {
		return nil, fmt.Errorf("recognizer: charset characters %q not in dictionary", string(missing))
	}
	return allow, nil
}

// allowed reports whether class c may be emitted under mask allow (nil allows
// every class; classes beyond the mask, which have no dictionary entry, are
// excluded).
func allowed(allow []bool, c int) bool {
	return allow == nil || c < len(allow) && allow[c]
}

func (r *Recognizer) recognizeBatch(img image.Image, boxes []Box, allow []bool) ([]string, []float64, error) {
	if len(boxes) == 0 {
		return nil, nil, nil
	}
	H := r.height
	widths := make([]int, len(boxes))
	Wmax := 0
	for i, b := range boxes {
		widths[i] = cropWidth(b, H)
		Wmax = max(Wmax, widths[i])
	}
	in := tensor.New(tensor.F32, len(boxes), 3, H, Wmax) // zeroed: padding is 0
	f := in.F32()
	for i, b := range boxes {
		cropInto(f[i*3*H*Wmax:(i+1)*3*H*Wmax], img, b, H, widths[i], Wmax, cropUpMax)
	}
	outs, err := r.sess.Run(map[string]*tensor.Tensor{r.inName: in})
	if err != nil {
		return nil, nil, err
	}
	out := outs[r.outName]
	os := out.Shape()
	if os.Rank() != 3 || os[0] != len(boxes) {
		return nil, nil, fmt.Errorf("recognizer: unexpected output %v for batch %d", os, len(boxes))
	}
	T, C := os[1], os[2]
	of := out.F32()
	texts := make([]string, len(boxes))
	confs := make([]float64, len(boxes))
	for i := range boxes {
		if r.BeamWidth > 1 {
			texts[i], confs[i] = r.beamDecode(of[i*T*C:(i+1)*T*C], T, C, allow)
			continue
		}
		t, c, err := r.ctcDecode(of[i*T*C:(i+1)*T*C], T, C, allow)
		if err != nil {
			return nil, nil, err
		}
		texts[i], confs[i] = t, c
	}
	if r.RTL {
		for i := range texts {
			texts[i] = logicalOrder(texts[i])
		}
	}
	r.sess.Release(outs) // decoded to strings above; tensors no longer referenced
	return texts, confs, nil
}

// ctcDecode performs greedy CTC decoding over a [1,T,C] probability tensor,
// taking each frame's argmax over blank and the classes allow admits.
func (r *Recognizer) ctcDecode(p []float32, T, C int, allow []bool) (string, float64, error) {
	var sb strings.Builder
	prev := -1
	var conf float64
	var n int
	for t := 0; t < T; t++ {
		row := p[t*C : (t+1)*C]
		best, bestP := 0, row[0]
		for c := 1; c < C; c++ {
			if row[c] > bestP && allowed(allow, c) {
				best, bestP = c, row[c]
			}
		}
		if best != 0 && best != prev {
			if best < len(r.dict) {
				sb.WriteString(r.dict[best])
			}
			conf += float64(bestP)
			n++
		}
		prev = best
	}
	if n > 0 {
		conf /= float64(n)
	}
	return sb.String(), conf, nil
}

// cropWidth is the model-input width for a box at height H: its aspect ratio
// (using the longer of the two edges in each direction), at least 4.
func cropWidth(box Box, H int) int {
	p := box.Pts
	cw := math.Max(dist(p[0], p[1]), dist(p[3], p[2]))
	ch := math.Max(dist(p[0], p[3]), dist(p[1], p[2]))
	return int(math.Max(4, math.Round(float64(H)*cw/math.Max(ch, 1))))
}

// cropInto writes the normalised crop of box (resized to H×W) into the
// [3,H,Wstride] planes at dst; columns ≥ W are left untouched (the caller
// zeroes them for padding). Pixels are sampled with a bilinear corner blend
// (exact for parallelograms) and nearest-pixel lookup, reading *image.RGBA /
// *image.NRGBA pixel buffers directly when possible.
func cropInto(dst []float32, img image.Image, box Box, H, W, Wstride int, upMax float64) {
	p := box.Pts
	plane := H * Wstride
	b := img.Bounds()
	bw, bh := b.Dx(), b.Dy()
	var pix []uint8
	var stride int
	switch im := img.(type) {
	case *image.RGBA:
		pix, stride = im.Pix, im.Stride
	case *image.NRGBA:
		pix, stride = im.Pix, im.Stride
	}
	at := func(xi, yi int) (float64, float64, float64) {
		if pix != nil {
			o := yi*stride + xi*4
			return float64(pix[o]), float64(pix[o+1]), float64(pix[o+2])
		}
		r, g, bl, _ := img.At(b.Min.X+xi, b.Min.Y+yi).RGBA()
		return float64(r >> 8), float64(g >> 8), float64(bl >> 8)
	}
	// Sampling: bilinear, except when the crop magnifies the source by more
	// than upMax — then nearest. Interpolating a 1-2 px stroke across a
	// 3-4× enlargement turns it grey and PP-OCR loses spaces and edge
	// characters (synthetic 10-20 px corpus: exact 0.919 → 0.80 all-bilinear,
	// 0.919 at ≤1.5×); when shrinking or mildly enlarging, interpolation is
	// what the models were trained on (IIIT5K: PARSeq 96.8 → 97.6 all-bilinear,
	// PP-OCR 89.2 → 89.5 at ≤1.5× / 90.6 all-bilinear — see docs/PERF.md).
	nearest := cropNearest
	if !nearest {
		srcH := math.Max(dist(p[0], p[3]), dist(p[1], p[2]))
		if float64(H) > upMax*math.Max(srcH, 1) {
			nearest = true
		}
	}
	sample := func(x, y float64) (float64, float64, float64) {
		if nearest {
			return at(clampI(int(x+0.5), 0, bw-1), clampI(int(y+0.5), 0, bh-1))
		}
		// Bilinear over the four surrounding pixel centres (edges clamped).
		// Pixel centres sit at integer coordinates, the same convention as
		// the nearest path's rounding and the detector's box coordinates, so
		// an integer-aligned 1:1 crop reproduces the source pixels exactly.
		x0f, y0f := math.Floor(x), math.Floor(y)
		fx, fy := x-x0f, y-y0f
		x0, y0 := clampI(int(x0f), 0, bw-1), clampI(int(y0f), 0, bh-1)
		x1, y1 := clampI(int(x0f)+1, 0, bw-1), clampI(int(y0f)+1, 0, bh-1)
		r00, g00, b00 := at(x0, y0)
		r10, g10, b10 := at(x1, y0)
		r01, g01, b01 := at(x0, y1)
		r11, g11, b11 := at(x1, y1)
		w00, w10, w01, w11 := (1-fx)*(1-fy), fx*(1-fy), (1-fx)*fy, fx*fy
		return r00*w00 + r10*w10 + r01*w01 + r11*w11,
			g00*w00 + g10*w10 + g01*w01 + g11*w11,
			b00*w00 + b10*w10 + b01*w01 + b11*w11
	}
	for oy := 0; oy < H; oy++ {
		v := (float64(oy) + 0.5) / float64(H)
		for ox := 0; ox < W; ox++ {
			u := (float64(ox) + 0.5) / float64(W)
			topx := p[0].X*(1-u) + p[1].X*u
			topy := p[0].Y*(1-u) + p[1].Y*u
			botx := p[3].X*(1-u) + p[2].X*u
			boty := p[3].Y*(1-u) + p[2].Y*u
			sx := topx*(1-v) + botx*v
			sy := topy*(1-v) + boty*v
			rr, gg, bb := sample(sx, sy)
			o := oy*Wstride + ox
			dst[o] = float32(rr/255*2 - 1)
			dst[plane+o] = float32(gg/255*2 - 1)
			dst[2*plane+o] = float32(bb/255*2 - 1)
		}
	}
}

// cropNearest forces nearest-pixel crop sampling (A/B knob); cropUpMax is
// the magnification above which the PP-OCR recogniser and classifier fall
// back to nearest (see cropInto), overridable with OCR_CROP_UPMAX. PARSeq
// always interpolates (its training transform is bicubic at every scale).
var (
	cropNearest = os.Getenv("OCR_CROP_NEAREST") == "1"
	cropUpMax   = envFloat("OCR_CROP_UPMAX", 1.5)
)

func envFloat(name string, def float64) float64 {
	if v := os.Getenv(name); v != "" {
		var f float64
		if _, err := fmt.Sscan(v, &f); err == nil {
			return f
		}
	}
	return def
}

func dist(a, b Point) float64 { return math.Hypot(a.X-b.X, a.Y-b.Y) }
