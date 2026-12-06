package ocr

import (
	"image"
	"math"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"

	"github.com/giraffesyo/ingot/tensor"
)

// charsetDict is a small PP-OCR-style label layout: blank, letters that look
// like digits, digits, and the trailing space class.
var charsetDict = []string{"<blank>", "O", "l", "0", "1", "7", " "}

// randPosterior draws T rows of C-way probabilities, skewed so that some rows
// are near-one-hot.
func randPosterior(rng *rand.Rand, T, C int) []float32 {
	p := make([]float32, T*C)
	for t := range T {
		var sum float32
		for c := range C {
			v := rng.Float32()
			v *= v * v
			p[t*C+c] = v
			sum += v
		}
		for c := range C {
			p[t*C+c] /= sum
		}
	}
	return p
}

// zeroExcluded is the oracle for a charset restriction, written without the
// code under test: the posterior with every non-blank class whose dictionary
// entry is not one of chars set to probability 0.
func zeroExcluded(p []float32, T, C int, dict []string, chars string) []float32 {
	q := slices.Clone(p)
	for c := 1; c < C; c++ {
		if c < len(dict) && len([]rune(dict[c])) == 1 && strings.Contains(chars, dict[c]) {
			continue
		}
		for t := range T {
			q[t*C+c] = 0
		}
	}
	return q
}

// onlyChars reports whether every character of s is one of chars.
func onlyChars(s, chars string) bool {
	return !strings.ContainsFunc(s, func(c rune) bool { return !strings.ContainsRune(chars, c) })
}

func TestCharsetMask(t *testing.T) {
	allow, err := charsetMask(charsetDict, "01")
	if err != nil {
		t.Fatal(err)
	}
	if want := []bool{false, false, false, true, true, false, false}; !slices.Equal(allow, want) {
		t.Fatalf("mask %v, want %v", allow, want)
	}
	// The space class is a class like any other; blank is never marked.
	allow, err = charsetMask(charsetDict, "7 ")
	if err != nil {
		t.Fatal(err)
	}
	if want := []bool{false, false, false, false, false, true, true}; !slices.Equal(allow, want) {
		t.Fatalf("mask %v, want %v", allow, want)
	}
	// A dictionary that already ends in " " gets PP-OCR's appended space too:
	// both classes are the space character.
	allow, err = charsetMask([]string{"<blank>", "0", " ", " "}, " ")
	if err != nil {
		t.Fatal(err)
	}
	if want := []bool{false, false, true, true}; !slices.Equal(allow, want) {
		t.Fatalf("duplicate space classes: mask %v, want %v", allow, want)
	}
	for _, bad := range []string{"", "01x"} {
		if _, err := charsetMask(charsetDict, bad); err == nil {
			t.Fatalf("charset %q accepted", bad)
		}
	}
	if allowed(allow, 100) {
		t.Fatal("class beyond the dictionary allowed under a mask")
	}
}

// Greedy decoding under a charset equals greedy decoding of the posterior
// with the excluded classes zeroed, text and confidence alike.
func TestCharsetGreedyOracle(t *testing.T) {
	rng := rand.New(rand.NewPCG(5, 6))
	r := &Recognizer{dict: charsetDict}
	const T, C = 12, 7
	for _, cs := range []string{"01", "017", "0 ", "O"} {
		allow, err := charsetMask(r.dict, cs)
		if err != nil {
			t.Fatal(err)
		}
		for trial := range 200 {
			p := randPosterior(rng, T, C)
			got, gotC, _ := r.ctcDecode(p, T, C, allow)
			want, wantC, _ := r.ctcDecode(zeroExcluded(p, T, C, r.dict, cs), T, C, nil)
			if got != want || gotC != wantC {
				t.Fatalf("charset %q trial %d: got %q (%v), oracle %q (%v)", cs, trial, got, gotC, want, wantC)
			}
			if !onlyChars(got, cs) {
				t.Fatalf("charset %q trial %d: emitted %q", cs, trial, got)
			}
		}
	}
}

// Beam decoding under a charset equals beam decoding of the zeroed
// posterior, emits only charset characters, and — with a beam wide enough to
// prune nothing — reports the label's exact probability under the
// unrestricted posterior (the CTC forward oracle): not renormalised.
func TestCharsetBeamOracle(t *testing.T) {
	rng := rand.New(rand.NewPCG(7, 8))
	const T, C = 6, 7
	for _, cs := range []string{"01", "017", "0 ", "O"} {
		allow, err := charsetMask(charsetDict, cs)
		if err != nil {
			t.Fatal(err)
		}
		for trial := range 200 {
			p := randPosterior(rng, T, C)
			got, gotP := ctcBeamDecode(p, T, C, 16, 0, allow)
			want, wantP := ctcBeamDecode(zeroExcluded(p, T, C, charsetDict, cs), T, C, 16, 0, nil)
			if !slices.Equal(got, want) || gotP != wantP {
				t.Fatalf("charset %q trial %d: got %v (%v), oracle %v (%v)", cs, trial, got, gotP, want, wantP)
			}
			for _, c := range got {
				if !strings.Contains(cs, charsetDict[c]) {
					t.Fatalf("charset %q trial %d: emitted class %d", cs, trial, c)
				}
			}
			wide, wideP := ctcBeamDecode(p, T, C, 4096, 0, allow)
			if exact := ctcLabelProb(p, T, C, wide); math.Abs(wideP-exact) > 1e-9 {
				t.Fatalf("charset %q trial %d: wide beam reports %v for %v, exact %v", cs, trial, wideP, wide, exact)
			}
		}
	}
}

// A charset covering the whole dictionary decodes exactly like no charset.
func TestCharsetWholeDictionary(t *testing.T) {
	rng := rand.New(rand.NewPCG(9, 10))
	r := &Recognizer{dict: charsetDict}
	const T, C = 12, 7
	allow, err := charsetMask(r.dict, strings.Join(r.dict[1:], ""))
	if err != nil {
		t.Fatal(err)
	}
	for trial := range 100 {
		p := randPosterior(rng, T, C)
		a, ac, _ := r.ctcDecode(p, T, C, allow)
		b, bc, _ := r.ctcDecode(p, T, C, nil)
		la, pa := ctcBeamDecode(p, T, C, 8, 0, allow)
		lb, pb := ctcBeamDecode(p, T, C, 8, 0, nil)
		if a != b || ac != bc || !slices.Equal(la, lb) || pa != pb {
			t.Fatalf("trial %d: whole-dictionary charset differs from no charset", trial)
		}
	}
}

// The case the restriction exists for: the model prefers the letter "O" but
// ranks the digit "0" above blank. Restricted to digits the field reads "0",
// and the confidence is the model's own probability for "0", not a
// renormalised one.
func TestCharsetLookalike(t *testing.T) {
	r := &Recognizer{dict: charsetDict}
	const C = 7
	p := []float32{
		// blank  O    l    0    1    7   space
		0.05, 0.60, 0.00, 0.30, 0.03, 0.01, 0.01,
		0.90, 0.02, 0.02, 0.02, 0.02, 0.01, 0.01,
		0.02, 0.01, 0.55, 0.02, 0.38, 0.01, 0.01,
	}
	if got, _, _ := r.ctcDecode(p, 3, C, nil); got != "Ol" {
		t.Fatalf("unrestricted read %q, want \"Ol\"", got)
	}
	allow, err := charsetMask(r.dict, "01")
	if err != nil {
		t.Fatal(err)
	}
	got, conf, _ := r.ctcDecode(p, 3, C, allow)
	if got != "01" {
		t.Fatalf("restricted read %q, want \"01\"", got)
	}
	if want := (float64(float32(0.30)) + float64(float32(0.38))) / 2; conf != want {
		t.Fatalf("confidence %v, want the raw mean %v", conf, want)
	}
}

// stubRunner stands in for the recognition model: every crop of a batch gets
// the same [T,C] posterior.
type stubRunner struct {
	p    []float32
	T, C int
}

func (s stubRunner) Run(feeds map[string]*tensor.Tensor) (map[string]*tensor.Tensor, error) {
	n := feeds["x"].Shape()[0]
	out := tensor.New(tensor.F32, n, s.T, s.C)
	f := out.F32()
	for i := range n {
		copy(f[i*s.T*s.C:], s.p)
	}
	return map[string]*tensor.Tensor{"y": out}, nil
}

func (stubRunner) Release(map[string]*tensor.Tensor) {}

// RecognizeBatchCharset wires the mask built from the recognizer's own
// dictionary into both decoders, for every box of the batch.
func TestRecognizeBatchCharset(t *testing.T) {
	rng := rand.New(rand.NewPCG(11, 12))
	const T, C = 12, 7
	p := randPosterior(rng, T, C)
	img := image.NewRGBA(image.Rect(0, 0, 64, 32))
	boxes := []Box{
		{Pts: [4]Point{{2, 2}, {40, 2}, {40, 14}, {2, 14}}},
		{Pts: [4]Point{{2, 16}, {60, 16}, {60, 30}, {2, 30}}},
	}
	for _, beam := range []int{0, 4} {
		r := &Recognizer{sess: stubRunner{p, T, C}, inName: "x", outName: "y", dict: charsetDict, height: 48, BeamWidth: beam}
		texts, confs, err := r.RecognizeBatchCharset(img, boxes, "01")
		if err != nil {
			t.Fatal(err)
		}
		q := zeroExcluded(p, T, C, charsetDict, "01")
		var want string
		var wantC float64
		if beam > 1 {
			want, wantC = r.beamDecode(q, T, C, nil)
		} else {
			want, wantC, _ = r.ctcDecode(q, T, C, nil)
		}
		for i := range boxes {
			if texts[i] != want || confs[i] != wantC {
				t.Fatalf("beam %d box %d: got %q (%v), want %q (%v)", beam, i, texts[i], confs[i], want, wantC)
			}
		}
		if _, _, err := r.RecognizeBatchCharset(img, boxes, "0x"); err == nil {
			t.Fatalf("beam %d: unknown character accepted", beam)
		}
	}
}
