package stream

import (
	"bytes"
	"context"
	"errors"
	"io"
	"math/rand"
	"testing"

	"github.com/radryc/compressor/model"
)

// runWriter feeds chunks through a Writer and returns the encoded stream plus
// the writer's stats.
func runWriter(t *testing.T, m *model.Model, chunks [][]byte, opts ...Option) ([]byte, Stats) {
	t.Helper()
	var buf bytes.Buffer
	w, err := NewWriter(&buf, &testProvider{m}, "d", opts...)
	if err != nil {
		t.Fatalf("new writer: %v", err)
	}
	for i, c := range chunks {
		n, err := w.Write(c)
		if err != nil {
			t.Fatalf("write chunk %d: %v", i, err)
		}
		if n != len(c) {
			t.Fatalf("write chunk %d: %d of %d bytes", i, n, len(c))
		}
	}
	if err := w.Close(); err != nil {
		t.Fatalf("close: %v", err)
	}
	return buf.Bytes(), w.Stats()
}

// readAllStream drains a stream through a Reader.
func readAllStream(t *testing.T, m *model.Model, stream []byte, opts ...Option) ([]byte, Stats) {
	t.Helper()
	r, err := NewReader(bytes.NewReader(stream), &testProvider{m}, opts...)
	if err != nil {
		t.Fatalf("new reader: %v", err)
	}
	out, err := io.ReadAll(r)
	if err != nil {
		t.Fatalf("read: %v", err)
	}
	return out, r.Stats()
}

func joinChunks(chunks [][]byte) []byte {
	var out []byte
	for _, c := range chunks {
		out = append(out, c...)
	}
	return out
}

func rasterRows(rows, width int) []byte {
	b := make([]byte, rows*width)
	for r := 0; r < rows; r++ {
		for c := 0; c < width; c++ {
			b[r*width+c] = byte((c/3 + r) % 251)
		}
	}
	return b
}

func TestWriterReaderBlocks(t *testing.T) {
	m := testModel(t, 16, 40)
	rng := rand.New(rand.NewSource(41))

	noise := make([]byte, 3000)
	rng.Read(noise)
	chunks := [][]byte{
		corpus(6000),
		bytes.Repeat([]byte("the quick brown fox jumps over the lazy dog, again\n"), 400),
		rasterRows(60, 768),
		noise,
	}
	obs := &countingObserver{}
	opts := []Option{WithBlockSize(8192), WithWorkers(2), WithObserver(obs)}

	stream, wst := runWriter(t, m, chunks, opts...)
	out, rst := readAllStream(t, m, stream, opts...)
	if obs.calls != int(wst.Frames) {
		t.Fatalf("observer saw %d blocks, stats %d frames", obs.calls, wst.Frames)
	}

	// An empty buffer must not emit a frame.
	w, err := NewWriter(io.Discard, &testProvider{m}, "d")
	if err != nil {
		t.Fatal(err)
	}
	if err := w.flushFrame(); err != nil {
		t.Fatalf("empty flushFrame: %v", err)
	}

	want := joinChunks(chunks)
	if !bytes.Equal(out, want) {
		t.Fatalf("roundtrip mismatch: got %d bytes want %d", len(out), len(want))
	}
	if wst.RawBytes != int64(len(want)) || rst.RawBytes != wst.RawBytes {
		t.Fatalf("raw stats: writer %d, reader %d, want %d", wst.RawBytes, rst.RawBytes, len(want))
	}
	if wst.Frames != rst.Frames || wst.Frames == 0 {
		t.Fatalf("frame stats: writer %d, reader %d", wst.Frames, rst.Frames)
	}
	if wst.CompBytes == 0 {
		t.Fatal("compressed stats not recorded")
	}
}

func TestWriterReaderSession(t *testing.T) {
	m := testModel(t, 16, 41)
	chunks := [][]byte{
		corpus(1500),
		corpus(2000),
		corpus(2500),
		corpus(700),
	}
	opts := []Option{WithMode(ModeSession), WithBlockSize(4096)}

	stream, wst := runWriter(t, m, chunks, opts...)
	out, rst := readAllStream(t, m, stream, opts...)
	if !bytes.Equal(out, joinChunks(chunks)) {
		t.Fatal("session roundtrip mismatch")
	}
	if wst.RawBytes != rst.RawBytes || wst.Frames != rst.Frames {
		t.Fatalf("session stats differ: writer %+v reader %+v", wst, rst)
	}
}

func TestWriterReaderSessionKeyframe(t *testing.T) {
	m := testModel(t, 16, 42)
	// Random data produces passthrough frames and, once enough bytes have been
	// coded, a keyframe that the reader must restore from.
	src := make([]byte, 1<<20)
	rand.New(rand.NewSource(43)).Read(src)
	opts := []Option{
		WithMode(ModeSession),
		WithBlockSize(8192),
		WithKeyframeInterval(8192),
		WithWorkers(1),
	}

	stream, _ := runWriter(t, m, [][]byte{src}, opts...)
	hi, err := ReadHeader(stream[:headerLen])
	if err != nil {
		t.Fatal(err)
	}
	rd := bytes.NewReader(stream[headerLen:])
	var keyframes int
	for {
		fi, _, err := hi.NextFrame(rd)
		if err != nil {
			t.Fatal(err)
		}
		if fi.IsEnd() {
			break
		}
		if fi.Flags&FlagKeyframe != 0 {
			keyframes++
		}
	}
	if keyframes == 0 {
		t.Fatal("expected at least one keyframe")
	}

	out, _ := readAllStream(t, m, stream, opts...)
	if !bytes.Equal(out, src) {
		t.Fatal("keyframe session roundtrip mismatch")
	}
}

func TestWriterReaderDictionary(t *testing.T) {
	m := testModel(t, 16, 43)
	dict := corpus(4096)
	chunks := [][]byte{
		corpus(2000),
		bytes.Repeat([]byte("structured text with repeated words and spaces\n"), 200),
		rasterRows(40, 768),
		corpus(3000),
	}
	opts := []Option{
		WithDictionary(dict),
		WithBlockSize(1 << 16),
		WithWorkers(2),
	}
	stream, _ := runWriter(t, m, chunks, opts...)
	out, _ := readAllStream(t, m, stream, opts...)
	if !bytes.Equal(out, joinChunks(chunks)) {
		t.Fatal("dictionary roundtrip mismatch")
	}
}

func TestWriterLifecycle(t *testing.T) {
	m := testModel(t, 16, 44)
	var buf bytes.Buffer
	w, err := NewWriter(&buf, &testProvider{m}, "d", WithBlockSize(64))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := w.Write([]byte("hello world")); err != nil {
		t.Fatal(err)
	}
	if err := w.Flush(); err != nil {
		t.Fatal(err)
	}
	// Flushing an empty buffer is a no-op.
	if err := w.Flush(); err != nil {
		t.Fatal(err)
	}
	if err := w.Close(); err != nil {
		t.Fatal(err)
	}
	// Close is idempotent after a clean shutdown.
	if err := w.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := w.Write([]byte("x")); err == nil {
		t.Fatal("write after close was accepted")
	}
	if err := w.Flush(); err == nil {
		t.Fatal("flush after close was accepted")
	}
	if st := w.Stats(); st.RawBytes != 11 || st.Frames != 1 {
		t.Fatalf("stats after close: %+v", st)
	}
}

func TestWriterBufferedWriteSplitsFrames(t *testing.T) {
	m := testModel(t, 16, 45)
	src := corpus(5000)
	var buf bytes.Buffer
	w, err := NewWriter(&buf, &testProvider{m}, "d", WithBlockSize(512))
	if err != nil {
		t.Fatal(err)
	}
	// A single Write larger than the block size emits several frames.
	if n, err := w.Write(src); err != nil || n != len(src) {
		t.Fatalf("write: n=%d err=%v", n, err)
	}
	if err := w.Close(); err != nil {
		t.Fatal(err)
	}
	if st := w.Stats(); st.Frames < 2 {
		t.Fatalf("expected multiple frames, got %d", st.Frames)
	}
	out, _ := readAllStream(t, m, buf.Bytes(), WithBlockSize(512))
	if !bytes.Equal(out, src) {
		t.Fatal("buffered write roundtrip mismatch")
	}
}

func TestWriterValidationErrors(t *testing.T) {
	m := testModel(t, 16, 46)
	var buf bytes.Buffer
	if _, err := NewWriter(&buf, &testProvider{m}, "d", WithBlockSize(0)); err == nil {
		t.Fatal("zero block size accepted")
	}
	if _, err := NewWriter(&buf, &testProvider{m}, "d", WithBlockSize(MaxBlockSize+1)); err == nil {
		t.Fatal("oversized block size accepted")
	}
	if _, err := NewWriter(&buf, &testProvider{m}, "d", WithBlockSize(1024), WithDictionary(make([]byte, 1025))); err == nil {
		t.Fatal("oversized dictionary accepted")
	}
	if _, err := NewWriter(&buf, &inactiveProvider{m}, "d"); err == nil {
		t.Fatal("missing model accepted")
	}
}

func TestWriterStickyError(t *testing.T) {
	m := testModel(t, 16, 47)
	// Accept the 32-byte header, then fail on the first frame.
	fw := &failAfter{n: headerLen}
	w, err := NewWriter(fw, &testProvider{m}, "d", WithBlockSize(16))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := w.Write(make([]byte, 32)); err == nil {
		t.Fatal("expected write error")
	}
	if _, err := w.Write([]byte("x")); err == nil {
		t.Fatal("write did not stay failed")
	}
	if err := w.Flush(); err == nil {
		t.Fatal("flush did not stay failed")
	}
	if err := w.Close(); err == nil {
		t.Fatal("close did not stay failed")
	}
}

func TestReaderErrors(t *testing.T) {
	m := testModel(t, 16, 48)
	prov := &testProvider{m}

	if _, err := NewReader(bytes.NewReader(nil), prov); err == nil {
		t.Fatal("empty stream accepted")
	}
	if _, err := NewReader(bytes.NewReader(make([]byte, headerLen)), prov); err == nil {
		t.Fatal("bad magic accepted")
	}
	if _, err := NewReader(bytes.NewReader(make([]byte, headerLen-1)), prov); err == nil {
		t.Fatal("short header accepted")
	}

	// A well-formed header must still resolve the model.
	stream, _ := runWriter(t, m, [][]byte{corpus(200)})
	if _, err := NewReader(bytes.NewReader(stream), &errGetProvider{}); err == nil {
		t.Fatal("model resolution error ignored")
	}
}

// errGetProvider always fails model resolution.
type errGetProvider struct{}

func (p *errGetProvider) Active(string) (*model.Model, bool) { return nil, false }
func (p *errGetProvider) Get(context.Context, uint32, uint32) (*model.Model, error) {
	return nil, errors.New("model unavailable")
}

// inactiveProvider reports no active model but resolves any id.
type inactiveProvider struct{ m *model.Model }

func (p *inactiveProvider) Active(string) (*model.Model, bool) { return nil, false }
func (p *inactiveProvider) Get(context.Context, uint32, uint32) (*model.Model, error) {
	return p.m, nil
}

// failAfter accepts n bytes and then fails every write with errBoom.
type failAfter struct{ n int }

var errBoom = errors.New("boom")

func (f *failAfter) Write(p []byte) (int, error) {
	if f.n <= 0 {
		return 0, errBoom
	}
	if len(p) > f.n {
		n := f.n
		f.n = 0
		return n, errBoom
	}
	f.n -= len(p)
	return len(p), nil
}

var _ io.Writer = (*failAfter)(nil)
