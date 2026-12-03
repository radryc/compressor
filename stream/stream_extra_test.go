package stream

import (
	"bytes"
	"context"
	"io"
	"math/rand"
	"testing"

	"github.com/radryc/compressor/codec"
)

// ------------------------------------------------------------------ helpers

type craftedFrame struct {
	h       frameHeader
	payload []byte
}

func marshalHeader(h *header) []byte {
	b := h.marshal()
	return b[:]
}

func craftedStream(t *testing.T, h *header, frames []craftedFrame, endSeq uint64) []byte {
	t.Helper()
	var b bytes.Buffer
	hb := h.marshal()
	b.Write(hb[:])
	for _, f := range frames {
		if err := writeFrame(&b, &f.h, f.payload); err != nil {
			t.Fatalf("write frame: %v", err)
		}
	}
	if err := writeFrame(&b, &frameHeader{seq: endSeq, flags: FlagEnd}, nil); err != nil {
		t.Fatalf("write end: %v", err)
	}
	return b.Bytes()
}

// errReader yields data and then a non-EOF error.
type errReader struct {
	data []byte
	err  error
}

func (r *errReader) Read(p []byte) (int, error) {
	if len(r.data) > 0 {
		n := copy(p, r.data)
		r.data = r.data[n:]
		return n, nil
	}
	return 0, r.err
}

// ------------------------------------------------------------- primitive bits

func TestStatsHelpers(t *testing.T) {
	var zero Stats
	if zero.Ratio() != 0 || zero.BPB() != 0 {
		t.Fatalf("zero stats: %v %v", zero.Ratio(), zero.BPB())
	}
	s := Stats{RawBytes: 100, CompBytes: 50}
	if s.Ratio() != 0.5 {
		t.Fatalf("ratio %v", s.Ratio())
	}
	if s.BPB() != 4 {
		t.Fatalf("bpb %v", s.BPB())
	}
}

func TestConfigValidate(t *testing.T) {
	cases := map[string]config{
		"zero block":     {blockSize: 0, frameMax: MaxFramePayload},
		"huge block":     {blockSize: MaxBlockSize + 1, frameMax: MaxFramePayload},
		"zero frame cap": {blockSize: 1024, frameMax: 0},
		"huge frame cap": {blockSize: 1024, frameMax: MaxFramePayload + 1},
		"oversized dict": {blockSize: 1024, frameMax: MaxFramePayload, dict: make([]byte, 1025)},
	}
	for name, cfg := range cases {
		if err := cfg.validate(); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
	cfg := config{blockSize: 1024, frameMax: MaxFramePayload, workers: 0}
	if err := cfg.validate(); err != nil {
		t.Fatal(err)
	}
	if cfg.workers != 1 {
		t.Fatalf("workers not clamped: %d", cfg.workers)
	}
}

func TestBlendFlagsRoundTrip(t *testing.T) {
	blends := []codec.Blend{
		{},
		{GRU: true},
		{Match: true},
		{Table: true},
		{Run: true},
		codec.Full,
	}
	for _, b := range blends {
		cfg := config{blend: b}
		h := &header{flags: cfg.blendFlags(), blockSize: 1024, frameMax: MaxFramePayload}
		if got := h.blend(); got != b {
			t.Errorf("blend %+v round-tripped to %+v", b, got)
		}
		if h.session() {
			t.Error("session flag set unexpectedly")
		}
		h.flags |= flagSession
		if !h.session() {
			t.Error("session flag not detected")
		}
	}
}

func TestFrameHeaderRoundTrip(t *testing.T) {
	in := &frameHeader{
		seq: 0x0102030405060708, rawLen: 300, compLen: 200,
		flags: FlagPassthrough, profile: 2, transform: 3, stride: 512,
	}
	b := in.marshal()
	out := parseFrameHeader(b[:])
	if out.seq != in.seq || out.rawLen != in.rawLen || out.compLen != in.compLen ||
		out.flags != in.flags || out.profile != in.profile || out.transform != in.transform ||
		out.stride != in.stride {
		t.Fatalf("frame header mismatch: %+v vs %+v", out, in)
	}
}

func TestUnmarshalHeaderErrors(t *testing.T) {
	base := &header{
		modelID: 1, modelHash: 2, blockSize: 1024, frameMax: MaxFramePayload,
	}
	mutate := func(f func([]byte)) []byte {
		b := base.marshal()
		f(b[:])
		return b[:]
	}
	cases := map[string][]byte{
		"short":           make([]byte, headerLen-1),
		"bad magic":       mutate(func(b []byte) { b[0] = 'X' }),
		"bad version":     mutate(func(b []byte) { b[4] = Version + 1 }),
		"bad header len":  mutate(func(b []byte) { b[6] = 0 }),
		"bad checksum":    mutate(func(b []byte) { b[28] ^= 0xFF }),
		"zero block size": marshalHeader(&header{blockSize: 0, frameMax: MaxFramePayload}),
		"huge block size": marshalHeader(&header{blockSize: MaxBlockSize + 1, frameMax: MaxFramePayload}),
		"zero frame cap":  marshalHeader(&header{blockSize: 1024, frameMax: 0}),
		"huge frame cap":  marshalHeader(&header{blockSize: 1024, frameMax: MaxFramePayload + 1}),
	}
	for name, b := range cases {
		if _, err := unmarshalHeader(b); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
	if _, err := unmarshalHeader(marshalHeader(base)); err != nil {
		t.Fatalf("valid header rejected: %v", err)
	}
}

func TestValidateFrame(t *testing.T) {
	h := &header{blockSize: 1024, frameMax: MaxFramePayload}
	bad := map[string]frameHeader{
		"end with data":          {flags: FlagEnd, rawLen: 1},
		"payload cap":            {compLen: MaxFramePayload + 1, rawLen: 1},
		"unknown profile":        {profile: 9, rawLen: 1},
		"unknown transform":      {transform: 9, rawLen: 1},
		"bad stride":             {profile: 0, stride: 1, rawLen: 1},
		"transform needs image":  {profile: byte(codec.ProfileTelemetry), transform: byte(codec.TransformDelta), stride: 4, rawLen: 8},
		"transform needs stride": {profile: byte(codec.ProfileImage), transform: byte(codec.TransformDelta), rawLen: 8},
		"passthrough mismatch":   {flags: FlagPassthrough, rawLen: 4, compLen: 3},
		"passthrough transform":  {flags: FlagPassthrough, profile: byte(codec.ProfileImage), stride: 4, rawLen: 4, compLen: 4},
		"passthrough oversize":   {flags: FlagPassthrough, rawLen: 2048, compLen: 2048},
		"keyframe with data":     {flags: FlagKeyframe, rawLen: 1},
		"keyframe too large":     {flags: FlagKeyframe, compLen: maxKeyframe + 1},
		"dictionary raw":         {flags: FlagDictionary, rawLen: 1},
		"dictionary oversize":    {flags: FlagDictionary, compLen: 2048},
		"raw oversize":           {rawLen: 2048, compLen: 10},
		"implausible coded size": {rawLen: 10, compLen: 1000},
	}
	for name, fh := range bad {
		fh := fh
		if err := validateFrame(h, &fh); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
	good := []frameHeader{
		{flags: FlagPassthrough, rawLen: 4, compLen: 4},
		{flags: FlagKeyframe, compLen: 8},
		{flags: FlagDictionary, compLen: 8},
		{rawLen: 10, compLen: 10},
	}
	for i, fh := range good {
		fh := fh
		if err := validateFrame(h, &fh); err != nil {
			t.Errorf("valid frame %d rejected: %v", i, err)
		}
	}
}

func TestReadWriteFrameErrors(t *testing.T) {
	h := &header{blockSize: 1024, frameMax: MaxFramePayload}
	if _, _, err := readFrame(bytes.NewReader(nil), h); err == nil {
		t.Fatal("empty frame accepted")
	}

	var buf bytes.Buffer
	fh := &frameHeader{seq: 0, rawLen: 4, compLen: 4}
	if err := writeFrame(&buf, fh, []byte("abcd")); err != nil {
		t.Fatal(err)
	}
	truncated := buf.Bytes()[:buf.Len()-1]
	if _, _, err := readFrame(bytes.NewReader(truncated), h); err == nil {
		t.Fatal("truncated payload accepted")
	}

	// Header write failure, then payload write failure.
	if err := writeFrame(&failAfter{n: 0}, fh, []byte("abcd")); err == nil {
		t.Fatal("writeFrame ignored a header write error")
	}
	if err := writeFrame(&failAfter{n: frameLen}, fh, []byte("abcd")); err == nil {
		t.Fatal("writeFrame ignored a payload write error")
	}
}

// ---------------------------------------------------------------- compressor

func TestNewCompressorValidationAndGuard(t *testing.T) {
	m := testModel(t, 16, 60)
	if _, err := NewCompressor(&testProvider{m}, WithBlockSize(0)); err == nil {
		t.Fatal("invalid compressor config accepted")
	}
	if _, err := NewDecompressor(&testProvider{m}, WithBlockSize(0)); err == nil {
		t.Fatal("invalid decompressor config accepted")
	}

	// A huge worker request is clamped by the memory budget.
	c, err := NewCompressor(&testProvider{m}, WithBlockSize(MaxBlockSize), WithWorkers(1<<20))
	if err != nil {
		t.Fatal(err)
	}
	if c.cfg.workers >= 1<<20 {
		t.Fatalf("workers not clamped: %d", c.cfg.workers)
	}
}

func TestCompressorErrors(t *testing.T) {
	m := testModel(t, 16, 61)
	ctx := context.Background()
	src := corpus(256)

	// No active model.
	c, _ := NewCompressor(&inactiveProvider{m})
	if _, err := c.Compress(ctx, "d", bytes.NewReader(src), io.Discard); err == nil {
		t.Fatal("missing active model accepted")
	}

	// Header write failure.
	c, _ = NewCompressor(&testProvider{m})
	var out bytes.Buffer
	if _, err := c.Compress(ctx, "d", bytes.NewReader(src), &failAfter{n: 0}); err == nil {
		t.Fatal("header write failure ignored")
	}

	// Dictionary frame write failure.
	dict := corpus(128)
	c, _ = NewCompressor(&testProvider{m}, WithBlockSize(1024), WithDictionary(dict))
	if _, err := c.Compress(ctx, "d", bytes.NewReader(src), &failAfter{n: headerLen}); err == nil {
		t.Fatal("dictionary write failure ignored")
	}

	// Block reader error.
	c, _ = NewCompressor(&testProvider{m}, WithBlockSize(64), WithWorkers(1))
	if _, err := c.Compress(ctx, "d", &errReader{data: src, err: errBoom}, &out); err == nil {
		t.Fatal("block reader error ignored")
	}

	// Block write error after a successful header.
	c, _ = NewCompressor(&testProvider{m}, WithBlockSize(64), WithWorkers(1))
	if _, err := c.Compress(ctx, "d", bytes.NewReader(src), &failAfter{n: headerLen}); err == nil {
		t.Fatal("block write error ignored")
	}

	// Session reader error.
	c, _ = NewCompressor(&testProvider{m}, WithMode(ModeSession), WithBlockSize(64))
	if _, err := c.Compress(ctx, "d", &errReader{data: src, err: errBoom}, &out); err == nil {
		t.Fatal("session reader error ignored")
	}

	// Session write error after a successful header.
	c, _ = NewCompressor(&testProvider{m}, WithMode(ModeSession), WithBlockSize(64))
	if _, err := c.Compress(ctx, "d", bytes.NewReader(src), &failAfter{n: headerLen}); err == nil {
		t.Fatal("session write error ignored")
	}

	// Cancelled session context.
	cctx, cancel := context.WithCancel(ctx)
	cancel()
	c, _ = NewCompressor(&testProvider{m}, WithMode(ModeSession), WithBlockSize(64))
	if _, err := c.Compress(cctx, "d", bytes.NewReader(src), &out); err == nil {
		t.Fatal("cancelled session context ignored")
	}
}

func TestCompressorSessionObserver(t *testing.T) {
	m := testModel(t, 16, 62)
	obs := &countingObserver{}
	c, err := NewCompressor(&testProvider{m},
		WithMode(ModeSession), WithBlockSize(1024), WithObserver(obs))
	if err != nil {
		t.Fatal(err)
	}
	var buf bytes.Buffer
	st, err := c.Compress(context.Background(), "d", bytes.NewReader(corpus(5000)), &buf)
	if err != nil {
		t.Fatal(err)
	}
	if obs.calls != int(st.Frames) {
		t.Fatalf("observer saw %d frames, stats %d", obs.calls, st.Frames)
	}
}

// -------------------------------------------------------------- decompressor

func TestDecompressHeaderAndModelErrors(t *testing.T) {
	m := testModel(t, 16, 63)
	d := mustDecomp(t, &testProvider{m})
	base := &header{modelID: m.ID, modelHash: m.Hash, blockSize: 1024, frameMax: MaxFramePayload}
	mutate := func(f func([]byte)) []byte {
		b := base.marshal()
		f(b[:])
		return b[:]
	}
	cases := map[string][]byte{
		"empty":        nil,
		"short":        make([]byte, headerLen-1),
		"bad magic":    mutate(func(b []byte) { b[0] = 'X' }),
		"bad version":  mutate(func(b []byte) { b[4] = Version + 1 }),
		"bad checksum": mutate(func(b []byte) { b[28] ^= 0xFF }),
	}
	for name, b := range cases {
		if _, err := d.Decompress(context.Background(), bytes.NewReader(b), io.Discard); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}

	// Valid stream, but the model cannot be resolved.
	stream, _ := runWriter(t, m, [][]byte{corpus(100)})
	d2, err := NewDecompressor(&errGetProvider{})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := d2.Decompress(context.Background(), bytes.NewReader(stream), io.Discard); err == nil {
		t.Fatal("model resolution error ignored")
	}
}

func TestDecompressDictionaryErrors(t *testing.T) {
	m := testModel(t, 16, 64)
	prov := &testProvider{m}
	dict := corpus(256)
	other := corpus(257)

	// Header declares a dictionary whose payload does not match.
	h := &header{
		modelID: m.ID, modelHash: m.Hash, blockSize: 1024,
		frameMax: MaxFramePayload, dictHash: dictHash(dict),
	}
	stream := craftedStream(t, h, []craftedFrame{
		{h: frameHeader{seq: 0, compLen: uint32(len(other)), flags: FlagDictionary}, payload: other},
	}, 1)
	if _, err := mustDecomp(t, prov).Decompress(context.Background(), bytes.NewReader(stream), io.Discard); err == nil {
		t.Fatal("dictionary checksum mismatch accepted")
	}

	// Header declares a dictionary that is not present.
	stream = craftedStream(t, h, nil, 0)
	if _, err := mustDecomp(t, prov).Decompress(context.Background(), bytes.NewReader(stream), io.Discard); err == nil {
		t.Fatal("missing dictionary accepted")
	}

	// A second dictionary frame in a session stream is malformed.
	hs := &header{
		modelID: m.ID, modelHash: m.Hash, blockSize: 1024,
		frameMax: MaxFramePayload, dictHash: dictHash(dict), flags: flagSession,
	}
	stream = craftedStream(t, hs, []craftedFrame{
		{h: frameHeader{seq: 0, compLen: uint32(len(dict)), flags: FlagDictionary}, payload: dict},
		{h: frameHeader{seq: 1, compLen: uint32(len(dict)), flags: FlagDictionary}, payload: dict},
	}, 2)
	if _, err := mustDecomp(t, prov).Decompress(context.Background(), bytes.NewReader(stream), io.Discard); err == nil {
		t.Fatal("duplicate dictionary accepted")
	}
}

func TestDecompressBlocksKeyframeIsSkipped(t *testing.T) {
	m := testModel(t, 16, 65)
	h := &header{modelID: m.ID, modelHash: m.Hash, blockSize: 1024, frameMax: MaxFramePayload}
	stream := craftedStream(t, h, []craftedFrame{
		{h: frameHeader{seq: 0, rawLen: 4, compLen: 4, flags: FlagPassthrough}, payload: []byte("abcd")},
		{h: frameHeader{seq: 1, compLen: 8, flags: FlagKeyframe}, payload: []byte("snapshot")},
	}, 2)
	var out bytes.Buffer
	if _, err := mustDecomp(t, &testProvider{m}).Decompress(context.Background(), bytes.NewReader(stream), &out); err != nil {
		t.Fatalf("decompress: %v", err)
	}
	if out.String() != "abcd" {
		t.Fatalf("output %q", out.String())
	}
}

func TestDecompressBlocksStartSeq(t *testing.T) {
	m := testModel(t, 16, 66)
	src := corpus(100)
	stream, _ := runWriter(t, m, [][]byte{src}, WithBlockSize(50), WithWorkers(1))
	d, err := NewDecompressor(&testProvider{m}, WithStartSeq(1))
	if err != nil {
		t.Fatal(err)
	}
	var out bytes.Buffer
	if _, err := d.Decompress(context.Background(), bytes.NewReader(stream), &out); err != nil {
		t.Fatalf("decompress: %v", err)
	}
	if !bytes.Equal(out.Bytes(), src[50:]) {
		t.Fatalf("start seq resumed with %q, want %q", out.Bytes(), src[50:])
	}
}

func TestDecompressWriteErrors(t *testing.T) {
	m := testModel(t, 16, 67)
	prov := &testProvider{m}
	for _, mode := range []Mode{ModeBlocks, ModeSession} {
		stream, _ := runWriter(t, m, [][]byte{corpus(2000)}, WithMode(mode), WithBlockSize(512))
		if _, err := mustDecomp(t, prov).Decompress(context.Background(),
			bytes.NewReader(stream), &failAfter{n: 0}); err == nil {
			t.Fatalf("mode %v: write error ignored", mode)
		}
	}
}

func TestDecompressCancel(t *testing.T) {
	m := testModel(t, 16, 68)
	prov := &testProvider{m}
	for _, mode := range []Mode{ModeBlocks, ModeSession} {
		stream, _ := runWriter(t, m, [][]byte{corpus(2000)}, WithMode(mode), WithBlockSize(512))
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		if _, err := mustDecomp(t, prov).Decompress(ctx, bytes.NewReader(stream), io.Discard); err == nil {
			t.Fatalf("mode %v: cancellation ignored", mode)
		}
	}
}

func TestDecompressSessionErrors(t *testing.T) {
	m := testModel(t, 16, 69)
	prov := &testProvider{m}
	h := &header{modelID: m.ID, modelHash: m.Hash, blockSize: 1024, frameMax: MaxFramePayload, flags: flagSession}

	// A keyframe whose payload is not a valid snapshot.
	stream := craftedStream(t, h, []craftedFrame{
		{h: frameHeader{seq: 0, compLen: 7, flags: FlagKeyframe}, payload: []byte("garbage")},
	}, 1)
	if _, err := mustDecomp(t, prov).Decompress(context.Background(), bytes.NewReader(stream), io.Discard); err == nil {
		t.Fatal("bad keyframe accepted")
	}

	// Resuming without a keyframe must fail.
	stream = craftedStream(t, h, []craftedFrame{
		{h: frameHeader{seq: 1, rawLen: 1, compLen: 1, flags: FlagPassthrough}, payload: []byte("A")},
	}, 2)
	d, err := NewDecompressor(prov, WithStartSeq(1))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := d.Decompress(context.Background(), bytes.NewReader(stream), io.Discard); err == nil {
		t.Fatal("session resume without keyframe accepted")
	}
}

func TestDecompressSessionTransform(t *testing.T) {
	m := testModel(t, 16, 70)
	h := &header{modelID: m.ID, modelHash: m.Hash, blockSize: 1024, frameMax: MaxFramePayload, flags: flagSession}
	stream := craftedStream(t, h, []craftedFrame{
		{h: frameHeader{
			seq: 0, rawLen: 16, compLen: 8,
			profile: byte(codec.ProfileImage), transform: byte(codec.TransformDelta), stride: 4,
		}, payload: []byte("01234567")},
	}, 1)
	var out bytes.Buffer
	if _, err := mustDecomp(t, &testProvider{m}).Decompress(context.Background(), bytes.NewReader(stream), &out); err != nil {
		t.Fatalf("decompress: %v", err)
	}
	if out.Len() != 16 {
		t.Fatalf("decoded %d bytes, want 16", out.Len())
	}
}

func TestDecompressSessionTruncated(t *testing.T) {
	m := testModel(t, 16, 71)
	stream, _ := runWriter(t, m, [][]byte{corpus(4000)}, WithMode(ModeSession), WithBlockSize(512))
	if _, err := mustDecomp(t, &testProvider{m}).Decompress(context.Background(),
		bytes.NewReader(stream[:len(stream)-1]), io.Discard); err == nil {
		t.Fatal("truncated session stream accepted")
	}
}

// ------------------------------------------------------------------- reader

func TestReaderSkipsBeforeStartSeq(t *testing.T) {
	m := testModel(t, 16, 72)
	src := corpus(100)
	stream, _ := runWriter(t, m, [][]byte{src}, WithBlockSize(50), WithWorkers(1))
	out, _ := readAllStream(t, m, stream, WithStartSeq(1))
	if !bytes.Equal(out, src[50:]) {
		t.Fatalf("reader resumed with %q, want %q", out, src[50:])
	}
}

func TestReaderSessionResumeNeedsKeyframe(t *testing.T) {
	m := testModel(t, 16, 73)
	h := &header{modelID: m.ID, modelHash: m.Hash, blockSize: 1024, frameMax: MaxFramePayload, flags: flagSession}
	stream := craftedStream(t, h, []craftedFrame{
		{h: frameHeader{seq: 1, rawLen: 1, compLen: 1, flags: FlagPassthrough}, payload: []byte("A")},
	}, 2)
	r, err := NewReader(bytes.NewReader(stream), &testProvider{m}, WithStartSeq(1))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := io.ReadAll(r); err == nil {
		t.Fatal("reader accepted a session resume without a keyframe")
	}
}

func TestReaderDictionaryErrors(t *testing.T) {
	m := testModel(t, 16, 74)
	prov := &testProvider{m}
	dict := corpus(256)
	other := corpus(257)

	// Wrong dictionary payload.
	h := &header{
		modelID: m.ID, modelHash: m.Hash, blockSize: 1024,
		frameMax: MaxFramePayload, dictHash: dictHash(dict),
	}
	stream := craftedStream(t, h, []craftedFrame{
		{h: frameHeader{seq: 0, compLen: uint32(len(other)), flags: FlagDictionary}, payload: other},
	}, 1)
	r, err := NewReader(bytes.NewReader(stream), prov)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := io.ReadAll(r); err == nil {
		t.Fatal("reader accepted a dictionary checksum mismatch")
	}

	// A dictionary frame after data has started is malformed.
	h = &header{modelID: m.ID, modelHash: m.Hash, blockSize: 1024, frameMax: MaxFramePayload}
	stream = craftedStream(t, h, []craftedFrame{
		{h: frameHeader{seq: 0, rawLen: 4, compLen: 4, flags: FlagPassthrough}, payload: []byte("abcd")},
		{h: frameHeader{seq: 1, compLen: uint32(len(dict)), flags: FlagDictionary}, payload: dict},
	}, 2)
	r, err = NewReader(bytes.NewReader(stream), prov)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := io.ReadAll(r); err == nil {
		t.Fatal("reader accepted a second dictionary frame")
	}
}

func TestReaderKeyframeErrors(t *testing.T) {
	m := testModel(t, 16, 75)
	h := &header{modelID: m.ID, modelHash: m.Hash, blockSize: 1024, frameMax: MaxFramePayload, flags: flagSession}
	stream := craftedStream(t, h, []craftedFrame{
		{h: frameHeader{seq: 0, compLen: 7, flags: FlagKeyframe}, payload: []byte("garbage")},
	}, 1)
	r, err := NewReader(bytes.NewReader(stream), &testProvider{m})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := io.ReadAll(r); err == nil {
		t.Fatal("reader accepted an invalid keyframe")
	}
}

func TestReaderSessionTransform(t *testing.T) {
	m := testModel(t, 16, 76)
	h := &header{modelID: m.ID, modelHash: m.Hash, blockSize: 1024, frameMax: MaxFramePayload, flags: flagSession}
	stream := craftedStream(t, h, []craftedFrame{
		{h: frameHeader{
			seq: 0, rawLen: 16, compLen: 8,
			profile: byte(codec.ProfileImage), transform: byte(codec.TransformDelta), stride: 4,
		}, payload: []byte("01234567")},
	}, 1)
	out, _ := readAllStream(t, m, stream)
	if len(out) != 16 {
		t.Fatalf("reader decoded %d bytes, want 16", len(out))
	}
}

func TestClassifySamplesAndBinary(t *testing.T) {
	prose := bytes.Repeat([]byte("the quick brown fox jumps over the lazy dog\n"), 4000)
	if d := Classify(prose); d.Profile != codec.ProfileText {
		t.Errorf("large prose classified as %v", d.Profile)
	}
	// Non-ASCII share and printable share both low: plain telemetry.
	low := bytes.Repeat([]byte{0x01, 0x02, 0x03, 0x04}, 1000)
	if d := Classify(low); d.Profile != codec.ProfileTelemetry {
		t.Errorf("binary control data classified as %v", d.Profile)
	}
}

func TestOptionApplication(t *testing.T) {
	m := testModel(t, 16, 83)
	c, err := NewCompressor(&testProvider{m},
		WithBlockSize(1024),
		WithWorkers(0),
		WithBlend(codec.Blend{GRU: true, Match: true}),
		WithKeyframeInterval(0),
		WithStartSeq(3),
	)
	if err != nil {
		t.Fatal(err)
	}
	if c.cfg.workers != 1 {
		t.Fatalf("workers %d, want clamped to 1", c.cfg.workers)
	}
	if c.cfg.blend != (codec.Blend{GRU: true, Match: true}) {
		t.Fatalf("blend %+v", c.cfg.blend)
	}
	if c.cfg.startSeq != 3 {
		t.Fatalf("start seq %d", c.cfg.startSeq)
	}
}

func TestNewWriterWriteErrors(t *testing.T) {
	m := testModel(t, 16, 84)
	prov := &testProvider{m}

	if _, err := NewWriter(&failAfter{n: 0}, prov, "d"); err == nil {
		t.Fatal("header write error ignored")
	}

	dict := corpus(128)
	if _, err := NewWriter(&failAfter{n: headerLen}, prov, "d",
		WithBlockSize(1024), WithDictionary(dict)); err == nil {
		t.Fatal("dictionary write error ignored")
	}

	// Closing fails when the buffered bytes cannot be flushed.
	w, err := NewWriter(&failAfter{n: headerLen}, prov, "d", WithBlockSize(1024))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := w.Write([]byte("hello")); err != nil {
		t.Fatal(err)
	}
	if err := w.Close(); err == nil {
		t.Fatal("close flush error ignored")
	}
}

func TestWriterCloseEndFrameError(t *testing.T) {
	m := testModel(t, 16, 85)
	src := make([]byte, 16)
	rand.New(rand.NewSource(86)).Read(src)

	// Measure a complete stream so the failure can be aimed at the end frame.
	var tmp bytes.Buffer
	w, err := NewWriter(&tmp, &testProvider{m}, "d", WithBlockSize(16), WithWorkers(1))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := w.Write(src); err != nil {
		t.Fatal(err)
	}
	if err := w.Close(); err != nil {
		t.Fatal(err)
	}

	fw := &failAfter{n: tmp.Len() - frameLen}
	w2, err := NewWriter(fw, &testProvider{m}, "d", WithBlockSize(16), WithWorkers(1))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := w2.Write(src); err != nil {
		t.Fatal(err)
	}
	if err := w2.Close(); err == nil {
		t.Fatal("end frame write error ignored")
	}
}

func TestReaderValidationError(t *testing.T) {
	m := testModel(t, 16, 87)
	if _, err := NewReader(bytes.NewReader(nil), &testProvider{m}, WithBlockSize(0)); err == nil {
		t.Fatal("invalid reader config accepted")
	}
}

func TestDecompressDictionaryTruncatedAfterFrame(t *testing.T) {
	m := testModel(t, 16, 88)
	dict := corpus(128)
	h := &header{
		modelID: m.ID, modelHash: m.Hash, blockSize: 1024,
		frameMax: MaxFramePayload, dictHash: dictHash(dict),
	}
	var b bytes.Buffer
	hb := h.marshal()
	b.Write(hb[:])
	if err := writeFrame(&b, &frameHeader{seq: 0, compLen: uint32(len(dict)), flags: FlagDictionary}, dict); err != nil {
		t.Fatal(err)
	}
	// No terminating frame follows the dictionary.
	if _, err := mustDecomp(t, &testProvider{m}).Decompress(context.Background(),
		bytes.NewReader(b.Bytes()), io.Discard); err == nil {
		t.Fatal("stream without an end frame accepted")
	}
}

func TestReaderFrameReadErrors(t *testing.T) {
	m := testModel(t, 16, 89)
	h := &header{modelID: m.ID, modelHash: m.Hash, blockSize: 1024, frameMax: MaxFramePayload}
	hb := h.marshal()

	// A data frame followed by EOF: the reader reports the truncation.
	var b bytes.Buffer
	b.Write(hb[:])
	if err := writeFrame(&b, &frameHeader{seq: 0, rawLen: 4, compLen: 4, flags: FlagPassthrough}, []byte("abcd")); err != nil {
		t.Fatal(err)
	}
	r, err := NewReader(bytes.NewReader(b.Bytes()), &testProvider{m})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := io.ReadAll(r); err == nil {
		t.Fatal("reader accepted a truncated stream")
	}

	// A structurally invalid frame is reported as-is.
	var b2 bytes.Buffer
	b2.Write(hb[:])
	if err := writeFrame(&b2, &frameHeader{seq: 0, rawLen: 2048, compLen: 1, flags: FlagPassthrough}, []byte("x")); err != nil {
		t.Fatal(err)
	}
	r2, err := NewReader(bytes.NewReader(b2.Bytes()), &testProvider{m})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := io.ReadAll(r2); err == nil {
		t.Fatal("reader accepted an oversized frame")
	}
}

func TestCompressorSessionDictionary(t *testing.T) {
	m := testModel(t, 16, 90)
	c, err := NewCompressor(&testProvider{m},
		WithMode(ModeSession), WithDictionary(corpus(512)),
		WithBlockSize(1024), WithWorkers(1))
	if err != nil {
		t.Fatal(err)
	}
	var buf bytes.Buffer
	if _, err := c.Compress(context.Background(), "d", bytes.NewReader(corpus(3000)), &buf); err != nil {
		t.Fatalf("session dictionary compress: %v", err)
	}
	if buf.Len() == 0 {
		t.Fatal("no output")
	}
	d, err := NewDecompressor(&testProvider{m})
	if err != nil {
		t.Fatal(err)
	}
	var out bytes.Buffer
	if _, err := d.Decompress(context.Background(), bytes.NewReader(buf.Bytes()), &out); err != nil {
		t.Fatalf("session dictionary decompress: %v", err)
	}
	if !bytes.Equal(out.Bytes(), corpus(3000)) {
		t.Fatalf("session dictionary round-trip mismatch: %d bytes", out.Len())
	}
}

// keyframeOffsets returns the byte offsets of keyframe headers in a stream.
func keyframeOffsets(t *testing.T, stream []byte) []int {
	t.Helper()
	if _, err := unmarshalHeader(stream[:headerLen]); err != nil {
		t.Fatal(err)
	}
	var out []int
	for off := headerLen; off+frameLen <= len(stream); {
		fh := parseFrameHeader(stream[off : off+frameLen])
		if fh.flags&FlagKeyframe != 0 {
			out = append(out, off)
		}
		if fh.flags&FlagEnd != 0 {
			break
		}
		off += frameLen + int(fh.compLen)
	}
	return out
}

func sessionKeyframeOptions() []Option {
	return []Option{
		WithMode(ModeSession),
		WithBlockSize(8192),
		WithKeyframeInterval(8192),
		WithWorkers(1),
	}
}

func TestWriterKeyframeWriteError(t *testing.T) {
	m := testModel(t, 16, 91)
	src := make([]byte, 1<<20)
	rand.New(rand.NewSource(92)).Read(src)
	opts := sessionKeyframeOptions()

	stream, _ := runWriter(t, m, [][]byte{src}, opts...)
	offs := keyframeOffsets(t, stream)
	if len(offs) == 0 {
		t.Fatal("expected a keyframe")
	}
	w, err := NewWriter(&failAfter{n: offs[0]}, &testProvider{m}, "d", opts...)
	if err != nil {
		t.Fatal(err)
	}
	_, werr := w.Write(src)
	cerr := w.Close()
	if werr == nil && cerr == nil {
		t.Fatal("keyframe write error ignored")
	}
}

func TestCompressorKeyframeWriteError(t *testing.T) {
	m := testModel(t, 16, 93)
	src := make([]byte, 1<<20)
	rand.New(rand.NewSource(94)).Read(src)
	opts := sessionKeyframeOptions()

	c, err := NewCompressor(&testProvider{m}, opts...)
	if err != nil {
		t.Fatal(err)
	}
	var buf bytes.Buffer
	if _, err := c.Compress(context.Background(), "d", bytes.NewReader(src), &buf); err != nil {
		t.Fatal(err)
	}
	offs := keyframeOffsets(t, buf.Bytes())
	if len(offs) == 0 {
		t.Fatal("expected a keyframe")
	}
	c2, err := NewCompressor(&testProvider{m}, opts...)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := c2.Compress(context.Background(), "d", bytes.NewReader(src), &failAfter{n: offs[0]}); err == nil {
		t.Fatal("keyframe write error ignored")
	}
}
