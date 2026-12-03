package stream

import (
	"bytes"
	"testing"

	"github.com/radryc/compressor/codec"
)

func TestReadHeaderInfo(t *testing.T) {
	cfg := config{blend: codec.Full}
	h := &header{
		flags:     cfg.blendFlags() | flagSession,
		modelID:   42,
		modelHash: 0xdeadbeef,
		blockSize: 1 << 16,
		frameMax:  MaxFramePayload,
		dictHash:  0x12345678,
	}
	hb := h.marshal()
	info, err := ReadHeader(hb[:])
	if err != nil {
		t.Fatal(err)
	}
	if info.Version != Version || info.ModelID != 42 || info.ModelHash != 0xdeadbeef {
		t.Fatalf("bad header info: %+v", info)
	}
	if info.BlockSize != 1<<16 || info.FrameMax != MaxFramePayload || info.DictHash != 0x12345678 {
		t.Fatalf("bad header info: %+v", info)
	}
	if !info.Session {
		t.Error("session flag not reported")
	}
	if info.Blend != codec.Full {
		t.Errorf("blend %+v, want full", info.Blend)
	}
	if info.h == nil {
		t.Error("internal header not retained")
	}
}

func TestReadHeaderErrors(t *testing.T) {
	base := &header{blockSize: 1024, frameMax: MaxFramePayload}
	cases := map[string][]byte{
		"short":           make([]byte, headerLen-1),
		"bad magic":       func() []byte { b := base.marshal(); b[0] = 'X'; return b[:] }(),
		"bad version":     func() []byte { b := base.marshal(); b[4] = 0; return b[:] }(),
		"bad header len":  func() []byte { b := base.marshal(); b[6] = 0; return b[:] }(),
		"bad checksum":    func() []byte { b := base.marshal(); b[28] ^= 0xFF; return b[:] }(),
		"zero block size": func() []byte { b := (&header{blockSize: 0, frameMax: MaxFramePayload}).marshal(); return b[:] }(),
		"zero frame cap":  func() []byte { b := (&header{blockSize: 1024}).marshal(); return b[:] }(),
	}
	for name, b := range cases {
		if _, err := ReadHeader(b); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
}

func TestNextFrameAndDescribe(t *testing.T) {
	m := testModel(t, 16, 80)
	h := &header{modelID: m.ID, modelHash: m.Hash, blockSize: 1024, frameMax: MaxFramePayload}
	frames := []craftedFrame{
		{h: frameHeader{seq: 0, rawLen: 4, compLen: 4, flags: FlagPassthrough}, payload: []byte("abcd")},
		{h: frameHeader{seq: 1, compLen: 8, flags: FlagKeyframe}, payload: []byte("snapshot")},
	}
	stream := craftedStream(t, h, frames, 2)

	hi, err := ReadHeader(stream[:headerLen])
	if err != nil {
		t.Fatal(err)
	}
	rd := bytes.NewReader(stream[headerLen:])
	fi, payload, err := hi.NextFrame(rd)
	if err != nil {
		t.Fatal(err)
	}
	if fi.Seq != 0 || fi.RawLen != 4 || fi.CompLen != 4 || fi.Flags&FlagPassthrough == 0 {
		t.Fatalf("bad frame info: %+v", fi)
	}
	if string(payload) != "abcd" {
		t.Fatalf("payload %q", payload)
	}

	fi, _, err = hi.NextFrame(rd)
	if err != nil {
		t.Fatal(err)
	}
	if fi.Seq != 1 || fi.Flags&FlagKeyframe == 0 {
		t.Fatalf("second frame: %+v", fi)
	}

	fi, _, err = hi.NextFrame(rd)
	if err != nil {
		t.Fatal(err)
	}
	if !fi.IsEnd() {
		t.Fatalf("expected end frame, got %+v", fi)
	}

	// Reading past the end, or from a truncated buffer, must error.
	if _, _, err := hi.NextFrame(rd); err == nil {
		t.Fatal("frame read past end succeeded")
	}
	hi2, err := ReadHeader(marshalHeader(&header{blockSize: 1024, frameMax: MaxFramePayload}))
	if err != nil {
		t.Fatal(err)
	}
	if _, _, err := hi2.NextFrame(bytes.NewReader(make([]byte, frameLen-1))); err == nil {
		t.Fatal("short frame accepted")
	}
}

func TestDescribe(t *testing.T) {
	cases := []struct {
		flags uint8
		want  string
	}{
		{0, "coded"},
		{FlagPassthrough, "passthrough"},
		{FlagKeyframe, "keyframe"},
		{FlagDictionary, "dictionary"},
		{FlagEnd, "end"},
		{FlagPassthrough | FlagKeyframe | FlagDictionary | FlagEnd, "passthrough,keyframe,dictionary,end"},
	}
	for _, c := range cases {
		fi := &FrameInfo{Flags: c.flags}
		if got := fi.Describe(); got != c.want {
			t.Errorf("flags %#x: %q, want %q", c.flags, got, c.want)
		}
		if fi.IsEnd() != (c.flags&FlagEnd != 0) {
			t.Errorf("flags %#x: IsEnd mismatch", c.flags)
		}
	}
}
