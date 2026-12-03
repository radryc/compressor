package fs

import (
	"context"
	"os"
	"path/filepath"
	"testing"

	"github.com/radryc/compressor/model"
)

func TestLoadAndLoadHashFallbacks(t *testing.T) {
	dir := t.TempDir()
	s := NewStore(dir)
	raw := artifact(t, 10)
	m, err := s.Put(raw)
	if err != nil {
		t.Fatal(err)
	}

	got, err := s.Load(context.Background(), m.ID)
	if err != nil {
		t.Fatal(err)
	}
	if string(got) != string(raw) {
		t.Fatal("Load returned different bytes")
	}

	// Without the content-addressed copy, LoadHash must fall back to the id
	// path and verify the checksum.
	if err := os.Remove(s.hashPath(m.Hash)); err != nil {
		t.Fatal(err)
	}
	got, err = s.LoadHash(context.Background(), m.ID, m.Hash)
	if err != nil {
		t.Fatal(err)
	}
	if string(got) != string(raw) {
		t.Fatal("fallback LoadHash returned different bytes")
	}

	if _, err := s.Load(context.Background(), m.ID+1); err == nil {
		t.Fatal("Load of a missing model succeeded")
	}
	if _, err := s.LoadHash(context.Background(), m.ID+1, 0xdeadbeef); err == nil {
		t.Fatal("LoadHash of a missing model succeeded")
	}
}

func TestPutErrors(t *testing.T) {
	if _, err := NewStore(t.TempDir()).Put([]byte("garbage")); err == nil {
		t.Fatal("invalid artifact accepted")
	}

	raw := artifact(t, 11)

	// The store directory is actually a regular file.
	parent := filepath.Join(t.TempDir(), "file")
	if err := os.WriteFile(parent, []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := NewStore(filepath.Join(parent, "sub")).Put(raw); err == nil {
		t.Fatal("MkdirAll failure ignored")
	}

	m, err := model.Parse(raw)
	if err != nil {
		t.Fatal(err)
	}

	// The content-addressed path is already a directory.
	s := NewStore(t.TempDir())
	if err := os.Mkdir(s.hashPath(m.Hash), 0o755); err != nil {
		t.Fatal(err)
	}
	if _, err := s.Put(raw); err == nil {
		t.Fatal("hash write failure ignored")
	}

	// The id-addressed path is already a directory.
	s = NewStore(t.TempDir())
	if err := os.Mkdir(s.idPath(m.ID), 0o755); err != nil {
		t.Fatal(err)
	}
	if _, err := s.Put(raw); err == nil {
		t.Fatal("id write failure ignored")
	}
}

// junkDir returns a store directory containing one valid artifact plus entries
// that LoadAll and List must skip.
func junkDir(t *testing.T) (*Store, *model.Model) {
	t.Helper()
	dir := t.TempDir()
	s := NewStore(dir)
	m, err := s.Put(artifact(t, 12))
	if err != nil {
		t.Fatal(err)
	}
	if err := os.Mkdir(filepath.Join(dir, "sub"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "notes.txt"), []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "garbage.bin"), []byte("garbage"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink("does-not-exist", filepath.Join(dir, "gone.bin")); err != nil {
		t.Fatal(err)
	}
	return s, m
}

func TestLoadAllSkipsJunk(t *testing.T) {
	s, _ := junkDir(t)
	reg := model.NewRegistry(s)
	if err := s.LoadAll(reg); err != nil {
		t.Fatal(err)
	}
	if reg.Count() != 1 {
		t.Fatalf("registry has %d models, want 1", reg.Count())
	}
}

func TestLoadAllReadDirError(t *testing.T) {
	s := NewStore(filepath.Join(t.TempDir(), "missing"))
	reg := model.NewRegistry(s)
	if err := s.LoadAll(reg); err == nil {
		t.Fatal("missing directory accepted")
	}
}

func TestListSkipsJunkAndSorts(t *testing.T) {
	s, m := junkDir(t)
	// A second real model exercises the sort comparator.
	if _, err := s.Put(artifact(t, 3)); err != nil {
		t.Fatal(err)
	}
	arts, err := s.List()
	if err != nil {
		t.Fatal(err)
	}
	if len(arts) != 2 {
		t.Fatalf("List returned %d artifacts: %+v", len(arts), arts)
	}
	if arts[0].ID >= arts[1].ID {
		t.Fatalf("artifacts not sorted: %+v", arts)
	}
	found := false
	for _, a := range arts {
		if a.ID == m.ID {
			found = true
		}
	}
	if !found {
		t.Fatal("valid artifact missing from List")
	}
}

func TestListAndSingleModelErrors(t *testing.T) {
	missing := NewStore(filepath.Join(t.TempDir(), "missing"))
	if _, err := missing.List(); err == nil {
		t.Fatal("List on a missing directory succeeded")
	}
	if _, err := missing.SingleModelID(); err == nil {
		t.Fatal("SingleModelID on a missing directory succeeded")
	}
	if _, err := NewStore(t.TempDir()).SingleModelID(); err == nil {
		t.Fatal("SingleModelID on an empty directory succeeded")
	}
}

func TestActiveManifestErrors(t *testing.T) {
	missing := NewStore(filepath.Join(t.TempDir(), "missing"))
	if _, err := missing.GetActive("x"); err == nil {
		t.Fatal("GetActive on a missing directory succeeded")
	}
	if _, err := missing.ListActive(); err == nil {
		t.Fatal("ListActive on a missing directory succeeded")
	}

	dir := t.TempDir()
	s := NewStore(dir)
	if err := os.WriteFile(s.activePath("bad"), []byte("{not json"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := s.GetActive("bad"); err == nil {
		t.Fatal("corrupt manifest accepted")
	}
	if err := os.Symlink("does-not-exist", s.activePath("gone")); err != nil {
		t.Fatal(err)
	}
	list, err := s.ListActive()
	if err != nil {
		t.Fatal(err)
	}
	if len(list) != 0 {
		t.Fatalf("ListActive returned %d entries for junk: %+v", len(list), list)
	}

	// Two valid manifests exercise the sort comparator.
	if err := s.SetActive(Active{Dataset: "b", ModelID: 2}); err != nil {
		t.Fatal(err)
	}
	if err := s.SetActive(Active{Dataset: "a", ModelID: 1}); err != nil {
		t.Fatal(err)
	}
	list, err = s.ListActive()
	if err != nil {
		t.Fatal(err)
	}
	if len(list) != 2 || list[0].Dataset != "a" || list[1].Dataset != "b" {
		t.Fatalf("manifests not sorted: %+v", list)
	}
}

func TestSetActiveDefaultsAndSanitize(t *testing.T) {
	s := NewStore(t.TempDir())
	if err := s.SetActive(Active{Dataset: ""}); err != nil {
		t.Fatal(err)
	}
	a, err := s.GetActive("")
	if err != nil {
		t.Fatal(err)
	}
	if a.Created.IsZero() {
		t.Fatal("SetActive did not default Created")
	}

	// Characters outside the safe set are replaced, but the same mapping is
	// used on read.
	if err := s.SetActive(Active{Dataset: "otel/traces v1", ModelID: 7}); err != nil {
		t.Fatal(err)
	}
	if _, err := s.GetActive("otel/traces v1"); err != nil {
		t.Fatal(err)
	}
}

func TestSetActiveMkdirError(t *testing.T) {
	parent := filepath.Join(t.TempDir(), "file")
	if err := os.WriteFile(parent, []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := NewStore(filepath.Join(parent, "sub")).SetActive(Active{Dataset: "x"}); err == nil {
		t.Fatal("MkdirAll failure ignored")
	}
}
