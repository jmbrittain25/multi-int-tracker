package shard

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"time"

	"github.com/minio/minio-go/v7"
	"github.com/minio/minio-go/v7/pkg/credentials"

	"github.com/jmbrittain25/multi-int-tracker/internal/objstore"
)

// bucket writes objects on a condition: only if they are missing, or only if
// they are as last read. S3 has done that since 2024 (If-None-Match and
// If-Match on PUT), and so does versitygw. It is the only coordination that
// the replicas need: there is no database.
type bucket struct {
	c    *minio.Client
	name string
}

func newBucket(cfg objstore.Config) (*bucket, error) {
	creds := credentials.NewStaticV4(cfg.AccessKey, cfg.SecretKey, "")
	if cfg.AccessKey == "" {
		creds = credentials.NewIAM("")
	}
	c, err := minio.New(cfg.Endpoint, &minio.Options{Creds: creds, Secure: cfg.TLS, Region: cfg.Region, BucketLookup: minio.BucketLookupPath})
	if err != nil {
		return nil, err
	}
	return &bucket{c, cfg.Bucket}, nil
}

// errChanged says that an object was not as the condition said.
var errChanged = errors.New("changed meanwhile")

// get reads an object and its tag; a missing one is nil with no error.
func (b *bucket) get(ctx context.Context, key string) ([]byte, string, error) {
	o, err := b.c.GetObject(ctx, b.name, key, minio.GetObjectOptions{})
	if err != nil {
		return nil, "", err
	}
	defer o.Close()
	data, err := io.ReadAll(o)
	if minio.ToErrorResponse(err).Code == "NoSuchKey" {
		return nil, "", nil
	}
	if err != nil {
		return nil, "", err
	}
	st, err := o.Stat()
	if err != nil {
		return nil, "", err
	}
	return data, st.ETag, nil
}

// swap writes an object if it is still as read with tag, or if it is missing
// when tag is empty. It returns the new tag.
func (b *bucket) swap(ctx context.Context, key string, data []byte, tag string) (string, error) {
	var o minio.PutObjectOptions
	o.ContentType = "application/json"
	if tag == "" {
		o.SetMatchETagExcept("*")
	} else {
		o.SetMatchETag(tag)
	}
	info, err := b.c.PutObject(ctx, b.name, key, bytes.NewReader(data), int64(len(data)), o)
	switch minio.ToErrorResponse(err).Code {
	case "PreconditionFailed", "ConditionalRequestConflict":
		return "", errChanged
	}
	if err != nil {
		return "", err
	}
	return info.ETag, nil
}

func (b *bucket) remove(ctx context.Context, key string) error {
	return b.c.RemoveObject(ctx, b.name, key, minio.RemoveObjectOptions{})
}

// Lease says which replica owns a cell, until when.
type Lease struct {
	Cell  string `json:"cell"`
	Owner string `json:"owner"` // empty: free
	// Token goes up with every new owner. Checkpoints carry it, and an owner
	// that finds another token in the lease stops at once: a fencing token.
	Token   int64     `json:"token"`
	Expires time.Time `json:"expires"`
	Since   time.Time `json:"since"`
}

// held is a lease that this replica holds, with the tag that it was written with.
type held struct {
	Lease
	tag string
}

// acquire takes the lease of a cell if it is free, has run out, or is this
// replica's own from before a restart.
func (b *bucket) acquire(ctx context.Context, key, cell, me string, ttl time.Duration) (*held, error) {
	data, tag, err := b.get(ctx, key)
	if err != nil {
		return nil, err
	}
	now := time.Now()
	l := Lease{Cell: cell}
	if data != nil {
		if err := json.Unmarshal(data, &l); err != nil {
			return nil, err
		}
		if l.Owner != "" && l.Owner != me && now.Before(l.Expires) {
			return nil, nil // another's
		}
	}
	l.Owner, l.Token, l.Expires, l.Since = me, l.Token+1, now.Add(ttl), now
	out, _ := json.Marshal(l)
	tag, err = b.swap(ctx, key, out, tag)
	if errors.Is(err, errChanged) {
		return nil, nil // another was quicker
	}
	if err != nil {
		return nil, err
	}
	return &held{l, tag}, nil
}

// renew makes a lease last longer. errChanged says that it is lost.
func (b *bucket) renew(ctx context.Context, key string, h *held, ttl time.Duration) error {
	l := h.Lease
	l.Expires = time.Now().Add(ttl)
	out, _ := json.Marshal(l)
	tag, err := b.swap(ctx, key, out, h.tag)
	if err != nil {
		return err
	}
	h.Lease, h.tag = l, tag
	return nil
}

// release gives a lease up, so that another replica can take it at once.
func (b *bucket) release(ctx context.Context, key string, h *held) error {
	l := h.Lease
	l.Owner, l.Expires = "", time.Now()
	out, _ := json.Marshal(l)
	_, err := b.swap(ctx, key, out, h.tag)
	return err
}
