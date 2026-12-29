package tracker

import (
	"context"
	"encoding/json"
	"errors"
	"log/slog"
	"slices"
	"strings"
	"time"

	"github.com/twmb/franz-go/pkg/kgo"

	"github.com/jmbrittain25/multi-int-tracker/internal/kafka"
	"github.com/jmbrittain25/multi-int-tracker/internal/wire"
)

// loadSensor marks measurements of load tests, which are left alone.
const loadSensor = "LOAD-"

func producer(ctx context.Context, brokers []string, opts ...kgo.Opt) (*kgo.Client, error) {
	cl, err := kgo.NewClient(append([]kgo.Opt{
		kgo.SeedBrokers(brokers...),
		kgo.ProducerLinger(50 * time.Millisecond),
		kgo.ProducerBatchCompression(kgo.Lz4Compression()),
		kgo.MaxBufferedRecords(500_000),
		// A topic that was just made may be unknown for a moment. kafka.Guard
		// sees when one is gone for good.
		kgo.UnknownTopicRetries(-1),
	}, opts...)...)
	if err != nil {
		return nil, err
	}
	if err := kafka.MakeTopics(ctx, cl); err != nil {
		return nil, err
	}
	return cl, nil
}

func logProduce(_ *kgo.Record, err error) {
	if err != nil && !errors.Is(err, context.Canceled) {
		slog.Error("produce", "err", err)
	}
}

// Live consumes measurements and produces track reports. It waits two
// seconds for stragglers, so that it can work in time order.
func Live(ctx context.Context, cfg Config, brokers []string) error {
	cl, err := producer(ctx, brokers, kgo.ConsumeTopics(wire.TopicMeasurements),
		kgo.ConsumeResetOffset(kgo.NewOffset().AtEnd()), kgo.FetchMaxWait(200*time.Millisecond))
	if err != nil {
		return err
	}
	defer cl.Close()
	ctx, stop := kafka.Guard(ctx, cl, wire.TopicMeasurements)
	defer stop()
	if cfg.Prefix == "" {
		cfg.Prefix = time.Now().UTC().Format("0102-1504-") // new ids after a restart
	}
	tr := New(cfg)
	const wait = 2000
	var pending []wire.Measurement
	var newest, done int64
	said := time.Now()
	for ctx.Err() == nil {
		fs := cl.PollFetches(ctx)
		fs.EachError(func(t string, p int32, err error) {
			if ctx.Err() == nil {
				slog.Error("fetch", "topic", t, "partition", p, "err", err)
			}
		})
		fs.EachRecord(func(r *kgo.Record) {
			var m wire.Measurement
			if json.Unmarshal(r.Value, &m) != nil || m.Check(r.Timestamp) != nil || m.T <= done || strings.HasPrefix(m.Sensor, loadSensor) {
				return
			}
			newest = max(newest, m.T)
			pending = append(pending, m)
		})
		until := newest - wait
		if until <= done || len(pending) == 0 {
			continue
		}
		slices.SortStableFunc(pending, func(a, b wire.Measurement) int { return int(a.T - b.T) })
		n, _ := slices.BinarySearchFunc(pending, until+1, func(m wire.Measurement, t int64) int { return int(m.T - t) })
		for _, t := range tr.Process(pending[:n], until) {
			b, _ := json.Marshal(&t)
			cl.Produce(ctx, &kgo.Record{Topic: wire.TopicTracks, Key: []byte(t.ID), Value: b}, logProduce)
		}
		pending = append([]wire.Measurement(nil), pending[n:]...)
		done = until
		if time.Since(said) > 30*time.Second {
			said = time.Now()
			c, all := tr.Count()
			slog.Info("tracker", "tracks", c, "unconfirmed", all-c, "lag", (time.Duration(time.Now().UnixMilli()-newest) * time.Millisecond).String())
		}
	}
	if kafka.Replaced(ctx) {
		return kafka.ErrReplaced
	}
	return nil
}
