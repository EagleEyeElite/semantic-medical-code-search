package de.conradklaus.semanticsearch.api;

import static org.junit.jupiter.api.Assertions.*;

import java.util.Map;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import org.junit.jupiter.api.Test;

/**
 * Where a request's time went, as the process that spent it reports.
 *
 * <p>The property that matters is not precision — a millisecond either way changes nothing — but
 * that the phases ADD UP and survive the batch pool. A search runs its queries on several threads
 * and each of them retrieves and possibly reranks, so a recorder that lost updates under contention
 * would report a breakdown that is quietly smaller than the total it sits next to, and nobody would
 * notice until they tried to explain a slow run with it.
 */
class PhasesTest {

  @Test
  void sumsRepeatedPhasesRatherThanOverwritingThem() throws Exception {
    Phases phases = new Phases();
    phases.time(Phases.RETRIEVE, () -> sleep(20));
    phases.time(Phases.RETRIEVE, () -> sleep(20));

    Map<String, Double> millis = phases.millis();
    assertTrue(
        millis.get(Phases.RETRIEVE) >= 35,
        "two 20ms retrievals should sum, got " + millis.get(Phases.RETRIEVE));
  }

  @Test
  void recordsFromEveryThreadOfTheBatchPool() throws Exception {
    // The real shape: one recorder, one phase, many threads. The pool is
    // max(2, cores - 4) in production and this is what feeds it.
    Phases phases = new Phases();
    int threads = 8;
    int perThread = 50;
    ExecutorService pool = Executors.newFixedThreadPool(threads);
    CountDownLatch ready = new CountDownLatch(threads);
    try {
      for (int t = 0; t < threads; t++) {
        pool.submit(
            () -> {
              for (int i = 0; i < perThread; i++) {
                phases.record(Phases.RETRIEVE, 1_000_000L); // exactly 1ms each
              }
              ready.countDown();
            });
      }
      assertTrue(ready.await(30, TimeUnit.SECONDS), "workers did not finish");
    } finally {
      pool.shutdownNow();
    }

    assertEquals(
        (double) threads * perThread,
        phases.millis().get(Phases.RETRIEVE),
        0.001,
        "every recorded millisecond has to survive the pool");
  }

  @Test
  void timesWorkThatThrowsAndStillReportsThePhase() {
    Phases phases = new Phases();
    assertThrows(
        IllegalStateException.class,
        () ->
            phases.timeChecked(
                Phases.RERANK,
                () -> {
                  Thread.sleep(15);
                  throw new IllegalStateException("the reranker fell over");
                }));
    // A phase that failed still cost time, and a breakdown that omitted it would
    // make a failing rerank look free.
    assertTrue(phases.millis().get(Phases.RERANK) >= 10, "a failed phase is still a phase");
  }

  @Test
  void cumulativeCountersAreMonotonicAndCountCalls() {
    Phases first = new Phases();
    first.record("probe-phase", 5_000_000L);
    double after1 =
        (double) ((Map<?, ?>) Phases.cumulative().get("probe-phase")).get("total_ms");

    Phases second = new Phases();
    second.record("probe-phase", 5_000_000L);
    Map<?, ?> entry = (Map<?, ?>) Phases.cumulative().get("probe-phase");

    // Never reset: a sampler differences these across its poll interval, and a
    // counter that resets cannot be differenced.
    assertTrue((double) entry.get("total_ms") > after1);
    assertEquals(2L, entry.get("calls"));
  }

  private static Object sleep(long ms) {
    try {
      Thread.sleep(ms);
    } catch (InterruptedException e) {
      Thread.currentThread().interrupt();
    }
    return null;
  }
}
