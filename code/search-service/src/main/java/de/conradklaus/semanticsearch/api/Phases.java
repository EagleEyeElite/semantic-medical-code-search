package de.conradklaus.semanticsearch.api;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicLong;
import java.util.function.Supplier;

/**
 * Where a request's time went, measured by the process that spent it.
 *
 * <p>WHY THE CALLER CANNOT WORK THIS OUT. A benchmark sweep sees one number per request: the wall
 * time of a POST. Inside that number are an embed call to a GPU service, one Lucene search per
 * pipeline, and possibly a cross-encoder rerank — and the only way to tell a slow ANN graph from a
 * cold embedder from a saturated card is to ask the process that ran each step. Everything else is
 * inference from a total, and the inference is usually wrong: the 199.6-minute sweep that led to
 * this stack being co-located on one node was diagnosed by GPU utilisation being 0% in 100% of
 * samples, which took a separate profiler and a day.
 *
 * <p>TWO CONSUMERS, ONE MEASUREMENT. Per request, the timings ride back in the response, so a
 * benchmark row carries its own breakdown and nothing has to be correlated by clock. Cumulatively,
 * the same counters are exposed at {@code GET /api/v1/metrics}, so a sampler can poll them once a
 * second and see the shape of a whole sweep. Neither needs the other; a run gets both.
 *
 * <p>THE COST IS TWO CLOCK READS PER PHASE. `System.nanoTime()` is a handful of nanoseconds against
 * phases measured in milliseconds, and the accumulators are per request except for the totals,
 * which are the only shared state and are plain atomics.
 */
public final class Phases {

  /** Cumulative, process-wide, for /api/v1/metrics. Never reset: a counter that resets cannot be
   *  differenced across a poll interval, which is the only way anyone reads these. */
  private static final Map<String, AtomicLong> TOTAL_NANOS = new ConcurrentHashMap<>();
  private static final Map<String, AtomicLong> TOTAL_CALLS = new ConcurrentHashMap<>();

  /** This request's own, in insertion order so the response reads as a timeline. */
  private final Map<String, Long> nanos = new LinkedHashMap<>();

  /** Run `work`, and record how long it took under `phase`. */
  public <T> T time(String phase, Supplier<T> work) {
    long started = System.nanoTime();
    try {
      return work.get();
    } finally {
      record(phase, System.nanoTime() - started);
    }
  }

  /**
   * The same, for work that throws.
   *
   * <p>A separate method rather than one that swallows or wraps: the retrieval path throws Lucene's
   * checked ParseException, and a timer that forced every caller to wrap its exceptions would be a
   * timer that changes what the caller reports when a query is malformed.
   */
  public <T> T timeChecked(String phase, java.util.concurrent.Callable<T> work) throws Exception {
    long started = System.nanoTime();
    try {
      return work.call();
    } finally {
      record(phase, System.nanoTime() - started);
    }
  }

  /** Record a duration measured elsewhere — a client that timed its own call, say. */
  public void record(String phase, long elapsedNanos) {
    synchronized (nanos) {
      nanos.merge(phase, elapsedNanos, Long::sum);
    }
    TOTAL_NANOS.computeIfAbsent(phase, k -> new AtomicLong()).addAndGet(elapsedNanos);
    TOTAL_CALLS.computeIfAbsent(phase, k -> new AtomicLong()).incrementAndGet();
  }

  /**
   * This request's phases, in milliseconds.
   *
   * <p>Milliseconds because that is the unit every consumer of this already speaks — the benchmark
   * manifest's phase table, the frontend's "took" line, the route's timeout. Fractional, because a
   * Lucene search over a warm index is 3.4 ms and rounding that to 3 loses a third of the
   * difference between two of them.
   */
  public Map<String, Double> millis() {
    Map<String, Double> out = new LinkedHashMap<>();
    synchronized (nanos) {
      nanos.forEach((phase, ns) -> out.put(phase, ns / 1_000_000.0));
    }
    return out;
  }

  public boolean isEmpty() {
    synchronized (nanos) {
      return nanos.isEmpty();
    }
  }

  /** Every phase this process has ever spent time in: total ms and call count. */
  public static Map<String, Object> cumulative() {
    Map<String, Object> out = new LinkedHashMap<>();
    TOTAL_NANOS.forEach(
        (phase, ns) -> {
          Map<String, Object> entry = new LinkedHashMap<>();
          entry.put("total_ms", ns.get() / 1_000_000.0);
          entry.put("calls", TOTAL_CALLS.getOrDefault(phase, new AtomicLong()).get());
          out.put(phase, entry);
        });
    return out;
  }

  // Phase names, in one place so the service and everything reading its output agree on the
  // spelling. They are the boundaries a reader of a slow run actually asks about.
  public static final String EMBED = "embed";
  public static final String RETRIEVE = "retrieve";
  public static final String RERANK = "rerank";
  public static final String TOTAL = "total";
}
