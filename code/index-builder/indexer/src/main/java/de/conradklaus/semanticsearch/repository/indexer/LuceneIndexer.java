package de.conradklaus.semanticsearch.repository.indexer;

import de.conradklaus.semanticsearch.converter.fhirpackage.FhirTermsResourceLoader;
import de.conradklaus.semanticsearch.model.loaddata.ConceptRepresentation;
import de.conradklaus.semanticsearch.repository.config.LuceneConfig;
import de.conradklaus.semanticsearch.repository.model.ConceptField;
import de.conradklaus.semanticsearch.tools.FileHelper;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ForkJoinPool;
import java.util.concurrent.atomic.AtomicLong;
import java.util.stream.Collectors;
import java.util.stream.Stream;
import lombok.extern.slf4j.Slf4j;
import me.tongfei.progressbar.ProgressBar;
import me.tongfei.progressbar.ProgressBarBuilder;
import me.tongfei.progressbar.ProgressBarStyle;
import org.apache.lucene.codecs.Codec;
import org.apache.lucene.codecs.FilterCodec;
import org.apache.lucene.codecs.KnnVectorsFormat;
import org.apache.lucene.codecs.lucene99.Lucene99HnswVectorsFormat;
import org.apache.lucene.codecs.perfield.PerFieldKnnVectorsFormat;
import org.apache.lucene.index.ConcurrentMergeScheduler;
import org.apache.lucene.index.IndexWriter;
import org.apache.lucene.index.IndexWriterConfig;
import org.apache.lucene.store.Directory;
import org.hl7.fhir.r4.model.CodeSystem;

@Slf4j
public class LuceneIndexer {

  private static final Path WORGING_DIR_PATH =
      Path.of(System.getProperty("java.io.tmpdir") + "/ssb-lucene-indexer");
  private final IndexWriter writer;
  private final DocumentFieldMapper documentFieldMapper;

  public LuceneIndexer(LuceneConfig config, DocumentFieldMapper mapper) throws IOException {
    this.documentFieldMapper = mapper;
    Directory directory = config.getIndex();
    this.writer = new IndexWriter(directory, withMergeOverrides(config.getIndexWriterConfig()));
  }

  /**
   * HNSW merge workers ({@code ssb.hnsw-merge-workers}): threads one merge may use to build a
   * field's graph. 1, Lucene's default, builds every merged graph on the merge's own thread.
   */
  public static int hnswMergeWorkers() {
    return Integer.getInteger("ssb.hnsw-merge-workers", 1);
  }

  /** Concurrent merge threads ({@code ssb.merge-threads}); 0 leaves Lucene's (cores / 2). */
  public static int mergeThreads() {
    return Integer.getInteger("ssb.merge-threads", 0);
  }

  /** Segments to force-merge down to before close ({@code ssb.force-merge-segments}); 0 = none. */
  public static int forceMergeSegments() {
    return Integer.getInteger("ssb.force-merge-segments", 0);
  }

  /**
   * The writer core-lib configures, with the merge side changed for building: core-lib is a
   * pinned dependency shared with the reader, so what only the builder needs is set here.
   *
   * <p>Every merge rebuilds an HNSW graph per vector field, on the merge's one thread unless
   * {@code ssb.hnsw-merge-workers} > 1 lets it insert from that many, borrowed from the
   * ConcurrentMergeScheduler's intra-merge executor -- which hands out at most {@code
   * maxThreadCount - running merges - 1} of them, so {@code ssb.merge-threads} is the budget both
   * share. Measured 2026-10-21: it does not make the write faster
   * (300 s against 291 s on 64 CPUs; the cores used go from ~10 to ~28), but the graphs it
   * merges walk like {@code ordered}'s again -- recall at a walk of 10 0.954 instead of 0.937 --
   * and without it one field's graph fell below the e2e gate at the service's walk (0.979).
   * The forced merge is where the workers save time: 264 s instead of 1,338 s.
   *
   * <p>The index stays readable by anything that reads it today: the codec is still named
   * Lucene101 and every vector field still Lucene99HnswVectorsFormat, with the maxConn and beam
   * width LuceneConfig would use. Merge workers are a property of the writer only; they decide
   * how the graph is built, not how it is stored.
   */
  static IndexWriterConfig withMergeOverrides(IndexWriterConfig writerConfig) {
    int threads = mergeThreads();
    if (threads > 0) {
      ConcurrentMergeScheduler cms = new ConcurrentMergeScheduler();
      // maxMergeCount = threads + 5 is Lucene's own ratio (setDefaultMaxMergesAndThreads).
      cms.setMaxMergesAndThreads(threads + 5, threads);
      writerConfig.setMergeScheduler(cms);
      log.info("Merge threads: {} (ssb.merge-threads)", threads);
    }
    int workers = hnswMergeWorkers();
    if (workers > 1) {
      // The same defaults LuceneConfig falls back to when only one of the two is set.
      int maxConn = intProperty("ssb.hnsw-max-conn", 16);
      int beamWidth = intProperty("ssb.hnsw-beam-width", 100);
      // mergeExec null: the scheduler's intra-merge executor, bounded by its thread count,
      // rather than a pool of our own that would not know how many merges are running.
      KnnVectorsFormat knn = new Lucene99HnswVectorsFormat(maxConn, beamWidth, workers, null);
      writerConfig.setCodec(
          new FilterCodec("Lucene101", Codec.forName("Lucene101")) {
            @Override
            public KnnVectorsFormat knnVectorsFormat() {
              return new PerFieldKnnVectorsFormat() {
                @Override
                public KnnVectorsFormat getKnnVectorsFormatForField(String field) {
                  return knn;
                }
              };
            }
          });
      log.info(
          "HNSW merge workers: {} (ssb.hnsw-merge-workers), maxConn={} beamWidth={}",
          workers,
          maxConn,
          beamWidth);
    }
    return writerConfig;
  }

  private static int intProperty(String name, int fallback) {
    String value = System.getProperty(name);
    return (value == null || value.isBlank()) ? fallback : Integer.parseInt(value.trim());
  }

  /**
   * Merges the index down to {@code ssb.force-merge-segments} segments, if set, and returns the
   * seconds it took (0 when unset). Fewer segments means fewer graphs per query: one call walks
   * one graph per segment. Off by default: one segment made ANN calls ~5x faster but moved one
   * benchmark row past the noise between builds (measured 2026-10-21).
   */
  public long forceMergeIfConfigured() throws IOException {
    int segments = forceMergeSegments();
    if (segments <= 0) {
      return 0;
    }
    long start = System.nanoTime();
    writer.forceMerge(segments);
    long seconds = (System.nanoTime() - start) / 1_000_000_000L;
    log.info("Force merge to {} segment(s): {} s (ssb.force-merge-segments)", segments, seconds);
    return seconds;
  }

  public void indexPreparedData(Path inputFileDirectory) {

    indexPreparedCsvData(inputFileDirectory);
    indexPreparedTgzData(inputFileDirectory);
  }

  /**
   * Indexiert vorbereitete TGZ-Daten (FhirPackages) aus dem angegebenen Verzeichnis.
   *
   * @param inputFileDirectory Verzeichnis, das die TGZ-Dateien enthält
   */
  public void indexPreparedTgzData(Path inputFileDirectory) {
    log.info("Indexing TGZ Files in :{}", inputFileDirectory.toString());

    FhirTermsResourceLoader loader = new FhirTermsResourceLoader();
    loader.load(inputFileDirectory, WORGING_DIR_PATH);

    for (CodeSystem codeSystem : loader.getCodeSystemMap().values()) {
      log.info("Processing CodeSystem: {}", codeSystem.getUrl());
      if (codeSystem.getContent() != CodeSystem.CodeSystemContentMode.COMPLETE) {
        log.warn("CodeSystem {} is not 'complete', skipping.", codeSystem.getUrl());
        continue;
      }


      try (ProgressBar pb =
          new ProgressBarBuilder()
              .setTaskName("Verarbeite")
              .setInitialMax(codeSystem.getConcept().size())
              .setStyle(ProgressBarStyle.COLORFUL_UNICODE_BLOCK) // Optional
              .build()) {

        for (CodeSystem.ConceptDefinitionComponent concept : codeSystem.getConcept()) {

          // Anlegen des Lucene-Dokuments
          writer.addDocument(
              documentFieldMapper.toLuceneDocument(
                  codeSystem.getUrl(), codeSystem.getVersion(), concept));

          pb.step();
          if (commitInterval() > 0 && pb.getCurrent() % commitInterval() == 0) {
            try {
              writer.commit();
            } catch (IOException e) {
              log.error("Error while committing index: {}", e.getMessage(), e);
              throw new RuntimeException(e);
            }
          }
        }

      } catch (IOException e) {
        log.error("Error while processing CodeSystem: {}", e.getMessage(), e);
        throw new RuntimeException(e);
      }
    }
  }

  // ===================================================================================================================

  /**
   * Indexiert vorbereitete CSV-Daten aus dem angegebenen Verzeichnis.
   *
   * <p>Per-row decode (base64 → gzip → NPY → float[] + analyzer-free field construction) runs
   * across a ForkJoinPool sized by {@code ssb.indexing-parallelism} (default: all available
   * processors). By default the IndexWriter is fed via {@code forEachOrdered}, so the
   * addDocument() sequence is identical to a single-threaded run — the resulting index is
   * reproducible regardless of parallelism.
   *
   * <p>Be aware what that costs: ordering the terminal action serialises the pipeline in
   * practice. Profiled on CI job 1595220 this phase ran at 1.07 cores of the 32 allocated for
   * about 29 minutes. {@code ssb.indexing-mode=parallel} lifts the ordering, and the builder
   * (main.py) asks for it; see {@link #parallelWrites()}.
   *
   * @param csvFileDirectory Verzeichnis, das die CSV-Dateien enthält
   */
  public void indexPreparedCsvData(Path csvFileDirectory) {
    log.info("Indexing CSV Files in :{}", csvFileDirectory.toString());

    List<Path> csvList;
    try {
      csvList = FileHelper.selectCsvFiles(csvFileDirectory);
    } catch (IOException e) {
      throw new RuntimeException(e);
    }
    csvList = defaultLanguageFirst(csvList);

    int parallelism =
        Integer.getInteger(
            "ssb.indexing-parallelism", Runtime.getRuntime().availableProcessors());
    log.info("Indexing parallelism: {} (ssb.indexing-parallelism)", parallelism);
    log.info("Commit interval: {} documents (ssb.commit-interval; 0 = only at the end)",
        commitInterval());

    for (Path csvFile : csvList) {
      indexOneCsv(csvFile, parallelism);
    }
  }

  /**
   * The CSVs in listing order, except that a CSV whose rows are not in the default language goes
   * after all of those that are.
   *
   * <p>English SNOMED was added as a CSV of its own (snomed-ct-en.csv) so that the German index
   * inside the combined one is the German index that was always built: the German CSVs reach the
   * writer in the order they always did, with every German document's position and segment
   * neighbours as before, and only then the English ones. Without this the directory listing
   * decides where the new file lands, and documents of 638,243 English rows interleaved with
   * German ones would move German tie order and the German HNSW graphs' segment layout.
   * Stable: within each group the listing order is kept.
   */
  static List<Path> defaultLanguageFirst(List<Path> csvList) {
    List<Path> first = new java.util.ArrayList<>();
    List<Path> after = new java.util.ArrayList<>();
    for (Path csv : csvList) {
      (isDefaultLanguage(csv) ? first : after).add(csv);
    }
    if (!after.isEmpty()) {
      log.info("Indexing after the default-language CSVs: {}", after);
    }
    first.addAll(after);
    return first;
  }

  /** Whether the first row of {@code csv} is in the default language (a CSV is one language). */
  private static boolean isDefaultLanguage(Path csv) {
    try (Stream<ConceptRepresentation> rows = ConceptRepresentation.parseFileAsStreamSafe(csv)) {
      return rows.findFirst()
          .map(DocumentFieldMapper::languageOf)
          .map(ConceptField.DEFAULT_LANGUAGE::equals)
          .orElse(true);
    }
  }

  /** True when the row carries at least one non-blank vector column. */
  private static boolean hasAnyVector(ConceptRepresentation concept) {
    return concept.getExtraEmbeddings() != null
        && concept.getExtraEmbeddings().values().stream()
            .anyMatch(v -> v != null && !v.isBlank());
  }

  /**
   * How often {@link IndexWriter#commit()} is called during a CSV, in documents.
   *
   * <p>A commit is not a progress marker: it flushes every in-memory buffer to a segment and
   * fsyncs the directory. Doing that every 1,000 documents -- which is what this used to do
   * unconditionally -- both pays hundreds of fsyncs and takes segment sizing away from the
   * writer's RAM buffer, which is the setting LuceneConfig documents as worth ~3.3 points of
   * approximate recall. In other words the periodic commit was silently deciding a quality
   * trade-off that a comment elsewhere describes as deliberate.
   *
   * <p>0 means commit once, when the CSV is finished, which leaves segment layout entirely to the
   * RAM buffer. That is NOT the default: the layout decides approximate recall, so changing it is
   * a retrieval-quality decision and belongs to a measurement rather than to a performance patch.
   * 1,000 is what this code has always done. Set the property to compare.
   */
  private static int commitInterval() {
    return Integer.getInteger("ssb.commit-interval", 1000);
  }

  /**
   * Whether documents may reach the writer concurrently ({@code ssb.indexing-mode=parallel}) or
   * must arrive in encounter order (the default, {@code ordered}).
   *
   * <p>Ordered is what this has always done, and it is why the index is reproducible: a run with
   * one thread and a run with thirty-two produce the same addDocument sequence, so the same
   * document ids and the same segment contents. It is also why the phase is single-threaded in
   * practice. Profiled on CI job 1595220, indexing sat at 1.07 cores of the 32 allocated for
   * about 29 minutes of an 88 minute build -- the largest single block of idle hardware in the
   * pipeline, larger than the embedding phase's.
   *
   * <p>Parallel lets Lucene do what it is built for: IndexWriter is thread-safe and gives each
   * calling thread its own buffer, so document decoding, buffering and HNSW graph construction
   * all proceed at once instead of behind one thread.
   *
   * <p>Document ids are then assigned in completion order rather than input order, so the
   * vectors land in different HNSW graphs and BM25 ties break differently. That was measured
   * against the benchmark before the builder switched (measured 2026-10-21):
   * from the same embedded CSVs, parallel builds moved no benchmark row further from ordered
   * than a second ordered build did (max |delta nDCG@10| 0.0029 either way, all of it on the
   * graph rows of ops-de's 938-query split; the published lexical and exhaustive rows within
   * 0.0008), because ordered is not reproducible either -- concurrent merges decide its layout.
   * Parallel took 336-371 s against 776-783 s. Its graphs (30-34 segments against 22) walk a
   * little worse at a beam of 10 (recall 0.93-0.94 against 0.95), which the service's search
   * floor of 1000 does not see (0.999 either way). The default here stays {@code ordered} so
   * a caller that sets nothing (IndexLab, bench-lucene.py) keeps measuring what it always has;
   * the builder passes the property explicitly.
   */
  private static boolean parallelWrites() {
    return "parallel".equalsIgnoreCase(System.getProperty("ssb.indexing-mode", "ordered"));
  }

  private void indexOneCsv(Path csvFile, int parallelism) {
    log.info("Processing CSV file: {}", csvFile.toString());
    long lines = FileHelper.countLines(csvFile);

    // Materialise first: the Spliterator from parseFileAsStreamSafe has no
    // size hint, which makes parallel stream splitting pathological. With a
    // List-backed parallel stream we get SIZED + ORDERED + SUBSIZED spliterators,
    // which split cleanly and preserve encounter order.
    // Timed separately from the indexing loop below. The two halves have
    // different cures -- parsing 13 GB of CSV is a decode problem, feeding the
    // writer is a concurrency one -- and a single number for the phase cannot
    // say which one is worth attacking.
    long parseStart = System.nanoTime();
    List<ConceptRepresentation> concepts;
    try (Stream<ConceptRepresentation> raw = ConceptRepresentation.parseFileAsStreamSafe(csvFile)) {
      concepts =
          raw.filter(
                  concept ->
                      concept.getResourceUrl() != null
                          && concept.getResourceVersion() != null
                          && concept.getConceptCode() != null
                          && concept.getConceptDisplay() != null
                          // At least one vector, whichever model produced it. This used to
                          // test the plain "embedding" column, which stopped existing when
                          // every vector column took its model's name -- and because the
                          // test is a FILTER, that would not have failed the build: it would
                          // have dropped every row and archived an empty index.
                          && hasAnyVector(concept))
              .collect(Collectors.toList());
    }
    log.info(
        "Parsed {} rows of {} in {} s",
        concepts.size(),
        csvFile.getFileName(),
        (System.nanoTime() - parseStart) / 1_000_000_000L);

    long indexStart = System.nanoTime();
    try (ProgressBar pb =
        new ProgressBarBuilder()
            .setTaskName("Verarbeite")
            .setInitialMax(lines)
            .setStyle(ProgressBarStyle.COLORFUL_UNICODE_BLOCK)
            .build()) {

      AtomicLong written = new AtomicLong();
      final int commitEvery = commitInterval();
      final boolean parallel = parallelWrites();
      ForkJoinPool pool = new ForkJoinPool(parallelism);
      java.util.function.Consumer<org.apache.lucene.document.Document> write =
          doc -> {
            try {
              writer.addDocument(doc);
            } catch (IOException e) {
              throw new UncheckedIOException(e);
            }
            long n = written.incrementAndGet();
            pb.step();
            if (commitEvery > 0 && n % commitEvery == 0) {
              try {
                writer.commit();
              } catch (IOException e) {
                throw new UncheckedIOException(e);
              }
            }
          };
      try {
        pool.submit(
                () -> {
                  var docs =
                      concepts.parallelStream().map(documentFieldMapper::toLuceneDocument);
                  if (parallel) {
                    docs.forEach(write);
                  } else {
                    docs.forEachOrdered(write);
                  }
                })
            .get();
      } catch (InterruptedException e) {
        Thread.currentThread().interrupt();
        throw new RuntimeException("Indexing interrupted", e);
      } catch (ExecutionException e) {
        Throwable cause = e.getCause();
        if (cause instanceof RuntimeException re) throw re;
        throw new RuntimeException(cause);
      } finally {
        pool.shutdown();
      }
      log.info(
          "Indexed {} documents of {} in {} s ({} mode, commit every {})",
          written.get(),
          csvFile.getFileName(),
          (System.nanoTime() - indexStart) / 1_000_000_000L,
          parallel ? "parallel" : "ordered",
          commitEvery > 0 ? commitEvery : "never");
    }
  }

  public void indexDocument(ConceptRepresentation data) throws IOException {
    writer.addDocument(documentFieldMapper.toLuceneDocument(data));
  }

  public void commit() throws IOException {
    writer.commit();
  }

  /**
   * The RAM buffer this writer is actually using, in MB.
   *
   * <p>Asked of the live writer rather than rebuilt from LuceneConfig, so it reports what wrote
   * the index rather than what a fresh config would have chosen. Those agree today because both
   * come from getIndexWriterConfig(); they would stop agreeing the moment anyone tuned the
   * writer at a call site, and the metadata would then describe a build that never happened.
   *
   * <p>Must be read before {@link #close()}.
   */
  public double ramBufferSizeMB() {
    return writer.getConfig().getRAMBufferSizeMB();
  }

  public void close() throws IOException {
    writer.close();
  }

  public void deleteAll() throws IOException {
    writer.deleteAll();
    writer.commit();
  }
}
