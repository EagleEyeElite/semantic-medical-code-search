package de.conradklaus.semanticsearch.repository.config;

import de.conradklaus.semanticsearch.exceptions.ConceptIndexException;
import de.conradklaus.semanticsearch.repository.analyzer.AnalyzerLibrary;
import de.conradklaus.semanticsearch.repository.analyzer.LexicalChainAnalyzer;
import de.conradklaus.semanticsearch.repository.model.ConceptField;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.Map;
import lombok.Getter;
import lombok.extern.slf4j.Slf4j;
import org.apache.lucene.analysis.Analyzer;
import org.apache.lucene.analysis.miscellaneous.PerFieldAnalyzerWrapper;
import org.apache.lucene.analysis.standard.StandardAnalyzer;
import org.apache.lucene.index.IndexWriterConfig;
import org.apache.lucene.store.Directory;
import org.apache.lucene.store.FSDirectory;

@Slf4j
@Getter
public class LuceneConfig {
  private final Directory index;
  private final Path indexPath;
  private final Analyzer analyzer;

  public LuceneConfig(Path indexPath) {
    this.indexPath = indexPath;

    try {
      log.info("Try to open index at {}", indexPath);
      index = FSDirectory.open(indexPath);
    } catch (Exception e) {
      throw new ConceptIndexException("Error while opening resource index.", e);
    }

    this.analyzer = createAnalyzer(); // Instanz des Analyzers
  }

  /**
   * Writer configuration: the analyzer, an open mode, and Lucene's defaults for everything else.
   *
   * <p>The defaults are a deliberate choice, not an oversight, and the one that matters is the
   * 16 MB RAM buffer. This index carries ten vector fields totalling about 8.4 KB per document,
   * so 16 MB holds under 2,000 of them: the writer flushes constantly and builds an HNSW graph
   * per small segment. That reads like a mistake and is not. Measured by re-indexing 30,000 real
   * documents out of a built index, varying only the buffer:
   *
   * <pre>
   *   buffer     build     segments   ANN latency   ANN recall@10
   *   16 MB      26.2 s    12          0.69 ms       0.9495
   *   64 MB      49.6 s     8          0.66 ms       0.9790
   *   256 MB     80.8 s     5          0.53 ms       0.9735
   *   1024 MB   109.2 s     2          0.44 ms       0.9820
   * </pre>
   *
   * <p>A bigger buffer makes the build SLOWER, not faster: HNSW insertion cost grows with graph
   * size, so many small graphs are cheaper to build than one large one. What it buys is query
   * side -- roughly 1.5x latency and about 3.3 points of recall@10, measured against an
   * exhaustive scan of the same index, so that is approximation error rather than a difference
   * between indexes.
   *
   * <p>forceMerge does not substitute for it: merging reuses the existing graph structure rather
   * than building a well-connected one, and reached 0.9520 -- latency without the recall.
   *
   * <p>So the default trades ~3.3 points of ANN recall for a roughly 4x faster build. That was
   * chosen knowingly. Revisit it when ANN quality matters more than build turnaround, and note
   * that the *_exact retrievers are unaffected either way: they scan every vector.
   *
   * <p>The buffer is now set EXPLICITLY, to the same 16 MB the default resolved to. Not to raise
   * it -- to fix it. Leaving it at Lucene's default did not mean "the same every time": the
   * writer flushes when its buffer fills, and that boundary moves with memory accounting between
   * runs. Two builds of byte-identical input produced different segment layouts (index
   * 2026.08.19-2c16059f: 8 large + 16 compound segments; 2026.08.26-6362f22f, same 300,176
   * documents and the same csv_sha256 for all eight terminologies: 4 large + 20 compound) and
   * measurably different approximate recall. On the older layout, "apnoe" filtered to OPS +
   * ICD-10-GM returned G47.39 and G47.3 at the top; on the newer one the same query through the
   * same code returned neither, and search-service had to start scanning exhaustively under a
   * filter to get correct answers back.
   *
   * <p>Retrieval quality was therefore a property of when the writer happened to flush. Pinning
   * does not change build time -- it is the number the default already resolved to -- but it
   * makes a recall change attributable to something a human did rather than to a rebuild, which
   * is the precondition for tuning anything else here: without it, the effect of a tuning change
   * cannot be told apart from the noise between two runs of the same build.
   *
   * <p>{@code ssb.ram-buffer-mb} overrides it, for measuring. index-metadata.json records what
   * the writer actually used, so an index built with an override says so.
   */
  /** The 16 MB Lucene has defaulted to; named here so it is a decision, not a default. */
  public static final double DEFAULT_RAM_BUFFER_MB = 16.0;

  public IndexWriterConfig getIndexWriterConfig() {
    IndexWriterConfig writerConfig = new IndexWriterConfig(this.analyzer);
    writerConfig.setOpenMode(IndexWriterConfig.OpenMode.CREATE_OR_APPEND);
    double ramBufferMb =
        Double.parseDouble(
            System.getProperty("ssb.ram-buffer-mb", Double.toString(DEFAULT_RAM_BUFFER_MB)));
    writerConfig.setRAMBufferSizeMB(ramBufferMb);
    log.info("Index writer RAM buffer: {} MB (ssb.ram-buffer-mb)", ramBufferMb);

    // The largest segment a merge is allowed to produce, in MB. Lucene's default is
    // 5 GB, which for a ten-gigabyte index means merges keep going almost to the end:
    // profiled on the published 2026.08.31 index rebuilt from its own vectors, close()
    // -- which waits for pending merges -- was 614 s of the 1,308 s phase.
    //
    // Unset leaves Lucene's default, so an index built without this is the index that
    // has always been built. Set, it is recorded in index-metadata.json like the buffer,
    // because it decides segment layout and layout is what approximate recall is a
    // property of. That is not a theoretical concern here: at 24 segments this index
    // measured recall@10 0.9165 at 9.05 ms, and at 20 segments 0.8585 at 12.10 ms --
    // fewer, larger graphs were both slower to search and less accurate.
    // HNSW graph quality, as the two numbers that decide it.
    //
    // Lucene's defaults are maxConn 16 and beamWidth 100, and everything else here is
    // measured against them. They matter because every cheaper way of building this
    // index costs approximate recall: measured on 112,566 of these documents,
    // recall@10 against an exhaustive scan of the same index went 0.9100 for the
    // shipped configuration, 0.8765 without the periodic commit, 0.8730 with parallel
    // writes, 0.8460 with both. beamWidth is the knob that buys quality back -- it is
    // how many candidates the builder considers when linking each new vector -- so it
    // is the one to spend a faster writer's savings on.
    //
    // Unset leaves Lucene's defaults, which is what every published index was built
    // with. Set, both are recorded in index-metadata.json: they are properties of the
    // writer that the finished index does not state, and they move recall further than
    // anything else here.
    String beam = System.getProperty("ssb.hnsw-beam-width");
    String maxConn = System.getProperty("ssb.hnsw-max-conn");
    if ((beam != null && !beam.isBlank()) || (maxConn != null && !maxConn.isBlank())) {
      int m = (maxConn == null || maxConn.isBlank()) ? 16 : Integer.parseInt(maxConn);
      int b = (beam == null || beam.isBlank()) ? 100 : Integer.parseInt(beam);
      writerConfig.setCodec(hnswCodec(m, b));
      log.info("HNSW graph: maxConn={} beamWidth={} (ssb.hnsw-*)", m, b);
    }

    String maxMerged = System.getProperty("ssb.max-merged-segment-mb");
    if (maxMerged != null && !maxMerged.isBlank()) {
      org.apache.lucene.index.TieredMergePolicy policy =
          new org.apache.lucene.index.TieredMergePolicy();
      policy.setMaxMergedSegmentMB(Double.parseDouble(maxMerged));
      writerConfig.setMergePolicy(policy);
      log.info("Max merged segment: {} MB (ssb.max-merged-segment-mb)", maxMerged);
    }
    return writerConfig;
  }

  /**
   * The default codec with one thing changed: every KNN field gets an HNSW format built
   * to the given maxConn and beamWidth.
   *
   * <p>Per field rather than globally, because that is the only place Lucene lets these
   * be set, and named formats rather than a custom one, so an index written this way is
   * read by any Lucene that knows Lucene99HnswVectorsFormat -- search-service included,
   * without a change there.
   */
  private static org.apache.lucene.codecs.Codec hnswCodec(int maxConn, int beamWidth) {
    final org.apache.lucene.codecs.KnnVectorsFormat knn =
        new org.apache.lucene.codecs.lucene99.Lucene99HnswVectorsFormat(maxConn, beamWidth);
    return new org.apache.lucene.codecs.FilterCodec(
        "Lucene101", org.apache.lucene.codecs.Codec.forName("Lucene101")) {
      @Override
      public org.apache.lucene.codecs.KnnVectorsFormat knnVectorsFormat() {
        return new org.apache.lucene.codecs.perfield.PerFieldKnnVectorsFormat() {
          @Override
          public org.apache.lucene.codecs.KnnVectorsFormat getKnnVectorsFormatForField(
              String field) {
            return knn;
          }
        };
      }
    };
  }

  private Analyzer createAnalyzer() {
    // Prepare PerField Analyzers
    Analyzer perFieldAnalyzer =
        new PerFieldAnalyzerWrapper(new StandardAnalyzer(), preparePerFieldAnalyzers());
    return perFieldAnalyzer;
  }

  private Map<String, Analyzer> preparePerFieldAnalyzers() {
    Map<String, Analyzer> fieldAnalyzers = new HashMap<>();
    // The same chain for every language: it folds and splits, and has no stemmer or stopword
    // list that would need to know which language it reads. Each language gets its own fields
    // only for their statistics (ConceptField.inLanguage).
    //
    // The plain names too (text_word), which no index field has had since German was suffixed
    // (2026-11-02): tools that analyse a text "as the field does" ask by the plain name
    // (AnalyzeCli, the benchmark's lexical-overlap annotation, pinned by source), and would
    // otherwise get the StandardAnalyzer without a word of warning.
    java.util.List<String> suffixes = new java.util.ArrayList<>();
    suffixes.add("");
    ConceptField.LANGUAGES.forEach(l -> suffixes.add(ConceptField.LANGUAGE_SEPARATOR + l));
    for (String suffix : suffixes) {
      fieldAnalyzers.put(
          ConceptField.TEXT_WORD.getFieldName() + suffix,
          AnalyzerLibrary.getLexicalChainAnalyzer(LexicalChainAnalyzer.Variant.WORD));
      fieldAnalyzers.put(
          ConceptField.TEXT_GRAM3_WB.getFieldName() + suffix,
          AnalyzerLibrary.getLexicalChainAnalyzer(LexicalChainAnalyzer.Variant.GRAM3_WB));
    }
    return fieldAnalyzers;
  }
}
