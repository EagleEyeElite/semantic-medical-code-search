package de.conradklaus.semanticsearch.lab;

import de.conradklaus.semanticsearch.repository.config.LuceneConfig;
import de.conradklaus.semanticsearch.repository.indexer.DocumentFieldMapper;
import de.conradklaus.semanticsearch.repository.indexer.LuceneIndexer;
import java.io.BufferedWriter;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Base64;
import java.util.Comparator;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Random;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.zip.GZIPOutputStream;
import java.util.stream.IntStream;
import org.apache.lucene.index.DirectoryReader;
import org.apache.lucene.index.FloatVectorValues;
import org.apache.lucene.index.IndexReader;
import org.apache.lucene.index.LeafReader;
import org.apache.lucene.index.LeafReaderContext;
import org.apache.lucene.index.StoredFields;
import org.apache.lucene.search.IndexSearcher;
import org.apache.lucene.search.KnnFloatVectorQuery;
import org.apache.lucene.search.ScoreDoc;
import org.apache.lucene.search.TopDocs;
import org.apache.lucene.store.FSDirectory;

/**
 * A bench for the index-writing half of the build, so the knobs that decide it can be measured
 * instead of argued about.
 *
 * <p>The build's own profile says the Lucene phase is the largest single block of idle hardware
 * in it: 17:55 of a 58:47 run at 3.0 of 32 cores and no GPU at all. LuceneIndexer and
 * LuceneConfig both carry system properties that exist precisely so that can be attacked --
 * {@code ssb.indexing-mode}, {@code ssb.commit-interval}, {@code ssb.ram-buffer-mb},
 * {@code ssb.indexing-parallelism} -- and all four are documented as retrieval-quality
 * decisions that need a measurement rather than a patch. This is that measurement.
 *
 * <p>Measuring it inside a real build costs an hour of eight GPUs per data point, nearly all of
 * it re-embedding text that has not changed. So this works from a BUILT index instead:
 *
 * <pre>
 *   dump   &lt;index&gt; &lt;csvDir&gt; [--limit N]   built index  -&gt; embedded CSVs (the indexer's input)
 *   index  &lt;csvDir&gt; &lt;outIndex&gt;             those CSVs  -&gt; a fresh index, timed
 *   probe  &lt;index&gt; &lt;field&gt; [--queries N]   that index  -&gt; ANN recall@10 against an exact scan
 * </pre>
 *
 * <p>{@code dump} reconstructs the interchange CSV byte-for-byte in the shape
 * ConceptRepresentation parses: pipe-separated, one {@code embedding.&lt;model&gt;.&lt;variant&gt;} column
 * per vector field, each holding base64(gzip(npy float32)) exactly as the Python embedding stage
 * writes it. So {@code index} runs the production path -- the same LuceneIndexer, the same
 * analyzers, the same decode -- not a model of it.
 *
 * <p>What it does NOT reproduce: designations. Those reach the index through the FHIR-package
 * path, not the CSV path, and they are not recoverable from a built index. A dumped-and-rebuilt
 * index therefore has the same documents and the same vectors as its source but fewer lexical
 * surface forms. That makes it a valid instrument for vector-side cost and recall, which is what
 * every knob here moves, and an invalid one for BM25 quality.
 */
public final class IndexLab {

  private static final String[] CSV_HEAD = {
    "packageName", "packageVersion", "resourceType", "resourceUrl", "resourceVersion",
    "conceptCode", "conceptDisplay", "conceptDisplayLanguage", "conceptDisplayType"
  };

  public static void main(String[] args) throws Exception {
    if (args.length < 1) {
      System.err.println("usage: IndexLab <dump|index|probe|stats> ...");
      System.exit(2);
    }
    switch (args[0]) {
      case "dump" -> dump(args);
      case "index" -> index(args);
      case "probe" -> probe(args);
      case "stats" -> stats(args);
      default -> {
        System.err.println("unknown command: " + args[0]);
        System.exit(2);
      }
    }
  }

  private static String opt(String[] a, String name, String dflt) {
    for (int i = 0; i < a.length - 1; i++) if (a[i].equals(name)) return a[i + 1];
    return dflt;
  }

  // ---------------------------------------------------------------- dump

  /** Every vector field in the index, in a stable order. */
  private static List<String> vectorFields(IndexReader reader) {
    List<String> names = new ArrayList<>();
    for (LeafReaderContext ctx : reader.leaves()) {
      ctx.reader().getFieldInfos().forEach(fi -> {
        if (fi.getVectorDimension() > 0 && !names.contains(fi.name)) names.add(fi.name);
      });
    }
    names.sort(Comparator.naturalOrder());
    return names;
  }

  private static void dump(String[] args) throws Exception {
    Path src = Path.of(args[1]);
    Path outDir = Path.of(args[2]);
    int limit = Integer.parseInt(opt(args, "--limit", "-1"));
    int shards = Integer.parseInt(opt(args, "--shards", "8"));
    Files.createDirectories(outDir);

    try (DirectoryReader reader = DirectoryReader.open(FSDirectory.open(src))) {
      List<String> vfields = vectorFields(reader);
      System.out.printf("source: %d docs, %d vector fields%n", reader.numDocs(), vfields.size());
      vfields.forEach(f -> System.out.println("  " + f));

      // One CSV per leaf group. Sharding is what makes this usable as a knob: the production
      // build feeds the indexer one CSV per FHIR package (eight of them), and a single giant
      // CSV would measure a case the build never has.
      List<LeafReaderContext> leaves = reader.leaves();
      int total = limit > 0 ? Math.min(limit, reader.numDocs()) : reader.numDocs();
      int perShard = (total + shards - 1) / shards;
      System.out.printf("writing %d docs into %d shards of ~%d%n", total, shards, perShard);

      AtomicInteger written = new AtomicInteger();
      long t0 = System.nanoTime();
      // Shard by document id range so each writer thread owns a disjoint slice.
      IntStream.range(0, shards).parallel().forEach(shard -> {
        int from = shard * perShard;
        int to = Math.min(total, from + perShard);
        if (from >= to) return;
        Path out = outDir.resolve(String.format(Locale.ROOT, "shard-%02d.csv", shard));
        try (BufferedWriter w = Files.newBufferedWriter(out, StandardCharsets.UTF_8)) {
          w.write(String.join("|", CSV_HEAD));
          for (String f : vfields) { w.write("|"); w.write(f); }
          w.write("\n");
          for (LeafReaderContext ctx : leaves) {
            int base = ctx.docBase, max = base + ctx.reader().maxDoc();
            if (max <= from || base >= to) continue;
            writeLeaf(w, ctx, vfields, Math.max(from, base) - base, Math.min(to, max) - base,
                written);
          }
        } catch (IOException e) {
          throw new RuntimeException("shard " + shard, e);
        }
      });
      System.out.printf("dumped %d rows in %.1f s%n",
          written.get(), (System.nanoTime() - t0) / 1e9);
    }
  }

  private static void writeLeaf(BufferedWriter w, LeafReaderContext ctx, List<String> vfields,
      int from, int to, AtomicInteger written) throws IOException {
    LeafReader lr = ctx.reader();
    StoredFields stored = lr.storedFields();
    // Vector values are an iterator per field, so walk them in lockstep with the doc ids
    // rather than seeking: seeking a KNN field per document is O(n) per call in Lucene 10.
    Map<String, FloatVectorValues> vv = new LinkedHashMap<>();
    Map<String, FloatVectorValues.DocIndexIterator> it = new LinkedHashMap<>();
    for (String f : vfields) {
      FloatVectorValues v = lr.getFloatVectorValues(f);
      if (v != null) { vv.put(f, v); it.put(f, v.iterator()); }
    }
    Map<String, Integer> at = new HashMap<>();
    for (String f : it.keySet()) at.put(f, -1);

    for (int doc = from; doc < to; doc++) {
      var d = stored.document(doc);
      StringBuilder sb = new StringBuilder(256);
      sb.append(csv(d.get("url"))).append('|')          // packageName    (not stored; reuse)
          .append(csv(d.get("version"))).append('|')     // packageVersion
          .append("CodeSystem").append('|')
          .append(csv(d.get("url"))).append('|')
          .append(csv(d.get("version"))).append('|')
          .append(csv(d.get("code"))).append('|')
          .append(csv(d.get("text_raw"))).append('|')
          .append("de").append('|')
          .append("display");
      for (String f : vfields) {
        sb.append('|');
        var iter = it.get(f);
        if (iter != null) {
          int cur = at.get(f);
          while (cur < doc) {
            cur = iter.nextDoc();
            if (cur == FloatVectorValues.DocIndexIterator.NO_MORE_DOCS) break;
          }
          at.put(f, cur);
          if (cur == doc) sb.append(encode(vv.get(f).vectorValue(iter.index())));
        }
      }
      sb.append('\n');
      w.write(sb.toString());
      written.incrementAndGet();
    }
  }

  private static String csv(String s) {
    if (s == null) return "";
    // The interchange format is pipe-separated with opencsv's default quoting. A display
    // containing a pipe or a quote has to survive the round trip, or the rebuilt index quietly
    // holds different text than the source.
    if (s.indexOf('|') < 0 && s.indexOf('"') < 0 && s.indexOf('\n') < 0) return s;
    return '"' + s.replace("\"", "\"\"").replace("\n", " ") + '"';
  }

  /** base64(gzip(npy float32)) -- the exact shape VectorHelper.deriveVector reads. */
  static String encode(float[] v) throws IOException {
    String header = "{'descr': '<f4', 'fortran_order': False, 'shape': (" + v.length + ",), }";
    byte[] head = new byte[128];
    head[0] = (byte) 0x93; head[1] = 'N'; head[2] = 'U'; head[3] = 'M'; head[4] = 'P'; head[5] = 'Y';
    head[6] = 1; head[7] = 0;
    int hlen = 128 - 10;
    head[8] = (byte) (hlen & 0xff); head[9] = (byte) ((hlen >> 8) & 0xff);
    byte[] hb = header.getBytes(StandardCharsets.US_ASCII);
    System.arraycopy(hb, 0, head, 10, hb.length);
    Arrays.fill(head, 10 + hb.length, 127, (byte) ' ');
    head[127] = '\n';

    ByteArrayOutputStream bos = new ByteArrayOutputStream(128 + v.length * 4 + 64);
    try (GZIPOutputStream gz = new GZIPOutputStream(bos, 8192)) {
      gz.write(head);
      byte[] payload = new byte[v.length * 4];
      java.nio.ByteBuffer.wrap(payload).order(java.nio.ByteOrder.LITTLE_ENDIAN)
          .asFloatBuffer().put(v);
      gz.write(payload);
    }
    return Base64.getEncoder().encodeToString(bos.toByteArray());
  }

  // --------------------------------------------------------------- index

  private static void index(String[] args) throws Exception {
    Path csvDir = Path.of(args[1]);
    Path out = Path.of(args[2]);
    if (Files.exists(out)) deleteTree(out);
    Files.createDirectories(out);

    System.out.printf(
        "mode=%s commit=%s buffer=%s parallelism=%s%n",
        System.getProperty("ssb.indexing-mode", "ordered"),
        System.getProperty("ssb.commit-interval", "1000"),
        System.getProperty("ssb.ram-buffer-mb", "16.0"),
        System.getProperty("ssb.indexing-parallelism",
            String.valueOf(Runtime.getRuntime().availableProcessors())));

    long t0 = System.nanoTime();
    LuceneConfig config = new LuceneConfig(out);
    LuceneIndexer indexer = new LuceneIndexer(config, new DocumentFieldMapper());
    indexer.indexPreparedCsvData(csvDir);
    double buffer = indexer.ramBufferSizeMB();
    long tIndexed = System.nanoTime();
    indexer.commit();
    indexer.close();
    long t1 = System.nanoTime();

    try (DirectoryReader r = DirectoryReader.open(FSDirectory.open(out))) {
      System.out.printf(
          "RESULT seconds=%.1f close=%.1f docs=%d segments=%d buffer=%.1f bytes=%d%n",
          (t1 - t0) / 1e9, (t1 - tIndexed) / 1e9, r.numDocs(), r.leaves().size(), buffer,
          dirSize(out));
    }
  }

  // --------------------------------------------------------------- probe

  /**
   * ANN recall@k against an exhaustive scan of the SAME index.
   *
   * <p>That comparison is the one that means something here: it isolates approximation error
   * from every other difference between two indexes. A knob that halves build time and costs
   * two points of this has to be argued for; one that costs none is free.
   */
  private static void probe(String[] args) throws Exception {
    Path idx = Path.of(args[1]);
    String field = args[2];
    int nq = Integer.parseInt(opt(args, "--queries", "500"));
    int k = Integer.parseInt(opt(args, "--k", "10"));
    // The graph walk's beam. Lucene's KnnFloatVectorQuery has no beam of its own: the k it is
    // given IS the candidate queue it walks each segment with, so probing at k=10 measured the
    // graph at a beam of 10. search-service asks for at least 400 (ssb.ann-min-k); a writer
    // setting is priced at the beam the service searches with, not at the depth scored.
    int beam = Math.max(k, Integer.parseInt(opt(args, "--beam", String.valueOf(k))));
    long seed = Long.parseLong(opt(args, "--seed", "42"));

    try (DirectoryReader reader = DirectoryReader.open(FSDirectory.open(idx))) {
      IndexSearcher searcher = new IndexSearcher(reader);
      var leaves = reader.leaves();
      // Queries are index vectors, drawn by CONCEPT CODE rather than by document id.
      //
      // Document id is not a stable name for a document across the builds being compared:
      // ssb.indexing-mode=parallel assigns ids in completion order, so the same seed would
      // ask a parallel-built index a different set of questions than an ordered one, and
      // the recall difference between them would be partly the questions. Codes are the
      // corpus's own identifiers and survive any layout.
      List<String> codes = new ArrayList<>(reader.numDocs());
      Map<String, Integer> docOfCode = new HashMap<>();
      for (LeafReaderContext ctx : leaves) {
        StoredFields stored = ctx.reader().storedFields();
        for (int d = 0; d < ctx.reader().maxDoc(); d++) {
          String code = stored.document(d).get("code");
          if (code != null && docOfCode.putIfAbsent(code, ctx.docBase + d) == null) {
            codes.add(code);
          }
        }
      }
      codes.sort(Comparator.naturalOrder());
      Random rnd = new Random(seed);
      List<float[]> queries = new ArrayList<>(nq);
      for (int i = 0; i < nq; i++) {
        String code = codes.get(rnd.nextInt(codes.size()));
        float[] v = vectorOf(leaves, field, docOfCode.get(code));
        if (v != null) queries.add(v);
      }

      double recall = 0;
      long annNanos = 0, exactNanos = 0;
      for (float[] q : queries) {
        long a0 = System.nanoTime();
        TopDocs ann = searcher.search(new KnnFloatVectorQuery(field, q, beam), k);
        annNanos += System.nanoTime() - a0;

        long e0 = System.nanoTime();
        int[] exact = exactTopK(leaves, field, q, k);
        exactNanos += System.nanoTime() - e0;

        var truth = Arrays.stream(exact).boxed().toList();
        long hit = Arrays.stream(ann.scoreDocs).map(sd -> sd.doc).filter(truth::contains).count();
        recall += (double) hit / k;
      }
      int m = queries.size();
      System.out.printf(
          "PROBE field=%s queries=%d k=%d beam=%d recall@%d=%.4f ann_ms=%.2f exact_ms=%.2f%n",
          field, m, k, beam, k, recall / m, annNanos / 1e6 / m, exactNanos / 1e6 / m);
    }
  }

  private static float[] vectorOf(List<LeafReaderContext> leaves, String field, int doc)
      throws IOException {
    for (LeafReaderContext ctx : leaves) {
      if (doc < ctx.docBase || doc >= ctx.docBase + ctx.reader().maxDoc()) continue;
      FloatVectorValues v = ctx.reader().getFloatVectorValues(field);
      if (v == null) return null;
      var it = v.iterator();
      int target = doc - ctx.docBase;
      for (int d = it.nextDoc(); d != FloatVectorValues.DocIndexIterator.NO_MORE_DOCS;
          d = it.nextDoc()) {
        if (d == target) return v.vectorValue(it.index()).clone();
        if (d > target) return null;
      }
      return null;
    }
    return null;
  }

  /** Brute-force cosine top-k over every vector, as global doc ids. */
  private static int[] exactTopK(List<LeafReaderContext> leaves, String field, float[] q, int k)
      throws IOException {
    float[] best = new float[k];
    int[] bestDoc = new int[k];
    Arrays.fill(best, -Float.MAX_VALUE);
    Arrays.fill(bestDoc, -1);
    for (LeafReaderContext ctx : leaves) {
      FloatVectorValues v = ctx.reader().getFloatVectorValues(field);
      if (v == null) continue;
      var it = v.iterator();
      for (int d = it.nextDoc(); d != FloatVectorValues.DocIndexIterator.NO_MORE_DOCS;
          d = it.nextDoc()) {
        float[] u = v.vectorValue(it.index());
        float dot = 0, nu = 0, nq = 0;
        for (int i = 0; i < q.length; i++) { dot += u[i] * q[i]; nu += u[i] * u[i]; nq += q[i] * q[i]; }
        float score = dot / (float) (Math.sqrt(nu) * Math.sqrt(nq) + 1e-12);
        if (score > best[k - 1]) {
          int p = k - 1;
          while (p > 0 && best[p - 1] < score) { best[p] = best[p - 1]; bestDoc[p] = bestDoc[p - 1]; p--; }
          best[p] = score; bestDoc[p] = ctx.docBase + d;
        }
      }
    }
    return bestDoc;
  }

  // --------------------------------------------------------------- stats

  private static void stats(String[] args) throws Exception {
    try (DirectoryReader r = DirectoryReader.open(FSDirectory.open(Path.of(args[1])))) {
      System.out.printf("docs=%d segments=%d bytes=%d%n",
          r.numDocs(), r.leaves().size(), dirSize(Path.of(args[1])));
      for (String f : vectorFields(r)) System.out.println("  vector field: " + f);
    }
  }

  private static long dirSize(Path p) throws IOException {
    try (var s = Files.walk(p)) {
      return s.filter(Files::isRegularFile).mapToLong(f -> {
        try { return Files.size(f); } catch (IOException e) { return 0; }
      }).sum();
    }
  }

  private static void deleteTree(Path p) throws IOException {
    try (var s = Files.walk(p)) {
      s.sorted(Comparator.reverseOrder()).forEach(f -> {
        try { Files.delete(f); } catch (IOException ignored) { }
      });
    }
  }

  private IndexLab() {}
}
