package de.conradklaus.semanticsearch.repository.service;

import de.conradklaus.semanticsearch.SsbConfiguration;
import de.conradklaus.semanticsearch.api.SystemFilter;
import de.conradklaus.semanticsearch.clients.embedclient.EmbedAndRerankClient;
import de.conradklaus.semanticsearch.clients.embedclient.EmbeddingVersionChecker;
import de.conradklaus.semanticsearch.model.rest.MatchCandidate;
import de.conradklaus.semanticsearch.model.rest.SearchMode;
import de.conradklaus.semanticsearch.model.rest.SearchResponse;
import de.conradklaus.semanticsearch.repository.config.LuceneConfig;
import de.conradklaus.semanticsearch.repository.model.ConceptField;
import de.conradklaus.semanticsearch.repository.query.ConceptQueryBuilder;
import java.io.IOException;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Collection;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import lombok.extern.slf4j.Slf4j;
import org.apache.lucene.document.Document;
import org.apache.lucene.index.DirectoryReader;
import org.apache.lucene.index.IndexNotFoundException;
import org.apache.lucene.index.IndexReader;
import org.apache.lucene.queryparser.classic.ParseException;
import org.apache.lucene.search.*;
import org.apache.lucene.store.Directory;
import org.apache.lucene.store.FilterDirectory;
import org.apache.lucene.store.FilterIndexInput;
import org.apache.lucene.store.IOContext;
import org.apache.lucene.store.IndexInput;
import org.apache.lucene.store.ReadAdvice;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.stereotype.Repository;

@Repository
@Slf4j
public class ConceptRepository {

  private final SsbConfiguration properties;

  private final LuceneConfig config;
  private final ConceptQueryBuilder queryBuilder;
  private IndexReader reader;
  private IndexSearcher searcher;

  private EmbedAndRerankClient embeddingGenerationClient;

  // ================================================================================================

  /**
   * The vector files read with the kernel's readahead on. Lucene opens every .vec file RANDOM
   * (madvise MADV_RANDOM: no readahead), which suits a graph search touching a few hundred vectors
   * and is ruinous for a scan that reads one front to back: each page not in the cache is then one
   * read of 4 KiB. On the cluster's volume that is ~0.35 ms a page -- an exhaustive scan of one
   * 2.2 GB field took 187 s cold on stage (530k major faults, 2026-11-12), and the cache cannot be
   * counted on: the vectors (15.5 GB) are larger than what the pod caches, and a shared node
   * reclaims it anyway. NORMAL is the kernel's default readahead, not SEQUENTIAL, which would
   * also drop pages behind the read.
   *
   * <p>A small segment is one compound file (.cfs), and its .vec is a slice of it: the compound
   * reader opens the .cfs through here, then slices each file out with the advice it was asked
   * for. So the .cfs handle turns RANDOM into NORMAL for a .vec slice too. The slice it returns is
   * the directory's own input (MMap's), so the vector scorer's direct path is untouched. Measured
   * locally (dbbaef96, whole index evicted): one cold scan read 0.8 GB of its vectors from .cfs
   * files.
   */
  static Directory withReadahead(Directory index) {
    return new FilterDirectory(index) {
      @Override
      public IndexInput openInput(String name, IOContext context) throws IOException {
        if (isVectors(name) && context.readAdvice() == ReadAdvice.RANDOM) {
          context = context.withReadAdvice(ReadAdvice.NORMAL);
        }
        IndexInput input = in.openInput(name, context);
        return name.endsWith(".cfs") ? new VectorSlicesReadahead(input) : input;
      }
    };
  }

  private static boolean isVectors(String name) {
    return name.endsWith(".vec");
  }

  /** A compound file whose .vec slices are read with readahead (see withReadahead). */
  private static final class VectorSlicesReadahead extends FilterIndexInput {
    VectorSlicesReadahead(IndexInput in) {
      super("readahead(" + in + ")", in);
    }

    @Override
    public IndexInput slice(String description, long offset, long length, ReadAdvice advice)
        throws IOException {
      if (isVectors(description) && advice == ReadAdvice.RANDOM) {
        advice = ReadAdvice.NORMAL;
      }
      return in.slice(description, offset, length, advice);
    }

    @Override
    public IndexInput clone() {
      return new VectorSlicesReadahead(in.clone());
    }
  }

  @Autowired
  public ConceptRepository(SsbConfiguration properties) throws IOException {

    log.info("Initialize Search Index");

    this.properties = properties;
    this.config = new LuceneConfig(Paths.get(properties.getWorkingDir()).resolve("index"));
    this.queryBuilder = new ConceptQueryBuilder(config.getAnalyzer());

    try {
      this.reader = DirectoryReader.open(withReadahead(config.getIndex()));
    } catch (IndexNotFoundException e) {
      log.error("Index not found at: {}", config.getIndexPath());
      log.error("Please build the index first using IndexBuilder.buildLuceneIndexIfNeeded()");
      throw new RuntimeException("Lucene index not found. Please build the index first.", e);
    }
    this.searcher = new IndexSearcher(reader);

    if (!hasConcepts()) {
      log.error("Index exists but contains no documents.");
      log.error("Please build the index using IndexBuilder.buildLuceneIndexIfNeeded()");
      throw new RuntimeException("Lucene index is empty. Please build the index first.");
    }

    this.embeddingGenerationClient =
        new EmbedAndRerankClient(
            properties.getEmbedGenerationUrl(), properties.getEmbedHttpVersion());

    // Compare embedding fingerprints between index and rerank-service
    EmbeddingVersionChecker.check(
        Paths.get(properties.getWorkingDir()), this.embeddingGenerationClient);
  }

  // ================================================================================================

  /**
   * The embed/rerank client this repository already opened. Shared rather than duplicated so the
   * fingerprint the registry's guard compares against is the one this index was checked with.
   */
  public EmbedAndRerankClient embedClient() {
    return embeddingGenerationClient;
  }

  public void close() throws IOException {
    if (reader != null) {
      reader.close();
    }
  }

  public boolean hasConcepts() {
    return reader.numDocs() > 0;
  }

  // ================================================================================================
  // Index-Metadaten (für /index-info und Benchmark-Provenienz)
  // ================================================================================================

  /**
   * What the open index holds right now: its document and segment counts, counted from the reader
   * on every call and never read from metadata. A segment count is derived data: it can be
   * recomputed at any time, and anything stored that can be recomputed is a claim that can quietly
   * stop being true.
   *
   * <p>Local and cheap, and nothing else: it used to be {@code indexInfo()}, which also asked the
   * embed service for its {@code /version}. On this deployment that call goes through slurm-proxy,
   * which holds a request for as long as the GPU job restarts, so /api/v1/index/identity -- "safe
   * to poll, wakes nothing" -- took 25 s on int during a restart (2026-10-19) and the frontend
   * reported the search service as not answering. Neither caller used the answer.
   */
  public java.util.Map<String, Object> liveCounts() {
    java.util.Map<String, Object> counts = new java.util.LinkedHashMap<>();
    counts.put("num_docs", reader.numDocs());
    counts.put("segments", reader.leaves().size());
    return counts;
  }

  // ================================================================================================
  // Operationen auf dem Index, die Suchanfragen durchführen
  // ================================================================================================

  /**
   * The engine-level search. Which modes run is decided by the caller; the API layer above
   * translates a named retriever into exactly one of them.
   *
   * @param systemFilters optional CodeSystem filters, each with an optional version (null or empty
   *     means every document)
   * @param queryText the search text
   * @param precomputedVector query vector for the semantic modes when the caller already has one
   *     (a batch embeds every term in ONE /embed/batch call, with the model the vector field
   *     was built with). Required for the semantic modes: this layer does not know which model
   *     a field belongs to, so it cannot embed on its own.
   * @param modes which search modes to run; responses come back in this order
   * @param limit how many CONCEPTS the result should hold per mode
   * @param designationOverfetch factor to over-fetch by before concept grouping. The index holds
   *     one document per designation rather than per concept, so fetching `limit` documents
   *     usually groups to fewer than `limit` concepts. Over-fetching by this factor and cutting
   *     back after grouping is what lets `limit` count concepts; 1 disables it.
   */
  public List<SearchResponse> searchModes(
      Collection<SystemFilter> systemFilters,
      String queryText,
      float[] precomputedVector,
      List<SearchMode> modes,
      int limit,
      int designationOverfetch)
      throws ParseException, IOException {
    return searchModes(
        systemFilters,
        queryText,
        precomputedVector,
        modes,
        limit,
        designationOverfetch,
        ConceptField.EMBEDDING.getFieldName());
  }

  /**
   * As above, against a chosen vector field. A multi-model index (lucene-index-builder,
   * --extra-models / --variants) carries "embedding.&lt;model&gt;.&lt;variant&gt;" fields next to
   * the default "embedding", and this argument selects which one the semantic modes run against.
   *
   * <p>Nothing here checks that the field and the query vector come from the same model — that
   * pairing is decided one layer up, where a named retriever binds the two together and the
   * registry refuses combinations the embed service cannot serve correctly. This method is not
   * reachable from a request except through that resolution.
   *
   * <p>An unknown field throws immediately, listing the fields that do exist: a silent empty
   * result would read as "the model found nothing".
   */
  public List<SearchResponse> searchModes(
      Collection<SystemFilter> systemFilters,
      String queryText,
      float[] precomputedVector,
      List<SearchMode> modes,
      int limit,
      int designationOverfetch,
      String vectorField)
      throws ParseException, IOException {
    return searchModes(
        systemFilters,
        queryText,
        precomputedVector,
        modes,
        limit,
        designationOverfetch,
        vectorField,
        java.util.Set.of());
  }

  /**
   * As above, leaving out the query's own designation: a document whose text IS the query and
   * whose code is one of {@code ownCodes} (SearchRequest.leave_one_out). Left out BEFORE the
   * documents are collapsed to concepts -- the collapse keeps each concept's best document, so
   * dropping that concept's hit afterwards would drop the concept, not the document, even when
   * another of its designations ranks it. One more document per own code is fetched, so the depth
   * asked for is still reached.
   */
  public List<SearchResponse> searchModes(
      Collection<SystemFilter> systemFilters,
      String queryText,
      float[] precomputedVector,
      List<SearchMode> modes,
      int limit,
      int designationOverfetch,
      String vectorField,
      java.util.Set<String> ownCodes)
      throws ParseException, IOException {
    return searchModes(
        systemFilters,
        queryText,
        precomputedVector,
        modes,
        limit,
        designationOverfetch,
        vectorField,
        ownCodes,
        List.of(ConceptField.DEFAULT_LANGUAGE));
  }

  /**
   * As above, in the designations of {@code languages} -- "de", "en", or both.
   *
   * <p>A vector search is one search of one field, whatever the languages: every language's
   * vectors are in embedding.&lt;model&gt;.&lt;variant&gt; (core-lib, since 2026-11-04), one HNSW graph,
   * and a request for some of the index's languages filters on {@code lang}; a request for all of
   * them filters on nothing. Measured before the fields were merged (2026-11-03, index ba556a18's
   * own vectors, all 20 sweep splits): nDCG@10 the same to four decimals as one graph per
   * language, the worst metric 0.0023 apart against 0.0034 between two builds of the split
   * fields; an unfiltered German visitor query 23 -&gt; 30 ms.
   *
   * <p>A lexical search is a set of fields, not a filter (core-lib ConceptField.inLanguage):
   * German searches text_word@de, English text_word@en, each against its own language's BM25
   * statistics. Several languages run one search each, at the full depth, and are merged per
   * concept: a concept keeps its best-scoring designation of any language, which is the concept
   * grouping applied across languages. BM25 scores of two fields are not strictly (each has its own IDF), and they are merged raw
   * all the same, because nothing else measured better (2026-10-25, snomed-de and snomed-en,
   * 5,000 paired queries each, nDCG@10 against this raw max): statistics shared by both
   * languages -- exactly one multilingual field -- -0.003 and -0.010 German, +0.002 and -0.002
   * English; per-language z-scores -0.007 to -0.077; scores over their query's IDF bound
   * -0.000 to -0.126; reciprocal rank fusion (k = 60) -0.047 to -0.307. One analyzer and one
   * BM25 on both sides keep the scales close; what normalisation does is force the languages
   * level, and a language without the query's words is then promoted.
   */
  public List<SearchResponse> searchModes(
      Collection<SystemFilter> systemFilters,
      String queryText,
      float[] precomputedVector,
      List<SearchMode> modes,
      int limit,
      int designationOverfetch,
      String vectorField,
      java.util.Set<String> ownCodes,
      Collection<String> languages)
      throws ParseException, IOException {

    if (languages == null || languages.isEmpty()) {
      languages = List.of(ConceptField.DEFAULT_LANGUAGE);
    }
    boolean needsVector =
        modes.contains(SearchMode.SEMANTIC) || modes.contains(SearchMode.SEMANTIC_EXACT);
    java.util.SortedSet<String> held = languages();
    if (needsVector) {
      if (!vectorFieldExists(vectorField)) {
        throw new IllegalArgumentException(
            "unknown vector field '" + vectorField + "'; index has: " + listVectorFields());
      }
      for (String language : languages) {
        if (!held.contains(language)) {
          throw new IllegalArgumentException(
              "the index has no '" + language + "' documents for '" + vectorField
                  + "'; languages: " + held);
        }
      }
    }

    Query urlFilterQuery = queryBuilder.buildSystemFilterQuery(systemFilters);
    Query vectorFilter = and(urlFilterQuery, languageFilter(languages, held));
    int fetchLimit = Math.max(1, limit * Math.max(1, designationOverfetch)) + ownCodes.size();
    Exclusion leftOut = new Exclusion(queryText, ownCodes);

    float[] queryVector = precomputedVector;
    if (queryVector == null
        && (modes.contains(SearchMode.SEMANTIC) || modes.contains(SearchMode.SEMANTIC_EXACT))) {
      throw new IllegalArgumentException(
          "a vector search needs the query's vector, embedded with the model of '"
              + vectorField + "'");
    }

    List<SearchResponse> resultList = new ArrayList<>();
    for (SearchMode mode : modes) {
      SearchResponse response;
      if (mode == SearchMode.SEMANTIC || mode == SearchMode.SEMANTIC_EXACT) {
        response =
            searchVectors(mode, queryVector, vectorField, vectorFilter, fetchLimit, leftOut);
      } else {
        List<SearchResponse> perLanguage = new ArrayList<>(languages.size());
        for (String language : languages) {
          perLanguage.add(
              searchLexical(mode, language, queryText, urlFilterQuery, fetchLimit, leftOut));
        }
        response =
            perLanguage.size() == 1 ? perLanguage.get(0) : mergeByConcept(mode, perLanguage);
      }
      // Nach der Gruppierung auf die angefragte Konzeptzahl zurückschneiden (bei
      // designationOverfetch == 1 ein No-Op, das Grouping liefert dann höchstens limit).
      if (response.getMatches() != null && response.getMatches().size() > limit) {
        response.setMatches(new ArrayList<>(response.getMatches().subList(0, limit)));
      }
      resultList.add(response);
    }
    return resultList;
  }

  /**
   * The filter that keeps a vector search to {@code languages}: none when they are every
   * language the index holds ({@code held}), so a search of all of them walks the graph
   * unfiltered.
   */
  public static Query languageFilter(
      Collection<String> languages, java.util.Set<String> held) {
    if (languages.containsAll(held)) {
      return null;
    }
    BooleanQuery.Builder any = new BooleanQuery.Builder();
    for (String language : new java.util.TreeSet<>(languages)) {
      any.add(
          new TermQuery(new org.apache.lucene.index.Term(ConceptField.LANG.getFieldName(), language)),
          BooleanClause.Occur.SHOULD);
    }
    return any.build();
  }

  /** Both filters; either may be null or match everything. */
  private static Query and(Query a, Query b) {
    if (b == null) {
      return a;
    }
    if (a == null || a instanceof org.apache.lucene.search.MatchAllDocsQuery) {
      return b;
    }
    return new BooleanQuery.Builder()
        .add(a, BooleanClause.Occur.FILTER)
        .add(b, BooleanClause.Occur.FILTER)
        .build();
  }

  /** A vector mode: one search of the field every language shares, under {@code filter}. */
  private SearchResponse searchVectors(
      SearchMode mode,
      float[] queryVector,
      String vectorField,
      Query filter,
      int fetchLimit,
      Exclusion leftOut)
      throws ParseException, IOException {
    return searchOne(mode, null, null, queryVector, vectorField, filter, fetchLimit, leftOut);
  }

  /** A lexical mode in one language's fields. */
  private SearchResponse searchLexical(
      SearchMode mode,
      String language,
      String queryText,
      Query urlFilterQuery,
      int fetchLimit,
      Exclusion leftOut)
      throws ParseException, IOException {
    return searchOne(mode, language, queryText, null, null, urlFilterQuery, fetchLimit, leftOut);
  }

  private SearchResponse searchOne(
      SearchMode mode,
      String language,
      String queryText,
      float[] queryVector,
      String vectorField,
      Query urlFilterQuery,
      int fetchLimit,
      Exclusion leftOut)
      throws ParseException, IOException {
    return switch (mode) {
            case SEMANTIC -> {
              // The query's k is the graph walk's beam, and fetchLimit (limit x 4) was it: a
              // search for 10 concepts walked every segment with a queue of 40 and lost
              // recall@10 of 0.019 against an exhaustive scan -- see SsbConfiguration.annMinK
              // and annBeamFactor for the measurements. The graph is asked for the floor or
              // annBeamFactor times the depth, whichever is more; the caller still gets
              // fetchLimit of them.
              int k =
                  Math.max(
                      fetchLimit,
                      Math.max(
                          properties.getAnnMinK(),
                          (int)
                              Math.min(
                                  Integer.MAX_VALUE,
                                  (long) fetchLimit * properties.getAnnBeamFactor())));
              Query query =
                  queryBuilder.buildEmbeddingQuery(vectorField, queryVector, urlFilterQuery, k);
              yield processQuery(query, SearchMode.SEMANTIC, fetchLimit, leftOut);
            }
            case SEMANTIC_EXACT -> {
              TopDocs hits =
                  exhaustiveVectorSearch(vectorField, queryVector, urlFilterQuery, fetchLimit);
              yield extractSearchResults(hits, SearchMode.SEMANTIC_EXACT, leftOut);
            }
            case BM25_WORD, BM25_GRAM3_WB -> {
              Query query =
                  new BooleanQuery.Builder()
                      .add(
                          queryBuilder.buildAnyTermQuery(
                              lexicalChainField(mode).getFieldName(language), queryText),
                          BooleanClause.Occur.SHOULD)
                      .add(urlFilterQuery, BooleanClause.Occur.FILTER)
                      .build();
              yield extractSearchResults(
                  searcher.search(query, fetchLimit), mode, leftOut);
            }
          };
  }

  /**
   * Several languages' results as one list: concepts by their best score in any language, the
   * designation that scored it kept with its language. Stable, so an equal score keeps the order
   * of {@code perLanguage} (the request's language order).
   */
  private static SearchResponse mergeByConcept(SearchMode mode, List<SearchResponse> perLanguage) {
    java.util.Map<String, MatchCandidate> best = new java.util.LinkedHashMap<>();
    for (SearchResponse response : perLanguage) {
      if (response.getMatches() == null) {
        continue;
      }
      for (MatchCandidate match : response.getMatches()) {
        String key = match.getSystem() + "|" + match.getVersion() + "#" + match.getCode();
        MatchCandidate kept = best.get(key);
        if (kept == null || match.getScore() > kept.getScore()) {
          best.put(key, match);
        }
      }
    }
    List<MatchCandidate> merged = new ArrayList<>(best.values());
    merged.sort((m1, m2) -> Float.compare(m2.getScore(), m1.getScore()));
    return SearchResponse.builder().searchMode(mode).matches(merged).build();
  }

  /** Documents per language in the whole index. */
  public java.util.Map<String, Integer> languageCounts() {
    return languageCounts(new org.apache.lucene.search.MatchAllDocsQuery());
  }

  /** Documents per language among those {@code scope} matches; all German before the field. */
  java.util.Map<String, Integer> languageCounts(Query scope) {
    java.util.Map<String, Integer> counts = new java.util.LinkedHashMap<>();
    try {
      java.util.SortedSet<String> held = termValues(ConceptField.LANG.getFieldName());
      if (held.isEmpty()) {
        counts.put(ConceptField.DEFAULT_LANGUAGE, searcher.count(scope));
        return counts;
      }
      for (String language : held) {
        int n =
            searcher.count(
                new BooleanQuery.Builder()
                    .add(scope, BooleanClause.Occur.FILTER)
                    .add(
                        new TermQuery(
                            new org.apache.lucene.index.Term(
                                ConceptField.LANG.getFieldName(), language)),
                        BooleanClause.Occur.FILTER)
                    .build());
        if (n > 0) {
          counts.put(language, n);
        }
      }
    } catch (IOException e) {
      log.warn("Failed to count documents per language: {}", e.getMessage());
    }
    return counts;
  }

  /** The languages the index holds documents in, from the stored {@code lang} field. */
  public java.util.SortedSet<String> languages() {
    try {
      java.util.SortedSet<String> found = termValues(ConceptField.LANG.getFieldName());
      // An index from before the field: every document German.
      return found.isEmpty()
          ? new java.util.TreeSet<>(List.of(ConceptField.DEFAULT_LANGUAGE))
          : found;
    } catch (IOException e) {
      log.warn("Failed to read the index's languages: {}", e.getMessage());
      return new java.util.TreeSet<>(List.of(ConceptField.DEFAULT_LANGUAGE));
    }
  }

  /**
   * The parsed index-metadata.json of the loaded index; empty when the file is absent.
   *
   * <p>Read from the file, once, and never asking the embed service for anything: this one is called while the catalog is being
   * rebuilt under its lock. int, 2026-09-16: during a GPU job restart the proxy holds every
   * request until the new job is ready, so a catalog rebuild triggered by the old job's socket
   * closing held the registry's monitor for the whole restart, and every frame the new job
   * pushed queued behind it -- the catalog said "the GPU job is loading" until the moment the
   * job served, three int gates in a row. The metadata is a property of the index on disk; it
   * does not change while the process lives.
   */
  @SuppressWarnings("unchecked")
  public java.util.Map<String, Object> indexMetadata() {
    java.util.Map<String, Object> cached = indexMetadataCache;
    if (cached != null) {
      return cached;
    }
    java.util.Map<String, Object> read = java.util.Map.of();
    java.nio.file.Path metadataFile =
        Paths.get(properties.getWorkingDir()).resolve("index-metadata.json");
    if (java.nio.file.Files.exists(metadataFile)) {
      try {
        Object parsed =
            new com.fasterxml.jackson.databind.ObjectMapper()
                .readValue(java.nio.file.Files.readString(metadataFile), java.util.Map.class);
        if (parsed instanceof java.util.Map) {
          read = java.util.Collections.unmodifiableMap((java.util.Map<String, Object>) parsed);
        }
      } catch (IOException e) {
        log.warn("Failed to read {}: {}", metadataFile, e.getMessage());
      }
    }
    indexMetadataCache = read;
    return read;
  }

  private volatile java.util.Map<String, Object> indexMetadataCache;

  /**
   * Which (CodeSystem, version) pairs the index actually holds, with their document counts.
   *
   * <p>This is what makes the version filter usable without guessing: an index carries ICD-10-GM
   * across several years, a pinned LOINC release and a SNOMED edition side by side, and until now
   * there was no way to find out which. Systems and versions are a handful of terms each, so the
   * cross product is cheap.
   */
  public List<java.util.Map<String, Object>> systemVersions() {
    List<java.util.Map<String, Object>> out = new ArrayList<>();
    try {
      java.util.SortedSet<String> urls = termValues(ConceptField.URL.getFieldName());
      java.util.SortedSet<String> versions = termValues(ConceptField.VERSION.getFieldName());
      for (String url : urls) {
        for (String version : versions) {
          Query both =
              new BooleanQuery.Builder()
                  .add(
                      new TermQuery(
                          new org.apache.lucene.index.Term(
                              ConceptField.URL.getFieldName(), url)),
                      BooleanClause.Occur.MUST)
                  .add(
                      new TermQuery(
                          new org.apache.lucene.index.Term(
                              ConceptField.VERSION.getFieldName(), version)),
                      BooleanClause.Occur.MUST)
                  .build();
          int count = searcher.count(both);
          if (count > 0) {
            java.util.Map<String, Object> entry = new java.util.LinkedHashMap<>();
            entry.put("system", url);
            entry.put("version", version);
            entry.put("canonical", url + "|" + version);
            entry.put("documents", count);
            entry.put("languages", languageCounts(both));
            out.add(entry);
          }
        }
      }
    } catch (IOException e) {
      log.warn("Failed to enumerate system/version pairs: {}", e.getMessage());
    }
    return out;
  }

  /** Every term value of a keyword field, across all segments. */
  private java.util.SortedSet<String> termValues(String field) throws IOException {
    java.util.SortedSet<String> values = new java.util.TreeSet<>();
    for (org.apache.lucene.index.LeafReaderContext ctx : reader.leaves()) {
      org.apache.lucene.index.Terms terms = ctx.reader().terms(field);
      if (terms == null) {
        continue;
      }
      org.apache.lucene.index.TermsEnum it = terms.iterator();
      for (org.apache.lucene.util.BytesRef term = it.next();
          term != null;
          term = it.next()) {
        values.add(term.utf8ToString());
      }
    }
    return values;
  }

  /** The index field a lexical-chain mode searches (core-lib LexicalChainAnalyzer). */
  public static ConceptField lexicalChainField(SearchMode mode) {
    return switch (mode) {
      case BM25_WORD -> ConceptField.TEXT_WORD;
      case BM25_GRAM3_WB -> ConceptField.TEXT_GRAM3_WB;
      default -> throw new IllegalArgumentException(mode + " is not a lexical-chain mode");
    };
  }

  /** Is there an indexed (searchable) text field of this name in at least one segment? */
  public boolean textFieldExists(String field) {
    for (org.apache.lucene.index.LeafReaderContext ctx : reader.leaves()) {
      org.apache.lucene.index.FieldInfo fi = ctx.reader().getFieldInfos().fieldInfo(field);
      if (fi != null && fi.getIndexOptions() != org.apache.lucene.index.IndexOptions.NONE) {
        return true;
      }
    }
    return false;
  }

  /** Existiert ein Vektorfeld dieses Namens in mindestens einem Segment? */
  private boolean vectorFieldExists(String field) {
    for (org.apache.lucene.index.LeafReaderContext ctx : reader.leaves()) {
      org.apache.lucene.index.FieldInfo fi = ctx.reader().getFieldInfos().fieldInfo(field);
      if (fi != null && fi.getVectorDimension() > 0) {
        return true;
      }
    }
    return false;
  }

  /**
   * The dimension Lucene reports for a vector field, or -1 if there is no such field.
   *
   * <p>Compared against the dimension the build recorded, so a field whose bytes were
   * misinterpreted on the way in cannot be offered as a working retriever.
   */
  public int vectorFieldDimension(String field) {
    for (org.apache.lucene.index.LeafReaderContext ctx : reader.leaves()) {
      org.apache.lucene.index.FieldInfo fi = ctx.reader().getFieldInfos().fieldInfo(field);
      if (fi != null && fi.getVectorDimension() > 0) {
        return fi.getVectorDimension();
      }
    }
    return -1;
  }

  /** Alle Vektorfeld-Namen des Index (für Fehlermeldungen und /index-info). */
  public java.util.SortedSet<String> listVectorFields() {
    java.util.SortedSet<String> fields = new java.util.TreeSet<>();
    for (org.apache.lucene.index.LeafReaderContext ctx : reader.leaves()) {
      for (org.apache.lucene.index.FieldInfo fi : ctx.reader().getFieldInfos()) {
        if (fi.getVectorDimension() > 0) {
          fields.add(fi.name);
        }
      }
    }
    return fields;
  }

  /**
   * Brute-Force-Vektorsuche: vergleicht den Query-Vektor mit JEDEM Dokumentvektor, statt den
   * HNSW-Graphen zu fragen. Gleiche Embeddings, gleiche Similarity-Funktion (aus den FieldInfos
   * des Index gelesen) wie die KnnFloatVectorQuery — die Differenz zwischen beiden Modi auf
   * identischen Anfragen ist exakt der Recall-Verlust der ANN-Näherung. Bei ~10^5 Dokumenten ist
   * der volle Scan billig; als obere Schranke für Modellqualität ist er die Referenz, gegen die
   * der KNN-Modus gemessen wird.
   */
  private TopDocs exhaustiveVectorSearch(
      String field, float[] queryVector, Query filterQuery, int k) throws IOException {

    Weight filterWeight = null;
    if (filterQuery != null && !(filterQuery instanceof MatchAllDocsQuery)) {
      filterWeight =
          searcher.createWeight(
              searcher.rewrite(filterQuery), ScoreMode.COMPLETE_NO_SCORES, 1f);
    }

    // Min-Heap der Größe k: Wurzel = schlechtester gehaltener Treffer. Bei Score-Gleichstand
    // fliegt die höhere Doc-ID zuerst raus — deterministisch und konsistent mit Lucene.
    java.util.PriorityQueue<ScoreDoc> heap =
        new java.util.PriorityQueue<>(
            (a, b) ->
                a.score != b.score
                    ? Float.compare(a.score, b.score)
                    : Integer.compare(b.doc, a.doc));

    for (org.apache.lucene.index.LeafReaderContext ctx : reader.leaves()) {
      org.apache.lucene.index.FloatVectorValues vectors =
          ctx.reader().getFloatVectorValues(field);
      if (vectors == null) {
        continue;
      }
      org.apache.lucene.index.VectorSimilarityFunction similarity =
          ctx.reader().getFieldInfos().fieldInfo(field).getVectorSimilarityFunction();
      org.apache.lucene.util.Bits liveDocs = ctx.reader().getLiveDocs();

      org.apache.lucene.util.BitSet accepted = null;
      if (filterWeight != null) {
        Scorer scorer = filterWeight.scorer(ctx);
        if (scorer == null) {
          continue; // kein Dokument dieses Segments passiert den Filter
        }
        accepted =
            org.apache.lucene.util.BitSet.of(scorer.iterator(), ctx.reader().maxDoc());
      }

      org.apache.lucene.index.KnnVectorValues.DocIndexIterator it = vectors.iterator();
      for (int doc = it.nextDoc();
          doc != org.apache.lucene.search.DocIdSetIterator.NO_MORE_DOCS;
          doc = it.nextDoc()) {
        if (liveDocs != null && !liveDocs.get(doc)) {
          continue;
        }
        if (accepted != null && !accepted.get(doc)) {
          continue;
        }
        float score = similarity.compare(queryVector, vectors.vectorValue(it.index()));
        int globalDoc = ctx.docBase + doc;
        if (heap.size() < k) {
          heap.add(new ScoreDoc(globalDoc, score));
        } else {
          ScoreDoc worst = heap.peek();
          if (score > worst.score || (score == worst.score && globalDoc < worst.doc)) {
            heap.poll();
            heap.add(new ScoreDoc(globalDoc, score));
          }
        }
      }
    }

    ScoreDoc[] scoreDocs = heap.toArray(new ScoreDoc[0]);
    java.util.Arrays.sort(
        scoreDocs,
        (a, b) ->
            a.score != b.score ? Float.compare(b.score, a.score) : Integer.compare(a.doc, b.doc));
    return new TopDocs(
        new TotalHits(scoreDocs.length, TotalHits.Relation.EQUAL_TO), scoreDocs);
  }

  /**
   * How well the ANN graph of {@code field} reproduces an exhaustive scan of the same vectors,
   * measured on this index, now, with no embed service: the queries are {@code queries} of the
   * index's own vectors, drawn with {@code seed}, each searched both ways and compared on the top
   * {@code top}.
   *
   * <p>This is the test that {@code <model>_exact} retrievers used to be the only way to run, and
   * it needs nothing but the index: an exhaustive scan is a way of reading the vectors, not
   * something an index has to contain. It exists so that "ANN performs as well as exhaustive" is
   * a number a deployment can be asked for and a gate can assert -- through the benchmark it was
   * not measurable at all: every benchmark query carries a system filter, and a filtered vector
   * search is scanned exhaustively, so the {@code _exact} rows were copies of their ANN twins.
   *
   * <p>Three recalls, because they answer different questions:
   *
   * <ul>
   *   <li>{@code recall_docs}: of the top documents, how many the graph returned. Ties within
   *       {@code 1e-5} of the last score count as the truth (a terminology corpus is full of
   *       near-identical strings, and which of two 0.99999 neighbours comes first is float noise).
   *   <li>{@code recall_vectors}: the same with bit-identical vectors collapsed. The corpus holds
   *       the same display in several terminologies, and the bare variant embeds the display
   *       alone, so 10.3% of documents share a vector with another; HNSW's diversity heuristic
   *       refuses links between identical points, and the graph reaches one copy but not its
   *       siblings. The gap between this and {@code recall_docs} is that effect, and nothing a
   *       wider beam fixes -- at k=1000, 132 of 161 remaining misses on the 2026-08-31 index were
   *       twins of a document that was returned. The fix for that is upstream: one document per
   *       distinct vector at index time, or a graph that dedups.
   *   <li>{@code top1_agreement}: whether the best-scoring vector is the same one.
   * </ul>
   */
  public Map<String, Object> annRecall(String field, int queries, int k, int top, long seed)
      throws IOException {
    return annRecall(field, queries, k, top, seed, null, null);
  }

  /**
   * As above, under a system filter: both the graph search and the scan are restricted to the
   * documents of {@code systems}, and the queries are drawn from them. This is the case the
   * filtered-to-exhaustive substitution (SearchService.effectiveMode) existed for; measuring it
   * here is what let the substitution be switched off.
   */
  public Map<String, Object> annRecall(
      String field, int queries, int k, int top, long seed, Collection<SystemFilter> systems)
      throws IOException {
    return annRecall(field, queries, k, top, seed, systems, null);
  }

  /**
   * As above, in the designations of {@code languages} as well (null or empty: every language,
   * the graph unfiltered) -- the filter a search in one language walks the shared graph with.
   */
  public Map<String, Object> annRecall(
      String field,
      int queries,
      int k,
      int top,
      long seed,
      Collection<SystemFilter> systems,
      Collection<String> languages)
      throws IOException {
    if (!vectorFieldExists(field)) {
      throw new IllegalArgumentException(
          "unknown vector field '" + field + "'; index has: " + listVectorFields());
    }
    java.util.SortedSet<String> held = languages();
    if (languages != null) {
      for (String language : languages) {
        if (!held.contains(language)) {
          throw new IllegalArgumentException(
              "the index has no '" + language + "' documents; languages: " + held);
        }
      }
    }
    Query filter =
        and(
            systems == null || systems.isEmpty() ? null : queryBuilder.buildSystemFilterQuery(systems),
            languages == null || languages.isEmpty() ? null : languageFilter(languages, held));
    Weight filterWeight =
        filter == null
            ? null
            : searcher.createWeight(searcher.rewrite(filter), ScoreMode.COMPLETE_NO_SCORES, 1f);
    // Every document that has the vector (and passes the filter), so the sample is drawn from
    // the population searched and not from the whole index.
    List<int[]> holders = new ArrayList<>();
    for (org.apache.lucene.index.LeafReaderContext ctx : reader.leaves()) {
      org.apache.lucene.index.FloatVectorValues vectors = ctx.reader().getFloatVectorValues(field);
      if (vectors == null) {
        continue;
      }
      org.apache.lucene.util.Bits liveDocs = ctx.reader().getLiveDocs();
      org.apache.lucene.util.BitSet accepted = null;
      if (filterWeight != null) {
        Scorer scorer = filterWeight.scorer(ctx);
        if (scorer == null) {
          continue;
        }
        accepted = org.apache.lucene.util.BitSet.of(scorer.iterator(), ctx.reader().maxDoc());
      }
      org.apache.lucene.index.KnnVectorValues.DocIndexIterator it = vectors.iterator();
      for (int doc = it.nextDoc();
          doc != org.apache.lucene.search.DocIdSetIterator.NO_MORE_DOCS;
          doc = it.nextDoc()) {
        if ((liveDocs == null || liveDocs.get(doc)) && (accepted == null || accepted.get(doc))) {
          holders.add(new int[] {ctx.docBase + doc, it.index(), ctx.ord});
        }
      }
    }
    java.util.Random random = new java.util.Random(seed);
    java.util.Collections.shuffle(holders, random);
    List<int[]> sample = holders.subList(0, Math.min(queries, holders.size()));

    double recallDocs = 0;
    double recallVectors = 0;
    int top1 = 0;
    long annNanos = 0;
    long exactNanos = 0;
    int twinMisses = 0;
    int misses = 0;
    for (int[] h : sample) {
      org.apache.lucene.index.LeafReaderContext ctx = reader.leaves().get(h[2]);
      float[] queryVector =
          ctx.reader().getFloatVectorValues(field).vectorValue(h[1]).clone();

      long t0 = System.nanoTime();
      // Wider than top, so that documents tied with the top-th one are seen (one scan; the
      // heap is the only thing that grows).
      TopDocs exact = exhaustiveVectorSearch(field, queryVector, filter, top * 4);
      long t1 = System.nanoTime();
      TopDocs ann =
          searcher.search(queryBuilder.buildEmbeddingQuery(field, queryVector, filter, k), top);
      long t2 = System.nanoTime();
      exactNanos += t1 - t0;
      annNanos += t2 - t1;

      // The truth: every document within TIE of the top-th exact score.
      int edge = Math.min(top, exact.scoreDocs.length) - 1;
      float kth = exact.scoreDocs[edge].score;
      float tie = 1e-5f;
      java.util.Set<Integer> want = new java.util.HashSet<>();
      for (ScoreDoc sd : exact.scoreDocs) {
        if (sd.score >= kth - tie) want.add(sd.doc);
      }
      java.util.Set<Integer> got = new java.util.HashSet<>();
      for (ScoreDoc sd : ann.scoreDocs) got.add(sd.doc);

      java.util.Set<Integer> hit = new java.util.HashSet<>(got);
      hit.retainAll(want);
      recallDocs += Math.min(top, hit.size()) / (double) Math.min(top, want.size());

      // Collapsed on the vector itself: two documents with bit-identical vectors are one.
      java.util.Map<Integer, String> keys = new java.util.HashMap<>();
      java.util.Set<String> wantKeys = new java.util.HashSet<>();
      for (int d : want) wantKeys.add(keys.computeIfAbsent(d, x -> vectorKey(field, x)));
      java.util.Set<String> gotKeys = new java.util.HashSet<>();
      for (int d : got) gotKeys.add(keys.computeIfAbsent(d, x -> vectorKey(field, x)));
      java.util.Set<String> hitKeys = new java.util.HashSet<>(gotKeys);
      hitKeys.retainAll(wantKeys);
      recallVectors += Math.min(top, hitKeys.size()) / (double) Math.min(top, wantKeys.size());
      for (int d : want) {
        if (!got.contains(d)) {
          misses++;
          if (gotKeys.contains(keys.get(d))) twinMisses++;
        }
      }
      if (ann.scoreDocs.length > 0
          && keys.get(ann.scoreDocs[0].doc).equals(keys.get(exact.scoreDocs[0].doc))) {
        top1++;
      }
    }
    int n = sample.size();
    Map<String, Object> out = new LinkedHashMap<>();
    out.put("field", field);
    out.put("queries", n);
    out.put("k", k);
    out.put("top", top);
    out.put("seed", seed);
    out.put("segments", reader.leaves().size());
    out.put("population", holders.size());
    out.put("systems", systems == null ? List.of() : systems.stream().map(SystemFilter::url).toList());
    out.put("languages", languages == null || languages.isEmpty() ? List.copyOf(held) : List.copyOf(languages));
    out.put("recall_docs", n == 0 ? null : round4(recallDocs / n));
    out.put("recall_vectors", n == 0 ? null : round4(recallVectors / n));
    out.put("top1_agreement", n == 0 ? null : round4(top1 / (double) n));
    out.put("misses", misses);
    out.put("misses_that_are_twins_of_a_hit", twinMisses);
    out.put("ann_ms_mean", n == 0 ? null : round4(annNanos / 1e6 / n));
    out.put("exact_ms_mean", n == 0 ? null : round4(exactNanos / 1e6 / n));
    return out;
  }

  /** The least number of candidates an ANN search collects (ssb.ann-min-k). */
  public int annMinK() {
    return properties.getAnnMinK();
  }

  /** The bytes of a document's vector, as a key: bit-identical vectors get the same one. */
  private String vectorKey(String field, int globalDoc) {
    try {
      for (org.apache.lucene.index.LeafReaderContext ctx : reader.leaves()) {
        if (globalDoc < ctx.docBase || globalDoc >= ctx.docBase + ctx.reader().maxDoc()) {
          continue;
        }
        org.apache.lucene.index.FloatVectorValues vectors =
            ctx.reader().getFloatVectorValues(field);
        org.apache.lucene.index.KnnVectorValues.DocIndexIterator it = vectors.iterator();
        if (it.advance(globalDoc - ctx.docBase) != globalDoc - ctx.docBase) {
          return "none:" + globalDoc;
        }
        return java.util.Arrays.hashCode(vectors.vectorValue(it.index()))
            + ":"
            + java.util.Arrays.toString(vectors.vectorValue(it.index())).hashCode();
      }
    } catch (IOException e) {
      throw new java.io.UncheckedIOException(e);
    }
    return "none:" + globalDoc;
  }

  private static double round4(double v) {
    return Math.round(v * 10000.0) / 10000.0;
  }

  // ------------------------------------------------------------------------------------------------


  // ================================================================================================

  /**
   * Führt die Suchanfrage aus und verarbeitet die Ergebnisse.
   *
   * @param query
   * @param searchMode
   * @param limit
   * @return
   * @throws IOException
   */
  private SearchResponse processQuery(Query query, SearchMode searchMode, int limit)
      throws IOException {
    return processQuery(query, searchMode, limit, Exclusion.NONE);
  }

  private SearchResponse processQuery(
      Query query, SearchMode searchMode, int limit, Exclusion leftOut) throws IOException {

    TopDocs hits = searcher.search(query, limit);
    return extractSearchResults(hits, searchMode, leftOut);
  }

  /**
   * The documents a search leaves out: those whose text is {@code text} (trimmed, case-folded)
   * AND whose code is one of {@code codes} -- a query's own designation. {@link #NONE} leaves
   * nothing out.
   */
  record Exclusion(String text, java.util.Set<String> codes) {
    static final Exclusion NONE = new Exclusion(null, java.util.Set.of());

    boolean leavesOut(String code, String display) {
      return text != null
          && !codes.isEmpty()
          && codes.contains(code)
          && display != null
          && display.trim().equalsIgnoreCase(text.trim());
    }
  }

  /**
   * Extrahiert die Suchergebnisse aus den TopDocs und erstellt eine SearchResponse.
   *
   * @param hits
   * @param searchMode
   * @return
   * @throws IOException
   */
  private SearchResponse extractSearchResults(TopDocs hits, SearchMode searchMode)
      throws IOException {
    return extractSearchResults(hits, searchMode, Exclusion.NONE);
  }

  private SearchResponse extractSearchResults(
      TopDocs hits, SearchMode searchMode, Exclusion leftOut) throws IOException {

    List<MatchCandidate> matchCandidateList = new ArrayList<>();

    for (ScoreDoc scoreDoc : hits.scoreDocs) {
      Document doc = searcher.getIndexReader().storedFields().document(scoreDoc.doc);
      MatchCandidate matchCandidate =
          MatchCandidate.builder()
              .score(scoreDoc.score)
              .system(doc.get(ConceptField.URL.getFieldName()))
              .version(doc.get(ConceptField.VERSION.getFieldName()))
              .code(doc.get(ConceptField.CODE.getFieldName()))
              .display(doc.get(ConceptField.TEXT_RAW.getFieldName()))
              .lang(languageOf(doc))
              .build();

      if (leftOut.leavesOut(matchCandidate.getCode(), matchCandidate.getDisplay())) continue;
      if (scoreDoc.score > 0) matchCandidateList.add(matchCandidate);
    }

    List<MatchCandidate> groupedMatches = new ArrayList<>();
    if (searchMode.isLexical()) {
      groupedMatches = groupBySystemVersionCodeSimple(matchCandidateList);
    } else if (searchMode == SearchMode.SEMANTIC || searchMode == SearchMode.SEMANTIC_EXACT) {
      // Bei semantischer Suche keine Gruppierung, da Matches bereits gruppiert sind
      groupedMatches = groupBySystemVersionCodeVectorScore(matchCandidateList);
    }

    return SearchResponse.builder().searchMode(searchMode).matches(groupedMatches).build();
  }

  /** A document's stored language; German for an index from before the field existed. */
  private static String languageOf(Document doc) {
    String lang = doc.get(ConceptField.LANG.getFieldName());
    return lang == null ? ConceptField.DEFAULT_LANGUAGE : lang;
  }

  /**
   * Gruppiert die Match-Kandidaten nach System, Version und Code. Dabei wird der Match mit dem
   * höchsten Score behalten. Falls mehrere Matches den gleichen Score haben, wird der erste Match
   * genommen.
   *
   * @param matchCandidateList
   * @return
   */
  private static List<MatchCandidate> groupBySystemVersionCodeSimple(
      List<MatchCandidate> matchCandidateList) {

    List<MatchCandidate> groupedMatchList = new ArrayList<>();

    matchCandidateList.stream()
        .collect(
            java.util.stream.Collectors.groupingBy(
                m -> m.getSystem() + "|" + m.getVersion() + "#" + m.getCode()))
        .forEach(
            (key, matches) -> {
              // Wir behalten nur den Match mit dem höchsten Score. Sind die Scores gleich, wird der
              // erste Match genommen.
              MatchCandidate groupedMatch = matches.get(0);
              matches.stream()
                  .max((m1, m2) -> Float.compare(m1.getScore(), m2.getScore()))
                  .ifPresent(
                      maxMatch -> {
                        groupedMatch.setDisplay(maxMatch.getDisplay());
                        groupedMatch.setScore(maxMatch.getScore());
                        groupedMatch.setLang(maxMatch.getLang());
                      });

              groupedMatchList.add(groupedMatch);
            });

    // Sortiere die gruppierten Matches nach Score absteigend
    groupedMatchList.sort((m1, m2) -> Float.compare(m2.getScore(), m1.getScore()));

    return groupedMatchList;
  }

  private static List<MatchCandidate> groupBySystemVersionCodeVectorScore(
      List<MatchCandidate> matchCandidateList) {

    List<MatchCandidate> groupedMatchList = new ArrayList<>();

    matchCandidateList.stream()
        .collect(
            java.util.stream.Collectors.groupingBy(
                m -> m.getSystem() + "|" + m.getVersion() + "#" + m.getCode()))
        .forEach(
            (key, matches) -> {
              // Statistik für die Scores der Matches in dieser Gruppe bilden
              // Annahme: Eigentlichen müssten die Scores für verschiedene Designations des
              // Konzeptes sehr nah beieinander liegen. Ist das nicht der Fall, dann
              // sollte das Konzept vielleicht doch besser nicht im Gesamtergebnis auftauchen.
              // TODO: Annahme muss noch validiert werden

              // Maximalen Abstand der Scores in dieser Gruppe ermitteln
              float maxScore =
                  matches.stream().map(MatchCandidate::getScore).max(Float::compare).orElse(0f);
              float minScore =
                  matches.stream().map(MatchCandidate::getScore).min(Float::compare).orElse(0f);
              // Debug, not warn: a concept's designations legitimately score far apart (a
              // SNOMED concept with a dozen synonyms of very different wording), so this fires
              // on a large share of grouped results. At warn it filled a benchmark job's log
              // past GitLab's 4 MB cap before the sweep's own progress lines could land
              // (retrieval-benchmark pipeline 570229). The assumption in the comment above
              // is still unvalidated; a debug line keeps it observable without drowning
              // everything else.
              if (maxScore - minScore > 0.1 && log.isDebugEnabled()) {
                log.debug(
                    "Scores for matches in group {} {} differ too much: max = {}, min = {}",
                    key,
                    matches.stream().findFirst().get().getDisplay(),
                    maxScore,
                    minScore);
              }
            });

    groupedMatchList = groupBySystemVersionCodeSimple(matchCandidateList);
    // Sortiere die gruppierten Matches nach Score absteigend
    groupedMatchList.sort((m1, m2) -> Float.compare(m2.getScore(), m1.getScore()));

    return groupedMatchList;
  }
  // =====================

}
