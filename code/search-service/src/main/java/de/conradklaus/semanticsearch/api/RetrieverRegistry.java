package de.conradklaus.semanticsearch.api;

import de.conradklaus.semanticsearch.clients.embedclient.EmbedAndRerankClient;
import de.conradklaus.semanticsearch.model.rest.SearchMode;
import de.conradklaus.semanticsearch.repository.model.ConceptField;
import de.conradklaus.semanticsearch.repository.service.ConceptRepository;
import java.util.ArrayList;
import java.util.Collection;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicLong;
import com.fasterxml.jackson.databind.ObjectMapper;
import lombok.extern.slf4j.Slf4j;

/**
 * What this service can actually run, discovered from the index it opened and the embed service it
 * talks to, and published at {@code GET /api/v1/retrievers}.
 *
 * <p>The registry exists to make one class of wrong answer unrepresentable. A vector search is
 * only meaningful when the query vector and the document vectors come from the same model; the
 * previous API split those across two places — the query vector came from whichever single model
 * the embed service served, the document vectors from whatever Lucene field the caller named — and
 * checked nothing. Here each vector retriever carries both halves, and its availability is decided
 * by comparing the fingerprint the index recorded for that field against the fingerprint the embed
 * service reports. A mismatch makes the retriever unnameable rather than silently wrong.
 *
 * <p>The comparison is per model, so a multi-model index offers exactly those fields whose model
 * the embed service can serve and withholds the rest — with the reason attached, so "why can I not
 * query BioLORD" has an answer in the API instead of in someone's memory.
 */
@Slf4j
public class RetrieverRegistry {

  /**
   * Short public ids for the registry model names, which are far too long to type into a request
   * ({@code cambridgeltl-SapBERT-UMLS-2020AB-all-lang-from-XLMR-large}). Unknown models still get
   * an id — slugified from the model name — so a new model is usable before anyone edits this map;
   * the map only makes the common ones pleasant.
   */
  private static final Map<String, String> MODEL_ALIASES =
      Map.of(
          "cambridgeltl-SapBERT-UMLS-2020AB-all-lang-from-XLMR-large", "sapbert",
          "FremyCompany-BioLORD-2023-M", "biolord",
          "intfloat-multilingual-e5-small", "e5_small",
          "intfloat-multilingual-e5-large-instruct", "e5_large",
          "Snowflake-snowflake-arctic-embed-l-v2.0", "arctic");

  /**
   * The template whose name is left off a retriever id, so the sentence-templated fields keep the
   * short ids ({@code biolord}) and everything else is suffixed ({@code biolord_bare}).
   *
   * <p>This used to key off the {@code variant} label with a constant named DEFAULT_VARIANT, which
   * made "templated" a magic word only this class understood: nothing in the index said what a
   * variant meant, so the id derivation and the build's notion of a default could drift silently.
   * The index now names the template it used, and an id is derived from the model and that name.
   */
  private static final String UNSUFFIXED_TEMPLATE = "concept_sentence_de";

  /**
   * The stage id for a reranker that cannot be named: the job is not serving yet, or it is too old
   * to report which rerankers it has. Never available -- a stage nobody can name cannot be held to
   * a pin. Every usable id is derived from the model (see rerankerId).
   */
  public static final String RERANKER_UNKNOWN = "reranker";
  public static final String EXPANDER_OLLAMA = "ollama_synonyms";

  /**
   * SWAPPED, NEVER EDITED IN PLACE. A rebuild (every pushed frame, four a second while a model
   * loads) builds the next map and publishes it with one write; a reader sees the catalog before
   * or the catalog after, never the moment between "vector stages removed" and "vector stages
   * re-added". That moment was real: int, 2026-09-07, /pipelines read "3 of 3 retrieval stages"
   * -- the lexical three and nothing else -- from a read that landed mid-rebuild, and showed it
   * for the two minutes until the next read.
   */
  private volatile Map<String, Retriever> retrievers = new LinkedHashMap<>();
  private volatile List<StageInfo> rerankers = List.of();
  private final List<StageInfo> expanders = new ArrayList<>();
  /**
   * The query templates the job's core-lib renders a {@code retriever~name} query with, name to
   * text, as its last frame listed them (rerank-service's {@code query_templates}). Kept when the
   * job goes: they are its core-lib's, which the index pins, and no vector stage runs without a
   * job that pushes them again. Empty until the first frame.
   */
  private volatile Map<String, Object> queryTemplates = Map.of();
  /** What the last applied frame said, as far as the catalog cares; a frame that says the same
   *  again (the bytes of a load counted moved, a card's figures changed) rebuilds nothing. */
  private volatile String lastCatalogKey;

  private final ConceptRepository index;
  private final EmbedAndRerankClient embedClient;
  /** How long a read may reuse the last answer from the GPU job, in ms. */
  static final long REFRESH_MS = 2_000;
  /**
   * How long a PUSHED frame counts as the truth, in ms. The job pushes at least every three
   * seconds while it lives (GpuStatusHub); a frame older than this means the job stopped pushing
   * -- gone, or an older service -- and the proxy is asked instead.
   */
  static final long FRAME_FRESH_MS = 10_000;

  private volatile long refreshedAt = 0;
  private volatile long frameAppliedAt = 0;
  /**
   * Counts every frame received and every socket close: a polled answer is applied only if this
   * has not moved since the poll was asked for (see {@link #applyPolled}).
   */
  private final AtomicLong frameSerial = new AtomicLong();
  /**
   * The refresh that goes over the wire (/admin/self, then /version through the tunnel) runs HERE,
   * off the request: it cost every fifth search 650 ms on stage (2026-09-07: 143 ms or 820 ms,
   * nothing between, one request in each two-second window paying for the rest). A read gets the
   * last answer at once; the answer is renewed behind it.
   */
  private final ExecutorService refresher =
      Executors.newSingleThreadExecutor(
          r -> {
            Thread t = new Thread(r, "retriever-registry-refresh");
            t.setDaemon(true);
            return t;
          });
  private final AtomicBoolean refreshing = new AtomicBoolean(false);
  private final ObjectMapper frameMapper = new ObjectMapper();

  public RetrieverRegistry(ConceptRepository index, EmbedAndRerankClient embedClient) {
    this.index = index;
    this.embedClient = embedClient;
    Map<String, Retriever> lexical = new LinkedHashMap<>();
    registerLexical(lexical);
    retrievers = lexical;
    registerExpanders();
    // LIVE, NOT A SNAPSHOT. The vector retrievers and the rerank stage used to
    // be decided once, here, from the embed service's answer at boot -- so
    // "available" stayed true for as long as this pod lived, whatever the GPU
    // job did afterwards, and asking meant starting the job. Now every read
    // of the catalog re-resolves them from what the job is doing right now
    // (refresh), and this constructor is just the first read.
    refresh();

    log.info(
        "Retriever registry: {} retrievers ({} available), {} rerankers, {} expanders",
        retrievers.size(),
        retrievers.values().stream().filter(Retriever::available).count(),
        rerankers.size(),
        expanders.size());
    retrievers.values().stream()
        .filter(r -> !r.available())
        .forEach(r -> log.info("  unavailable: {} — {}", r.id(), r.reason()));
  }

  // ================================================================================================
  // Lookup
  // ================================================================================================

  /**
   * Re-resolve the vector retrievers and the rerank stage from the GPU job's current state, at
   * most every {@link #REFRESH_MS}. Lexical retrievers and expanders do not depend on it.
   */
  public void refresh() {
    long now = System.currentTimeMillis();
    // Fed by the job's own pushes: nothing to ask while they keep coming.
    if (now - frameAppliedAt < FRAME_FRESH_MS) {
      return;
    }
    if (now - refreshedAt < REFRESH_MS && refreshedAt != 0) {
      return;
    }
    if (refreshedAt == 0) {
      // The first read, at boot: the catalog must exist before it is served.
      applyPolled(embedClient.liveState(), frameSerial.get());
      return;
    }
    if (refreshing.compareAndSet(false, true)) {
      refresher.submit(
          () -> {
            try {
              long asked = frameSerial.get();
              long t0 = System.currentTimeMillis();
              EmbedAndRerankClient.LiveState polled = embedClient.liveState();
              long took = System.currentTimeMillis() - t0;
              if (took > 1_000) {
                // A poll that takes long holds the only poll slot: nothing else is asked until
                // it returns, and what it returns is that long out of date.
                log.info("the proxy answered the catalog's poll in {} ms ({})", took, polled.phase());
              }
              applyPolled(polled, asked);
            } catch (RuntimeException e) {
              log.warn("refreshing the catalog from the GPU job failed: {}", e.toString());
            } finally {
              refreshing.set(false);
            }
          });
    }
  }

  /** Whether a poll of the proxy is in flight behind a read. For tests. */
  boolean isRefreshing() {
    return refreshing.get();
  }

  /**
   * The job's push socket closed (GpuStatusHub). The last frame said what THAT job could do; it
   * is not carried forward as the catalog of a job that is gone. Every vector stage becomes
   * unavailable with the reason that the job stopped reporting, at once, in the thread that saw
   * the socket close -- and the next read asks the proxy what the job is doing now.
   */
  public void producerGone() {
    frameSerial.incrementAndGet();
    applyLive(
        new EmbedAndRerankClient.LiveState(
            "not reporting",
            "its status stream closed",
            Map.of(),
            Map.of(),
            null,
            false,
            false),
        "socket closed");
    frameAppliedAt = 0;
    // Let the next read ask the proxy at once rather than after REFRESH_MS.
    refreshedAt = 1;
  }

  /**
   * A frame the job pushed (GpuStatusHub): the catalog is rebuilt from it at once, in the thread
   * that received it, and no request pays for a round trip. Nothing polls the job.
   */
  @SuppressWarnings("unchecked")
  public void applyFrame(String frame) {
    Map<String, Object> f;
    try {
      f = frameMapper.readValue(frame, Map.class);
    } catch (Exception e) {
      log.warn("a pushed GPU frame could not be read: {}", e.toString());
      return;
    }
    Map<String, Object> models =
        f.get("models") instanceof Map<?, ?> m ? (Map<String, Object>) m : Map.of();
    if (f.get("query_templates") instanceof Map<?, ?> q && !q.isEmpty()) {
      queryTemplates = Map.copyOf((Map<String, Object>) q);
    }
    Map<String, Object> readiness =
        f.get("readiness") instanceof Map<?, ?> m ? (Map<String, Object>) m : Map.of();
    boolean serving = "ready".equals(readiness.get("status"));
    String coreLib =
        f.get("core_lib") instanceof Map<?, ?> m && m.get("commit") != null
            ? String.valueOf(m.get("commit"))
            : null;
    EmbedAndRerankClient.LiveState live =
        new EmbedAndRerankClient.LiveState(
            serving ? "serving" : "loading",
            serving ? "" : String.valueOf(readiness.getOrDefault("detail", "loading")),
            EmbedAndRerankClient.modelIdentities(models),
            EmbedAndRerankClient.modelStates(models),
            rerankersFromFrame(models),
            models.containsKey("rerankers"),
            serving,
            coreLib);
    frameSerial.incrementAndGet();
    applyFrameLive(live);
    frameAppliedAt = System.currentTimeMillis();
  }

  /**
   * A frame's state, applied if it would build a different catalog from the last frame's. Under
   * the lock, key and all: the key used to be written after {@link #applyLive} returned, and a
   * polled state applied in that gap left the catalog saying one thing under the key of another.
   */
  private synchronized void applyFrameLive(EmbedAndRerankClient.LiveState live) {
    String key = catalogKey(live);
    if (key.equals(lastCatalogKey)) return;
    applyLive(live, "frame");
    lastCatalogKey = key;
  }

  /**
   * A state asked of the proxy (and /version) is applied only if no frame arrived and no socket
   * closed since it was asked for: a frame beats a poll.
   *
   * <p>int, 2026-09-16, the "reranker off and on again" gate: the job was serving from 08:37:50
   * by the proxy's own record, and the catalog said "the GPU job is loading" until the next
   * restart at 08:39:20. The poll had been asked while the proxy still said loading (a two-second
   * phase), and its answer landed after the job's first serving frame -- on a one-CPU pod the
   * refresher runs the moment the frame's apply releases the monitor. It overwrote the catalog
   * while the frame's key was recorded as applied, so every later frame (same key, every three
   * seconds) was skipped as unchanged, and the frames kept the proxy from being asked again.
   */
  private synchronized void applyPolled(EmbedAndRerankClient.LiveState live, long askedAt) {
    if (frameSerial.get() != askedAt) {
      log.info("a polled GPU state ({}) is stale: a frame arrived meanwhile; keeping the frame's", live.phase());
      return;
    }
    applyLive(live, "poll");
  }

  /**
   * The part of a frame the catalog is a function of: the phase, each model's identity and state
   * (not its footprint or its seconds), the reranker, the core-lib. Two frames with the same key
   * would build the same catalog.
   */
  static String catalogKey(EmbedAndRerankClient.LiveState live) {
    StringBuilder key =
        new StringBuilder()
            .append(live.phase())
            .append('|')
            .append(live.detail())
            .append('|')
            .append(live.serving())
            .append('|')
            .append(live.coreLib())
            .append('|')
            .append(live.rerankersReported())
            .append('|');
    if (live.rerankers() != null) {
      live.rerankers()
          .forEach((k, v) -> key.append(k).append('=').append(v.get("model")).append('/').append(v.get("loaded")).append(';'));
    }
    for (Map.Entry<String, Map<String, Object>> m : live.models().entrySet()) {
      key.append('|').append(m.getKey()).append('=').append(m.getValue());
      Map<String, Object> state = live.states().get(m.getKey());
      if (state != null) {
        for (String field : new String[] {"state", "device", "load_error", "waiting_reason"}) {
          key.append(',').append(state.get(field));
        }
      }
    }
    return key.toString();
  }

  private synchronized void applyLive(EmbedAndRerankClient.LiveState live) {
    applyLive(live, "poll");
  }

  /** What the catalog last said about the GPU job, for the log line below and for a reader. */
  private volatile String lastPhaseLine = "";

  private synchronized void applyLive(EmbedAndRerankClient.LiveState live, String source) {
    Map<String, Retriever> next = new LinkedHashMap<>();
    for (Retriever r : retrievers.values()) {
      if (!r.isVector()) next.put(r.id(), r);
    }
    registerVector(index, live, next);
    List<StageInfo> nextRerankers = rerankerStages(live);
    retrievers = next;
    rerankers = nextRerankers;
    lastCatalogKey = null;
    refreshedAt = System.currentTimeMillis();
    // One line per change of what the catalog says about the job, naming the source. int,
    // 2026-09-16: the catalog said "the GPU job is loading" for two minutes of a job the proxy
    // had serving, twice, and the log had nothing to read -- neither which frame said what nor
    // whether a poll had spoken last.
    String rerankLine =
        nextRerankers.isEmpty()
            ? "none served"
            : nextRerankers.stream()
                .map(r -> r.id() + " " + (r.available() ? "available" : r.reason()))
                .collect(java.util.stream.Collectors.joining(", "));
    String line =
        "GPU job " + live.phase()
            + (live.detail().isEmpty() ? "" : " (" + live.detail() + ")")
            + "; vector stages available: " + next.values().stream().filter(r -> r.isVector() && r.available()).count()
            + " of " + next.values().stream().filter(Retriever::isVector).count()
            + "; rerankers: " + rerankLine;
    if (!line.equals(lastPhaseLine)) {
      log.info("catalog via {}: {}", source, line);
      lastPhaseLine = line;
    }
  }

  public Optional<Retriever> retriever(String id) {
    refresh();
    return Optional.ofNullable(retrievers.get(id));
  }

  public Collection<Retriever> retrievers() {
    return retrievers.values();
  }

  public List<String> availableRetrieverIds() {
    refresh();
    return retrievers.values().stream().filter(Retriever::available).map(Retriever::id).toList();
  }

  /** The rerank stage ids that can serve right now, for an error message that helps. */
  public List<String> availableRerankerIds() {
    refresh();
    return rerankers.stream().filter(StageInfo::available).map(StageInfo::id).toList();
  }

  public boolean hasReranker(String id) {
    return rerankers.stream().anyMatch(s -> s.id().equals(id) && s.available());
  }

  public boolean hasExpander(String id) {
    return expanders.stream().anyMatch(s -> s.id().equals(id) && s.available());
  }

  public Optional<StageInfo> reranker(String id) {
    return rerankers.stream().filter(s -> s.id().equals(id)).findFirst();
  }

  public Optional<StageInfo> expander(String id) {
    return expanders.stream().filter(s -> s.id().equals(id)).findFirst();
  }

  public RetrieverCatalog catalog() {
    refresh();
    return new RetrieverCatalog(
        expanders,
        retrievers.values().stream().map(Retriever::toStageInfo).toList(),
        rerankers,
        new java.util.TreeMap<>(queryTemplates));
  }

  // ================================================================================================
  // Discovery
  // ================================================================================================

  private void registerLexical(Map<String, Retriever> into) {
    // The lexical chain (core-lib 0.2.7): a naive word-level BM25 and BM25 over padded character
    // 3-grams. Available only where the loaded index carries the field -- an index built before
    // core-lib 0.2.6 does not, and a retriever that would silently match nothing is not offered.
    addLexicalChain(into, "bm25_word", SearchMode.BM25_WORD);
    addLexicalChain(into, "bm25_3gram_wb", SearchMode.BM25_GRAM3_WB);
  }

  private void addLexicalChain(Map<String, Retriever> into, String id, SearchMode mode) {
    // The German field (core-lib ConceptField.inLanguage: text_word@de): German is every
    // index's language, English an addition the request selects.
    String field =
        ConceptRepository.lexicalChainField(mode).getFieldName(ConceptField.DEFAULT_LANGUAGE);
    boolean present = index.textFieldExists(field);
    add(
        into,
        new Retriever(
            id, mode, null, null, null, null, null, null, present,
            present ? null : "the loaded index has no field " + field + " (built before core-lib 0.2.6)",
            "bm25", null));
  }

  /**
   * One pair of retrievers per vector field in the index: the ANN one that production serves, and
   * the exhaustive one that brute-force scans every vector. Both are published because the
   * difference between them on the same query IS the ANN recall loss — that comparison is a
   * measurement the benchmark takes, so both sides of it are first-class names.
   */
  /**
   * The core-lib the index's vectors were built with against the one the job embeds queries with;
   * null when they agree or either side is unknown. Compared whole: two commits are not comparable
   * by prefix, and the embed service's own guard compares them whole too.
   */
  static String coreLibMismatch(ConceptRepository index, EmbedAndRerankClient.LiveState live) {
    if (!live.serving() || live.coreLib() == null) return null;
    Object recorded = index.indexMetadata().get("core_lib");
    String indexCoreLib =
        recorded instanceof Map<?, ?> m && m.get("commit") != null
            ? String.valueOf(m.get("commit"))
            : null;
    if (indexCoreLib == null || indexCoreLib.equals(live.coreLib())) return null;
    return "core-lib mismatch: this index was built with core-lib "
        + indexCoreLib.substring(0, Math.min(8, indexCoreLib.length()))
        + ", the embed service embeds with "
        + live.coreLib().substring(0, Math.min(8, live.coreLib().length()))
        + " — document vectors and query vectors would come out of different code, so the "
        + "scores would be meaningless rather than visibly wrong; deploy an index built with "
        + "the service's core-lib, or a service built with the index's";
  }

  private void registerVector(
      ConceptRepository index, EmbedAndRerankClient.LiveState live, Map<String, Retriever> into) {
    Map<String, Map<String, Object>> serviceModels = live.models();
    Map<String, Object> fieldMetadata = vectorFieldMetadata(index);

    for (String field : index.listVectorFields()) {
      // A retriever is a model and a variant; which languages it searches is the request's
      // (SearchRequest.languages), a filter on lang within the one field every language shares
      // (core-lib, 2026-11-04: embedding.<model>.<variant>). A field with a language is an index
      // from before that (one field per language), which this service does not search.
      if (ConceptField.languageOf(field) != null) {
        continue;
      }
      String retrieverField = field;
      // One format, no dialects. Every vector field must describe itself
      // completely: model, variant, fingerprint and dimensions. The tolerant
      // version of this — derive the model from the top-level fingerprint, warn
      // and continue when a field said nothing — meant an index could be half
      // described and still serve, and a missing check looked exactly like a
      // passing one. An index that does not meet the contract stops the service
      // at startup instead, where it is one obvious failure rather than a
      // retriever quietly absent from a listing nobody re-reads.
      Map<String, Object> meta = asMap(fieldMetadata.get(field));
      Map<String, Object> indexModel = asMap(meta.get("model"));
      String model = str(indexModel.get("name"));
      String variant = str(meta.get("variant"));
      String template = str(meta.get("template"));
      // "bare" records no text: the designation as written is {text}.
      String templateText =
          meta.get("template_text") != null
              ? str(meta.get("template_text"))
              : "bare".equals(template) ? "{text}" : null;
      Integer recordedDimensions = intOrNull(meta.get("dimensions"));

      List<String> missing = new ArrayList<>();
      if (model == null) missing.add("model.name");
      if (str(indexModel.get("version")) == null) missing.add("model.version");
      if (indexModel.get("package_id") == null) missing.add("model.package_id");
      if (variant == null) missing.add("variant");
      if (template == null) missing.add("template");
      if (recordedDimensions == null) missing.add("dimensions");
      if (!missing.isEmpty()) {
        throw new IllegalStateException(
            "index-metadata.json describes vector field '"
                + field
                + "' without "
                + missing
                + ". Every field must carry a model object (name, version, project, "
                + "package_id), variant, template and dimensions; rebuild with a current "
                + "lucene-index-builder.");
      }

      String baseId = alias(model) + (UNSUFFIXED_TEMPLATE.equals(template) ? "" : "_" + template);

      // Does the field hold vectors of the shape the build says it wrote?
      //
      // Fingerprints prove the same MODEL produced both sides. They cannot prove
      // the bytes survived the trip, and once they did not: a float16 model's
      // vectors were read as float32, so 1024 values became 512 of reinterpreted
      // bit pairs and were indexed as a 512-dimensional field, with the metadata
      // still naming the right model, the right variant and a matching
      // fingerprint. It surfaced only when a query vector arrived at the true
      // width and Lucene refused -- had both sides been float16 it would have
      // ranked on noise indefinitely.
      int actualDimensions = index.vectorFieldDimension(field);
      String dimensionMismatch = null;
      if (recordedDimensions != actualDimensions) {
        dimensionMismatch =
            "the build recorded "
                + recordedDimensions
                + " dimensions for this field but Lucene opened it with "
                + actualDimensions
                + " — the vectors were misread on the way in and this field holds "
                + "reinterpreted bytes, not embeddings";
      }

      // The guard. A field is queryable exactly when the embed service can produce query vectors
      // in the same space its document vectors live in — which is what equal fingerprints mean.
      // The comparison is per model, so a multi-model index offers each field whose model the
      // service serves and withholds the rest, rather than being all-or-nothing.
      boolean available = true;
      String reason = null;
      String serviceModel = null;
      String coreLibMismatch = coreLibMismatch(index, live);
      if (dimensionMismatch != null) {
        // Checked before the embed service, because no configuration of models
        // can make a field of reinterpreted bytes queryable.
        available = false;
        reason = dimensionMismatch;
      } else if (coreLibMismatch != null) {
        // The embed service would refuse every query anyway (409, its own
        // core-lib guard), and it used to surface as an HTTP 500 on the first
        // search with the guard's JSON in the message. Said here, once, as
        // the reason every vector stage is unavailable: the catalog shows
        // it, the corner reports it, and lexical search keeps working.
        available = false;
        reason = coreLibMismatch;
      } else if (!live.serving()) {
        // No job to ask. Said as the phase the proxy reports, so "idle" (start
        // it from /system) reads differently from "queued" or "unreachable".
        available = false;
        reason =
            "the GPU job is "
                + live.phase()
                + (live.detail().isEmpty() ? "" : " — " + live.detail())
                + "; query embedding needs it serving";
      } else if (serviceModels.isEmpty()) {
        available = false;
        reason = "the GPU job serves no embedding model";
      } else {
        serviceModel = modelServing(serviceModels, indexModel);
        if (serviceModel == null) {
          available = false;
          reason =
              "no model on the embed-service matches this field's model "
                  + describe(indexModel)
                  + " (it serves: "
                  + serviceModels.keySet()
                  + ") — a query vector from a different model, or from a different upload "
                  + "of the same one, would produce meaningless scores";
        } else if (!live.loaded(serviceModel)) {
          // Served but not on a card: loading, waiting for a card, or failed.
          available = false;
          reason = live.notLoadedReason(serviceModel);
        }
      }

      add(
          into,
          new Retriever(
              baseId,
              SearchMode.SEMANTIC,
              retrieverField,
              model,
              variant,
              template,
              templateText,
              describe(indexModel),
              available,
              reason,
              "cosine",
              serviceModel));
      add(
          into,
          new Retriever(
              baseId + "_exact",
              SearchMode.SEMANTIC_EXACT,
              retrieverField,
              model,
              variant,
              template,
              templateText,
              describe(indexModel),
              available,
              reason,
              "cosine",
              serviceModel));
    }
  }

  /**
   * One stage per reranker the job serves, in the job's order.
   *
   * <p>This produced exactly one stage, under the constant id {@code qwen3_reranker}, whatever
   * model was actually loaded -- so a deployment serving bge-reranker-v2-m3 offered a stage called
   * "qwen3_reranker" whose details named a different model. The id is derived from the model now,
   * which is also what makes two rerankers addressable in one request.
   *
   * <p>A job that serves none yields an empty list rather than an unavailable stage: there is no
   * model to name one after, and "this deployment has no reranker" is what an empty rerankers list
   * on /pipelines says. A job that is not serving yet, or one too old to report its set, yields one
   * unavailable stage carrying the reason, so the page can say why rather than show nothing.
   */
  private List<StageInfo> rerankerStages(EmbedAndRerankClient.LiveState live) {
    if (!live.serving()) {
      return List.of(
          StageInfo.unavailable(
              RERANKER_UNKNOWN,
              "cross-encoder",
              "the GPU job is " + live.phase(),
              Map.of("stage", "rerank", "input", "candidates")));
    }
    if (!live.rerankersReported()) {
      // A service too old to name its rerankers. It is NOT treated as "has one,
      // unnamed": a stage nobody can name cannot be checked against a pin, and
      // a pipeline naming it would rerank with whatever the job happens to
      // hold. One unavailable stage carrying the reason, so the page says why
      // rather than offering something that could only mislead.
      return List.of(
          StageInfo.unavailable(
              RERANKER_UNKNOWN,
              "cross-encoder",
              "this GPU job does not report which rerankers it serves; it predates "
                  + "rerank-service a1d4cf5 and cannot be asked for one by name",
              Map.of("stage", "rerank", "input", "candidates")));
    }
    if (live.rerankers() == null || live.rerankers().isEmpty()) {
      return List.of();
    }
    List<StageInfo> out = new ArrayList<>();
    for (Map.Entry<String, Map<String, Object>> e : live.rerankers().entrySet()) {
      Map<String, Object> details =
          new LinkedHashMap<>(Map.of("stage", "rerank", "input", "candidates"));
      details.put("model", e.getValue().get("model"));
      details.put("reranker", e.getKey());
      String id = rerankerId(e.getKey());
      out.add(
          Boolean.FALSE.equals(e.getValue().get("loaded"))
              ? StageInfo.unavailable(
                  id, "cross-encoder", "the GPU job is still loading this reranker", details)
              : StageInfo.available(id, "cross-encoder", details));
    }
    return List.copyOf(out);
  }

  /**
   * A stage id from a reranker's registry name: lower case, and anything that is not a letter or a
   * digit becomes an underscore, so {@code BAAI-bge-reranker-v2-m3} is {@code
   * baai_bge_reranker_v2_m3}.
   *
   * <p>Derived rather than listed, for the same reason a retriever's id is: a deployment can serve
   * a reranker nobody wrote down here, and it should be addressable without a code change.
   */
  /**
   * The rerankers out of a pushed frame's {@code models} object.
   *
   * <p>The frame carries the same map {@code /version} does, one entry per reranker the job
   * serves. It carried a single {@code reranker} object until rerank-service a1d4cf5; a frame
   * without the key at all is a job too old to say, which {@code rerankersReported} distinguishes
   * from a job that serves none.
   */
  @SuppressWarnings("unchecked")
  private static Map<String, Map<String, Object>> rerankersFromFrame(Map<String, Object> models) {
    if (!(models.get("rerankers") instanceof Map<?, ?> m)) {
      return null;
    }
    Map<String, Map<String, Object>> out = new LinkedHashMap<>();
    for (Map.Entry<?, ?> e : m.entrySet()) {
      if (e.getValue() instanceof Map<?, ?> v) {
        out.put(String.valueOf(e.getKey()), (Map<String, Object>) v);
      }
    }
    return out;
  }

  static String rerankerId(String registryName) {
    String id = registryName.toLowerCase(java.util.Locale.ROOT).replaceAll("[^a-z0-9]+", "_");
    return id.replaceAll("^_+|_+$", "");
  }

  /**
   * The Ollama query-expansion stage the old {@code isLlmSearch} was reaching for. Its legacy
   * code ({@code SemSearchAgent}, never wired into the API) was removed on 2026-11-10; the stage
   * stays declared and unavailable so that naming it gets an explanation rather than silence,
   * and turning it on later needs no second API change.
   */
  private void registerExpanders() {
    expanders.add(
        StageInfo.unavailable(
            EXPANDER_OLLAMA,
            "llm",
            "not implemented: query expansion waits for a benchmark that justifies the latency",
            Map.of("stage", "expand")));
  }

  // ================================================================================================
  // Helpers
  // ================================================================================================

  private static void add(Map<String, Retriever> into, Retriever retriever) {
    into.put(retriever.id(), retriever);
  }

  private static String alias(String model) {
    String known = MODEL_ALIASES.get(model);
    if (known != null) {
      return known;
    }
    String slug =
        model.toLowerCase(Locale.ROOT).replaceAll("[^a-z0-9]+", "_").replaceAll("^_|_$", "");
    return slug.length() > 40 ? slug.substring(0, 40) : slug;
  }


  /**
   * The embed-service model whose fingerprint equals this field's, or null if none does.
   *
   * <p>A field whose own fingerprint the index never recorded cannot be checked; it falls back to
   * the service default, which is the pre-multi-model behaviour and no worse than it was.
   */
  /**
   * The embed-service model whose identity matches this field's, or null.
   *
   * <p>All four parts must agree. package_id is the strictest and the one that matters
   * most: it pins the exact upload, so the same name and version re-uploaded is a
   * different model as far as this is concerned -- which is correct, because nothing
   * guarantees the second upload holds the same weights.
   */
  private static String modelServing(
      Map<String, Map<String, Object>> serviceModels, Map<String, Object> indexModel) {
    for (Map.Entry<String, Map<String, Object>> entry : serviceModels.entrySet()) {
      if (sameModel(indexModel, entry.getValue())) {
        return entry.getKey();
      }
    }
    return null;
  }

  /**
   * Equality over the registry's identity fields.
   *
   * <p>Compared with {@link #value}, not {@code str}. THIS IS THE FIX FOR A CHECK THAT WAS NOT
   * RUNNING. {@code str} returns null for anything that is not a String, and {@code package_id}
   * arrives from index-metadata.json as a JSON NUMBER — so this loop compared null against null
   * for the one field the comment below calls the strictest, and returned "same model" for two
   * different uploads of the same name and version. The field that pins the exact upload was
   * inert for every index ever built.
   *
   * <p>package_id is the strictest and the one that matters most: it pins the exact upload, so the
   * same name and version re-uploaded is a different model as far as this is concerned — which is
   * correct, because nothing guarantees the second upload holds the same weights.
   */
  public static boolean sameModel(Map<String, Object> a, Map<String, Object> b) {
    for (String key : new String[] {"name", "version", "project", "package_id"}) {
      if (!Objects.equals(value(a.get(key)), value(b.get(key)))) {
        return false;
      }
    }
    return true;
  }

  /**
   * A model identity rendered for a log line or an error.
   *
   * <p>Also {@link #value}: with {@code str} this printed
   * {@code …/-/packages/null} for every retriever on every deployment, because the id is a number.
   * That string reaches the frontend as each vector stage's {@code index_fingerprint}.
   */
  public static String describe(Map<String, Object> model) {
    return value(model.get("name"))
        + "@"
        + value(model.get("version"))
        + " ("
        + value(model.get("project"))
        + "/-/packages/"
        + value(model.get("package_id"))
        + ")";
  }

  private static Map<String, Object> indexMetadata(ConceptRepository index) {
    // The file, cached -- nothing that asks the embed service over HTTP, which the proxy holds
    // for a whole GPU job restart (see ConceptRepository.indexMetadata).
    return index.indexMetadata();
  }

  private static Map<String, Object> vectorFieldMetadata(ConceptRepository index) {
    return asMap(indexMetadata(index).get("vector_fields"));
  }

  @SuppressWarnings("unchecked")
  private static Map<String, Object> asMap(Object value) {
    return value instanceof Map ? (Map<String, Object>) value : Map.of();
  }

  private static Integer intOrNull(Object value) {
    return value instanceof Number n ? n.intValue() : null;
  }

  /**
   * The value of an identity field, whatever JSON type it arrived as.
   *
   * <p>Separate from {@link #str} on purpose. {@code str} answers "is this a usable String?" and
   * is what the presence checks want: a field written as a number where a name belongs is a
   * malformed index and should be caught. This one answers "what does this field SAY?", which is
   * what comparison and display want — and a number is a perfectly good answer to that.
   */
  private static String value(Object v) {
    if (v == null) return null;
    String text = String.valueOf(v).trim();
    return text.isEmpty() ? null : text;
  }

  private static String str(Object value) {
    return value instanceof String s && !s.isBlank() ? s : null;
  }
}
