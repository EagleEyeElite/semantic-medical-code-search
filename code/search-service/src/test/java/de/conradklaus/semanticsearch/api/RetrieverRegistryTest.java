package de.conradklaus.semanticsearch.api;

import static org.junit.jupiter.api.Assertions.*;

import de.conradklaus.semanticsearch.SsbConfiguration;
import de.conradklaus.semanticsearch.clients.embedclient.EmbedAndRerankClient;
import de.conradklaus.semanticsearch.repository.config.LuceneConfig;
import de.conradklaus.semanticsearch.repository.model.ConceptField;
import de.conradklaus.semanticsearch.repository.service.ConceptRepository;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Map;
import org.apache.lucene.document.Document;
import org.apache.lucene.document.KnnFloatVectorField;
import org.apache.lucene.index.IndexWriter;
import org.apache.lucene.index.VectorSimilarityFunction;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * The guard, which is the reason this registry exists.
 *
 * <p>A vector search only means anything when the query vector and the document vectors come from
 * the same model. The API this replaces let those two diverge silently: the caller named a Lucene
 * field, the query vector came from whichever single model the embed service served, and nothing
 * compared them — so querying a BioLORD field with a SapBERT query vector was a well-formed
 * request returning confident nonsense, and a benchmark run could record those numbers without
 * anything looking wrong.
 *
 * <p>The index here carries two models' fields, and the embed service serves one of them. The
 * matching model must come up available and the other must not.
 */
class RetrieverRegistryTest {

  /**
   * The stage id for Qwen3-Reranker-0.6B, derived from its registry name.
   *
   * <p>It was the constant "qwen3_reranker", emitted whatever model the job had loaded -- so a
   * deployment serving bge offered a stage by that name. The id follows the model now, which is
   * what makes two rerankers addressable in one request.
   */
  private static final String QWEN_STAGE = "qwen_qwen3_reranker_0_6b";
  private static final String QWEN_SERVED =
      "{\"Qwen-Qwen3-Reranker-0.6B\":{\"model\":\"Qwen-Qwen3-Reranker-0.6B@1.0.1\",\"loaded\":true}}";
  private static final String QWEN_LOADING =
      "{\"Qwen-Qwen3-Reranker-0.6B\":{\"model\":\"Qwen-Qwen3-Reranker-0.6B@1.0.1\",\"loaded\":false}}";

  static final String SAPBERT = "cambridgeltl-SapBERT-UMLS-2020AB-all-lang-from-XLMR-large";
  static final String BIOLORD = "FremyCompany-BioLORD-2023-M";
  static final int SAPBERT_PKG = 9953;
  static final int BIOLORD_PKG = 9954;
  static final String PROJECT = "registry";

  static final String BIOLORD_FIELD = "embedding.FremyCompany-BioLORD-2023-M.templated";
  static final String SAPBERT_BARE_FIELD =
      "embedding.cambridgeltl-SapBERT-UMLS-2020AB-all-lang-from-XLMR-large.bare";

  @TempDir static Path workingDir;
  static ConceptRepository repo;

  @BeforeAll
  static void buildMultiModelIndex() throws IOException {
    // Metadata as the multi-model index builder writes it: per-field model, variant and
    // fingerprint. This is what makes the two halves comparable at all.
    Files.writeString(
        workingDir.resolve("index-metadata.json"),
        """
        {
          "build_timestamp": "2026-08-01T00:00:00Z",
          "core_lib": {"version": "0.2.0", "commit": "855e9fc"},
          "builder": {"version": "0.2.0", "commit": "4e11e37"},
          "vector_fields": {
            "embedding": {
              "model": {"name": "%s", "version": "1.0.0", "project": "%s", "package_id": %d},
              "variant": "templated", "template": "concept_sentence_de",
              "template_text": "Das Konzept '{text}'",
              "dimensions": 4
            },
            "%s": {
              "model": {"name": "%s", "version": "1.0.0", "project": "%s", "package_id": %d},
              "variant": "bare", "template": "bare",
              "dimensions": 4
            },
            "%s": {
              "model": {"name": "%s", "version": "1.0.0", "project": "%s", "package_id": %d},
              "variant": "templated", "template": "concept_sentence_de",
              "dimensions": 4
            }
          }
        }
        """
            .formatted(
                SAPBERT, PROJECT, SAPBERT_PKG,
                SAPBERT_BARE_FIELD, SAPBERT, PROJECT, SAPBERT_PKG,
                BIOLORD_FIELD, BIOLORD, PROJECT, BIOLORD_PKG));

    LuceneConfig config = new LuceneConfig(workingDir.resolve("index"));
    try (IndexWriter writer = new IndexWriter(config.getIndex(), config.getIndexWriterConfig())) {
      Document doc = new Document();
      doc.add(ConceptField.URL.createField("http://fhir.de/CodeSystem/bfarm/icd-10-gm"));
      doc.add(ConceptField.VERSION.createField("2026"));
      doc.add(ConceptField.CODE.createField("E11"));
      doc.add(ConceptField.TEXT_RAW.createField("Diabetes mellitus Typ 2"));
      doc.add(ConceptField.TEXT_WORD.createField("Diabetes mellitus Typ 2", "de"));
      doc.add(ConceptField.TEXT_GRAM3_WB.createField("Diabetes mellitus Typ 2", "de"));
      doc.add(ConceptField.EMBEDDING.createField(new float[] {1f, 0f, 0f, 0f}));
      doc.add(
          new KnnFloatVectorField(
              SAPBERT_BARE_FIELD, new float[] {0f, 1f, 0f, 0f}, VectorSimilarityFunction.COSINE));
      doc.add(
          new KnnFloatVectorField(
              BIOLORD_FIELD, new float[] {0f, 0f, 1f, 0f}, VectorSimilarityFunction.COSINE));
      writer.addDocument(doc);
    }

    SsbConfiguration conf = new SsbConfiguration();
    conf.setWorkingDir(workingDir.toString());
    conf.setEmbedGenerationUrl("http://localhost:1");
    repo = new ConceptRepository(conf);
  }

  /** An embed service serving the given models, in the shape rerank-service publishes. */
  static EmbedAndRerankClient embedServiceServing(String... modelNames) {
    return new EmbedAndRerankClient("http://localhost:1") {
      @Override
      public Map<String, Object> getVersion() {
        if (modelNames.length == 0) {
          return null;
        }
        Map<String, Object> models = new java.util.LinkedHashMap<>();
        for (String name : modelNames) {
          models.put(name, Map.of("model", identityOf(name), "loaded", false));
        }
        return Map.of(
            "core_lib", Map.of("version", "0.2.0", "commit", "855e9fc"),
            "default_model", modelNames[0],
            "models", models);
      }
    };
  }

  /** An embed service serving the given models, built with a DIFFERENT core-lib than the index. */
  static EmbedAndRerankClient embedServiceWithCoreLib(String coreLibCommit, String... modelNames) {
    return new EmbedAndRerankClient("http://localhost:1") {
      @Override
      public Map<String, Object> getVersion() {
        Map<String, Object> models = new java.util.LinkedHashMap<>();
        for (String name : modelNames) {
          models.put(name, Map.of("model", identityOf(name), "loaded", true, "state", "ready"));
        }
        return Map.of(
            "core_lib", Map.of("version", "0.2.0", "commit", coreLibCommit),
            "default_model", modelNames[0],
            "models", models);
      }
    };
  }

  /** The registry identity this test uses for a model name. */
  static Map<String, Object> identityOf(String name) {
    return Map.of(
        "name", name,
        "version", "1.0.0",
        "project", PROJECT,
        "package_id", SAPBERT.equals(name) ? SAPBERT_PKG : BIOLORD_PKG);
  }

  /** An embed service that names no models at all. */
  static EmbedAndRerankClient legacyEmbedService(String ignored) {
    return new EmbedAndRerankClient("http://localhost:1") {
      @Override
      public Map<String, Object> getVersion() {
        return Map.of("core_lib", Map.of("version", "0.2.0", "commit", "855e9fc"));
      }
    };
  }

  @Test
  void modelMatchingTheEmbedServiceIsAvailable() {
    RetrieverRegistry registry =
        new RetrieverRegistry(repo, embedServiceServing(SAPBERT));

    Retriever sapbert = registry.retriever("sapbert").orElseThrow();
    assertTrue(sapbert.available(), sapbert.reason());
    assertEquals("embedding", sapbert.vectorField());
    assertEquals("cosine", sapbert.scoreType());
  }

  /**
   * The embed service's core-lib is not the index's: every vector stage is unavailable with that
   * as its reason, lexical search keeps working, and nothing throws. It used to surface as an
   * HTTP 500 on the first search ("CoreLibMismatchException: {...}") and, at boot, as a pod that
   * never became ready.
   */
  @Test
  void anEmbedServiceOfAnotherCoreLibMakesEveryVectorStageUnavailableWithTheReason() {
    RetrieverRegistry registry =
        new RetrieverRegistry(repo, embedServiceWithCoreLib("5f05d78c4e09", SAPBERT, BIOLORD));

    for (String id : new String[] {"sapbert", "sapbert_exact", "biolord", "biolord_exact"}) {
      Retriever r = registry.retriever(id).orElseThrow();
      assertFalse(r.available(), id + " must not be offered across a core-lib mismatch");
      assertTrue(r.reason().startsWith("core-lib mismatch:"), r.reason());
      assertTrue(r.reason().contains("855e9fc"), "names the index's core-lib: " + r.reason());
      assertTrue(r.reason().contains("5f05d78c"), "names the service's core-lib: " + r.reason());
    }
    assertTrue(registry.retriever("bm25_word").orElseThrow().available());
    assertTrue(registry.availableRetrieverIds().contains("bm25_word"));
    assertFalse(registry.availableRetrieverIds().contains("sapbert"));
  }

  /**
   * The job pushes its status; a frame rebuilds the catalog at once and no request asks the job
   * for anything while frames keep coming. Before this every fifth search paid 650 ms for the
   * round trip (stage, 2026-09-07).
   */
  @Test
  void aPushedFrameRebuildsTheCatalogAndNoRequestAsksTheJobWhileFramesAreFresh() {
    int[] asked = {0};
    EmbedAndRerankClient counting =
        new EmbedAndRerankClient("http://localhost:1") {
          @Override
          public Map<String, Object> getVersion() {
            asked[0]++;
            return null; // unreachable: nothing served
          }

          @Override
          public Map<String, Object> selfStatus() {
            return null;
          }
        };
    RetrieverRegistry registry = new RetrieverRegistry(repo, counting);
    assertFalse(registry.retriever("sapbert").orElseThrow().available());
    int askedAtBoot = asked[0];

    String frame =
        "{\"models\":{\"default_model\":\""
            + SAPBERT
            + "\",\"desired\":[\""
            + SAPBERT
            + "\"],\"busy\":[],\"models\":{\""
            + SAPBERT
            + "\":{\"model\":{\"name\":\""
            + SAPBERT
            + "\",\"version\":\"1.0.0\",\"project\":\""
            + PROJECT
            + "\",\"package_id\":"
            + SAPBERT_PKG
            + "},\"state\":\"ready\",\"loaded\":true,\"device\":\"cuda:0\"}},"
            + "\"rerankers\":{\"Qwen-Qwen3-Reranker-0.6B\":{\"model\":\"Qwen-Qwen3-Reranker-0.6B@1.0.1\",\"loaded\":true}}},"
            + "\"gpus\":{\"gpus\":[]},\"busy\":{},"
            + "\"readiness\":{\"status\":\"ready\",\"detail\":\"ready\"},"
            + "\"core_lib\":{\"version\":\"0.2.0\",\"commit\":\"855e9fc\"}}";
    registry.applyFrame(frame);
    assertTrue(registry.retriever("sapbert").orElseThrow().available());
    assertTrue(registry.hasReranker(QWEN_STAGE));

    registry.refresh();
    registry.availableRetrieverIds();
    assertEquals(askedAtBoot, asked[0], "a fresh frame means the job is not asked");

    // A frame from a job still loading: the stage is not offered, and says why.
    registry.applyFrame(frame.replace("\"state\":\"ready\"", "\"state\":\"loading\"")
        .replace("\"status\":\"ready\",\"detail\":\"ready\"", "\"status\":\"loading\",\"detail\":\"loading SapBERT onto a card\""));
    Retriever loading = registry.retriever("sapbert").orElseThrow();
    assertFalse(loading.available());
    assertTrue(loading.reason().contains("loading"), loading.reason());
  }

  @Test
  void aReadDuringARebuildSeesAWholeCatalogNeverAPartialOne() throws Exception {
    EmbedAndRerankClient silent =
        new EmbedAndRerankClient("http://localhost:1") {
          @Override
          public Map<String, Object> getVersion() {
            return null;
          }

          @Override
          public Map<String, Object> selfStatus() {
            return null;
          }
        };
    RetrieverRegistry registry = new RetrieverRegistry(repo, silent);
    int whole = registry.catalog().retrievers().size();
    assertTrue(whole > 3, "the test index carries vector fields");

    String ready =
        "{\"models\":{\"default_model\":\""
            + SAPBERT
            + "\",\"desired\":[\""
            + SAPBERT
            + "\"],\"busy\":[],\"models\":{\""
            + SAPBERT
            + "\":{\"model\":{\"name\":\""
            + SAPBERT
            + "\",\"version\":\"1.0.0\",\"project\":\""
            + PROJECT
            + "\",\"package_id\":"
            + SAPBERT_PKG
            + "},\"state\":\"ready\",\"loaded\":true,\"device\":\"cuda:0\"}},"
            + "\"rerankers\":{\"Qwen-Qwen3-Reranker-0.6B\":{\"model\":\"Qwen-Qwen3-Reranker-0.6B@1.0.1\",\"loaded\":true}}},"
            + "\"gpus\":{\"gpus\":[]},\"busy\":{},"
            + "\"readiness\":{\"status\":\"ready\",\"detail\":\"ready\"}}";
    String loading =
        ready
            .replace("\"state\":\"ready\"", "\"state\":\"loading\"")
            .replace("\"status\":\"ready\"", "\"status\":\"loading\"");

    // Frames four times a second, and faster: the catalog is rebuilt on every
    // one that differs. Meanwhile the readers read.
    java.util.concurrent.atomic.AtomicBoolean stop = new java.util.concurrent.atomic.AtomicBoolean();
    Thread pusher =
        new Thread(
            () -> {
              boolean flip = false;
              while (!stop.get()) {
                registry.applyFrame(flip ? ready : loading);
                flip = !flip;
              }
            });
    pusher.start();
    try {
      long until = System.currentTimeMillis() + 500;
      int reads = 0;
      while (System.currentTimeMillis() < until) {
        assertEquals(whole, registry.catalog().retrievers().size(), "a read mid-rebuild");
        assertEquals(1, registry.catalog().rerankers().size());
        reads++;
      }
      assertTrue(reads > 100, "the reads actually raced the rebuilds: " + reads);
    } finally {
      stop.set(true);
      pusher.join(2_000);
    }
  }

  @Test
  void theCatalogStatesEachFieldsTemplateTextAndTheJobsQueryTemplates() {
    EmbedAndRerankClient silent =
        new EmbedAndRerankClient("http://localhost:1") {
          @Override
          public Map<String, Object> getVersion() {
            return null;
          }

          @Override
          public Map<String, Object> selfStatus() {
            return null;
          }
        };
    RetrieverRegistry registry = new RetrieverRegistry(repo, silent);
    Map<String, Object> templated = null;
    Map<String, Object> bare = null;
    for (StageInfo s : registry.catalog().retrievers()) {
      if (!"vector".equals(s.kind())) continue;
      if ("embedding".equals(s.details().get("field"))) templated = s.details();
      if ("bare".equals(s.details().get("template"))) bare = s.details();
    }
    assertEquals("Das Konzept '{text}'", templated.get("template_text"), "as the index records it");
    assertEquals("{text}", bare.get("template_text"), "bare is the designation as written");
    assertTrue(registry.catalog().queryTemplates().isEmpty(), "nothing before the job reports");

    registry.applyFrame(
        "{\"models\":{\"models\":{}},\"readiness\":{\"status\":\"loading\"},"
            + "\"query_templates\":{\"bare\":\"{text}\",\"arctic_query\":\"query: {text}\"}}");
    assertEquals("query: {text}", registry.catalog().queryTemplates().get("arctic_query"));

    // The job going does not take its core-lib's templates with it.
    registry.producerGone();
    assertEquals("{text}", registry.catalog().queryTemplates().get("bare"));
  }

  @Test
  void aFrameThatChangesNothingTheCatalogCaresAboutIsNotARebuild() {
    EmbedAndRerankClient silent =
        new EmbedAndRerankClient("http://localhost:1") {
          @Override
          public Map<String, Object> getVersion() {
            return null;
          }

          @Override
          public Map<String, Object> selfStatus() {
            return null;
          }
        };
    RetrieverRegistry registry = new RetrieverRegistry(repo, silent);
    String frame =
        "{\"models\":{\"default_model\":\""
            + SAPBERT
            + "\",\"desired\":[\""
            + SAPBERT
            + "\"],\"busy\":[],\"models\":{\""
            + SAPBERT
            + "\":{\"model\":{\"name\":\""
            + SAPBERT
            + "\",\"version\":\"1.0.0\",\"project\":\""
            + PROJECT
            + "\",\"package_id\":"
            + SAPBERT_PKG
            + "},\"state\":\"loading\",\"loaded\":false,\"device\":\"cuda:0\","
            + "\"seconds_in_state\":1.5,\"memory_bytes\":100}},"
            + "\"rerankers\":{\"Qwen-Qwen3-Reranker-0.6B\":{\"model\":\"Qwen-Qwen3-Reranker-0.6B@1.0.1\",\"loaded\":true}}},"
            + "\"gpus\":{\"gpus\":[]},\"busy\":{},"
            + "\"readiness\":{\"status\":\"loading\",\"detail\":\"SapBERT on cuda:0\","
            + "\"progress\":{\"phase\":\"reading weights\",\"done_bytes\":100,\"total_bytes\":1000}}}";
    registry.applyFrame(frame);
    java.util.Collection<Retriever> first = registry.retrievers();
    // The same frame a quarter second later: seconds and the bytes counted moved.
    registry.applyFrame(
        frame
            .replace("\"seconds_in_state\":1.5", "\"seconds_in_state\":1.75")
            .replace("\"memory_bytes\":100", "\"memory_bytes\":900")
            .replace("\"done_bytes\":100,", "\"done_bytes\":120,"));
    assertSame(first, registry.retrievers(), "nothing the catalog cares about changed");
    // A state change is a rebuild.
    registry.applyFrame(frame.replace("\"state\":\"loading\",\"loaded\":false", "\"state\":\"ready\",\"loaded\":true"));
    assertNotSame(first, registry.retrievers());
  }

  @Test
  void aFrameBeatsAPollThatWasAskedBeforeIt() throws Exception {
    // int, 2026-09-16: the poll was asked while the proxy said "loading", its
    // answer landed after the job's first serving frame, and the catalog said
    // "the GPU job is loading" for the rest of that job's life while frames
    // saying "serving" were skipped as unchanged. The poll is held here until
    // the frame is in; its answer must then be dropped.
    java.util.concurrent.CountDownLatch polled = new java.util.concurrent.CountDownLatch(1);
    java.util.concurrent.CountDownLatch release = new java.util.concurrent.CountDownLatch(1);
    boolean[] hold = {false};
    EmbedAndRerankClient slow =
        new EmbedAndRerankClient("http://localhost:1") {
          @Override
          public Map<String, Object> selfStatus() {
            if (!hold[0]) return null;
            polled.countDown();
            try {
              release.await(5, java.util.concurrent.TimeUnit.SECONDS);
            } catch (InterruptedException e) {
              Thread.currentThread().interrupt();
            }
            return Map.of("phase", "loading", "detail", "loading the reranking model");
          }

          @Override
          public Map<String, Object> getVersion() {
            return null;
          }
        };
    RetrieverRegistry registry = new RetrieverRegistry(repo, slow);
    registry.producerGone(); // the last job went: the next read polls
    hold[0] = true;
    registry.refresh(); // submits the poll; it blocks in selfStatus
    assertTrue(polled.await(5, java.util.concurrent.TimeUnit.SECONDS), "the poll was asked");

    String frame =
        "{\"models\":{\"default_model\":\""
            + SAPBERT
            + "\",\"desired\":[\""
            + SAPBERT
            + "\"],\"busy\":[],\"models\":{\""
            + SAPBERT
            + "\":{\"model\":{\"name\":\""
            + SAPBERT
            + "\",\"version\":\"1.0.0\",\"project\":\""
            + PROJECT
            + "\",\"package_id\":"
            + SAPBERT_PKG
            + "},\"state\":\"ready\",\"loaded\":true,\"device\":\"cuda:0\"}},"
            + "\"rerankers\":{\"Qwen-Qwen3-Reranker-0.6B\":{\"model\":\"Qwen-Qwen3-Reranker-0.6B@1.0.1\",\"loaded\":true}}},"
            + "\"gpus\":{\"gpus\":[]},\"busy\":{},"
            + "\"readiness\":{\"status\":\"ready\",\"detail\":\"ready\"},"
            + "\"core_lib\":{\"version\":\"0.2.0\",\"commit\":\"855e9fc\"}}";
    registry.applyFrame(frame);
    assertTrue(registry.hasReranker(QWEN_STAGE));

    // The poll answers now, with what was true before the frame.
    release.countDown();
    long deadline = System.currentTimeMillis() + 5_000;
    while (registry.isRefreshing() && System.currentTimeMillis() < deadline) {
      Thread.sleep(10);
    }
    assertFalse(registry.isRefreshing(), "the poll completed");
    assertTrue(registry.hasReranker(QWEN_STAGE), "the frame's catalog stands");
    assertTrue(registry.retriever("sapbert").orElseThrow().available());
    // And the identical next frame is still the truth, not "unchanged" against a stale key.
    registry.applyFrame(frame);
    assertTrue(registry.hasReranker(QWEN_STAGE));
  }

  @Test
  void aJobServingTwoRerankersOffersTwoStages() {
    // The set is what makes an A/B possible: one request can put the same candidates through
    // both and show the two orders. It produced ONE stage before, under a constant id, whatever
    // the job had loaded -- so a deployment serving bge offered a stage called "qwen3_reranker".
    RetrieverRegistry registry = new RetrieverRegistry(repo, embedServiceServing());
    registry.applyFrame(
        frameJson(
            "ready",
            true,
            "ready",
            "ready",
            "{\"BAAI-bge-reranker-v2-m3\":{\"model\":\"BAAI-bge-reranker-v2-m3@1.0.0\",\"loaded\":true},"
                + "\"Qwen-Qwen3-Reranker-0.6B\":{\"model\":\"Qwen-Qwen3-Reranker-0.6B@1.0.1\",\"loaded\":true}}"));

    java.util.List<StageInfo> stages = registry.catalog().rerankers();
    assertEquals(2, stages.size(), "one stage per reranker the job serves");
    assertEquals(
        java.util.List.of("baai_bge_reranker_v2_m3", QWEN_STAGE),
        stages.stream().map(StageInfo::id).toList(),
        "ids derived from the model, in the job's order");
    assertTrue(registry.hasReranker("baai_bge_reranker_v2_m3"));
    assertTrue(registry.hasReranker(QWEN_STAGE));
    // The registry NAME rides along, because that is what the embed service is asked by --
    // sending the id would rerank with nothing and say nothing.
    assertEquals(
        "BAAI-bge-reranker-v2-m3", stages.get(0).details().get("reranker"));
    assertEquals(
        "BAAI-bge-reranker-v2-m3@1.0.0", stages.get(0).details().get("model"));
  }

  @Test
  void aJobServingNoRerankerOffersNoStage() {
    // Not one unavailable stage: there is no model to name it after, and an empty list is what
    // "this deployment does not rerank" looks like on /pipelines.
    RetrieverRegistry registry = new RetrieverRegistry(repo, embedServiceServing());
    registry.applyFrame(frameJson("ready", true, "ready", "ready", "{}"));
    assertTrue(registry.catalog().rerankers().isEmpty());
  }

  @Test
  void oneRerankerLoadingIsUnavailableWhileTheOtherServes() {
    RetrieverRegistry registry = new RetrieverRegistry(repo, embedServiceServing());
    registry.applyFrame(
        frameJson(
            "ready",
            true,
            "ready",
            "ready",
            "{\"BAAI-bge-reranker-v2-m3\":{\"model\":\"BAAI-bge-reranker-v2-m3@1.0.0\",\"loaded\":true},"
                + "\"Qwen-Qwen3-Reranker-0.6B\":{\"model\":\"Qwen-Qwen3-Reranker-0.6B@1.0.1\",\"loaded\":false}}"));
    assertTrue(registry.hasReranker("baai_bge_reranker_v2_m3"));
    assertFalse(registry.hasReranker(QWEN_STAGE), "still loading is not servable");
    assertEquals(
        "the GPU job is still loading this reranker",
        registry.reranker(QWEN_STAGE).orElseThrow().reason());
  }

  @Test
  void aRerankerIdIsDerivedFromItsRegistryName() {
    assertEquals("baai_bge_reranker_v2_m3", RetrieverRegistry.rerankerId("BAAI-bge-reranker-v2-m3"));
    assertEquals("qwen_qwen3_reranker_0_6b", RetrieverRegistry.rerankerId("Qwen-Qwen3-Reranker-0.6B"));
    // Derived, not listed: a deployment can serve a reranker nobody wrote down here and it is
    // still addressable.
    assertEquals("mixedbread_ai_mxbai_rerank_large_v2",
        RetrieverRegistry.rerankerId("mixedbread-ai/mxbai-rerank-large-v2"));
  }

  static String frameJson(String modelState, boolean loaded, String readinessStatus, String detail, Object rerankers) {
    return "{\"models\":{\"default_model\":\""
        + SAPBERT
        + "\",\"desired\":[\""
        + SAPBERT
        + "\"],\"busy\":[],\"models\":{\""
        + SAPBERT
        + "\":{\"model\":{\"name\":\""
        + SAPBERT
        + "\",\"version\":\"1.0.0\",\"project\":\""
        + PROJECT
        + "\",\"package_id\":"
        + SAPBERT_PKG
        + "},\"state\":\"" + modelState + "\",\"loaded\":" + loaded + ",\"device\":\"cuda:0\"}},"
        + "\"rerankers\":" + rerankers + "},"
        + "\"gpus\":{\"gpus\":[]},\"busy\":{},"
        + "\"readiness\":{\"status\":\"" + readinessStatus + "\",\"detail\":\"" + detail + "\"},"
        + "\"core_lib\":{\"version\":\"0.2.0\",\"commit\":\"855e9fc\"}}";
  }

  @Test
  void aJobReplacedByAnotherEndsWithTheNewJobsCatalog() throws Exception {
    // int, 2026-09-16, the "reranker off and on again" gate, twice: the job was
    // serving with its reranker for two minutes and the catalog said "the GPU job
    // is loading" throughout. The sequence a restart produces, frame by frame.
    boolean[] hold = {false};
    java.util.concurrent.CountDownLatch polled = new java.util.concurrent.CountDownLatch(1);
    java.util.concurrent.CountDownLatch release = new java.util.concurrent.CountDownLatch(1);
    EmbedAndRerankClient proxy =
        new EmbedAndRerankClient("http://localhost:1") {
          @Override
          public Map<String, Object> selfStatus() {
            if (!hold[0]) return null;
            polled.countDown();
            try {
              release.await(5, java.util.concurrent.TimeUnit.SECONDS);
            } catch (InterruptedException e) {
              Thread.currentThread().interrupt();
            }
            return Map.of("phase", "loading", "detail", "loading the reranking model");
          }

          @Override
          public Map<String, Object> getVersion() {
            return null;
          }
        };
    RetrieverRegistry registry = new RetrieverRegistry(repo, proxy);
    String on = frameJson("ready", true, "ready", "ready", QWEN_SERVED);
    String off = frameJson("ready", true, "ready", "ready", "null");
    // Job A: on. Job B: off (the first leg). Job C: on again.
    registry.applyFrame(on);
    assertTrue(registry.hasReranker(QWEN_STAGE));
    registry.producerGone();
    registry.applyFrame(frameJson("loading", false, "loading", "loading BioLORD", "null"));
    registry.applyFrame(off);
    assertFalse(registry.hasReranker(QWEN_STAGE));
    registry.producerGone();
    hold[0] = true;
    registry.refresh(); // between jobs: the proxy is asked, and answers slowly
    assertTrue(polled.await(5, java.util.concurrent.TimeUnit.SECONDS));
    registry.applyFrame(frameJson("loading", false, "loading", "loading the reranking model onto the GPU", QWEN_LOADING));
    registry.applyFrame(on);
    release.countDown();
    long deadline = System.currentTimeMillis() + 5_000;
    while (registry.isRefreshing() && System.currentTimeMillis() < deadline) Thread.sleep(10);
    assertTrue(registry.hasReranker(QWEN_STAGE), "the reranker stage follows the new job");
    for (int i = 0; i < 3; i++) registry.applyFrame(on);
    assertTrue(registry.hasReranker(QWEN_STAGE));
    assertTrue(registry.retriever("sapbert").orElseThrow().available());
  }

  @Test
  void theJobGoingMakesEveryVectorStageUnavailableAtOnceAndAsksTheProxyNext() {
    int[] asked = {0};
    EmbedAndRerankClient counting =
        new EmbedAndRerankClient("http://localhost:1") {
          @Override
          public Map<String, Object> getVersion() {
            asked[0]++;
            return null;
          }

          @Override
          public Map<String, Object> selfStatus() {
            return null;
          }
        };
    RetrieverRegistry registry = new RetrieverRegistry(repo, counting);
    String frame =
        "{\"models\":{\"default_model\":\""
            + SAPBERT
            + "\",\"desired\":[\""
            + SAPBERT
            + "\"],\"busy\":[],\"models\":{\""
            + SAPBERT
            + "\":{\"model\":{\"name\":\""
            + SAPBERT
            + "\",\"version\":\"1.0.0\",\"project\":\""
            + PROJECT
            + "\",\"package_id\":"
            + SAPBERT_PKG
            + "},\"state\":\"ready\",\"loaded\":true,\"device\":\"cuda:0\"}},"
            + "\"rerankers\":{\"Qwen-Qwen3-Reranker-0.6B\":{\"model\":\"Qwen-Qwen3-Reranker-0.6B@1.0.1\",\"loaded\":true}}},"
            + "\"gpus\":{\"gpus\":[]},\"busy\":{},"
            + "\"readiness\":{\"status\":\"ready\",\"detail\":\"ready\"},"
            + "\"core_lib\":{\"version\":\"0.2.0\",\"commit\":\"855e9fc\"}}";
    registry.applyFrame(frame);
    assertTrue(registry.retriever("sapbert").orElseThrow().available());
    assertTrue(registry.hasReranker(QWEN_STAGE));
    int askedBefore = asked[0];

    // The push socket closed: the frame's "ready" is not the catalog of a job
    // that is gone. Unavailable now, with the reason, in this thread.
    registry.producerGone();
    Retriever gone = registry.retriever("sapbert").orElseThrow();
    assertFalse(gone.available());
    assertTrue(gone.reason().contains("not reporting"), gone.reason());
    assertFalse(registry.hasReranker(QWEN_STAGE));
    // And the proxy is asked what the job is doing now, behind the next read.
    registry.refresh();
    long deadline = System.currentTimeMillis() + 5_000;
    while (asked[0] <= askedBefore && System.currentTimeMillis() < deadline) {
      try {
        Thread.sleep(20);
      } catch (InterruptedException e) {
        Thread.currentThread().interrupt();
        break;
      }
    }
    assertTrue(asked[0] > askedBefore, "the proxy is asked once the job stopped reporting");
  }

  @Test
  void modelTheEmbedServiceCannotServeIsUnavailableWithTheReason() {
    RetrieverRegistry registry =
        new RetrieverRegistry(repo, embedServiceServing(SAPBERT));

    Retriever biolord = registry.retriever("biolord").orElseThrow();
    assertFalse(
        biolord.available(),
        "a BioLORD field queried with a SapBERT query vector must not be offered");
    assertTrue(biolord.reason().contains("FremyCompany-BioLORD-2023-M"), biolord.reason());
    assertFalse(registry.availableRetrieverIds().contains("biolord"));

    // Unavailable, but still listed — "not built" and "not currently servable" are different
    // answers and a caller needs to be able to tell them apart.
    assertTrue(
        registry.catalog().retrievers().stream().anyMatch(s -> s.id().equals("biolord")),
        "an unavailable retriever must still be discoverable");
  }

  /**
   * The point of the whole multi-model change: one embed service serving both models makes both
   * of the index's model fields queryable in the same request, each with its own query vector.
   */
  @Test
  void anEmbedServiceServingBothModelsMakesBothAvailable() {
    RetrieverRegistry registry =
        new RetrieverRegistry(repo, embedServiceServing(SAPBERT, BIOLORD));

    Retriever sapbert = registry.retriever("sapbert").orElseThrow();
    Retriever biolord = registry.retriever("biolord").orElseThrow();
    assertTrue(sapbert.available(), sapbert.reason());
    assertTrue(biolord.available(), biolord.reason());

    // Each carries the embed-service model name its query vectors must come from — that is what
    // makes "one /embed/batch call per model" possible instead of one shared default.
    assertEquals("cambridgeltl-SapBERT-UMLS-2020AB-all-lang-from-XLMR-large", sapbert.embedModel());
    assertEquals("FremyCompany-BioLORD-2023-M", biolord.embedModel());
    assertNotEquals(sapbert.vectorField(), biolord.vectorField());
  }

  @Test
  void anEmbedServiceThatNamesNoModelsServesNoVectorRetrievers() {
    // Only the flat embedding_fingerprint, no model list. That fingerprint says a model was used
    // but not WHICH, so a match against it was always a guess: two different models can be
    // configured behind the same older service and the index cannot tell them apart. Support for
    // it is gone, so every vector retriever is unavailable and says why.
    RetrieverRegistry registry = new RetrieverRegistry(repo, legacyEmbedService(SAPBERT));

    Retriever sapbert = registry.retriever("sapbert").orElseThrow();
    assertFalse(sapbert.available());
    assertFalse(registry.retriever("biolord").orElseThrow().available());
    // Lexical retrieval does not depend on the embed service and must keep working.
    assertTrue(registry.retriever("bm25_word").orElseThrow().available());
  }

  @Test
  void lexicalRetrieversNameNoEmbedModel() {
    RetrieverRegistry registry = new RetrieverRegistry(repo, embedServiceServing(SAPBERT));
    assertNull(registry.retriever("bm25_word").orElseThrow().embedModel());
  }

  @Test
  void switchingTheEmbedServiceModelSwitchesWhichRetrieverIsAvailable() {
    RetrieverRegistry serving_biolord =
        new RetrieverRegistry(repo, embedServiceServing(BIOLORD));

    assertTrue(serving_biolord.retriever("biolord").orElseThrow().available());
    assertFalse(serving_biolord.retriever("sapbert").orElseThrow().available());
  }

  @Test
  void anUnreachableEmbedServiceMakesVectorRetrieversUnavailableNotWrong() {
    RetrieverRegistry registry = new RetrieverRegistry(repo, embedServiceServing());

    Retriever sapbert = registry.retriever("sapbert").orElseThrow();
    assertFalse(sapbert.available());
    assertTrue(sapbert.reason().contains("unreachable"), sapbert.reason());

    // Lexical retrievers do not depend on the embed service and must stay usable.
    assertTrue(registry.retriever("bm25_word").orElseThrow().available());
  }

  @Test
  void everyVectorFieldGetsAnAnnAndAnExhaustiveRetriever() {
    RetrieverRegistry registry = new RetrieverRegistry(repo, embedServiceServing(SAPBERT));

    // Both sides of the ANN-recall-loss comparison are first-class names, because that
    // difference is a measurement the benchmark takes.
    assertTrue(registry.retriever("sapbert").isPresent());
    assertTrue(registry.retriever("sapbert_exact").isPresent());
    assertTrue(registry.retriever("sapbert_bare").isPresent());
    assertTrue(registry.retriever("sapbert_bare_exact").isPresent());

    assertEquals(
        SAPBERT_BARE_FIELD, registry.retriever("sapbert_bare").orElseThrow().vectorField());
  }

  /**
   * A field whose recorded dimension disagrees with Lucene's must not be offered.
   *
   * <p>This is the case fingerprints cannot catch. The float16 incident had a correct model, a
   * correct variant and a matching fingerprint; only the width was wrong, because the bytes were
   * reinterpreted on the way in. Availability therefore has to consider what Lucene actually
   * opened, not only who produced it.
   */
  @Test
  void aFieldWhoseDimensionDisagreesWithLuceneIsUnavailable() throws IOException {
    Path dir = Files.createTempDirectory("dim-mismatch");
    // The bare field really holds 4-dimensional vectors; claim 1024, as a misread
    // float16 column would have.
    Files.writeString(
        dir.resolve("index-metadata.json"),
        """
        {
          "core_lib": {"version": "0.2.0", "commit": "855e9fc"},
          "vector_fields": {
            "embedding": {"model": {"name": "%s", "version": "1.0.0",
                                    "project": "%s", "package_id": %d},
                          "variant": "templated", "template": "concept_sentence_de", "dimensions": 4},
            "%s": {"model": {"name": "%s", "version": "1.0.0",
                             "project": "%s", "package_id": %d},
                   "variant": "bare", "template": "bare", "dimensions": 1024}
          }
        }
        """
            .formatted(SAPBERT, PROJECT, SAPBERT_PKG,
                       SAPBERT_BARE_FIELD, SAPBERT, PROJECT, SAPBERT_PKG));

    LuceneConfig config = new LuceneConfig(dir.resolve("index"));
    try (IndexWriter writer = new IndexWriter(config.getIndex(), config.getIndexWriterConfig())) {
      Document doc = new Document();
      doc.add(ConceptField.URL.createField("http://fhir.de/CodeSystem/bfarm/icd-10-gm"));
      doc.add(ConceptField.VERSION.createField("2026"));
      doc.add(ConceptField.CODE.createField("E11"));
      doc.add(ConceptField.TEXT_RAW.createField("Diabetes"));
      doc.add(ConceptField.TEXT_WORD.createField("Diabetes", "de"));
      doc.add(ConceptField.TEXT_GRAM3_WB.createField("Diabetes", "de"));
      doc.add(ConceptField.EMBEDDING.createField(new float[] {1f, 0f, 0f, 0f}));
      doc.add(
          new KnnFloatVectorField(
              SAPBERT_BARE_FIELD, new float[] {0f, 1f, 0f, 0f}, VectorSimilarityFunction.COSINE));
      writer.addDocument(doc);
    }

    SsbConfiguration conf = new SsbConfiguration();
    conf.setWorkingDir(dir.toString());
    conf.setEmbedGenerationUrl("http://localhost:1");
    ConceptRepository mismatched = new ConceptRepository(conf);

    RetrieverRegistry registry =
        new RetrieverRegistry(mismatched, embedServiceServing(SAPBERT));

    // The honest field is offered; the one claiming a width it does not have is not.
    assertTrue(registry.retriever("sapbert").orElseThrow().available());

    Retriever bare = registry.retriever("sapbert_bare").orElseThrow();
    assertFalse(bare.available(), "a width the field does not have must not be queryable");
    assertTrue(bare.reason().contains("1024"), bare.reason());
    assertTrue(bare.reason().contains("4"), bare.reason());
  }

  /**
   * An index that does not name the template each field was built from is refused outright.
   *
   * <p>Strict on purpose. The alternative — defaulting the missing name to "templated" — would let
   * an index built before the name existed serve retrievers whose ids claim a template nobody
   * recorded, and a benchmark run against it could not be traced back to the code that wrote the
   * strings. That is the whole point of recording the name, so a half-described index stops the
   * service instead.
   */
  @Test
  void anIndexThatNamesNoTemplateIsRefused() throws IOException {
    Path dir = Files.createTempDirectory("no-template");
    Files.writeString(
        dir.resolve("index-metadata.json"),
        """
        {
          "core_lib": {"version": "0.2.0", "commit": "855e9fc"},
          "vector_fields": {
            "embedding": {"model": {"name": "%s", "version": "1.0.0",
                                    "project": "%s", "package_id": %d},
                          "variant": "templated", "dimensions": 4}
          }
        }
        """
            .formatted(SAPBERT, PROJECT, SAPBERT_PKG));

    LuceneConfig config = new LuceneConfig(dir.resolve("index"));
    try (IndexWriter writer = new IndexWriter(config.getIndex(), config.getIndexWriterConfig())) {
      Document doc = new Document();
      doc.add(ConceptField.URL.createField("http://fhir.de/CodeSystem/bfarm/icd-10-gm"));
      doc.add(ConceptField.VERSION.createField("2026"));
      doc.add(ConceptField.CODE.createField("E11"));
      doc.add(ConceptField.TEXT_RAW.createField("Diabetes"));
      doc.add(ConceptField.TEXT_WORD.createField("Diabetes", "de"));
      doc.add(ConceptField.TEXT_GRAM3_WB.createField("Diabetes", "de"));
      doc.add(ConceptField.EMBEDDING.createField(new float[] {1f, 0f, 0f, 0f}));
      writer.addDocument(doc);
    }

    SsbConfiguration conf = new SsbConfiguration();
    conf.setWorkingDir(dir.toString());
    conf.setEmbedGenerationUrl("http://localhost:1");
    ConceptRepository untemplated = new ConceptRepository(conf);

    IllegalStateException thrown =
        assertThrows(
            IllegalStateException.class,
            () -> new RetrieverRegistry(untemplated, embedServiceServing(SAPBERT)));
    assertTrue(thrown.getMessage().contains("template"), thrown.getMessage());
  }

  /** The retriever id comes from the template name, not from the variant label. */
  @Test
  void retrieverIdsAndDetailsCarryTheTemplateName() {
    RetrieverRegistry registry = new RetrieverRegistry(repo, embedServiceServing(SAPBERT));

    // concept_sentence_de is the unsuffixed one; every other template names itself in the id.
    assertEquals(
        "concept_sentence_de", registry.retriever("sapbert").orElseThrow().template());
    assertEquals("bare", registry.retriever("sapbert_bare").orElseThrow().template());

    assertEquals(
        "bare",
        registry.retriever("sapbert_bare").orElseThrow().toStageInfo().details().get("template"));
  }

  @Test
  void lexicalRetrieversDoNotDependOnAnyModel() {
    RetrieverRegistry registry = new RetrieverRegistry(repo, embedServiceServing(SAPBERT));

    for (String id : new String[] {"bm25_word", "bm25_3gram_wb"}) {
      Retriever retriever = registry.retriever(id).orElseThrow();
      assertTrue(retriever.available());
      assertFalse(retriever.isVector());
      assertNull(retriever.model());
      assertEquals("bm25", retriever.scoreType());
    }
  }

  @Test
  void ollamaExpanderIsDeclaredButNotAvailable() {
    RetrieverRegistry registry = new RetrieverRegistry(repo, embedServiceServing(SAPBERT));

    StageInfo ollama = registry.expander(RetrieverRegistry.EXPANDER_OLLAMA).orElseThrow();
    assertFalse(ollama.available());
    assertNotNull(ollama.reason());
  }

  /**
   * The package_id guard, which was not guarding anything.
   *
   * <p>Identity fields are compared as whatever JSON type they arrived as. package_id comes out of
   * index-metadata.json as a NUMBER, and the comparison used a helper that returns null for
   * anything that is not a String — so it compared null against null and answered "same model" for
   * two different uploads of the same name and version. That is precisely the case the field
   * exists to catch: nothing guarantees a re-upload holds the same weights.
   */
  @Test
  void aDifferentUploadOfTheSameModelIsADifferentModel() {
    Map<String, Object> index =
        Map.of("name", "m", "version", "1.0.0", "project", "12634", "package_id", 41207);
    Map<String, Object> sameUpload =
        Map.of("name", "m", "version", "1.0.0", "project", "12634", "package_id", 41207);
    Map<String, Object> reUploaded =
        Map.of("name", "m", "version", "1.0.0", "project", "12634", "package_id", 99999);

    assertTrue(RetrieverRegistry.sameModel(index, sameUpload));
    assertFalse(
        RetrieverRegistry.sameModel(index, reUploaded),
        "a different package_id is a different upload, whatever JSON type it arrived as");
  }

  /**
   * A number written as a string is the same identity.
   *
   * <p>The two sides come from different systems — the index's metadata and the embed service's
   * /version — and nothing makes them agree on JSON types. Comparing them by what they SAY is the
   * only comparison that survives that.
   */
  @Test
  void identityDoesNotDependOnHowTheNumberWasWritten() {
    assertTrue(
        RetrieverRegistry.sameModel(
            Map.of("name", "m", "version", "1.0.0", "project", "12634", "package_id", 41207),
            Map.of("name", "m", "version", "1.0.0", "project", "12634", "package_id", "41207")));
  }

  /** What the frontend shows as a stage's index_fingerprint: no nulls in it. */
  @Test
  void theRenderedIdentityCarriesTheNumbersItWasGiven() {
    String rendered =
        RetrieverRegistry.describe(
            Map.of("name", "m", "version", "1.0.0", "project", "12634", "package_id", 41207));
    assertEquals("m@1.0.0 (12634/-/packages/41207)", rendered);
    assertFalse(rendered.contains("null"), rendered);
  }
}
