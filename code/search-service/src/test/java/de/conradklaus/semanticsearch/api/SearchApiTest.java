package de.conradklaus.semanticsearch.api;

import static org.junit.jupiter.api.Assertions.*;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.post;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.jsonPath;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

import de.conradklaus.semanticsearch.SsbConfiguration;
import de.conradklaus.semanticsearch.clients.embedclient.EmbedAndRerankClient;
import de.conradklaus.semanticsearch.controller.ApiExceptionHandler;
import de.conradklaus.semanticsearch.controller.SearchController;
import de.conradklaus.semanticsearch.repository.config.LuceneConfig;
import de.conradklaus.semanticsearch.repository.model.ConceptField;
import de.conradklaus.semanticsearch.repository.service.ConceptRepository;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import org.apache.lucene.document.Document;
import org.apache.lucene.index.IndexWriter;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.springframework.http.MediaType;
import org.springframework.test.web.servlet.MockMvc;
import org.springframework.test.web.servlet.setup.MockMvcBuilders;

/**
 * The HTTP contract: the response envelope, that GET and POST produce the same one, and that
 * caller mistakes come back as usable 4xx problems.
 *
 * <p>Everything here uses the lexical retrievers, which need no embed service — the vector path's
 * own guarantees are covered in {@link RetrieverRegistryTest}.
 */
class SearchApiTest {

  static final String ICD = "http://fhir.de/CodeSystem/bfarm/icd-10-gm";
  static final String OPS = "http://fhir.de/CodeSystem/bfarm/ops";

  @TempDir static Path workingDir;
  static MockMvc mvc;

  @BeforeAll
  static void setUp() throws IOException {
    Files.writeString(
        workingDir.resolve("index-metadata.json"),
        "{\"core_lib\": {\"version\": \"0.2.0\", \"commit\": \"855e9fc\"},"
            // The builder commit is what a client compares against its own build to
            // decide whether it is describing the index that is actually loaded.
            + "\"builder\": {\"version\": \"0.2.0\", \"commit\": \"32fb0474\"},"
            + "\"build_timestamp\": \"2026-08-01T00:00:00Z\","
            + "\"vector_fields\": {\"embedding\": {"
            + "\"model\": {\"name\": \"cambridgeltl-SapBERT-UMLS-2020AB-all-lang-from-XLMR-large\","
            + "\"version\": \"1.0.0\", \"project\": \"registry\", \"package_id\": 9953},"
            + "\"variant\": \"templated\","
            + "\"template\": \"concept_sentence_de\","
            + "\"dimensions\": 4}}}");

    LuceneConfig config = new LuceneConfig(workingDir.resolve("index"));
    try (IndexWriter writer = new IndexWriter(config.getIndex(), config.getIndexWriterConfig())) {
      addDoc(writer, ICD, "2026", "E11", "Diabetes mellitus Typ 2");
      addDoc(writer, ICD, "2025", "E10", "Diabetes mellitus Typ 1");
      addDoc(writer, OPS, "2026", "5-511", "Cholezystektomie");
    }

    SsbConfiguration conf = conf();
    ConceptRepository repo = new ConceptRepository(conf);
    EmbedAndRerankClient embedClient = unreachableEmbedClient();
    RetrieverRegistry registry = new RetrieverRegistry(repo, embedClient);
    SearchService service = new SearchService(repo, registry, embedClient, conf);

    mvc =
        MockMvcBuilders.standaloneSetup(
                new SearchController(service),
                // null BuildProperties and an empty commit: a jar built without the
                // build-info goal (an IDE run, or this test) still reports what it
                // can rather than refusing to construct over a provenance field.
                new de.conradklaus.semanticsearch.controller.CatalogController(
                    registry, repo, null, "", "f1cd671"))
            .setControllerAdvice(new ApiExceptionHandler())
            .build();
  }

  static SsbConfiguration conf() {
    SsbConfiguration conf = new SsbConfiguration();
    conf.setWorkingDir(workingDir.toString());
    conf.setEmbedGenerationUrl("http://localhost:1");
    conf.setBatchParallelism(2);
    return conf;
  }

  /** Reachable enough to report a core-lib, on a port nothing is listening on. */
  /**
   * An embed service that is up and NAMES its rerankers, which is what makes a rerank stage
   * addressable: a job that does not report them offers one unavailable stage carrying the reason,
   * because a stage nobody can name cannot be held to a pin. The reranker itself is never called
   * here -- these tests are about resolving a pipeline, not about running one.
   */
  static EmbedAndRerankClient unreachableEmbedClient() {
    return new EmbedAndRerankClient("http://localhost:1") {
      @Override
      public Map<String, Object> getVersion() {
        return Map.of(
            "core_lib", Map.of("version", "0.2.0", "commit", "855e9fc"),
            "rerankers",
                Map.of(
                    RERANKER_NAME,
                    Map.of("model", RERANKER_NAME + "@1.0.0", "loaded", true)));
      }
    };
  }

  /** The reranker the stubbed job serves, and the stage id derived from it. */
  static final String RERANKER_NAME = "BAAI-bge-reranker-v2-m3";
  static final String RERANKER_STAGE = "baai_bge_reranker_v2_m3";

  static void addDoc(IndexWriter writer, String url, String version, String code, String text)
      throws IOException {
    Document doc = new Document();
    doc.add(ConceptField.URL.createField(url));
    doc.add(ConceptField.VERSION.createField(version));
    doc.add(ConceptField.CODE.createField(code));
    doc.add(ConceptField.TEXT_RAW.createField(text));
    doc.add(ConceptField.TEXT_WORD.createField(text, "de"));
    doc.add(ConceptField.TEXT_GRAM3_WB.createField(text, "de"));
    doc.add(ConceptField.EMBEDDING.createField(new float[] {1f, 0f, 0f, 0f}));
    writer.addDocument(doc);
  }

  // ================================================================================================

  @Test
  void indexEndpointCarriesProvenance() throws Exception {
    // It carried embedding_fingerprint after that key stopped being written, so it
    // reported null on every request and a caller recording provenance recorded
    // nothing. Nothing failed, which is why this is asserted.
    mvc
        .perform(get("/api/v1/index"))
        .andExpect(status().isOk())
        .andExpect(jsonPath("$.core_lib.commit").value("855e9fc"))
        .andExpect(jsonPath("$.core_lib.version").value("0.2.0"))
        .andExpect(jsonPath("$.embedding_fingerprint").doesNotExist());
  }

  @Test
  void identityCarriesProvenanceAndNoAvailability() throws Exception {
    // The whole point of the endpoint is what it LEAVES OUT. available_retrievers is
    // the one field on /api/v1/index that cannot be answered from this process, and
    // a caller polling for "which index is loaded" must not pay for it.
    mvc
        .perform(get("/api/v1/index/identity"))
        .andExpect(status().isOk())
        .andExpect(jsonPath("$.core_lib.commit").value("855e9fc"))
        .andExpect(jsonPath("$.builder.commit").value("32fb0474"))
        .andExpect(jsonPath("$.documents").value(3))
        .andExpect(jsonPath("$.segments").exists())
        .andExpect(jsonPath("$.service.name").value("search-service"))
        // The core-lib this build was compiled against, beside the index's own:
        // /system compares the two.
        .andExpect(jsonPath("$.service.core_lib.commit").value("f1cd671"))
        .andExpect(jsonPath("$.available_retrievers").doesNotExist());
  }

  @Test
  void identityTouchesNothingRemote() throws Exception {
    // Pinned against a registry that throws on every call rather than asserted by
    // reading the method: availability happens to be resolved once at construction
    // today, so a change making it live would turn every page view into a job
    // submission on a deployment whose embed service is a SLURM job started on
    // demand -- and nothing would fail, which is why this is a test.
    ConceptRepository repo = new ConceptRepository(conf());
    RetrieverRegistry hostile =
        new RetrieverRegistry(repo, unreachableEmbedClient()) {
          @Override
          public List<String> availableRetrieverIds() {
            throw new AssertionError("identity asked the embed service");
          }

          @Override
          public RetrieverCatalog catalog() {
            throw new AssertionError("identity asked the embed service");
          }
        };
    MockMvc isolated =
        MockMvcBuilders.standaloneSetup(
                new de.conradklaus.semanticsearch.controller.CatalogController(
                    hostile, repo, null, "", ""))
            .build();

    isolated
        .perform(get("/api/v1/index/identity"))
        .andExpect(status().isOk())
        .andExpect(jsonPath("$.core_lib.commit").value("855e9fc"));
  }

  @Test
  void identityAnswersWhileTheEmbedServiceHoldsEveryRequest() throws Exception {
    // What slurm-proxy does while the GPU job restarts: it accepts the request and holds it until
    // the new job serves. The test above used a port that refuses at once, so identity asking the
    // embed service for its /version still passed -- and on int it took 25 s during a restart
    // (2026-10-19), long enough for the frontend to call the search service unresponsive.
    com.sun.net.httpserver.HttpServer holding =
        com.sun.net.httpserver.HttpServer.create(new java.net.InetSocketAddress("127.0.0.1", 0), 0);
    holding.setExecutor(java.util.concurrent.Executors.newCachedThreadPool());
    holding.createContext(
        "/",
        exchange -> {
          try {
            Thread.sleep(60_000);
          } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
          }
          exchange.close();
        });
    holding.start();
    try {
      SsbConfiguration held = conf();
      held.setEmbedGenerationUrl("http://127.0.0.1:" + holding.getAddress().getPort());
      ConceptRepository repo = new ConceptRepository(held);
      RetrieverRegistry registry = new RetrieverRegistry(repo, unreachableEmbedClient());
      MockMvc isolated =
          MockMvcBuilders.standaloneSetup(
                  new de.conradklaus.semanticsearch.controller.CatalogController(
                      registry, repo, null, "", ""))
              .build();
      assertTimeoutPreemptively(
          java.time.Duration.ofSeconds(3),
          () ->
              isolated
                  .perform(get("/api/v1/index/identity"))
                  .andExpect(status().isOk())
                  .andExpect(jsonPath("$.documents").value(3)));
    } finally {
      holding.stop(0);
    }
  }

  @Test
  void postReturnsOneEntryPerQueryInRequestOrder() throws Exception {
    mvc.perform(
            post("/api/v1/search")
                .contentType(MediaType.APPLICATION_JSON)
                .content(
                    """
                    {"queries": ["Cholezystektomie", "Diabetes"],
                     "retrievers": ["bm25_word"], "limit": 5}
                    """))
        .andExpect(status().isOk())
        .andExpect(jsonPath("$.results.length()").value(2))
        .andExpect(jsonPath("$.results[0].query").value("Cholezystektomie"))
        .andExpect(jsonPath("$.results[1].query").value("Diabetes"))
        .andExpect(jsonPath("$.results[0].retrievers[0].id").value("bm25_word"))
        .andExpect(jsonPath("$.results[0].retrievers[0].score").value("bm25"))
        .andExpect(jsonPath("$.results[0].retrievers[0].matches[0].code").value("5-511"))
        .andExpect(jsonPath("$.results[0].retrievers[0].matches[0].rank").value(1))
        // The response echoes the index's own statement of what built it, which is
        // what a benchmark records: a number is only comparable to another one
        // measured against the same core-lib.
        .andExpect(jsonPath("$.index.core_lib.commit").value("855e9fc"));
  }

  /** The GET is a projection of the POST, not a second data model. */
  @Test
  void getReturnsTheSameEnvelopeAsPost() throws Exception {
    String viaGet =
        mvc.perform(get("/api/v1/search").param("q", "Diabetes").param("retrieve", "bm25_word"))
            .andExpect(status().isOk())
            .andReturn()
            .getResponse()
            .getContentAsString();

    String viaPost =
        mvc.perform(
                post("/api/v1/search")
                    .contentType(MediaType.APPLICATION_JSON)
                    .content(
                        "{\"queries\": [\"Diabetes\"], \"retrievers\": [\"bm25_word\"],"
                            + " \"limit\": 10}"))
            .andExpect(status().isOk())
            .andReturn()
            .getResponse()
            .getContentAsString();

    // Compared WITHOUT the timings. The claim is that one parser serves both
    // verbs — same envelope, same fields, same order — and the timings are the
    // one part of the envelope that is a measurement of this request rather
    // than a fact about the answer: two calls that agree on every result will
    // always disagree by microseconds here.
    assertEquals(withoutTimings(viaPost), withoutTimings(viaGet));
    // And both HAVE them, which is the other half of the claim.
    assertTrue(viaGet.contains("\"timings\""), viaGet);
    assertTrue(viaPost.contains("\"timings\""), viaPost);
  }

  /** The response envelope with its per-request measurement removed. */
  private static String withoutTimings(String json) {
    return json.replaceAll(",\"timings\":\\{[^}]*\\}", "");
  }

  @Test
  void eachPipelineProducesItsOwnRankedList() throws Exception {
    mvc.perform(
            post("/api/v1/search")
                .contentType(MediaType.APPLICATION_JSON)
                .content(
                    """
                    {"queries": ["Diabetes"],
                     "retrievers": ["bm25_word", "bm25_3gram_wb"]}
                    """))
        .andExpect(status().isOk())
        .andExpect(jsonPath("$.results[0].retrievers.length()").value(2))
        .andExpect(jsonPath("$.results[0].retrievers[0].id").value("bm25_word"))
        .andExpect(jsonPath("$.results[0].retrievers[1].id").value("bm25_3gram_wb"));
  }

  @Test
  void systemFilterCanPinAVersion() throws Exception {
    // Both E10 (2025) and E11 (2026) match the term; pinning the version selects one.
    mvc.perform(
            post("/api/v1/search")
                .contentType(MediaType.APPLICATION_JSON)
                .content(
                    """
                    {"queries": ["Diabetes"], "retrievers": ["bm25_word"],
                     "systems": ["http://fhir.de/CodeSystem/bfarm/icd-10-gm|2025"]}
                    """))
        .andExpect(status().isOk())
        .andExpect(jsonPath("$.results[0].retrievers[0].matches.length()").value(1))
        .andExpect(jsonPath("$.results[0].retrievers[0].matches[0].code").value("E10"));
  }

  @Test
  void limitCountsConcepts() throws Exception {
    mvc.perform(
            post("/api/v1/search")
                .contentType(MediaType.APPLICATION_JSON)
                .content(
                    "{\"queries\": [\"Diabetes\"], \"retrievers\": [\"bm25_word\"],"
                        + " \"limit\": 1}"))
        .andExpect(status().isOk())
        .andExpect(jsonPath("$.results[0].retrievers[0].matches.length()").value(1));
  }

  @Test
  void resultsCarryWhatActuallyRan() throws Exception {
    mvc.perform(
            get("/api/v1/search").param("q", "Diabetes").param("retrieve", "bm25_word"))
        .andExpect(status().isOk())
        .andExpect(jsonPath("$.results[0].retrievers[0].provenance.retrieve").value("bm25_word"))
        .andExpect(jsonPath("$.results[0].retrievers[0].provenance.mode").value("BM25_WORD"));
  }

  // ================================================================================================
  // Caller mistakes are 4xx with a reason, not 500 with an empty body
  // ================================================================================================

  @Test
  void unknownRetrieverListsTheAvailableOnes() throws Exception {
    mvc.perform(
            post("/api/v1/search")
                .contentType(MediaType.APPLICATION_JSON)
                .content("{\"queries\": [\"x\"], \"retrievers\": [\"sapbrt\"]}"))
        .andExpect(status().isBadRequest())
        .andExpect(jsonPath("$.title").value("Unknown retriever"))
        .andExpect(jsonPath("$.detail").value(org.hamcrest.Matchers.containsString("bm25_word")));
  }

  /**
   * `candidates` is not a pipeline field. It lives inside the rerank stage, which is what makes
   * "a candidate pool without a reranker" unrepresentable rather than something the server has to
   * detect and reject.
   */
  @Test
  void candidatesIsNotAPipelineField() throws Exception {
    mvc.perform(
            post("/api/v1/search")
                .contentType(MediaType.APPLICATION_JSON)
                .content(
                    """
                    {"queries": ["x"],
                     "retrievers": [{"retrieve": "bm25_word", "candidates": 200}]}
                    """))
        .andExpect(status().isBadRequest())
        .andExpect(
            jsonPath("$.detail")
                .value(org.hamcrest.Matchers.containsString("unknown pipeline field")));
  }

  @Test
  void rerankAcceptsBothTheStringAndTheObjectForm() throws Exception {
    // Both name the same reranker; only the object form sizes the pool. The canonical id
    // echoed back records which was used, so a run stays attributable to its request.
    //
    // The id is derived from the model the job says it serves; a job that does not say offers one
    // unavailable stage instead, which RetrieverRegistryTest covers.
    mvc.perform(
            post("/api/v1/search")
                .contentType(MediaType.APPLICATION_JSON)
                .content(
                    """
                    {"queries": ["Diabetes"], "retrievers": [
                       {"retrieve": "bm25_word", "rerank": "baai_bge_reranker_v2_m3"},
                       {"retrieve": "bm25_word",
                        "rerank": {"id": "baai_bge_reranker_v2_m3", "candidates": 50}}
                     ], "limit": 5}
                    """))
        .andExpect(status().isOk())
        .andExpect(jsonPath("$.results[0].retrievers[0].id").value("bm25_word+baai_bge_reranker_v2_m3"))
        .andExpect(
            jsonPath("$.results[0].retrievers[1].id").value("bm25_word+baai_bge_reranker_v2_m3@50"));
  }

  @Test
  void rerankWithoutAnIdIsRejected() throws Exception {
    mvc.perform(
            post("/api/v1/search")
                .contentType(MediaType.APPLICATION_JSON)
                .content(
                    """
                    {"queries": ["x"],
                     "retrievers": [{"retrieve": "bm25_word", "rerank": {"candidates": 50}}]}
                    """))
        .andExpect(status().isBadRequest())
        .andExpect(
            jsonPath("$.detail")
                .value(org.hamcrest.Matchers.containsString("'rerank' needs an 'id'")));
  }

  @Test
  void unknownRerankFieldIsRejected() throws Exception {
    mvc.perform(
            post("/api/v1/search")
                .contentType(MediaType.APPLICATION_JSON)
                .content(
                    """
                    {"queries": ["x"], "retrievers": [
                       {"retrieve": "bm25_word",
                        "rerank": {"id": "baai_bge_reranker_v2_m3", "candiates": 50}}]}
                    """))
        .andExpect(status().isBadRequest())
        .andExpect(
            jsonPath("$.detail")
                .value(org.hamcrest.Matchers.containsString("unknown rerank field")));
  }

  @Test
  void candidatePoolSmallerThanLimitIsRejected() throws Exception {
    mvc.perform(
            post("/api/v1/search")
                .contentType(MediaType.APPLICATION_JSON)
                .content(
                    """
                    {"queries": ["x"], "limit": 10, "retrievers": [
                       {"retrieve": "bm25_word",
                        "rerank": {"id": "baai_bge_reranker_v2_m3", "candidates": 2}}]}
                    """))
        .andExpect(status().isBadRequest())
        .andExpect(jsonPath("$.title").value("Candidate pool smaller than limit"));
  }

  @Test
  void unknownPipelineFieldIsRejected() throws Exception {
    mvc.perform(
            post("/api/v1/search")
                .contentType(MediaType.APPLICATION_JSON)
                .content(
                    "{\"queries\": [\"x\"], \"retrievers\": [{\"retreive\": \"bm25_word\"}]}"))
        .andExpect(status().isBadRequest())
        .andExpect(
            jsonPath("$.detail").value(org.hamcrest.Matchers.containsString("unknown pipeline")));
  }

  @Test
  void malformedSystemFilterIsRejected() throws Exception {
    mvc.perform(
            post("/api/v1/search")
                .contentType(MediaType.APPLICATION_JSON)
                .content(
                    """
                    {"queries": ["x"], "retrievers": ["bm25_word"],
                     "systems": ["http://loinc.org|"]}
                    """))
        .andExpect(status().isBadRequest())
        .andExpect(jsonPath("$.title").value("Invalid system filter"));
  }

  @Test
  void noQueriesIsRejected() throws Exception {
    mvc.perform(
            post("/api/v1/search")
                .contentType(MediaType.APPLICATION_JSON)
                .content("{\"queries\": [], \"retrievers\": [\"bm25_word\"]}"))
        .andExpect(status().isBadRequest())
        .andExpect(jsonPath("$.title").value("No queries"));
  }

  @Test
  void noRetrieversIsRejected() throws Exception {
    mvc.perform(
            post("/api/v1/search")
                .contentType(MediaType.APPLICATION_JSON)
                .content("{\"queries\": [\"x\"]}"))
        .andExpect(status().isBadRequest())
        .andExpect(jsonPath("$.title").value("No retrievers"));
  }

  @Test
  void limitOutOfRangeIsRejected() throws Exception {
    mvc.perform(
            post("/api/v1/search")
                .contentType(MediaType.APPLICATION_JSON)
                .content(
                    "{\"queries\": [\"x\"], \"retrievers\": [\"bm25_word\"], \"limit\": 0}"))
        .andExpect(status().isBadRequest())
        .andExpect(jsonPath("$.title").value("Invalid limit"));
  }

  /** Hostile input is content, not an error — the whole point of the escaping fix. */
  @Test
  void luceneSyntaxInAQueryIsContent() throws Exception {
    mvc.perform(
            get("/api/v1/search")
                .param("q", "Zustand nach OP [Z98]")
                .param("retrieve", "bm25_3gram_wb"))
        .andExpect(status().isOk());
  }
}
