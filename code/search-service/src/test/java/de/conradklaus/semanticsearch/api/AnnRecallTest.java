package de.conradklaus.semanticsearch.api;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.jsonPath;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

import de.conradklaus.semanticsearch.SsbConfiguration;
import de.conradklaus.semanticsearch.clients.embedclient.EmbedAndRerankClient;
import de.conradklaus.semanticsearch.controller.ApiExceptionHandler;
import de.conradklaus.semanticsearch.controller.CatalogController;
import de.conradklaus.semanticsearch.model.rest.SearchMode;
import de.conradklaus.semanticsearch.model.rest.SearchResponse;
import de.conradklaus.semanticsearch.repository.config.LuceneConfig;
import de.conradklaus.semanticsearch.repository.model.ConceptField;
import de.conradklaus.semanticsearch.repository.service.ConceptRepository;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Random;
import org.apache.lucene.document.Document;
import org.apache.lucene.index.IndexWriter;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.springframework.test.web.servlet.MockMvc;
import org.springframework.test.web.servlet.setup.MockMvcBuilders;

/**
 * ANN against exhaustive, measurable without an {@code _exact} retriever and without an embed
 * service.
 *
 * <p>The corpus here is random: 20,000 unit vectors in 64 dimensions, which is the hardest shape
 * for an HNSW graph (no cluster structure to follow), plus 2,000 documents that carry the
 * bit-identical vector of another document under a second code system -- the twins the real
 * corpus has 30,790 of. Random data makes the beam effect visible at a size a test can build in
 * seconds: with the graph asked for exactly {@code top} candidates it misses neighbours that a
 * wider walk finds. What the real index measures is in {@code SsbConfiguration#annMinK}; this
 * test pins the mechanism and the measurement, not that number.
 */
class AnnRecallTest {
  static final String ICD = "http://fhir.de/CodeSystem/bfarm/icd-10-gm";
  static final String OPS = "http://fhir.de/CodeSystem/bfarm/ops";
  static final int DIM = 64;
  static final int DOCS = 20_000;
  static final int TWINS = 2_000;
  static final Map<String, Object> MODEL =
      Map.of("name", "test-model", "version", "1.0.0", "project", "registry", "package_id", 1);

  @TempDir static Path workingDir;
  static ConceptRepository repo;
  static SsbConfiguration conf;
  static float[][] vectors;

  @BeforeAll
  static void setUp() throws IOException {
    Files.writeString(
        workingDir.resolve("index-metadata.json"),
        "{\"core_lib\": {\"version\": \"0.2.0\", \"commit\": \"855e9fc\"},"
            + "\"vector_fields\": {\"embedding\": {"
            + "\"model\": {\"name\": \"test-model\", \"version\": \"1.0.0\","
            + "\"project\": \"registry\", \"package_id\": 1},"
            + "\"variant\": \"templated\", \"template\": \"concept_sentence_de\","
            + "\"dimensions\": " + DIM + "}}}");
    Random random = new Random(7);
    vectors = new float[DOCS][];
    LuceneConfig config = new LuceneConfig(workingDir.resolve("index"));
    try (IndexWriter writer = new IndexWriter(config.getIndex(), config.getIndexWriterConfig())) {
      for (int i = 0; i < DOCS; i++) {
        float[] v = new float[DIM];
        double norm = 0;
        for (int d = 0; d < DIM; d++) {
          v[d] = (float) random.nextGaussian();
          norm += v[d] * v[d];
        }
        for (int d = 0; d < DIM; d++) v[d] /= (float) Math.sqrt(norm);
        vectors[i] = v;
        addDoc(writer, ICD, "C" + i, "Konzept " + i, v);
        if (i < TWINS) {
          // The same display in another terminology: the bare variant embeds the display
          // alone, so the vector is bit-identical.
          addDoc(writer, OPS, "O" + i, "Konzept " + i, v);
        }
      }
    }
    conf = new SsbConfiguration();
    conf.setWorkingDir(workingDir.toString());
    conf.setEmbedGenerationUrl("http://localhost:1");
    conf.setBatchParallelism(2);
    conf.setAnnMinK(400);
    repo = new ConceptRepository(conf);
  }

  static void addDoc(IndexWriter w, String url, String code, String text, float[] vec)
      throws IOException {
    Document doc = new Document();
    doc.add(ConceptField.URL.createField(url));
    doc.add(ConceptField.VERSION.createField("2026"));
    doc.add(ConceptField.CODE.createField(code));
    doc.add(ConceptField.TEXT_RAW.createField(text));
    doc.add(ConceptField.TEXT_WORD.createField(text, "de"));
    doc.add(ConceptField.TEXT_GRAM3_WB.createField(text, "de"));
    doc.add(ConceptField.EMBEDDING.createField(vec));
    w.addDocument(doc);
  }

  @Test
  void aWiderBeamRecoversWhatANarrowOneMisses() throws IOException {
    Map<String, Object> narrow = repo.annRecall("embedding", 200, 10, 10, 0);
    Map<String, Object> wide = repo.annRecall("embedding", 200, 400, 10, 0);
    double narrowDocs = (double) narrow.get("recall_docs");
    double wideDocs = (double) wide.get("recall_docs");
    assertTrue(
        narrowDocs < 0.99,
        "random vectors at k=top should show the beam effect, got " + narrow);
    assertTrue(wideDocs > narrowDocs, "k=400 must beat k=10: " + narrow + " vs " + wide);
    assertTrue((double) wide.get("recall_vectors") >= 0.99, "k=400 on 22k vectors: " + wide);
    assertTrue((double) wide.get("top1_agreement") >= 0.99, "" + wide);
    assertEquals(200, narrow.get("queries"));
    assertEquals(10, narrow.get("k"));
    assertEquals(400, wide.get("k"));
  }

  @Test
  void theMissesThatRemainAtAWideBeamAreTwins() throws IOException {
    // With one document in ten carrying a twin, the graph's remaining misses at k=400 are
    // dominated by twins of documents it did return -- which is what makes the vector recall
    // the number to gate on and the document recall the number to explain.
    Map<String, Object> wide = repo.annRecall("embedding", 300, 400, 10, 1);
    int misses = (int) wide.get("misses");
    int twins = (int) wide.get("misses_that_are_twins_of_a_hit");
    assertTrue(twins <= misses, "" + wide);
    if (misses > 0) {
      assertTrue(twins * 2 >= misses, "most remaining misses should be twins: " + wide);
    }
  }

  @Test
  void theAnnRetrieverCollectsAtLeastTheFloorSoItAgreesWithExhaustive() throws Exception {
    // What the change to searchModes buys: at limit 10 the query used to collect 40 and now
    // collects annMinK. Measured here as agreement of the two modes' top-10 codes.
    int agreeWithFloor = agreement(400, 200);
    int agreeWithout = agreement(1, 200);
    // Not 200: twins tie exactly, and which twin lands in the tenth slot is a tie-break the
    // graph and the scan make differently. The real index measures the same (see the
    // annRecall doc); the floor's job is the beam, and the beam is what moves this number.
    assertTrue(agreeWithFloor >= 190, "with the floor: " + agreeWithFloor + "/200 identical");
    assertTrue(
        agreeWithFloor > agreeWithout,
        "the floor must matter on this corpus: " + agreeWithFloor + " vs " + agreeWithout);
  }

  /** How many of {@code n} sampled queries get the same top-10 code SET from SEMANTIC and _EXACT. */
  static int agreement(int floor, int n) throws Exception {
    conf.setAnnMinK(floor);
    Random random = new Random(3);
    int same = 0;
    for (int q = 0; q < n; q++) {
      float[] query = perturb(vectors[random.nextInt(DOCS)], random);
      List<SearchResponse> both =
          repo.searchModes(
              null,
              "",
              query,
              List.of(SearchMode.SEMANTIC, SearchMode.SEMANTIC_EXACT),
              10,
              1,
              "embedding");
      if (new java.util.HashSet<>(codes(both.get(0))).equals(new java.util.HashSet<>(codes(both.get(1))))) {
        same++;
      }
    }
    conf.setAnnMinK(400);
    return same;
  }

  static float[] perturb(float[] v, Random random) {
    float[] q = v.clone();
    for (int d = 0; d < q.length; d++) q[d] += 0.15f * (float) random.nextGaussian();
    return q;
  }

  static List<String> codes(SearchResponse r) {
    List<String> out = new ArrayList<>();
    r.getMatches().forEach(m -> out.add(m.getCode()));
    return out;
  }

  @Test
  void theProbeMeasuresTheFilteredCaseToo() throws Exception {
    // Under a filter for OPS the population is the 2,000 twins, and both the graph search and
    // the scan are restricted to them; at the floor the filtered graph reproduces the scan.
    Map<String, Object> filtered =
        repo.annRecall(
            "embedding", 100, 400, 10, 0, List.of(new SystemFilter(OPS, null)));
    assertEquals(TWINS, filtered.get("population"));
    assertEquals(List.of(OPS), filtered.get("systems"));
    assertTrue((double) filtered.get("recall_docs") >= 0.99, "" + filtered);
    assertTrue((double) filtered.get("top1_agreement") >= 0.99, "" + filtered);
    Map<String, Object> whole = repo.annRecall("embedding", 10, 400, 10, 0);
    assertEquals(DOCS + TWINS, whole.get("population"));
  }

  @Test
  void theProbeIsAnEndpoint() throws Exception {
    EmbedAndRerankClient embed =
        new EmbedAndRerankClient("http://localhost:1") {
          @Override
          public Map<String, Object> getVersion() {
            return Map.of(
                "core_lib", Map.of("version", "0.2.0", "commit", "855e9fc"),
                "default_model", "test-model",
                "models", Map.of("test-model", Map.of("model", MODEL)));
          }
        };
    MockMvc mvc =
        MockMvcBuilders.standaloneSetup(
                new CatalogController(new RetrieverRegistry(repo, embed), repo, null, "test", ""))
            .setControllerAdvice(new ApiExceptionHandler())
            .build();
    mvc.perform(get("/api/v1/index/ann-recall").param("queries", "20"))
        .andExpect(status().isOk())
        .andExpect(jsonPath("$.field").value("embedding"))
        .andExpect(jsonPath("$.k").value(400))
        .andExpect(jsonPath("$.queries").value(20))
        .andExpect(jsonPath("$.recall_docs").isNumber())
        .andExpect(jsonPath("$.recall_vectors").isNumber())
        .andExpect(jsonPath("$.exact_ms_mean").isNumber());
    // The field as the catalog states it (a retriever's vector_field): every language unless
    // one is named, which filters both sides on lang; a field that names its language (the
    // name before 2026-11-04) is the shared field in that language.
    mvc.perform(get("/api/v1/index/ann-recall").param("field", "embedding").param("queries", "5"))
        .andExpect(status().isOk())
        .andExpect(jsonPath("$.field").value("embedding"))
        .andExpect(jsonPath("$.languages[0]").value("de"));
    mvc.perform(
            get("/api/v1/index/ann-recall")
                .param("field", "embedding")
                .param("language", "de")
                .param("queries", "5"))
        .andExpect(status().isOk())
        .andExpect(jsonPath("$.field").value("embedding"))
        .andExpect(jsonPath("$.languages[0]").value("de"));
    mvc.perform(get("/api/v1/index/ann-recall").param("field", "embedding@de").param("queries", "5"))
        .andExpect(status().isOk())
        .andExpect(jsonPath("$.field").value("embedding"));
    mvc.perform(get("/api/v1/index/ann-recall").param("field", "embedding").param("language", "en"))
        .andExpect(status().isBadRequest());
    mvc.perform(get("/api/v1/index/ann-recall").param("field", "no-such-field"))
        .andExpect(status().isBadRequest());
    mvc.perform(get("/api/v1/index/ann-recall").param("queries", "10").param("systems", OPS))
        .andExpect(status().isOk())
        .andExpect(jsonPath("$.population").value(TWINS))
        .andExpect(jsonPath("$.systems[0]").value(OPS));
  }
}
