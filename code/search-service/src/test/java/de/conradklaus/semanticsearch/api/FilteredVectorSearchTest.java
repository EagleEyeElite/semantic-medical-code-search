package de.conradklaus.semanticsearch.api;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.post;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.jsonPath;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

import com.fasterxml.jackson.databind.ObjectMapper;
import de.conradklaus.semanticsearch.SsbConfiguration;
import de.conradklaus.semanticsearch.clients.embedclient.EmbedAndRerankClient;
import de.conradklaus.semanticsearch.clients.embedclient.EmbedBatchResponse;
import de.conradklaus.semanticsearch.controller.ApiExceptionHandler;
import de.conradklaus.semanticsearch.controller.SearchController;
import de.conradklaus.semanticsearch.repository.config.LuceneConfig;
import de.conradklaus.semanticsearch.repository.model.ConceptField;
import de.conradklaus.semanticsearch.repository.service.ConceptRepository;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Base64;
import java.util.List;
import java.util.Map;
import java.util.zip.GZIPOutputStream;
import org.apache.lucene.document.Document;
import org.apache.lucene.index.IndexWriter;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.springframework.http.MediaType;
import org.springframework.test.web.servlet.MockMvc;
import org.springframework.test.web.servlet.setup.MockMvcBuilders;

/**
 * A vector search under a system filter must not run through the ANN graph.
 *
 * <p>The bug this pins down, measured on the deployed index: {@code apnoe} filtered to OPS +
 * ICD-10-GM returned R09.2 (0.9262) as its best hit while an exhaustive scan of the same vectors
 * returned G47.39 (0.9392) and G47.3 (0.9355) above it. The corpus carries exact vector duplicates
 * across terminologies -- "Schlafapnoe" is a document in ICD-10-GM, one in ICD-10-WHO and one in
 * SNOMED, and the bare variant embeds the display directly, so the three vectors are bit-identical.
 * HNSW collects whichever twins its beam reaches, the filter deletes exactly those, and the
 * surviving accepted twin was never collected.
 *
 * <p>What is asserted here is the routing, not the recall. A tiny test index cannot reproduce the
 * recall loss: Lucene short-circuits to an exact scan whenever the filter admits no more documents
 * than k, so an ANN failure needs a corpus far larger than a unit test should build. The
 * measurable guarantee -- that ANN and exhaustive agree on real data under a filter -- belongs in
 * retrieval-benchmark, which has the corpus for it. This test's job is to make sure the routing
 * that makes that guarantee reachable does not quietly disappear.
 */
class FilteredVectorSearchTest {

  static final String ICD = "http://fhir.de/CodeSystem/bfarm/icd-10-gm";
  static final String OPS = "http://fhir.de/CodeSystem/bfarm/ops";
  static final Map<String, Object> MODEL =
      Map.of(
          "name", "cambridgeltl-SapBERT-UMLS-2020AB-all-lang-from-XLMR-large",
          "version", "1.0.0",
          "project", "registry",
          "package_id", 9953);

  @TempDir static Path workingDir;
  static MockMvc mvc;
  static SsbConfiguration conf;

  /** base64(gzip(.npy)) — the wire format VectorHelper decodes. */
  static String encode(float[] v) throws IOException {
    ByteArrayOutputStream npy = new ByteArrayOutputStream();
    byte[] header = new byte[128];
    header[0] = (byte) 0x93;
    System.arraycopy("NUMPY".getBytes("US-ASCII"), 0, header, 1, 5);
    header[6] = 1;
    header[7] = 0;
    String dict = "{'descr': '<f4', 'fortran_order': False, 'shape': (" + v.length + ",), }";
    header[8] = (byte) ((118) & 0xff);
    header[9] = 0;
    byte[] d = dict.getBytes("US-ASCII");
    System.arraycopy(d, 0, header, 10, d.length);
    for (int i = 10 + d.length; i < 127; i++) header[i] = ' ';
    header[127] = '\n';
    npy.write(header);
    java.nio.ByteBuffer buf =
        java.nio.ByteBuffer.allocate(v.length * 4).order(java.nio.ByteOrder.LITTLE_ENDIAN);
    for (float f : v) buf.putFloat(f);
    npy.write(buf.array());
    ByteArrayOutputStream gz = new ByteArrayOutputStream();
    try (GZIPOutputStream g = new GZIPOutputStream(gz)) {
      g.write(npy.toByteArray());
    }
    return Base64.getEncoder().encodeToString(gz.toByteArray());
  }

  static class StubEmbed extends EmbedAndRerankClient {
    StubEmbed() {
      super("http://localhost:1");
    }

    @Override
    public Map<String, Object> getVersion() {
      return Map.of(
          "core_lib", Map.of("version", "0.2.0", "commit", "855e9fc"),
          "default_model", MODEL.get("name"),
          "models", Map.of(MODEL.get("name"), Map.of("model", MODEL)));
    }

    @Override
    public EmbedBatchResponse embedBatch(
        List<String> terms, String model, String template, String system) {
      try {
        EmbedBatchResponse r = new EmbedBatchResponse();
        r.setEmbeddings(List.of(encode(new float[] {1f, 0f, 0f, 0f})));
        return r;
      } catch (IOException e) {
        throw new IllegalStateException(e);
      }
    }
  }

  @BeforeAll
  static void setUp() throws IOException {
    Files.writeString(
        workingDir.resolve("index-metadata.json"),
        "{\"core_lib\": {\"version\": \"0.2.0\", \"commit\": \"855e9fc\"},"
            + "\"vector_fields\": {\"embedding\": {"
            + "\"model\": {\"name\": \"" + MODEL.get("name") + "\","
            + "\"version\": \"1.0.0\", \"project\": \"registry\", \"package_id\": 9953},"
            + "\"variant\": \"templated\","
            + "\"template\": \"concept_sentence_de\","
            + "\"dimensions\": 4}}}");

    LuceneConfig config = new LuceneConfig(workingDir.resolve("index"));
    try (IndexWriter writer = new IndexWriter(config.getIndex(), config.getIndexWriterConfig())) {
      // The same display in two terminologies: bit-identical vectors, which is the
      // shape that makes the ANN path lose the filtered twin on the real corpus.
      addDoc(writer, ICD, "G47.3", "Schlafapnoe", new float[] {1f, 0f, 0f, 0f});
      addDoc(writer, OPS, "8-718", "Schlafapnoe", new float[] {1f, 0f, 0f, 0f});
      addDoc(writer, ICD, "R06.0", "Dyspnoe", new float[] {0f, 1f, 0f, 0f});
    }

    conf = new SsbConfiguration();
    conf.setWorkingDir(workingDir.toString());
    conf.setEmbedGenerationUrl("http://localhost:1");
    conf.setBatchParallelism(2);

    ConceptRepository repo = new ConceptRepository(conf);
    EmbedAndRerankClient embed = new StubEmbed();
    SearchService service =
        new SearchService(repo, new RetrieverRegistry(repo, embed), embed, conf);
    mvc =
        MockMvcBuilders.standaloneSetup(new SearchController(service))
            .setControllerAdvice(new ApiExceptionHandler())
            .build();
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
  void aSystemFilterNoLongerSwitchesTheAnnRetrieverByDefault() throws Exception {
    // 2026-09-16: at the service's candidate floor the filtered graph search reproduces the
    // filtered scan (SearchService.effectiveMode has the numbers), and the scan cost a
    // benchmark sweep its whole wall time. The substitution is a property now, off.
    mvc.perform(
            get("/api/v1/search")
                .param("q", "Schlafapnoe")
                .param("retrieve", "sapbert")
                .param("systems", ICD))
        .andExpect(status().isOk())
        .andExpect(jsonPath("$.results[0].retrievers[0].provenance.retrieve").value("sapbert"))
        .andExpect(jsonPath("$.results[0].retrievers[0].provenance.mode").value("SEMANTIC"))
        .andExpect(jsonPath("$.results[0].retrievers[0].provenance.mode_substituted").doesNotExist());
  }

  @Test
  void aSystemFilterAtADepthBeyondTheBeamIsScanned() throws Exception {
    // limit 100 x overfetch 4 = 400 documents asked for; four times that is beyond the floor
    // of 1,000, so the graph would be walked at a beam near its depth -- the regime where the
    // sweep measured recall 0.899 of the top 400 (e5-small/OPS). Scanned instead, and said so.
    mvc.perform(
            get("/api/v1/search")
                .param("q", "Schlafapnoe")
                .param("retrieve", "sapbert")
                .param("systems", ICD)
                .param("limit", "100"))
        .andExpect(status().isOk())
        .andExpect(jsonPath("$.results[0].retrievers[0].provenance.retrieve").value("sapbert"))
        .andExpect(jsonPath("$.results[0].retrievers[0].provenance.mode").value("SEMANTIC_EXACT"))
        .andExpect(jsonPath("$.results[0].retrievers[0].provenance.mode_substituted").exists());
    // Without the filter the same depth walks the graph, at four times the depth.
    mvc.perform(
            get("/api/v1/search")
                .param("q", "Schlafapnoe")
                .param("retrieve", "sapbert")
                .param("limit", "100"))
        .andExpect(status().isOk())
        .andExpect(jsonPath("$.results[0].retrievers[0].provenance.mode").value("SEMANTIC"));
  }

  @Test
  void vectorModeNamedRunsEveryRetrieverAsItsIdSaysWhateverTheDepth() throws Exception {
    // The benchmark's request: both numbers, side by side. At limit 100 under a filter the
    // depth rule would scan; `named` walks the graph for the ANN id and scans for the exact id.
    mvc.perform(
            post("/api/v1/search")
                .contentType(MediaType.APPLICATION_JSON)
                .content(
                    "{\"queries\":[\"Schlafapnoe\"],\"retrievers\":[\"sapbert\",\"sapbert_exact\"],"
                        + "\"limit\":100,\"systems\":[\"" + ICD + "\"],\"vector_mode\":\"named\"}"))
        .andExpect(status().isOk())
        .andExpect(jsonPath("$.results[0].retrievers[0].provenance.mode").value("SEMANTIC"))
        .andExpect(jsonPath("$.results[0].retrievers[0].provenance.mode_substituted").doesNotExist())
        .andExpect(jsonPath("$.results[0].retrievers[1].provenance.mode").value("SEMANTIC_EXACT"));
    mvc.perform(
            post("/api/v1/search")
                .contentType(MediaType.APPLICATION_JSON)
                .content("{\"queries\":[\"Schlafapnoe\"],\"retrievers\":[\"sapbert\"],\"vector_mode\":\"sideways\"}"))
        .andExpect(status().isBadRequest());
  }

  @Test
  void aSystemFilterSwitchesTheAnnRetrieverToItsExhaustiveTwinWhenAsked() throws Exception {
    conf.setFilteredVectorExact(true);
    try {
      mvc.perform(
              get("/api/v1/search")
                  .param("q", "Schlafapnoe")
                  .param("retrieve", "sapbert")
                  .param("systems", ICD))
          .andExpect(status().isOk())
        // The id the caller asked for is echoed unchanged -- this is not a different
        // retriever, it is the same vectors scanned exhaustively.
          .andExpect(jsonPath("$.results[0].retrievers[0].provenance.retrieve").value("sapbert"))
          .andExpect(jsonPath("$.results[0].retrievers[0].provenance.mode").value("SEMANTIC_EXACT"))
          .andExpect(jsonPath("$.results[0].retrievers[0].provenance.mode_substituted").exists());
    } finally {
      conf.setFilteredVectorExact(false);
    }
  }

  @Test
  void withoutAFilterTheAnnRetrieverStaysApproximate() throws Exception {
    mvc.perform(get("/api/v1/search").param("q", "Schlafapnoe").param("retrieve", "sapbert"))
        .andExpect(status().isOk())
        .andExpect(jsonPath("$.results[0].retrievers[0].provenance.mode").value("SEMANTIC"))
        .andExpect(jsonPath("$.results[0].retrievers[0].provenance.mode_substituted").doesNotExist());
  }

  @Test
  void anExplicitlyExhaustiveRetrieverIsUnchangedEitherWay() throws Exception {
    for (boolean filtered : new boolean[] {false, true}) {
      var req = get("/api/v1/search").param("q", "Schlafapnoe").param("retrieve", "sapbert_exact");
      if (filtered) {
        req = req.param("systems", ICD);
      }
      mvc.perform(req)
          .andExpect(status().isOk())
          .andExpect(
              jsonPath("$.results[0].retrievers[0].provenance.mode").value("SEMANTIC_EXACT"))
          .andExpect(
              jsonPath("$.results[0].retrievers[0].provenance.mode_substituted").doesNotExist());
    }
  }

  @Test
  void aLexicalRetrieverIsNeverSubstituted() throws Exception {
    mvc.perform(
            get("/api/v1/search")
                .param("q", "Schlafapnoe")
                .param("retrieve", "bm25_word")
                .param("systems", ICD))
        .andExpect(status().isOk())
        .andExpect(jsonPath("$.results[0].retrievers[0].provenance.mode").value("BM25_WORD"))
        .andExpect(jsonPath("$.results[0].retrievers[0].provenance.mode_substituted").doesNotExist());
  }

  @Test
  void theFilterStillFiltersAndTheDuplicateTwinIsReturned() throws Exception {
    String body =
        mvc.perform(
                get("/api/v1/search")
                    .param("q", "Schlafapnoe")
                    .param("retrieve", "sapbert")
                    .param("systems", ICD))
            .andExpect(status().isOk())
            .andReturn()
            .getResponse()
            .getContentAsString();
    var matches =
        new ObjectMapper()
            .readTree(body)
            .path("results")
            .get(0)
            .path("retrievers")
            .get(0)
            .path("matches");
    // Both twins score identically; only the accepted one may come back.
    assertEquals("G47.3", matches.get(0).path("code").asText());
    for (var m : matches) {
      assertEquals(ICD, m.path("system").asText());
    }
    assertNull(null);
  }
}
