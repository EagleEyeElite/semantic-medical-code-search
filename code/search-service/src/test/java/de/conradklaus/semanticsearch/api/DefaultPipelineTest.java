package de.conradklaus.semanticsearch.api;

import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.post;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.jsonPath;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

import de.conradklaus.semanticsearch.SsbConfiguration;
import de.conradklaus.semanticsearch.clients.embedclient.EmbedAndRerankClient;
import de.conradklaus.semanticsearch.controller.ApiExceptionHandler;
import de.conradklaus.semanticsearch.controller.SearchController;
import de.conradklaus.semanticsearch.repository.config.LuceneConfig;
import de.conradklaus.semanticsearch.repository.service.ConceptRepository;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Map;
import org.apache.lucene.index.IndexWriter;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.springframework.http.MediaType;
import org.springframework.test.web.servlet.MockMvc;
import org.springframework.test.web.servlet.setup.MockMvcBuilders;

/**
 * A request that names no pipeline must resolve the same way on both methods.
 *
 * <p>It did not: the GET carried {@code @RequestParam(defaultValue = "bm25_word")}, so Spring
 * filled the parameter in before {@link SearchService} ever looked, and the GET could not reach
 * {@code ssb.default-pipeline} at all. A deployment configuring {@code biolord>qwen3_reranker@50}
 * got it on the POST and plain BM25 on the GET — the exact drift {@link SearchController}'s
 * javadoc claims the single service prevents.
 */
class DefaultPipelineTest {

  static final String ICD = "http://fhir.de/CodeSystem/bfarm/icd-10-gm";

  private static MockMvc mvcWithDefault(Path workingDir, String defaultPipeline)
      throws IOException {
    Files.writeString(
        workingDir.resolve("index-metadata.json"),
        "{\"core_lib\": {\"version\": \"0.2.0\", \"commit\": \"855e9fc\"},"
            + "\"build_timestamp\": \"2026-08-01T00:00:00Z\","
            + "\"vector_fields\": {\"embedding\": {"
            + "\"model\": {\"name\": \"cambridgeltl-SapBERT-UMLS-2020AB-all-lang-from-XLMR-large\","
            + "\"version\": \"1.0.0\", \"project\": \"registry\", \"package_id\": 9953},"
            + "\"variant\": \"templated\","
            + "\"template\": \"concept_sentence_de\","
            + "\"dimensions\": 4}}}");

    LuceneConfig config = new LuceneConfig(workingDir.resolve("index"));
    try (IndexWriter writer = new IndexWriter(config.getIndex(), config.getIndexWriterConfig())) {
      SearchApiTest.addDoc(writer, ICD, "2026", "E11", "Diabetes mellitus Typ 2");
      SearchApiTest.addDoc(writer, ICD, "2026", "J45", "Asthma bronchiale");
    }

    SsbConfiguration conf = new SsbConfiguration();
    conf.setWorkingDir(workingDir.toString());
    conf.setEmbedGenerationUrl("http://localhost:1");
    conf.setBatchParallelism(2);
    conf.setDefaultPipeline(defaultPipeline);

    ConceptRepository repo = new ConceptRepository(conf);
    EmbedAndRerankClient embedClient =
        new EmbedAndRerankClient("http://localhost:1") {
          @Override
          public Map<String, Object> getVersion() {
            return Map.of("embedding_fingerprint", "fp");
          }
        };
    SearchService service =
        new SearchService(repo, new RetrieverRegistry(repo, embedClient), embedClient, conf);

    return MockMvcBuilders.standaloneSetup(new SearchController(service))
        .setControllerAdvice(new ApiExceptionHandler())
        .build();
  }

  @Test
  void getAndPostBothUseTheConfiguredDefaultWhenNoPipelineIsNamed(@TempDir Path dir)
      throws Exception {
    // Not bm25_lucene, so a GET that fell back to the old hardcoded default would fail this.
    MockMvc mvc = mvcWithDefault(dir, "bm25_3gram_wb");

    mvc.perform(get("/api/v1/search").param("q", "Diabetes"))
        .andExpect(status().isOk())
        .andExpect(jsonPath("$.results[0].retrievers[0].id").value("bm25_3gram_wb"));

    mvc.perform(
            post("/api/v1/search")
                .contentType(MediaType.APPLICATION_JSON)
                .content("{\"queries\": [\"Diabetes\"]}"))
        .andExpect(status().isOk())
        .andExpect(jsonPath("$.results[0].retrievers[0].id").value("bm25_3gram_wb"));
  }

  @Test
  void namingARetrieverStillOverridesTheDefault(@TempDir Path dir) throws Exception {
    MockMvc mvc = mvcWithDefault(dir, "bm25_3gram_wb");

    mvc.perform(get("/api/v1/search").param("q", "Diabetes").param("retrieve", "bm25_word"))
        .andExpect(status().isOk())
        .andExpect(jsonPath("$.results[0].retrievers[0].id").value("bm25_word"));
  }

  @Test
  void withNoDefaultConfiguredBothMethodsRefuseTheSameWay(@TempDir Path dir) throws Exception {
    MockMvc mvc = mvcWithDefault(dir, "");

    mvc.perform(get("/api/v1/search").param("q", "Diabetes"))
        .andExpect(status().isBadRequest())
        .andExpect(jsonPath("$.title").value("No retrievers"));

    mvc.perform(
            post("/api/v1/search")
                .contentType(MediaType.APPLICATION_JSON)
                .content("{\"queries\": [\"Diabetes\"]}"))
        .andExpect(status().isBadRequest())
        .andExpect(jsonPath("$.title").value("No retrievers"));
  }
}
