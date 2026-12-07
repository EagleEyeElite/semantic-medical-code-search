package de.conradklaus.semanticsearch.api;

import static org.junit.jupiter.api.Assertions.*;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.post;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.jsonPath;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

import de.conradklaus.semanticsearch.SsbConfiguration;
import de.conradklaus.semanticsearch.clients.embedclient.EmbedAndRerankClient;
import de.conradklaus.semanticsearch.controller.ApiExceptionHandler;
import de.conradklaus.semanticsearch.controller.CatalogController;
import de.conradklaus.semanticsearch.controller.SearchController;
import de.conradklaus.semanticsearch.model.rest.MatchCandidate;
import de.conradklaus.semanticsearch.model.rest.SearchMode;
import de.conradklaus.semanticsearch.repository.config.LuceneConfig;
import de.conradklaus.semanticsearch.repository.model.ConceptField;
import de.conradklaus.semanticsearch.repository.service.ConceptRepository;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Set;
import org.apache.lucene.document.Document;
import org.apache.lucene.index.IndexWriter;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.springframework.http.MediaType;
import org.springframework.test.web.servlet.MockMvc;
import org.springframework.test.web.servlet.setup.MockMvcBuilders;

/**
 * Designation languages (since 2026-10-25): English SNOMED CT beside the German index.
 *
 * <p>The property everything else rests on is the first test: adding English documents changes
 * nothing about a German search -- not the order, not the scores. That is what lets a release with
 * English be compared row for row with one without it. It holds for BM25 because each language
 * writes its own lexical fields (core-lib ConceptField.inLanguage), and for the vectors, which
 * every language shares in one field (core-lib, since 2026-11-04), because a German search filters on lang
 * and a cosine score is the two vectors' alone.
 */
class LanguageSearchTest {

  static final String SCT = "http://snomed.info/sct";
  static final String ICD = "http://fhir.de/CodeSystem/bfarm/icd-10-gm";

  @TempDir static Path germanDir;
  @TempDir static Path bothDir;
  static ConceptRepository germanOnly;
  static ConceptRepository both;
  static MockMvc mvc;

  @BeforeAll
  static void setUp() throws IOException {
    germanOnly = build(germanDir, false);
    both = build(bothDir, true);

    SsbConfiguration conf = conf(bothDir);
    EmbedAndRerankClient embedClient = SearchApiTest.unreachableEmbedClient();
    RetrieverRegistry registry = new RetrieverRegistry(both, embedClient);
    SearchService service = new SearchService(both, registry, embedClient, conf);
    mvc =
        MockMvcBuilders.standaloneSetup(
                new SearchController(service),
                new CatalogController(registry, both, null, "", "f1cd671"))
            .setControllerAdvice(new ApiExceptionHandler())
            .build();
  }

  static SsbConfiguration conf(Path dir) {
    SsbConfiguration conf = new SsbConfiguration();
    conf.setWorkingDir(dir.toString());
    conf.setEmbedGenerationUrl("http://localhost:1");
    conf.setBatchParallelism(2);
    return conf;
  }

  /** The same German documents, with or without English ones written after them. */
  static ConceptRepository build(Path dir, boolean withEnglish) throws IOException {
    // What the builder writes: one field, each language's template under "languages".
    String field =
        "{\"model\": {\"name\": \"test-model\", \"version\": \"1.0.0\","
            + " \"project\": \"registry\", \"package_id\": 9953},"
            + " \"variant\": \"bare\", \"template\": \"bare\", \"dimensions\": 4,"
            + " \"languages\": {\"de\": {\"template\": \"bare\"}"
            + (withEnglish ? ", \"en\": {\"template\": \"bare\"}" : "")
            + "}}";
    Files.writeString(
        dir.resolve("index-metadata.json"),
        "{\"core_lib\": {\"version\": \"0.2.0\", \"commit\": \"855e9fc\"},"
            + " \"vector_fields\": {\"embedding\": " + field + "}}");
    LuceneConfig config = new LuceneConfig(dir.resolve("index"));
    try (IndexWriter writer = new IndexWriter(config.getIndex(), config.getIndexWriterConfig())) {
      addDoc(writer, ICD, "2026", "E11", "Diabetes mellitus Typ 2", "de", new float[] {1, 0, 0, 0});
      addDoc(writer, SCT, "20260515", "44054006", "Diabetes mellitus Typ 2", "de",
          new float[] {0.9f, 0.1f, 0, 0});
      addDoc(writer, SCT, "20260515", "73211009", "Diabetes mellitus", "de",
          new float[] {0.8f, 0.2f, 0, 0});
      addDoc(writer, SCT, "20260515", "38341003", "Hypertonie", "de", new float[] {0, 1, 0, 0});
      if (withEnglish) {
        // "diabetes" and "mellitus" occur in English too, which is exactly what would re-weight
        // them in a shared field.
        addDoc(writer, SCT, "20260515", "44054006", "Type 2 diabetes mellitus", "en",
            new float[] {0.95f, 0.05f, 0, 0});
        addDoc(writer, SCT, "20260515", "73211009", "Diabetes mellitus", "en",
            new float[] {0.85f, 0.15f, 0, 0});
        addDoc(writer, SCT, "20260515", "46635009", "Diabetes mellitus type 1", "en",
            new float[] {0.7f, 0.3f, 0, 0});
        addDoc(writer, SCT, "20260515", "195967001", "Asthma", "en", new float[] {0, 0, 1, 0});
      }
    }
    return new ConceptRepository(conf(dir));
  }

  /** What core-lib's indexer writes for a row of {@code lang}: its language's lexical fields, the shared vector field. */
  static void addDoc(
      IndexWriter writer, String url, String version, String code, String text, String lang,
      float[] vector)
      throws IOException {
    Document doc = new Document();
    doc.add(ConceptField.URL.createField(url));
    doc.add(ConceptField.VERSION.createField(version));
    doc.add(ConceptField.CODE.createField(code));
    doc.add(ConceptField.LANG.createField(lang));
    doc.add(ConceptField.TEXT_RAW.createField(text));
    doc.add(ConceptField.TEXT_WORD.createField(text, lang));
    doc.add(ConceptField.TEXT_GRAM3_WB.createField(text, lang));
    doc.add(
        new org.apache.lucene.document.KnnFloatVectorField(
            "embedding",
            vector,
            org.apache.lucene.index.VectorSimilarityFunction.COSINE));
    writer.addDocument(doc);
  }

  static List<MatchCandidate> search(
      ConceptRepository repo, SearchMode mode, String query, float[] vector, List<String> langs)
      throws Exception {
    return repo.searchModes(
            List.of(), query, vector, List.of(mode), 10, 4, "embedding", Set.of(), langs)
        .get(0)
        .getMatches();
  }

  static List<String> ranked(List<MatchCandidate> matches) {
    return matches.stream().map(m -> m.getCode() + "=" + m.getScore() + "/" + m.getLang()).toList();
  }

  // ================================================================================================

  @Test
  void englishDocumentsLeaveAGermanSearchExactlyAsItWas() throws Exception {
    float[] q = {1, 0.05f, 0, 0};
    for (SearchMode mode :
        List.of(SearchMode.BM25_WORD, SearchMode.BM25_GRAM3_WB, SearchMode.SEMANTIC_EXACT,
            SearchMode.SEMANTIC)) {
      for (String query : List.of("diabetes mellitus", "Diabetes Typ 2", "hypertonie")) {
        assertEquals(
            ranked(search(germanOnly, mode, query, q, List.of("de"))),
            ranked(search(both, mode, query, q, List.of("de"))),
            mode + " '" + query + "': same order and the same scores, to the bit");
      }
    }
  }

  @Test
  void theDefaultIsGerman() throws Exception {
    List<MatchCandidate> defaulted =
        both.searchModes(
                List.of(), "diabetes", null, List.of(SearchMode.BM25_WORD), 10, 4, "embedding",
                Set.of())
            .get(0)
            .getMatches();
    assertEquals(ranked(search(both, SearchMode.BM25_WORD, "diabetes", null, List.of("de"))),
        ranked(defaulted));
    assertTrue(defaulted.stream().allMatch(m -> "de".equals(m.getLang())));
  }

  @Test
  void englishSearchesOnlyEnglishDesignations() throws Exception {
    List<MatchCandidate> hits =
        search(both, SearchMode.BM25_WORD, "diabetes type", null, List.of("en"));
    assertFalse(hits.isEmpty());
    assertTrue(hits.stream().allMatch(m -> "en".equals(m.getLang())));
    assertTrue(hits.stream().noneMatch(m -> m.getSystem().equals(ICD)));
  }

  @Test
  void bothListsEachConceptOnceByItsBestDesignation() throws Exception {
    float[] q = {1, 0.05f, 0, 0};
    List<MatchCandidate> hits =
        search(both, SearchMode.SEMANTIC_EXACT, "x", q, List.of("de", "en"));
    List<String> keys = hits.stream().map(m -> m.getSystem() + "#" + m.getCode()).toList();
    assertEquals(Set.copyOf(keys).size(), keys.size(), "one entry per concept: " + keys);
    // 44054006 has a German and an English designation; the English one is closer.
    MatchCandidate t2 =
        hits.stream().filter(m -> m.getCode().equals("44054006")).findFirst().orElseThrow();
    assertEquals("en", t2.getLang());
    assertEquals("Type 2 diabetes mellitus", t2.getDisplay());
    // Concepts only one language has are there too.
    assertTrue(keys.contains(ICD + "#E11"));
    assertTrue(keys.contains(SCT + "#46635009"));
    for (int i = 1; i < hits.size(); i++) {
      assertTrue(hits.get(i - 1).getScore() >= hits.get(i).getScore(), "best first");
    }
  }

  @Test
  void aVectorSearchInOneLanguageFindsOnlyItsDesignations() throws Exception {
    float[] q = {1, 0.05f, 0, 0};
    for (SearchMode mode : List.of(SearchMode.SEMANTIC, SearchMode.SEMANTIC_EXACT)) {
      for (String lang : List.of("de", "en")) {
        List<MatchCandidate> hits = search(both, mode, "x", q, List.of(lang));
        assertFalse(hits.isEmpty());
        assertTrue(hits.stream().allMatch(m -> lang.equals(m.getLang())), mode + " " + lang);
      }
    }
  }

  @Test
  void everyLanguageIsOneUnfilteredSearchOfTheSharedGraph() throws Exception {
    // Both languages are all the index holds: no filter, and the same ranking as the
    // exhaustive scan of both -- every concept by its best designation in either language.
    float[] q = {1, 0.05f, 0, 0};
    assertNull(ConceptRepository.languageFilter(List.of("en", "de"), both.languages()));
    assertNotNull(ConceptRepository.languageFilter(List.of("de"), both.languages()));
    assertEquals(
        ranked(search(both, SearchMode.SEMANTIC_EXACT, "x", q, List.of("de", "en"))),
        ranked(search(both, SearchMode.SEMANTIC, "x", q, List.of("de", "en"))));
  }

  @Test
  void anIndexWithoutEnglishRefusesEnglishByName() {
    // No English documents: said, rather than an empty result that reads as "nothing found".
    IllegalArgumentException e =
        assertThrows(
            IllegalArgumentException.class,
            () ->
                search(germanOnly, SearchMode.SEMANTIC_EXACT, "x", new float[] {1, 0, 0, 0},
                    List.of("en")));
    assertTrue(e.getMessage().contains("no 'en' documents"), e.getMessage());
  }

  @Test
  void theIndexEndpointCountsDocumentsPerLanguage() throws Exception {
    mvc.perform(get("/api/v1/index"))
        .andExpect(status().isOk())
        .andExpect(jsonPath("$.languages.de").value(4))
        .andExpect(jsonPath("$.languages.en").value(4))
        .andExpect(jsonPath("$.systems[?(@.system == '" + SCT + "')].languages.en").value(4));
    assertEquals(Set.of("de"), germanOnly.languages(), "German before the lang field existed too");
  }

  @Test
  void matchesSayTheirLanguage() throws Exception {
    mvc.perform(
            post("/api/v1/search")
                .contentType(MediaType.APPLICATION_JSON)
                .content(
                    "{\"queries\": [\"asthma\"], \"retrievers\": [\"bm25_word\"],"
                        + " \"languages\": [\"en\"]}"))
        .andExpect(status().isOk())
        .andExpect(jsonPath("$.results[0].retrievers[0].matches[0].code").value("195967001"))
        .andExpect(jsonPath("$.results[0].retrievers[0].matches[0].lang").value("en"));
    mvc.perform(get("/api/v1/search").param("q", "asthma").param("retrieve", "bm25_word"))
        .andExpect(status().isOk())
        .andExpect(jsonPath("$.results[0].retrievers[0].matches").isEmpty());
    mvc.perform(
            get("/api/v1/search")
                .param("q", "asthma")
                .param("retrieve", "bm25_word")
                .param("languages", "de", "en"))
        .andExpect(status().isOk())
        .andExpect(jsonPath("$.results[0].retrievers[0].matches[0].lang").value("en"));
  }

  @Test
  void aLanguageTheIndexDoesNotHoldIsA400() throws Exception {
    mvc.perform(
            post("/api/v1/search")
                .contentType(MediaType.APPLICATION_JSON)
                .content(
                    "{\"queries\": [\"x\"], \"retrievers\": [\"bm25_word\"],"
                        + " \"languages\": [\"fr\"]}"))
        .andExpect(status().isBadRequest());
  }
}
