package de.conradklaus.semanticsearch.repository.service;

import static org.junit.jupiter.api.Assertions.*;

import de.conradklaus.semanticsearch.SsbConfiguration;
import de.conradklaus.semanticsearch.api.SystemFilter;
import de.conradklaus.semanticsearch.model.rest.MatchCandidate;
import de.conradklaus.semanticsearch.model.rest.SearchMode;
import de.conradklaus.semanticsearch.model.rest.SearchResponse;
import de.conradklaus.semanticsearch.repository.config.LuceneConfig;
import de.conradklaus.semanticsearch.repository.model.ConceptField;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.stream.Collectors;
import org.apache.lucene.document.Document;
import org.apache.lucene.index.IndexWriter;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * Offline integration test for the new search modes (WORD, SEMANTIC_EXACT), the
 * designation-overfetch contract and /index-info — against a tiny Lucene index built with the
 * production field definitions and analyzers (core-lib's ConceptField + LuceneConfig), so what is
 * tested is the real write/read path minus network and models. The embed URL points nowhere:
 * vectors are precomputed, and the version check degrades to a warning when the service is
 * unreachable.
 */
class ConceptRepositoryModesTest {

  static final String ICD = "http://fhir.de/CodeSystem/bfarm/icd-10-gm";
  static final String OPS = "http://fhir.de/CodeSystem/bfarm/ops";

  @TempDir static Path workingDir;
  static ConceptRepository repo;

  @BeforeAll
  static void buildTinyIndex() throws IOException {
    // The version checker requires the metadata file the index builder normally stamps.
    Files.writeString(
        workingDir.resolve("index-metadata.json"), "{\"core_lib\": {\"version\": \"0.2.0\", \"commit\": \"855e9fc\"}, \"vector_fields\": {\"embedding\": {\"model\": {\"name\": \"test-model\", \"version\": \"1.0.0\", \"project\": \"registry\", \"package_id\": 1}, \"variant\": \"templated\", \"template\": \"concept_sentence_de\", \"dimensions\": 4}}}");

    LuceneConfig config = new LuceneConfig(workingDir.resolve("index"));
    try (IndexWriter writer = new IndexWriter(config.getIndex(), config.getIndexWriterConfig())) {
      // One document per designation, like the real index. E11 has two designations to
      // exercise concept grouping.
      addDoc(writer, ICD, "E11", "Diabetes mellitus Typ 2", new float[] {1f, 0f, 0f, 0f});
      addDoc(writer, ICD, "E11", "Zuckerkrankheit", new float[] {0.95f, 0.05f, 0f, 0f});
      addDoc(writer, ICD, "J45", "Asthma bronchiale", new float[] {0f, 1f, 0f, 0f});
      addDoc(writer, OPS, "5-511", "Cholezystektomie", new float[] {0f, 0f, 1f, 0f});
    }

    SsbConfiguration conf = new SsbConfiguration();
    conf.setWorkingDir(workingDir.toString());
    conf.setEmbedGenerationUrl("http://localhost:1"); // unreachable on purpose
    repo = new ConceptRepository(conf);
  }

  static void addDoc(IndexWriter writer, String url, String code, String text, float[] vector)
      throws IOException {
    Document doc = new Document();
    doc.add(ConceptField.URL.createField(url));
    doc.add(ConceptField.VERSION.createField("2026"));
    doc.add(ConceptField.CODE.createField(code));
    doc.add(ConceptField.TEXT_RAW.createField(text));
    doc.add(ConceptField.TEXT_WORD.createField(text, "de"));
    doc.add(ConceptField.TEXT_GRAM3_WB.createField(text, "de"));
    doc.add(ConceptField.EMBEDDING.createField(vector));
    // A second vector field, like a multi-model index carries — deliberately with the
    // REVERSED vector, so a field-selection bug (querying the wrong field) flips rankings.
    float[] reversed = new float[vector.length];
    for (int i = 0; i < vector.length; i++) {
      reversed[i] = vector[vector.length - 1 - i];
    }
    doc.add(
        new org.apache.lucene.document.KnnFloatVectorField(
            "embedding.testmodel.bare",
            reversed,
            org.apache.lucene.index.VectorSimilarityFunction.COSINE));
    writer.addDocument(doc);
  }

  static List<String> codes(SearchResponse response) {
    return response.getMatches().stream().map(MatchCandidate::getCode).collect(Collectors.toList());
  }

  @Test
  void wordModeIsDisjunctiveBm25() throws Exception {
    // "Diabetes Asthma": no single document carries both words -- word-level BM25 must still
    // return both concepts, each on the word it has.
    List<SearchResponse> word =
        repo.searchModes(null, "Diabetes Asthma", null, List.of(SearchMode.BM25_WORD), 10, 1);
    assertEquals(SearchMode.BM25_WORD, word.get(0).getSearchMode());
    assertEquals(Set.of("E11", "J45"), Set.copyOf(codes(word.get(0))));
  }

  @Test
  void wordModeSurvivesLuceneSyntaxCharacters() throws Exception {
    // Real terminology queries carry colons, parentheses, slashes. Escaping must make
    // them plain text instead of a ParseException.
    List<SearchResponse> word =
        repo.searchModes(
            null, "Diabetes mellitus: (Typ 2)", null, List.of(SearchMode.BM25_WORD), 10, 1);
    assertEquals("E11", codes(word.get(0)).get(0));
  }

  /**
   * A vector search is embedded by the caller, with the model its field was built with -- this
   * layer cannot know which, so without a vector it refuses rather than embed (it once fell back
   * to the translator's endpoint, removed with it on 2026-11-10).
   */
  @Test
  void aVectorSearchWithoutTheQuerysVectorIsRefused() {
    for (SearchMode mode : List.of(SearchMode.SEMANTIC, SearchMode.SEMANTIC_EXACT)) {
      IllegalArgumentException e =
          assertThrows(
              IllegalArgumentException.class,
              () -> repo.searchModes(null, "egal", null, List.of(mode), 10, 1));
      assertTrue(e.getMessage().contains("needs the query's vector"), e.getMessage());
    }
  }

  @Test
  void exhaustiveVectorSearchRanksByCosineAndGroupsConcepts() throws Exception {
    float[] query = {1f, 0f, 0f, 0f};
    List<SearchResponse> exact =
        repo.searchModes(null, "egal", query, List.of(SearchMode.SEMANTIC_EXACT), 10, 1);

    SearchResponse response = exact.get(0);
    assertEquals(SearchMode.SEMANTIC_EXACT, response.getSearchMode());
    // E11's two designations group to one concept, ranked first (cosine 1.0).
    assertEquals("E11", codes(response).get(0));
    assertEquals(codes(response).size(), Set.copyOf(codes(response)).size(), "codes are grouped");
    assertEquals((float) 1.0, response.getMatches().get(0).getScore(), 1e-6f);
  }

  @Test
  void exhaustiveVectorSearchRespectsUrlFilter() throws Exception {
    float[] query = {1f, 0f, 0f, 0f};
    List<SearchResponse> exact =
        repo.searchModes(
            List.of(new SystemFilter(OPS, null)),
            "egal",
            query,
            List.of(SearchMode.SEMANTIC_EXACT),
            10,
            1);
    // Only the OPS concept passes the filter, however unlike the query it is.
    assertEquals(List.of("5-511"), codes(exact.get(0)));
  }

  @Test
  void systemFilterCanPinAVersion() throws Exception {
    // Every document in the tiny index is version 2026, so pinning that version changes nothing
    // while pinning any other must exclude the system entirely. This is the distinction the old
    // url-only filter could not express: an index carries several releases side by side.
    float[] query = {1f, 0f, 0f, 0f};

    List<SearchResponse> matchingVersion =
        repo.searchModes(
            List.of(new SystemFilter(ICD, "2026")),
            "egal",
            query,
            List.of(SearchMode.SEMANTIC_EXACT),
            10,
            1);
    assertEquals(List.of("E11", "J45"), codes(matchingVersion.get(0)));

    List<SearchResponse> otherVersion =
        repo.searchModes(
            List.of(new SystemFilter(ICD, "2025")),
            "egal",
            query,
            List.of(SearchMode.SEMANTIC_EXACT),
            10,
            1);
    assertTrue(otherVersion.get(0).getMatches().isEmpty(), "2025 is not in this index");
  }

  @Test
  void systemFilterEntriesAreOred() throws Exception {
    float[] query = {1f, 0f, 0f, 0f};
    List<SearchResponse> both =
        repo.searchModes(
            List.of(new SystemFilter(ICD, "2026"), new SystemFilter(OPS, null)),
            "egal",
            query,
            List.of(SearchMode.SEMANTIC_EXACT),
            10,
            1);
    assertEquals(Set.of("E11", "J45", "5-511"), Set.copyOf(codes(both.get(0))));
  }

  @Test
  void limitCountsConceptsWhenOverfetching() throws Exception {
    float[] query = {1f, 0f, 0f, 0f};
    List<SearchResponse> exact =
        repo.searchModes(null, "egal", query, List.of(SearchMode.SEMANTIC_EXACT), 2, 4);
    // 2*4=8 documents fetched, grouped to 3 concepts, cut back to limit=2.
    assertEquals(2, exact.get(0).getMatches().size());
    assertEquals("E11", codes(exact.get(0)).get(0));
  }

  @Test
  void vectorFieldSelectionSwitchesTheSearchedField() throws Exception {
    // Query [1, 0.1, 0, 0] — deliberately NOT one-hot, so nothing is orthogonal-to-
    // everything and ties cannot mask a wrong-field bug. Default field: E11's
    // [1,0,0,0] wins by far. Alternate field (stores each vector REVERSED): the only
    // non-zero cosine is 5-511's reversed [0,1,0,0] against the query's 0.1 component.
    float[] query = {1f, 0.1f, 0f, 0f};
    List<SearchResponse> byDefault =
        repo.searchModes(null, "egal", query, List.of(SearchMode.SEMANTIC_EXACT), 1, 1);
    assertEquals("E11", codes(byDefault.get(0)).get(0));

    List<SearchResponse> byAlternate =
        repo.searchModes(
            null, "egal", query, List.of(SearchMode.SEMANTIC_EXACT), 1, 1,
            "embedding.testmodel.bare");
    assertEquals("5-511", codes(byAlternate.get(0)).get(0));
  }

  @Test
  void unknownVectorFieldFailsFastWithTheAvailableFields() {
    float[] query = {1f, 0f, 0f, 0f};
    IllegalArgumentException e =
        assertThrows(
            IllegalArgumentException.class,
            () ->
                repo.searchModes(
                    null, "egal", query, List.of(SearchMode.SEMANTIC), 5, 1, "embedding.typo"));
    assertTrue(e.getMessage().contains("embedding.testmodel.bare"), e.getMessage());
  }

  @Test
  void theMetadataNamesItsCoreLibAndTheCountsAreLive() {
    // The index states which core-lib built it; that is what search-service checks
    // against the embed service, and what the fingerprint string used to bury.
    Map<String, Object> metadata = repo.indexMetadata();
    assertEquals("855e9fc", ((java.util.Map<?, ?>) metadata.get("core_lib")).get("commit"));
    Map<String, Object> counts = repo.liveCounts();
    assertEquals(4, counts.get("num_docs"));
    assertEquals(1, counts.get("segments"));
  }

  // ── leave-one-out: the query's own designation is left out before concepts are formed ──

  static final float[] ZUCKER = {0.95f, 0.05f, 0f, 0f};

  @Test
  void withoutLeaveOneOutTheQueryFindsItsOwnDesignation() throws Exception {
    SearchResponse r =
        repo.searchModes(null, "Zuckerkrankheit", ZUCKER, List.of(SearchMode.SEMANTIC_EXACT), 10, 1)
            .get(0);
    assertEquals("E11", codes(r).get(0));
    assertEquals("Zuckerkrankheit", r.getMatches().get(0).getDisplay());
  }

  @Test
  void leaveOneOutFindsTheConceptThroughItsOtherDesignation() throws Exception {
    // "Zuckerkrankheit" is one of E11's designations. Left out, E11 must still rank first --
    // through "Diabetes mellitus Typ 2" -- which dropping E11's hit AFTER the collapse to
    // concepts would have lost: the collapse keeps the concept's best document, the query itself.
    SearchResponse r =
        repo.searchModes(
                null,
                "Zuckerkrankheit",
                ZUCKER,
                List.of(SearchMode.SEMANTIC_EXACT),
                10,
                1,
                "embedding",
                Set.of("E11"))
            .get(0);
    assertEquals("E11", codes(r).get(0));
    assertEquals("Diabetes mellitus Typ 2", r.getMatches().get(0).getDisplay());
    // Lexically the concept has no other word in common with the query, so it is gone.
    SearchResponse word =
        repo.searchModes(
                null,
                "zuckerkrankheit ",
                null,
                List.of(SearchMode.BM25_WORD),
                10,
                1,
                "embedding",
                Set.of("E11"))
            .get(0);
    assertFalse(codes(word).contains("E11"), "trimmed and case-folded, it is still the query");
  }

  @Test
  void leaveOneOutLeavesTheSameTextOfAnotherConceptIn() throws Exception {
    // Only the query's OWN concepts are left out: the same text under another code is a
    // competitor the query has to beat, not the query.
    SearchResponse r =
        repo.searchModes(
                null,
                "Zuckerkrankheit",
                ZUCKER,
                List.of(SearchMode.SEMANTIC_EXACT),
                10,
                1,
                "embedding",
                Set.of("J45"))
            .get(0);
    assertEquals("Zuckerkrankheit", r.getMatches().get(0).getDisplay());
  }
}
