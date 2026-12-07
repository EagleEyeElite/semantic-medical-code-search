package de.conradklaus.semanticsearch.repository.service;

import static org.junit.jupiter.api.Assertions.*;

import de.conradklaus.semanticsearch.SsbConfiguration;
import de.conradklaus.semanticsearch.model.rest.MatchCandidate;
import de.conradklaus.semanticsearch.model.rest.SearchMode;
import de.conradklaus.semanticsearch.model.rest.SearchResponse;
import de.conradklaus.semanticsearch.repository.config.LuceneConfig;
import de.conradklaus.semanticsearch.repository.model.ConceptField;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.stream.Collectors;
import org.apache.lucene.document.Document;
import org.apache.lucene.index.IndexWriter;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

/**
 * No user input may fail a search request.
 *
 * <p>The search term arrives from a search box, so every character in it is content — but the
 * lexical modes hand it to Lucene's QueryParser, whose syntax then applies to it. Before this was
 * fixed, only WORD escaped its input: {@code Zustand nach OP [Z98]}, {@code Schmerz!} and an
 * unbalanced quote threw ParseException in TOKEN and NGRAM, and the single word {@code AND} threw
 * in all three (QueryParser.escape does not touch the boolean keywords). Each of those reached the
 * client as HTTP 500 with an empty body.
 *
 * <p>Whitespace is covered here too, because it was the reported symptom — but it was never this
 * service: HAPI's URL builder in the TERMzilla facade rejects a space when it constructs the
 * outbound call ("Invalid character ' ' for QUERY_PARAM"), so the request never arrived. These
 * cases pin that the service side is and stays fine.
 */
class HostileQueryTest {

  static final String ICD = "http://fhir.de/CodeSystem/bfarm/icd-10-gm";

  @TempDir static Path workingDir;
  static ConceptRepository repo;

  @BeforeAll
  static void buildTinyIndex() throws IOException {
    Files.writeString(
        workingDir.resolve("index-metadata.json"), "{\"core_lib\": {\"version\": \"0.2.0\", \"commit\": \"855e9fc\"}, \"vector_fields\": {\"embedding\": {\"model\": {\"name\": \"test-model\", \"version\": \"1.0.0\", \"project\": \"registry\", \"package_id\": 1}, \"variant\": \"templated\", \"template\": \"concept_sentence_de\", \"dimensions\": 4}}}");

    LuceneConfig config = new LuceneConfig(workingDir.resolve("index"));
    try (IndexWriter writer = new IndexWriter(config.getIndex(), config.getIndexWriterConfig())) {
      addDoc(writer, "E11", "Diabetes mellitus Typ 2");
      addDoc(writer, "J20", "Akute Bronchitis");
      addDoc(writer, "Z98", "Zustand nach Operation");
    }

    SsbConfiguration conf = new SsbConfiguration();
    conf.setWorkingDir(workingDir.toString());
    conf.setEmbedGenerationUrl("http://localhost:1"); // unreachable on purpose
    repo = new ConceptRepository(conf);
  }

  static void addDoc(IndexWriter writer, String code, String text) throws IOException {
    Document doc = new Document();
    doc.add(ConceptField.URL.createField(ICD));
    doc.add(ConceptField.VERSION.createField("2026"));
    doc.add(ConceptField.CODE.createField(code));
    doc.add(ConceptField.TEXT_RAW.createField(text));
    doc.add(ConceptField.TEXT_WORD.createField(text, "de"));
    doc.add(ConceptField.TEXT_GRAM3_WB.createField(text, "de"));
    doc.add(ConceptField.EMBEDDING.createField(new float[] {1f, 0f, 0f, 0f}));
    writer.addDocument(doc);
  }

  /** Every one of these threw ParseException in at least one lexical mode before the fix. */
  @ParameterizedTest(name = "[{index}] {0}")
  @ValueSource(
      strings = {
        "Zustand nach OP [Z98]",
        "Schmerz!",
        "AND",
        "OR",
        "NOT",
        "\"unbalanced",
        "Diabetes (Typ 2)",
        "Bronchitis: akut",
        "a~b",
        "gehirn^2",
        "C++",
        "50%",
        "was ist das?",
        "Diabetes mellitus",
        "  leading and trailing  ",
        "*",
        "-",
        "\\",
        "{}[]()",
      })
  void noUserInputCanFailALexicalSearch(String query) {
    for (SearchMode mode : List.of(SearchMode.BM25_WORD, SearchMode.BM25_GRAM3_WB)) {
      assertDoesNotThrow(
          () -> repo.searchModes(null, query, null, List.of(mode), 10, 1),
          () -> mode + " failed on " + "'" + query + "'");
    }
  }

  @Test
  void escapedSyntaxIsSearchedAsPlainText() throws Exception {
    // The brackets must not become a range query — the words around them still have to match.
    List<SearchResponse> word =
        repo.searchModes(null, "Zustand nach OP [Z98]", null, List.of(SearchMode.BM25_WORD), 10, 1);
    assertEquals(
        List.of("Z98"),
        word.get(0).getMatches().stream()
            .map(MatchCandidate::getCode)
            .collect(Collectors.toList()));
  }

  @Test
  void booleanKeywordsAreOrdinaryWordsNotOperators() throws Exception {
    // "Diabetes AND Bronchitis" as an operator would be a conjunction across two documents and
    // return nothing in WORD; as plain words it still finds Diabetes.
    List<SearchResponse> word =
        repo.searchModes(
            null, "Diabetes AND Bronchitis", null, List.of(SearchMode.BM25_WORD), 10, 1);
    assertFalse(word.get(0).getMatches().isEmpty(), "AND must not act as an operator");
  }
}
