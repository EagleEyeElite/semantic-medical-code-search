package de.conradklaus.semanticsearch.api;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.SerializationFeature;
import de.conradklaus.semanticsearch.repository.config.LuceneConfig;
import de.conradklaus.semanticsearch.repository.model.ConceptField;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import org.apache.lucene.document.Document;
import org.apache.lucene.index.IndexWriter;
import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.autoconfigure.web.servlet.AutoConfigureMockMvc;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.test.context.DynamicPropertyRegistry;
import org.springframework.test.context.DynamicPropertySource;
import org.springframework.test.web.servlet.MockMvc;

/**
 * The committed {@code openapi.json} must match what the controllers actually expose.
 *
 * <p>This is the half of design-first worth keeping without hand-maintaining YAML: the code stays
 * the single source of truth, but the contract is a reviewable file in the repository, so a pull
 * request that changes the API shows it in the diff instead of only in behaviour. CI runs this,
 * which is what stops the spec from quietly rotting into a lie.
 *
 * <p>To accept an intended change: {@code mvn test -Dopenapi.update=true}, then commit the file.
 */
@SpringBootTest
@AutoConfigureMockMvc
class OpenApiSpecTest {

  static final Path SPEC = Path.of("openapi.json");

  @Autowired MockMvc mvc;

  /**
   * A one-document index in a temp directory: the application context does not start without one,
   * because the repository opens the index during startup and refuses an empty one.
   */
  @DynamicPropertySource
  static void indexDirectory(DynamicPropertyRegistry registry) throws IOException {
    Path workingDir = Files.createTempDirectory("openapi-spec-index");
    workingDir.toFile().deleteOnExit();
    Files.writeString(
        workingDir.resolve("index-metadata.json"),
        "{\"core_lib\": {\"version\": \"0.2.0\", \"commit\": \"855e9fc\"},"
            + "\"vector_fields\": {\"embedding\": {"
            + "\"model\": {\"name\": \"cambridgeltl-SapBERT-UMLS-2020AB-all-lang-from-XLMR-large\","
            + "\"version\": \"1.0.0\", \"project\": \"registry\", \"package_id\": 9953},"
            + "\"variant\": \"templated\","
            + "\"template\": \"concept_sentence_de\","
            + "\"dimensions\": 4}}}");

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
      writer.addDocument(doc);
    }

    registry.add("ssb.working-dir", workingDir::toString);
    registry.add("ssb.embed-generation-url", () -> "http://localhost:1");
  }

  @Test
  void committedSpecMatchesTheControllers() throws Exception {
    String generated = normalise(fetchSpec());

    if (Boolean.getBoolean("openapi.update")) {
      Files.writeString(SPEC, generated);
      System.out.println("openapi.json updated — review and commit it");
      return;
    }

    if (!Files.exists(SPEC)) {
      Files.writeString(SPEC, generated);
      throw new AssertionError(
          "openapi.json did not exist and has been written. Review and commit it.");
    }

    assertEquals(
        Files.readString(SPEC),
        generated,
        "openapi.json is out of date with the controllers. If the change is intended, run "
            + "'mvn test -Dopenapi.update=true' and commit the result.");
  }

  private String fetchSpec() throws Exception {
    return mvc.perform(get("/v3/api-docs"))
        .andExpect(status().isOk())
        .andReturn()
        .getResponse()
        .getContentAsString();
  }

  /**
   * Stable key order and indentation, so the committed file diffs meaningfully.
   *
   * <p>The generated "servers" block holds the URL the spec was served from, which differs between
   * a developer's machine, CI and a deployment. Dropping it keeps the committed file a statement
   * about the API rather than about where it was generated.
   */
  private static String normalise(String json) throws IOException {
    ObjectMapper mapper = new ObjectMapper();
    mapper.configure(SerializationFeature.ORDER_MAP_ENTRIES_BY_KEYS, true);
    com.fasterxml.jackson.databind.JsonNode tree = mapper.readTree(json);
    ((com.fasterxml.jackson.databind.node.ObjectNode) tree).remove("servers");
    Object sorted = mapper.treeToValue(tree, Object.class);
    return mapper.writerWithDefaultPrettyPrinter().writeValueAsString(sorted) + "\n";
  }
}
