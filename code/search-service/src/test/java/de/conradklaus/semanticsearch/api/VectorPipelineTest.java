package de.conradklaus.semanticsearch.api;

import static org.junit.jupiter.api.Assertions.*;

import de.conradklaus.semanticsearch.SsbConfiguration;
import de.conradklaus.semanticsearch.clients.embedclient.EmbedAndRerankClient;
import de.conradklaus.semanticsearch.clients.embedclient.EmbedBatchResponse;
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

/**
 * Running a VECTOR pipeline through {@link SearchService}, which nothing else covered.
 *
 * <p>{@link SearchApiTest} deliberately uses only lexical retrievers so it needs no embed service,
 * and {@link RetrieverRegistryTest} stops at deciding what is available. Between them, the code
 * that turns an available vector retriever into an embed call was untested — and it had a bug that
 * only appeared against an embed service old enough not to publish a model list, which is to say
 * against every currently deployed one: mapping to a null model name before findFirst() threw NPE,
 * surfacing as a 500 on every semantic search.
 *
 * <p>What is asserted here is deliberately not the search result — that needs real vectors — but
 * that the request reaches the embed call and fails there in the declared way. The NPE happened
 * strictly before that point, so this pins it.
 */
class VectorPipelineTest {

  /** A realistic fingerprint: the registry derives the model name (and so the id) from it. */
  static final Map<String, Object> MODEL =
      Map.of("name", "cambridgeltl-SapBERT-UMLS-2020AB-all-lang-from-XLMR-large",
             "version", "1.0.0", "project", "registry", "package_id", 9953);

  static final String FP =
      "core-lib@0.1.0|cambridgeltl-SapBERT-UMLS-2020AB-all-lang-from-XLMR-large@v1.0.0|reg/9953";

  @TempDir static Path workingDir;
  static ConceptRepository repo;

  @BeforeAll
  static void buildIndex() throws IOException {
    // Full metadata: every vector field declares model, variant, fingerprint and
    // dimensions. The registry rejects an index that leaves any of them out.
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

    SsbConfiguration conf = new SsbConfiguration();
    conf.setWorkingDir(workingDir.toString());
    conf.setEmbedGenerationUrl("http://localhost:1");
    conf.setBatchParallelism(2);
    repo = new ConceptRepository(conf);
  }

  /** Records which model name the service asked to embed with. */
  static class RecordingClient extends EmbedAndRerankClient {
    final boolean publishesModels;
    volatile String requestedModel = "<not called>";
    volatile int calls = 0;
    final List<List<String>> embedded = new java.util.concurrent.CopyOnWriteArrayList<>();
    final List<String> templates = new java.util.concurrent.CopyOnWriteArrayList<>();
    volatile String refuse;

    RecordingClient(boolean publishesModels) {
      super("http://localhost:1");
      this.publishesModels = publishesModels;
    }

    @Override
    public Map<String, Object> getVersion() {
      Map<String, Object> core = Map.of("version", "0.2.0", "commit", "855e9fc");
      if (!publishesModels) {
        // Reachable, but naming no models: a service that can serve no vector query.
        return Map.of("core_lib", core);
      }
      return Map.of(
          "core_lib", core,
          "default_model", "the-model",
          "models", Map.of("the-model", Map.of("model", MODEL)));
    }

    @Override
    public EmbedBatchResponse embedBatch(
        List<String> terms, String model, String template, String system) {
      synchronized (this) {
        calls++;
        requestedModel = model;
        embedded.add(List.copyOf(terms));
        templates.add(template == null ? "-" : template + (system == null ? "" : "@" + system));
      }
      if (refuse != null && template != null) {
        throw new EmbedAndRerankClient.EmbedRefusedException(refuse);
      }
      return null; // the embed itself is not what is under test here
    }
  }

  static SearchService serviceWith(RecordingClient client) {
    SsbConfiguration conf = new SsbConfiguration();
    conf.setWorkingDir(workingDir.toString());
    conf.setEmbedGenerationUrl("http://localhost:1");
    conf.setBatchParallelism(2);
    return new SearchService(repo, new RetrieverRegistry(repo, client), client, conf);
  }

  static SearchRequest semanticSearch() {
    return new SearchRequest(List.of("Diabetes"), List.of(PipelineSpec.of("sapbert")), 5, null);
  }

  @Test
  void aVectorPipelineAgainstAServiceThatNamesNoModelsIsUnavailableRatherThanQueried() {
    RecordingClient client = new RecordingClient(false);
    SearchService service = serviceWith(client);

    // A service that names no models used to be mapped to one anonymous entry so a vector query
    // could still be attempted against it. Nothing deploys that shape, and pretending otherwise
    // meant a query went out to a service whose model was unknown -- scores from an unknown model
    // are not comparable to the index's. The retriever is now simply unavailable, and the failure
    // says so instead of reporting an embedding error from a call that should not have happened.
    ApiException e = assertThrows(ApiException.class, () -> service.search(semanticSearch()));
    assertEquals("Retriever unavailable", e.getTitle());
    assertEquals(0, client.calls, "no query may be embedded by a service that names no models");
  }

  @Test
  void aVectorPipelineNamesTheModelWhenTheServicePublishesOne() {
    RecordingClient client = new RecordingClient(true);
    SearchService service = serviceWith(client);

    ApiException e = assertThrows(ApiException.class, () -> service.search(semanticSearch()));
    assertEquals("Embedding failed", e.getTitle());
    assertEquals("the-model", client.requestedModel);
  }

  @Test
  void anAnnAndAnExhaustiveRetrieverOverTheSameFieldShareOneEmbedCall() {
    RecordingClient client = new RecordingClient(true);
    SearchService service = serviceWith(client);

    SearchRequest request =
        new SearchRequest(
            List.of("Diabetes"),
            List.of(PipelineSpec.of("sapbert"), PipelineSpec.of("sapbert_exact")),
            5,
            null);

    assertThrows(ApiException.class, () -> service.search(request));
    assertEquals(1, client.calls, "same model and field -> one embed call, not one per retriever");
  }

  static final String ICD = "http://fhir.de/CodeSystem/bfarm/icd-10-gm";

  @Test
  void aQueryTemplateIsNamedToTheEmbedServiceNotRenderedHere() {
    RecordingClient client = new RecordingClient(true);
    SearchRequest request =
        new SearchRequest(
            List.of("Diabetes"), List.of(PipelineSpec.of("sapbert_exact~arctic_query")), 5, null);

    assertThrows(ApiException.class, () -> serviceWith(client).search(request));
    assertEquals(List.of(List.of("Diabetes")), client.embedded);
    assertEquals(List.of("arctic_query"), client.templates);
  }

  @Test
  void aPipelineWithoutATemplateOrWithBareEmbedsTheQueryAsTyped() {
    RecordingClient client = new RecordingClient(true);
    assertThrows(ApiException.class, () -> serviceWith(client).search(semanticSearch()));
    RecordingClient bare = new RecordingClient(true);
    assertThrows(
        ApiException.class,
        () ->
            serviceWith(bare)
                .search(
                    new SearchRequest(
                        List.of("Diabetes"), List.of(PipelineSpec.of("sapbert~bare")), 5, null)));
    assertEquals(List.of("-"), client.templates);
    assertEquals(List.of("-"), bare.templates);
  }

  @Test
  void aTemplateIsAnotherTextAndSoAnotherEmbedCall() {
    // The embed calls run concurrently and the first failure is the request's, so each call
    // waits (briefly) for the other before failing: both are recorded either way.
    java.util.concurrent.CountDownLatch both = new java.util.concurrent.CountDownLatch(2);
    RecordingClient client =
        new RecordingClient(true) {
          @Override
          public EmbedBatchResponse embedBatch(
              List<String> terms, String model, String template, String system) {
            super.embedBatch(terms, model, template, system);
            both.countDown();
            try {
              both.await(5, java.util.concurrent.TimeUnit.SECONDS);
            } catch (InterruptedException e) {
              Thread.currentThread().interrupt();
            }
            return null;
          }
        };
    SearchRequest request =
        new SearchRequest(
            List.of("Diabetes"),
            List.of(
                PipelineSpec.of("sapbert"),
                PipelineSpec.of("sapbert_exact"),
                PipelineSpec.of("sapbert~label"),
                PipelineSpec.of("sapbert_exact~label")),
            5,
            null);

    assertThrows(ApiException.class, () -> serviceWith(client).search(request));
    assertEquals(2, client.calls, "one call per (model, template), shared by ANN and exact");
    assertEquals(java.util.Set.of("-", "label"), java.util.Set.copyOf(client.templates));
  }

  @Test
  void theRequestsOneSystemRidesAlongForATemplateThatNamesIt() {
    RecordingClient client = new RecordingClient(true);
    SearchRequest filtered =
        new SearchRequest(
            List.of("Diabetes"), List.of(PipelineSpec.of("sapbert_exact~label")), 5, List.of(ICD));
    assertThrows(ApiException.class, () -> serviceWith(client).search(filtered));
    assertEquals(List.of("label@" + ICD), client.templates);
  }

  @Test
  void theEmbedServicesRefusalIsTheRequestsError() {
    RecordingClient client = new RecordingClient(true);
    client.refuse = "query template 'label' names the code system";
    ApiException e =
        assertThrows(
            ApiException.class,
            () ->
                serviceWith(client)
                    .search(
                        new SearchRequest(
                            List.of("Diabetes"),
                            List.of(PipelineSpec.of("sapbert_exact~label")),
                            5,
                            null)));
    assertEquals("Query template refused", e.getTitle());
    assertTrue(e.getMessage().contains("names the code system"), e.getMessage());
  }

  @Test
  void aTemplateIsRefusedOnALexicalRetriever() {
    RecordingClient client = new RecordingClient(true);
    assertEquals(
        "Query template on a lexical retriever",
        assertThrows(
                ApiException.class,
                () ->
                    serviceWith(client)
                        .search(
                            new SearchRequest(
                                List.of("Diabetes"),
                                List.of(PipelineSpec.of("bm25_word~label")),
                                5,
                                null)))
            .getTitle());
    assertEquals(0, client.calls, "refused before anything is embedded");
  }

  @Test
  void alexicalOnlyRequestNeverTouchesTheEmbedService() {
    RecordingClient client = new RecordingClient(true);
    SearchService service = serviceWith(client);

    SearchResults results =
        service.search(
            new SearchRequest(
                List.of("Diabetes"), List.of(PipelineSpec.of("bm25_word")), 5, null));

    assertEquals(0, client.calls);
    assertEquals("E11", results.results().get(0).retrievers().get(0).matches().get(0).code());
  }
}
