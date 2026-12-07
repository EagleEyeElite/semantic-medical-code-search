package de.conradklaus.semanticsearch.api;

import de.conradklaus.semanticsearch.clients.embedclient.EmbedAndRerankClient;
import de.conradklaus.semanticsearch.controller.GpuStatusHub;
import de.conradklaus.semanticsearch.repository.service.ConceptRepository;
import io.swagger.v3.oas.models.OpenAPI;
import io.swagger.v3.oas.models.info.Info;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;

/** Wiring for the API layer. */
@Configuration
public class ApiConfiguration {

  /**
   * The repository opens this client during startup to verify the index fingerprint; reusing that
   * instance keeps the registry's guard comparing against the same service the index was checked
   * against, rather than a second client that could be pointed elsewhere.
   */
  @Bean
  public EmbedAndRerankClient embedAndRerankClient(ConceptRepository index) {
    return index.embedClient();
  }

  /**
   * Built once at startup: it reads the index's vector fields and the embed service's fingerprint.
   *
   * <p>This used to say "neither of which changes while the process runs", and that was wrong in a
   * way that cost six days of mismatched vector search on stage. The index does not change; the
   * EMBED SERVICE does — it is a SLURM job whose profile is re-registered independently of this
   * deployment, so the thing measured at startup can be replaced underneath a running pod.
   *
   * <p>The registry is still built once, because the vector FIELDS are fixed by the index. What is
   * no longer assumed fixed is whether the embedder still matches them — and that is enforced per
   * REQUEST rather than by re-polling: every embed call states the index's core-lib commit and the
   * embed service refuses with 409 if it does not match. A poll would have had to run often enough
   * to be useful, and anything that touches the embed service on a timer stops its idle timeout
   * ever firing, keeping a shared GPU allocated for nothing.
   */
  @Bean
  public RetrieverRegistry retrieverRegistry(
      ConceptRepository index, EmbedAndRerankClient embedClient, GpuStatusHub hub) {
    // The commit rides on every subsequent embed request. Read from the loaded index rather than
    // configuration: a second place to state it is a second place for it to be wrong.
    Object core = index.indexMetadata().get("core_lib");
    if (core instanceof java.util.Map<?, ?> map && map.get("commit") != null) {
      embedClient.setIndexCoreLibCommit(String.valueOf(map.get("commit")));
    }
    RetrieverRegistry registry = new RetrieverRegistry(index, embedClient);
    // The job pushes its status; every frame rebuilds the catalog at once, and no
    // request ever waits for the GPU job to be asked.
    hub.addListener(registry::applyFrame);
    hub.addGoneListener(registry::producerGone);
    return registry;
  }

  @Bean
  public OpenAPI searchServiceOpenApi() {
    return new OpenAPI()
        .info(
            new Info()
                .title("Semantic Search Service")
                .version("v1")
                .description(
                    "Concept retrieval over a Lucene index of FHIR terminologies "
                        + "(ICD-10-GM, OPS, ICD-O-3, ICF, Orphanet, SNOMED CT, LOINC).\n\n"
                        + "A request names one or more pipelines; each is `expand? -> retrieve -> "
                        + "rerank?` and produces its own ranked list. The available stage ids are "
                        + "published by `GET /api/v1/retrievers` and depend on what the loaded "
                        + "index was built with and what the embed service can serve."));
  }
}
