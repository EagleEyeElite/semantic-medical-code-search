package de.conradklaus.semanticsearch.clients.embedclient;

import com.fasterxml.jackson.core.type.TypeReference;
import com.fasterxml.jackson.databind.ObjectMapper;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.util.List;
import java.util.Map;
import lombok.extern.slf4j.Slf4j;

@Slf4j
public class EmbedAndRerankClient {

  // ObjectMapper für die JSON-Serialisierung und Deserialisierung
  private final ObjectMapper objectMapper = new ObjectMapper();
  /**
   * HTTP/1.1 — configurable, and 1.1 because that is what the other end speaks.
   *
   * <p>{@code HttpClient.newHttpClient()} defaults to HTTP/2, and over cleartext that means every
   * request carries the h2c upgrade headers. The embed service is uvicorn, which ships exactly two
   * HTTP implementations — {@code h11_impl} and {@code httptools_impl}, both HTTP/1.1 — and has no
   * HTTP/2 support at any version. It answers over 1.1 anyway, after logging two lines about the
   * upgrade it cannot honour:
   *
   * <pre>
   *   WARNING:  Unsupported upgrade request.
   *   WARNING:  No supported WebSocket library detected.
   * </pre>
   *
   * <p>On a benchmark sweep that is two warnings per request for tens of thousands of requests, and
   * the embed service's own log — the one that would say which model failed to load — is not
   * readable in it.
   *
   * <p>Everything on the other end now implements HTTP/2 (hypercorn under slurm-proxy and the GPU
   * service), and the question of using it was settled by measuring rather than arguing: a full
   * sweep on each wire, 34.1 min against 33.7, identical results. Two services exchanging query
   * batches over kept-alive connections gain nothing from multiplexing, so this stays 1.1 and the
   * property exists for whoever measures otherwise — see {@code ssb.embed-http-version} in
   * {@code SsbConfiguration} and {@code docs/http2.md} in the deployment repository. Any value
   * other than {@code 2} means HTTP/1.1, because a typo should not silently turn the negotiation
   * on.
   */
  private final HttpClient client;
  private String embedRestServiceUrl;

  /**
   * The core-lib commit this deployment's index was built with, sent on every embed request.
   *
   * <p>Set once from the loaded index — it genuinely cannot change while the process runs — and
   * then stated on each call, because the thing on the OTHER end can change and did. Empty means
   * an index too old to record it, and nothing is enforced.
   */
  private volatile String indexCoreLibCommit = "";

  public void setIndexCoreLibCommit(String commit) {
    this.indexCoreLibCommit = commit == null ? "" : commit.trim();
  }

  public EmbedAndRerankClient(String embedRestServiceUrl) {
    this(embedRestServiceUrl, "1.1");
  }

  public EmbedAndRerankClient(String embedRestServiceUrl, String httpVersion) {
    this.embedRestServiceUrl = embedRestServiceUrl;
    this.client =
        HttpClient.newBuilder()
            .version("2".equals(httpVersion) ? HttpClient.Version.HTTP_2 : HttpClient.Version.HTTP_1_1)
            .build();
  }

  public RerankResult rerank(String term, List<String> preliminaryResults) {
    return rerank(term, preliminaryResults, null);
  }

  /**
   * @param model which reranker, by registry name; null is the job's first.
   */
  public RerankResult rerank(String term, List<String> preliminaryResults, String model) {

    RerankRequest requestBody = new RerankRequest(term, preliminaryResults, model);

    try {
      // Objekt in JSON-String konvertieren (für den Request)
      String jsonRequestBody = objectMapper.writeValueAsString(requestBody);
        log.info("JSON Request Body: {}", jsonRequestBody);

      // HttpRequest erstellen (POST-Methode)
      HttpRequest request =
          HttpRequest.newBuilder()
              .uri(URI.create(embedRestServiceUrl + "/rerank")) // Rerank-Endpunkt
              .header("Content-Type", "application/json")
              .POST(HttpRequest.BodyPublishers.ofString(jsonRequestBody))
              .build();

      HttpResponse<String> response = client.send(request, HttpResponse.BodyHandlers.ofString());

      if (response.statusCode() == 200) {
        return objectMapper.readValue(response.body(), RerankResult.class);
      }
      // THE SERVICE'S OWN WORDS, not a status code and not null.
      //
      // This threw away every failure -- printStackTrace and `return null` --
      // and the caller turned that into "the rerank service returned no
      // result" whatever had happened. On 2026-09-25 that sentence was all int
      // said while the cause was a card packed to 11.0 of 11.0 GiB with no
      // room for a rerank's activations: an out-of-memory card, a crashed
      // model and a reranker that was never loaded all read the same.
      throw new RerankFailed(response.statusCode(), detailOf(response.body()));
    } catch (RerankFailed e) {
      throw e;
    } catch (Exception e) {
      throw new RerankFailed(0, "could not reach the rerank service: " + e);
    }
  }

  /** {@code detail} out of an RFC-7807 body, or the body itself when it is not one. */
  private String detailOf(String body) {
    if (body == null || body.isBlank()) {
      return "(no body)";
    }
    try {
      Object detail = objectMapper.readValue(body, java.util.Map.class).get("detail");
      if (detail != null) {
        return String.valueOf(detail);
      }
    } catch (Exception ignored) {
      // Not JSON, or not shaped like a problem document: the body is the reason.
    }
    return body.length() > 500 ? body.substring(0, 500) + "…" : body;
  }

  /** A rerank the service refused or could not do, with what it said. */
  public static class RerankFailed extends RuntimeException {
    private final int status;

    RerankFailed(int status, String detail) {
      super(status > 0 ? "the rerank service answered " + status + ": " + detail : detail);
      this.status = status;
    }

    public int status() {
      return status;
    }
  }

  /**
   * Embeds a whole list of terms in ONE request — POST /embed/batch, every term embedded as
   * given. This is the only way this service embeds: one request per query term does not scale
   * to benchmark-sized workloads (tens of thousands of terms per dataset).
   *
   * @param terms the texts to embed; the response is columnar (embeddings[i] belongs to terms[i])
   * @return the batch response incl. the service's embedding fingerprint, or null on failure
   */
  public EmbedBatchResponse embedBatch(List<String> terms) {
    return embedBatch(terms, null);
  }

  /**
   * As above, embedded with a named model.
   *
   * <p>A multi-model index carries one vector field per model, and a query only belongs in one of
   * those fields if it was embedded with that same model. Naming the model here is the query-side
   * half of that pairing; the index-side half is the fingerprint recorded for the field, and the
   * two are compared before any retriever using them is offered.
   *
   * @param model registry model name, or null for the service's default model
   */
  public EmbedBatchResponse embedBatch(List<String> terms, String model) {
    return embedBatch(terms, model, null, null);
  }

  /**
   * As above, the terms rendered by the embed service with a named query template first.
   *
   * <p>The template is core-lib's (semsearch_embedding.render QUERY_TEMPLATES), the renderer the
   * index's documents were rendered with -- so this service renders nothing and keeps no copy of
   * any template. The embed service refuses an unknown one, or one that names the code system
   * without {@code system}, with a 400, raised here as {@link EmbedRefusedException}.
   *
   * @param template core-lib query template name, or null: the terms as given
   * @param system the code system URL the request filters to, for a template that names it
   */
  public EmbedBatchResponse embedBatch(
      List<String> terms, String model, String template, String system) {
    try {
      Map<String, Object> body = new java.util.LinkedHashMap<>();
      body.put("terms", terms);
      if (model != null) {
        body.put("model", model);
      }
      if (template != null) {
        body.put("template", template);
        if (system != null) {
          body.put("system", system);
        }
      }
      // Every request, not once at startup. The embed service is a SLURM job whose
      // profile is re-registered independently of this deployment, so a check made
      // at startup is a check about a service that may since have been replaced —
      // which is exactly what happened, for six days. Stating the expectation here
      // costs nothing (it rides on a request that was happening anyway, so it
      // cannot keep the GPU job awake) and makes every query guarded.
      if (!indexCoreLibCommit.isEmpty()) {
        body.put("expect_core_lib", indexCoreLibCommit);
      }
      String jsonRequestBody = objectMapper.writeValueAsString(body);

      HttpRequest request =
          HttpRequest.newBuilder()
              .uri(URI.create(embedRestServiceUrl + "/embed/batch"))
              .header("Content-Type", "application/json")
              .POST(HttpRequest.BodyPublishers.ofString(jsonRequestBody))
              .build();

      HttpResponse<String> response = client.send(request, HttpResponse.BodyHandlers.ofString());

      if (response.statusCode() == 200) {
        return objectMapper.readValue(response.body(), EmbedBatchResponse.class);
      }
      // 409 is the embed service refusing because its core-lib does not match the
      // index this deployment loaded. Distinguished from every other failure and
      // rethrown with the service's own explanation, because "batch embedding
      // failed: 409" would send the reader to the wrong problem entirely.
      if (response.statusCode() == 409) {
        throw new CoreLibMismatchException(response.body());
      }
      if (response.statusCode() == 400 && template != null) {
        throw new EmbedRefusedException(detailOf(response.body()));
      }
      throw new RuntimeException("Batch-Embedding fehlgeschlagen: " + response.statusCode());

    } catch (CoreLibMismatchException | EmbedRefusedException e) {
      throw e;
    } catch (Exception e) {
      log.error("Batch embed request failed: {}", e.getMessage());
    }
    return null;
  }

  /** The embed service refused the request's query template (unknown, or no system for it). */
  public static class EmbedRefusedException extends RuntimeException {
    public EmbedRefusedException(String detail) {
      super(detail);
    }
  }

  /** The embed service refused: its core-lib is not the one this index was built with. */
  public static class CoreLibMismatchException extends RuntimeException {
    public CoreLibMismatchException(String detail) {
      super(detail);
    }
  }

  /**
   * Calls GET /version on the rerank-service.
   *
   * <p>{@code Map<String, Object>} rather than {@code Map<String, String>}: the response carries a
   * nested {@code models} object once the service is configured with more than the default model,
   * and a String-typed map makes Jackson throw on it.
   *
   * @return the parsed response, or null when the service cannot be reached
   */
  public Map<String, Object> getVersion() {
    try {
      HttpRequest request =
          HttpRequest.newBuilder()
              .uri(URI.create(embedRestServiceUrl + "/version"))
              .header("Accept", "application/json")
              .GET()
              .build();

      HttpResponse<String> response = client.send(request, HttpResponse.BodyHandlers.ofString());

      if (response.statusCode() == 200) {
        return objectMapper.readValue(
            response.body(), new TypeReference<Map<String, Object>>() {});
      } else {
        log.warn("GET /version returned status {}", response.statusCode());
      }
    } catch (Exception e) {
      // The exception's type as well: a refused or timed-out connection has no
      // message, and "...: null" said nothing about which of them it was.
      log.warn("Failed to fetch version from rerank-service: {}", describe(e));
    }
    return null;
  }

  /**
   * Which models this rerank-service can embed with, and the fingerprint of each.
   *
   * <p>This is what decides whether a vector retriever can be offered at all: a field is queryable
   * exactly when the fingerprint the index recorded for it appears here under the model the field
   * was embedded with.
   *
   * <p>Only models the service NAMES are returned. A service too old to publish a {@code models}
   * object reports one anonymous fingerprint that says nothing about which model produced it; it
   * used to be mapped to an unnamed entry so the comparison could still run, which meant every
   * check downstream had a special case for a shape nobody deploys. Such a service now reports no
   * models and gets no vector retrievers.
   *
   * @return model name to fingerprint; empty when the service is unreachable
   */
  @SuppressWarnings("unchecked")
  /**
   * What the GPU job is doing right now, without waking it.
   *
   * <p>{@code GET /admin/self} is slurm-proxy's answer for the service this URL maps to (the
   * tunnel rewrites the Host header; the proxy knows the profile). It says whether a job is
   * serving, and only then is {@code /version} asked -- because asking {@code /version} of an idle
   * service STARTS it, and a catalog read is not a reason to hold a GPU. A proxy too old to answer
   * (404, or unreachable) falls back to {@code /version}, which is the behaviour before this.
   *
   * <p>Every caller of the registry goes through this on a two-second cache, so "available" means
   * "loaded on the running job now" rather than "listed when this pod booted".
   */
  public LiveState liveState() {
    Map<String, Object> self = selfStatus();
    String phase = self == null ? null : String.valueOf(self.getOrDefault("phase", ""));
    if (self != null && !"serving".equals(phase)) {
      String detail = String.valueOf(self.getOrDefault("detail", ""));
      return new LiveState(phase, detail, Map.of(), Map.of(), null, false, false);
    }
    Map<String, Object> version = getVersion();
    if (version == null) {
      return new LiveState(
          phase == null ? "unreachable" : phase, "", Map.of(), Map.of(), null, false, false);
    }
    return new LiveState(
        "serving",
        "",
        modelIdentities(version),
        modelStates(version),
        rerankersOf(version),
        version.containsKey("rerankers"),
        true,
        coreLibOf(version));
  }

  /** {@code core_lib.commit} from a /version body; null when absent. */
  static String coreLibOf(Map<String, Object> version) {
    Object coreLib = version.get("core_lib");
    if (coreLib instanceof Map<?, ?> m && m.get("commit") != null) {
      return String.valueOf(m.get("commit"));
    }
    return null;
  }

  /** The GPU job as the catalog sees it: phase, and what is loaded. */
  public record LiveState(
      String phase,
      String detail,
      Map<String, Map<String, Object>> models,
      Map<String, Map<String, Object>> states,
      /** Every reranker the job serves, by id; null when it serves none. */
      Map<String, Map<String, Object>> rerankers,
      /** Whether /version said anything about rerankers at all (rerank-service a1d4cf5+). */
      boolean rerankersReported,
      boolean serving,
      /** The core-lib commit the job embeds with ({@code /version core_lib.commit}); null if unreported. */
      String coreLib) {
    public LiveState(
        String phase,
        String detail,
        Map<String, Map<String, Object>> models,
        Map<String, Map<String, Object>> states,
        Map<String, Map<String, Object>> rerankers,
        boolean rerankersReported,
        boolean serving) {
      this(phase, detail, models, states, rerankers, rerankersReported, serving, null);
    }

    /**
     * Whether a served model can embed right now.
     *
     * <p>Decided by the model's {@code state} when the service reports one (rerank-service
     * c2ec901b+: ready / loading / unloaded / failed). A service too old to report a state loads
     * on first use and is treated as ready -- its {@code loaded} flag is only informational.
     */
    public boolean loaded(String model) {
      Map<String, Object> state = states.get(model);
      if (state == null || state.get("state") == null) {
        return true;
      }
      return "ready".equals(String.valueOf(state.get("state")));
    }

    /** Why a served model cannot embed right now, or null. */
    public String notLoadedReason(String model) {
      Map<String, Object> state = states.get(model);
      if (state == null || loaded(model)) {
        return null;
      }
      String s = String.valueOf(state.get("state"));
      Object error = state.get("load_error");
      Object waiting = state.get("waiting_reason");
      if (error != null) {
        return "the GPU job could not load " + model + ": " + error;
      }
      if (waiting != null) {
        return "the GPU job has no card for " + model + ": " + waiting;
      }
      return "the GPU job is "
          + ("loading".equals(s) ? "still loading " : s + " for ")
          + model
          + (state.get("device") != null ? " (" + state.get("device") + ")" : "");
    }
  }

  /** {@code GET /admin/self} on the proxy in front of the embed service; null when it cannot. */
  public Map<String, Object> selfStatus() {
    try {
      HttpRequest request =
          HttpRequest.newBuilder()
              .uri(URI.create(embedRestServiceUrl + "/admin/self"))
              .header("Accept", "application/json")
              .timeout(java.time.Duration.ofSeconds(5))
              .GET()
              .build();
      HttpResponse<String> response = client.send(request, HttpResponse.BodyHandlers.ofString());
      if (response.statusCode() == 200) {
        return objectMapper.readValue(
            response.body(), new TypeReference<Map<String, Object>>() {});
      }
    } catch (Exception e) {
      log.debug("GET /admin/self failed: {}", e.getMessage());
    }
    return null;
  }

  /** {@code models[name] -> {loaded, device, load_error}} from a /version body. */
  @SuppressWarnings("unchecked")
  public static Map<String, Map<String, Object>> modelStates(Map<String, Object> version) {
    Map<String, Map<String, Object>> out = new java.util.LinkedHashMap<>();
    Object models = version.get("models");
    if (models instanceof Map<?, ?> map) {
      for (Map.Entry<?, ?> entry : map.entrySet()) {
        if (entry.getValue() instanceof Map<?, ?> m) {
          out.put(String.valueOf(entry.getKey()), (Map<String, Object>) m);
        }
      }
    }
    return out;
  }

  /**
   * The rerankers the job serves, by id, from {@code /version}.
   *
   * <p>A MAP where this read one object: the job serves a set (rerank-service a1d4cf5), and the
   * catalog derives one rerank stage per entry. A job that serves none reports {@code null}, which
   * is not the same as a job too old to say -- {@code rerankersReported} carries that.
   */
  @SuppressWarnings("unchecked")
  private static Map<String, Map<String, Object>> rerankersOf(Map<String, Object> version) {
    Object r = version.get("rerankers");
    if (!(r instanceof Map<?, ?> m)) {
      return null;
    }
    Map<String, Map<String, Object>> out = new java.util.LinkedHashMap<>();
    for (Map.Entry<?, ?> e : m.entrySet()) {
      if (e.getValue() instanceof Map<?, ?> v) {
        out.put(String.valueOf(e.getKey()), (Map<String, Object>) v);
      }
    }
    return out;
  }

  public Map<String, Map<String, Object>> modelIdentities() {
    Map<String, Object> version = getVersion();
    if (version == null) {
      return Map.of();
    }
    return modelIdentities(version);
  }

  /**
   * The models this service can embed with, as registry identity per model name.
   *
   * <p>Each value is {@code {name, version, project, package_id}} -- the same object an index
   * records for a vector field, so the two are compared field by field rather than by splitting
   * a string. It replaced a single fingerprint that packed the core-lib version in with the
   * model identity, which meant a core-lib bump invalidated every model even when no vector
   * changed. core-lib is now checked once, on its own, at the top level.
   *
   * <p>Separate from the fetch so a caller can tell "unreachable" from "reachable but naming no
   * models" instead of inferring both from one empty map.
   *
   * @param version a parsed /version body
   * @return model name to identity; empty when the service names none
   */
  @SuppressWarnings("unchecked")
  public static Map<String, Map<String, Object>> modelIdentities(Map<String, Object> version) {
    Map<String, Map<String, Object>> identities = new java.util.LinkedHashMap<>();
    Object models = version.get("models");
    if (models instanceof Map<?, ?> modelMap) {
      for (Map.Entry<?, ?> entry : modelMap.entrySet()) {
        if (entry.getValue() instanceof Map<?, ?> details
            && details.get("model") instanceof Map<?, ?> identity) {
          identities.put(String.valueOf(entry.getKey()), (Map<String, Object>) identity);
        }
      }
    }
    return identities;
  }

  public static void main(String[] args) {

    EmbedAndRerankClient embedClient =
        new EmbedAndRerankClient("http://localhost:8090");
    RerankResult result =
        embedClient.rerank(
            "Beinbruch",
            List.of(
                "Herzinfarkt",
                "Fraktur",
                "Meningitis Behandlung",
                "Meningitis Ursachen"));

    System.out.println("Rerank Result: " + result);
  }

  /** An exception in one line: its type, and its message when it has one. */
  static String describe(Throwable e) {
    String message = e.getMessage();
    return message == null || message.isBlank()
        ? e.getClass().getSimpleName()
        : e.getClass().getSimpleName() + ": " + message;
  }
}
