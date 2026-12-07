package de.conradklaus.semanticsearch.clients.embedclient;

import com.fasterxml.jackson.core.type.TypeReference;
import de.conradklaus.semanticsearch.api.RetrieverRegistry;
import com.fasterxml.jackson.databind.ObjectMapper;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.Map;
import java.util.Set;
import java.util.TreeSet;
import lombok.extern.slf4j.Slf4j;

/**
 * Startup gate between the index and the embed service: the models the service is configured to
 * embed with must be a SUBSET of the models the index has vector fields for.
 *
 * <p>The index states what is possible — one vector field per (model, variant), each carrying the
 * fingerprint of the model that produced it. It does not state what should be used; that is a
 * deployment decision, so it lives in the running system's configuration and can differ per
 * environment against the same index.
 *
 * <p>The direction of the check matters. A model in the index that the service does not serve is
 * fine: those retrievers are simply reported unavailable, which is how one index serves a small
 * environment and a large one. A model the service DOES serve that the index knows nothing about is
 * not fine — it was asked for, it can never answer a query, and nothing downstream would say so.
 * That asymmetry is the whole rule.
 *
 * <p>This replaces an earlier rule that required the index's default vector field to be servable.
 * That made the legacy {@code embedding} field privileged for no reason a deployment could act on:
 * an environment wanting only BioLORD had to serve SapBERT as well, purely to satisfy a check about
 * a field it never intended to query.
 */
@Slf4j
/*
 * What stops the service and what does not. An index that cannot describe
 * itself stops it: nothing could ever be served from it. What the EMBED SERVICE
 * says about itself does not: since 2026-09-06 the job's models are chosen per
 * job and its core-lib can move ahead of the index, and either used to crash
 * the pod at boot ("refusing to start") -- an int deploy that never became
 * ready, an operator with nothing but a helm timeout. Those are now reasons
 * on the vector stages (RetrieverRegistry.refresh, re-read every 2 s), the
 * catalog says them, /system shows them, and lexical search keeps working.
 */
public class EmbeddingVersionChecker {

  private static final String METADATA_FILE = "index-metadata.json";
  private static final String VECTOR_FIELDS_KEY = "vector_fields";
  private static final String CORE_LIB_KEY = "core_lib";
  private static final String COMMIT_KEY = "commit";
  private static final String VERSION_KEY = "version";

  /**
   * Fails startup when the embed service is configured with a model this index cannot answer for.
   *
   * @param indexDir index directory, containing index-metadata.json
   * @param client the embed/rerank client to call GET /version
   */
  public static void check(Path indexDir, EmbedAndRerankClient client) {
    Map<String, Map<String, Object>> supported = readSupportedModels(indexDir);
    Map<String, Object> version = client.getVersion();

    if (supported.isEmpty()) {
      throw new IllegalStateException(
          "No usable "
              + METADATA_FILE
              + " in "
              + indexDir
              + " — it must describe the vector fields it holds, each with the model and "
              + "embedding_fingerprint that produced it. Rebuild with a current "
              + "lucene-index-builder.");
    }

    // Unreachable is not a failure, and deliberately so: the embed service is a SLURM job
    // registered on-demand with an idle timeout, so being asleep is its normal resting state and
    // failing here would crash-loop the pod on a healthy system. Lexical retrieval does not need
    // it; the vector retrievers are reported unavailable until it answers.
    if (version == null) {
      log.warn(
          "Embed service did not answer at startup — asleep or unreachable. The model subset "
              + "check cannot run; vector retrievers stay unavailable until it responds.");
      return;
    }

    // Answering but naming no models is a different thing entirely, and it IS fatal. The service
    // is up -- so this is not the on-demand job resting -- and it has been configured in a way
    // that can never serve a vector query: EMBED_MODELS empty, or a service too old to publish a
    // model list. Starting would produce a search-service whose vector retrievers are all
    // unavailable for a reason no one is watching a log to discover.
    // Same core-lib on both sides, checked before the models. Query vectors and document
    // vectors have to come out of the same code, and the per-field fingerprints cannot verify
    // that: their version component comes from core-lib's pyproject, which has read 0.1.0
    // across every change the library has had -- including the float16 wire-format fix, which
    // is precisely a change that alters the bytes while leaving every fingerprint identical.
    checkCoreLib(indexDir, version);

    Map<String, Map<String, Object>> served = EmbedAndRerankClient.modelIdentities(version);
    if (served.isEmpty()) {
      log.error(
          "EMBED SERVICE NAMES NO MODELS — no vector stage can serve until it does.\n"
              + "It answered GET /version, so it is running; it just declares no embedding "
              + "models, which means no vector retriever could ever be served. Set EMBED_MODELS "
              + "on the embed service to a subset of what this index supports:\n"
              + supported.keySet());
      return;
    }

    Map<String, Map<String, Object>> unsupported = new LinkedHashMap<>();
    for (Map.Entry<String, Map<String, Object>> e : served.entrySet()) {
      boolean found = supported.values().stream()
          .anyMatch(indexModel -> RetrieverRegistry.sameModel(indexModel, e.getValue()));
      if (!found) {
        unsupported.put(e.getKey(), e.getValue());
      }
    }

    if (!unsupported.isEmpty()) {
      StringBuilder sb = new StringBuilder();
      sb.append("EMBED MODEL NOT IN THIS INDEX — those stages cannot serve; the rest can.\n")
          .append("The embed service is configured to serve ")
          .append(unsupported.size())
          .append(" model(s) this index has no vector field for, so queries naming them could ")
          .append("never be answered:\n");
      unsupported.forEach((name, m) -> sb.append("  serves    : ")
          .append(RetrieverRegistry.describe(m)).append('\n'));
      sb.append("This index supports:\n");
      supported.values().forEach(m -> sb.append("  supports  : ")
          .append(RetrieverRegistry.describe(m)).append('\n'));
      sb.append("Either drop it from EMBED_MODELS on the embed service, or build an index that ")
          .append("includes it. A difference on the SAME model name means the two sides used ")
          .append("different model versions or different uploads, which is equally unusable.");
      log.error(sb.toString());
      return;
    }

    log.info(
        "Embed models are a subset of this index: serves {} of the {} model(s) the index supports",
        new TreeSet<>(served.keySet()), supported.size());
  }

  /**
   * Fails startup unless the index and the embed service were built from the same core-lib.
   *
   * <p>Both sides must state it. "Cannot say" is not "matches": an unpinned install is exactly
   * where a mismatch is most likely, so silence is the case this check exists for.
   */
  private static void checkCoreLib(Path indexDir, Map<String, Object> version) {
    Map<String, Object> indexCore = readTopLevelMap(indexDir, CORE_LIB_KEY);
    Map<String, Object> serviceCore = asMap(version.get(CORE_LIB_KEY));

    String indexCommit = str(indexCore.get(COMMIT_KEY));
    String serviceCommit = str(serviceCore.get(COMMIT_KEY));
    String indexVersion = str(indexCore.get(VERSION_KEY));
    String serviceVersion = str(serviceCore.get(VERSION_KEY));

    if (indexCommit == null) {
      throw new IllegalStateException(
          "This index does not record which core-lib built it (" + CORE_LIB_KEY + "."
              + COMMIT_KEY + " in " + METADATA_FILE + "). Rebuild it with a "
              + "lucene-index-builder that stamps the commit; without it there is no way to "
              + "tell whether the service querying this index embeds the same way the index "
              + "was written.");
    }
    if (serviceCommit == null) {
      log.error(
          "The embed service does not report which core-lib it embeds with ("
              + CORE_LIB_KEY + "." + COMMIT_KEY + " on GET /version). The index was built with "
              + indexCommit + ". Deploy a service image that pins and reports "
              + "CORE_LIB_COMMIT.");
      return;
    }
    // Short vs long sha: both sides write whatever their build ARG held, so compare on the
    // shorter one rather than demanding the same abbreviation on each side.
    String a = indexCommit;
    String b = serviceCommit;
    int n = Math.min(a.length(), b.length());
    if (!a.regionMatches(true, 0, b, 0, n)) {
      log.error(
          "CORE-LIB MISMATCH — vector stages stay unavailable until the two agree (the catalog says so; lexical search keeps working).\n"
              + "  index built with  : " + indexCommit + "\n"
              + "  service embeds with: " + serviceCommit + "\n"
              + "Document vectors and query vectors would come out of different code. The "
              + "embedding fingerprints cannot catch this: they carry core-lib@<version>, and "
              + "that version does not move between commits. Align the CORE_LIB_COMMIT pin in "
              + "the builder and the embed service, and rebuild whichever is behind.");
      return;
    }
    // Versions are recorded, not enforced: equal commits already imply equal versions, and the
    // version is here so the history says which builds carried which -- useful on the day
    // core-lib starts bumping it, and it is what every embedding fingerprint embeds.
    log.info(
        "core-lib matches on both sides: commit {} (index version {}, service version {})",
        indexCommit,
        indexVersion,
        serviceVersion);
  }

  /** Trimmed string value, or null when absent or blank. */
  private static String str(Object value) {
    if (value == null) {
      return null;
    }
    String s = value.toString().trim();
    return s.isEmpty() ? null : s;
  }

  @SuppressWarnings("unchecked")
  private static Map<String, Object> asMap(Object value) {
    return value instanceof Map<?, ?> m ? (Map<String, Object>) m : Map.of();
  }

  /** A top-level object from index-metadata.json, or an empty map. */
  private static Map<String, Object> readTopLevelMap(Path indexDir, String key) {
    Path metadataFile = indexDir.resolve(METADATA_FILE);
    if (!Files.exists(metadataFile)) {
      return Map.of();
    }
    try {
      Map<String, Object> metadata =
          new ObjectMapper().readValue(Files.readString(metadataFile), new TypeReference<>() {});
      return asMap(metadata.get(key));
    } catch (IOException e) {
      log.warn("Failed to read {}: {}", metadataFile, e.getMessage());
      return Map.of();
    }
  }

  /**
   * The models this index has vector fields for, as model name to fingerprint.
   *
   * <p>Read from {@code vector_fields} only, which is the index's own statement of what it holds.
   * The top-level {@code embedding_fingerprint} is deliberately not consulted: it names one model
   * as the index's own, which is exactly the privileged default this design removed. An index
   * without vector_fields does not describe itself and is rejected by the caller.
   */
  private static Map<String, Map<String, Object>> readSupportedModels(Path indexDir) {
    Path metadataFile = indexDir.resolve(METADATA_FILE);
    Map<String, Map<String, Object>> supported = new LinkedHashMap<>();
    if (!Files.exists(metadataFile)) {
      return supported;
    }
    try {
      ObjectMapper mapper = new ObjectMapper();
      // Map<String, Object>, NOT Map<String, String>: the metadata carries nested objects, and a
      // String-typed map made Jackson throw on them — which surfaced as a bogus "no metadata found".
      Map<String, Object> metadata =
          mapper.readValue(Files.readString(metadataFile), new TypeReference<>() {});

      Object fields = metadata.get(VECTOR_FIELDS_KEY);
      if (fields instanceof Map<?, ?> fieldMap) {
        for (Object value : fieldMap.values()) {
          if (value instanceof Map<?, ?> info && info.get("model") instanceof Map<?, ?> model) {
            Object name = model.get("name");
            if (name != null) {
              // Keyed by name: the same model fills several fields (one per variant)
              // and they carry the same identity, so one entry per model is enough.
              supported.put(name.toString(), asMap(model));
            }
          }
        }
      }
    } catch (IOException e) {
      log.warn("Failed to read {}: {}", metadataFile, e.getMessage());
    }
    return supported;
  }
}
