package de.conradklaus.semanticsearch.clients.embedclient;

import static org.junit.jupiter.api.Assertions.assertDoesNotThrow;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.Map;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * The core-lib gate. Document vectors and query vectors have to come out of the same code, and
 * the per-field embedding fingerprints cannot verify that: their version component comes from
 * core-lib's pyproject, which has read 0.1.0 across every change the library has had. The float16
 * wire-format fix is the case in point -- it changed the bytes and left every fingerprint
 * identical.
 */
class CoreLibCheckTest {

  /** The one model both sides agree on, so only core-lib is under test here. */
  private static final Map<String, Object> MODEL =
      Map.of("name", "test-model", "version", "1.0.0", "project", "registry", "package_id", 1);

  private static Path indexWith(Path dir, String coreLibCommit) throws IOException {
    StringBuilder sb = new StringBuilder("{");
    if (coreLibCommit != null) {
      sb.append("\"core_lib\": {\"version\": \"0.1.0\", \"commit\": \"")
          .append(coreLibCommit)
          .append("\"}, ");
    }
    sb.append("\"vector_fields\": {\"embedding.test-model.templated\": {")
        .append("\"model\": {\"name\": \"test-model\", \"version\": \"1.0.0\", ")
        .append("\"project\": \"registry\", \"package_id\": 1}, ")
        .append("\"variant\": \"templated\", \"template\": \"concept_sentence_de\", \"dimensions\": 4}}}");
    Files.writeString(dir.resolve("index-metadata.json"), sb.toString());
    return dir;
  }

  private static EmbedAndRerankClient serviceWith(String coreLibCommit) {
    return new EmbedAndRerankClient("http://localhost:1") {
      @Override
      public Map<String, Object> getVersion() {
        Map<String, Object> v = new LinkedHashMap<>();
        if (coreLibCommit != null) {
          v.put("core_lib", Map.of("version", "0.2.0", "commit", coreLibCommit));
        }
        v.put("models", Map.of("test-model", Map.of("model", MODEL)));
        return v;
      }
    };
  }

  @Test
  @DisplayName("same commit on both sides starts")
  void matching(@TempDir Path dir) throws IOException {
    assertDoesNotThrow(
        () -> EmbeddingVersionChecker.check(indexWith(dir, "d443861"), serviceWith("d443861")));
  }

  @Test
  @DisplayName("a short sha matches the long one it abbreviates")
  void abbreviationsMatch(@TempDir Path dir) throws IOException {
    assertDoesNotThrow(
        () ->
            EmbeddingVersionChecker.check(
                indexWith(dir, "d443861"),
                serviceWith("d443861f0a9c8e7b6d5c4b3a29180706f5e4d3c2")));
  }

  @Test
  @DisplayName("different commits do not stop the service: the vector stages carry the reason")
  void mismatch(@TempDir Path dir) throws IOException {
    // Since 2026-09-06 the job's core-lib can move ahead of the index (the two are pinned and
    // rebuilt separately), and a boot that refused took an int deploy down for a helm timeout
    // with nothing to read. The mismatch is logged here and becomes the reason every vector
    // stage is unavailable (RetrieverRegistry.coreLibMismatch), while lexical search serves.
    Path idx = indexWith(dir, "c10a093");
    assertDoesNotThrow(() -> EmbeddingVersionChecker.check(idx, serviceWith("d3d1a5f7")));
  }

  @Test
  @DisplayName("an index that cannot say is refused, not assumed to match")
  void indexSilent(@TempDir Path dir) throws IOException {
    Path idx = indexWith(dir, null);
    IllegalStateException e =
        assertThrows(
            IllegalStateException.class,
            () -> EmbeddingVersionChecker.check(idx, serviceWith("d443861")));
    assertTrue(e.getMessage().contains("does not record which core-lib"), e.getMessage());
  }

  @Test
  @DisplayName("a service that cannot say does not stop the service either; it is logged")
  void serviceSilent(@TempDir Path dir) throws IOException {
    Path idx = indexWith(dir, "d443861");
    assertDoesNotThrow(() -> EmbeddingVersionChecker.check(idx, serviceWith(null)));
  }

  @Test
  @DisplayName("an unreachable service is still not a failure — the SLURM job sleeps")
  void unreachableStaysAWarning(@TempDir Path dir) throws IOException {
    Path idx = indexWith(dir, "d443861");
    EmbedAndRerankClient asleep =
        new EmbedAndRerankClient("http://localhost:1") {
          @Override
          public Map<String, Object> getVersion() {
            return null;
          }
        };
    assertDoesNotThrow(() -> EmbeddingVersionChecker.check(idx, asleep));
  }
}
