package de.conradklaus.semanticsearch.api;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

/**
 * The compact pipeline string is what a deployment sets in an env var or a Helm value, so it is
 * parsed from configuration rather than from a request body. A typo there fails startup, which is
 * the point: better than a service that runs and quietly ignores the default it was given.
 */
class PipelineSpecParseTest {

  @Test
  @DisplayName("blank means no default configured, not an error")
  void blankIsNull() {
    assertNull(PipelineSpec.parse(null));
    assertNull(PipelineSpec.parse(""));
    assertNull(PipelineSpec.parse("   "));
  }

  @Test
  @DisplayName("a bare id is a retrieve-only pipeline")
  void retrieveOnly() {
    PipelineSpec s = PipelineSpec.parse("biolord");
    assertEquals("biolord", s.retrieve());
    assertNull(s.rerank());
    assertNull(s.expand());
  }

  @Test
  @DisplayName("retrieve>rerank")
  void withRerank() {
    PipelineSpec s = PipelineSpec.parse("biolord>qwen3_reranker");
    assertEquals("biolord", s.retrieve());
    assertEquals("qwen3_reranker", s.rerank().id());
    assertNull(s.rerank().candidates());
  }

  @Test
  @DisplayName("@N sets the candidate pool the reranker reorders")
  void withCandidates() {
    PipelineSpec s = PipelineSpec.parse("biolord>qwen3_reranker@200");
    assertEquals("biolord", s.retrieve());
    assertEquals("qwen3_reranker", s.rerank().id());
    assertEquals(200, s.rerank().candidates());
  }

  @Test
  @DisplayName("three stages are expand>retrieve>rerank")
  void withExpand() {
    PipelineSpec s = PipelineSpec.parse("ollama_synonyms>biolord>qwen3_reranker@50");
    assertEquals("ollama_synonyms", s.expand());
    assertEquals("biolord", s.retrieve());
    assertEquals(50, s.rerank().candidates());
  }

  @Test
  @DisplayName("surrounding whitespace is not a different pipeline")
  void trims() {
    assertEquals("biolord", PipelineSpec.parse("  biolord > qwen3_reranker @ 200 ".replace(" ", ""))
        .retrieve());
    assertEquals("biolord", PipelineSpec.parse(" biolord ").retrieve());
  }

  @Test
  @DisplayName("a malformed candidate count fails loudly rather than silently dropping the rerank")
  void badCandidates() {
    IllegalArgumentException e =
        assertThrows(IllegalArgumentException.class, () -> PipelineSpec.parse("biolord>qwen@lots"));
    org.junit.jupiter.api.Assertions.assertTrue(e.getMessage().contains("lots"));
  }

  @Test
  @DisplayName("an empty retrieve stage is rejected")
  void emptyRetrieve() {
    assertThrows(IllegalArgumentException.class, () -> PipelineSpec.parse(">qwen3_reranker"));
  }

  @Test
  @DisplayName("more than three stages is not a pipeline this API has")
  void tooManyStages() {
    assertThrows(IllegalArgumentException.class, () -> PipelineSpec.parse("a>b>c>d"));
  }
}
