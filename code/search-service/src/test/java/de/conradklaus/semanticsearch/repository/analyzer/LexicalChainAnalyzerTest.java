package de.conradklaus.semanticsearch.repository.analyzer;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.IOException;
import java.util.ArrayList;
import java.util.List;
import org.apache.lucene.analysis.Analyzer;
import org.apache.lucene.analysis.TokenStream;
import org.apache.lucene.analysis.tokenattributes.CharTermAttribute;
import org.junit.jupiter.api.Test;

/** The two lexical fields this service searches: words, and padded character 3-grams. */
class LexicalChainAnalyzerTest {

  private static List<String> tokens(LexicalChainAnalyzer.Variant variant, String text)
      throws IOException {
    List<String> out = new ArrayList<>();
    try (Analyzer analyzer = new LexicalChainAnalyzer(variant);
        TokenStream stream = analyzer.tokenStream("f", text)) {
      CharTermAttribute term = stream.addAttribute(CharTermAttribute.class);
      stream.reset();
      while (stream.incrementToken()) {
        out.add(term.toString());
      }
      stream.end();
    }
    return out;
  }

  @Test
  void wordsAreFoldedButNotStemmed() throws IOException {
    // ICU folding: lower case and no diacritics, for any language. No stemmer: an inflected
    // form is a different word, which is what makes this the naive baseline.
    assertEquals(
        List.of("ruckenschmerzen", "grosse"),
        tokens(LexicalChainAnalyzer.Variant.WORD, "Rückenschmerzen Größe"));
    assertEquals(List.of("back", "pain"), tokens(LexicalChainAnalyzer.Variant.WORD, "Back pain"));
  }

  @Test
  void threeGramsArePaddedAtTheWordBoundaries() throws IOException {
    assertEquals(
        List.of("_st", "sta", "tar", "ar_"), tokens(LexicalChainAnalyzer.Variant.GRAM3_WB, "Star"));
    // A one-letter word still yields a term, thanks to the padding.
    assertEquals(List.of("_o_"), tokens(LexicalChainAnalyzer.Variant.GRAM3_WB, "O"));
  }

  @Test
  void aCompoundSharesGramsWithItsParts() throws IOException {
    List<String> compound = tokens(LexicalChainAnalyzer.Variant.GRAM3_WB, "Rückenschmerz");
    List<String> parts = tokens(LexicalChainAnalyzer.Variant.GRAM3_WB, "Schmerzen im Rücken");
    assertTrue(compound.contains("sch") && parts.contains("sch"));
    assertTrue(compound.contains("_ru") && parts.contains("_ru"));
  }
}
