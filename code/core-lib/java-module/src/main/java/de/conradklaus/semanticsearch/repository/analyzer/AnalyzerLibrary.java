package de.conradklaus.semanticsearch.repository.analyzer;

import de.conradklaus.semanticsearch.exceptions.ConceptIndexException;
import java.io.IOException;

import org.apache.lucene.analysis.Analyzer;
import org.apache.lucene.analysis.custom.CustomAnalyzer;

public class AnalyzerLibrary {

  public static Analyzer getNGramAnalyzer() {
    try {
      return CustomAnalyzer.builder()
          .withTokenizer("standard")
          .addTokenFilter("lowercase")
          .addTokenFilter("ngram", "minGramSize", "2", "maxGramSize", "20")
          .build();
    } catch (IOException e) {
      throw new ConceptIndexException("Failed to create NGram Analyzer", e);
    }
  }

  public static Analyzer getLexicalChainAnalyzer(LexicalChainAnalyzer.Variant variant) {
    return new LexicalChainAnalyzer(variant);
  }
}
