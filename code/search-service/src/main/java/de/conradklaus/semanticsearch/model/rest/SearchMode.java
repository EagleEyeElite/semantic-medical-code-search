package de.conradklaus.semanticsearch.model.rest;

public enum SearchMode {
  SEMANTIC,
  /**
   * Exhaustive (brute-force) vector search: every document's vector is compared against the query
   * vector, no HNSW graph involved. Same embeddings, same similarity function as SEMANTIC — the
   * score difference between the two modes on identical queries IS the ANN recall loss.
   */
  SEMANTIC_EXACT,
  /**
   * BM25 over one field of the lexical chain (core-lib LexicalChainAnalyzer: ICU tokenizer, ICU
   * folding, no stemmer, no stopwords -- one chain for German and English). The query is analysed
   * with that field's analyzer and its distinct terms are OR-combined as plain term queries, so
   * every word or character n-gram is a BM25 term of its own: character n-gram TF-IDF in the sense
   * of xMEN's lexical baseline, not QueryParser's blended synonym query.
   *
   * <p>BM25_WORD: the words -- a naive BM25. BM25_GRAM3_WB: character 3-grams of each word padded
   * "_word_" (scikit-learn's char_wb).
   */
  BM25_WORD,
  BM25_GRAM3_WB;

  /** Every mode that is not a vector search is lexical. */
  public boolean isLexical() {
    return this != SEMANTIC && this != SEMANTIC_EXACT;
  }



  @Override
  public String toString() {
    return name().toUpperCase();
  }
}
