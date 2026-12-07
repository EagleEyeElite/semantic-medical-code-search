package de.conradklaus.semanticsearch.repository.analyzer;

import java.util.regex.Pattern;
import org.apache.lucene.analysis.Analyzer;
import org.apache.lucene.analysis.TokenStream;
import org.apache.lucene.analysis.Tokenizer;
import org.apache.lucene.analysis.icu.ICUFoldingFilter;
import org.apache.lucene.analysis.icu.segmentation.ICUTokenizer;
import org.apache.lucene.analysis.ngram.NGramTokenFilter;
import org.apache.lucene.analysis.pattern.PatternReplaceFilter;

/**
 * The language-neutral lexical chain: one analyzer for German and English alike, in two variants
 * that differ only in what they build from the words.
 *
 * <pre>
 *   ICU tokenizer -> ICU folding -> WORD       the words themselves
 *                                -> GRAM3_WB   character 3-grams of each word padded with "_"
 * </pre>
 *
 * <p>ICU folding lowercases and folds diacritics for every script (ü -> u, ß -> ss, é -> e) -- the
 * language-neutral counterpart of GermanNormalizationFilter. There is deliberately no stemmer and
 * no stopword list: both are per language, BM25's IDF already makes function words worthless in
 * ranking, and the n-gram variant gives inflection and compound tolerance without a dictionary.
 *
 * <p>GRAM3_WB pads every word as "_word_" first -- scikit-learn's char_wb, which xMEN's character 3-gram TF-IDF
 * baseline uses -- so a word's first and last letters form terms of their own ("_st", "ar_").
 */
public final class LexicalChainAnalyzer extends Analyzer {

  public enum Variant {
    WORD,
    GRAM3_WB
  }

  private static final Pattern WHOLE_TOKEN = Pattern.compile("^(.*)$");

  private final Variant variant;

  public LexicalChainAnalyzer(Variant variant) {
    this.variant = variant;
  }

  @Override
  protected TokenStreamComponents createComponents(String fieldName) {
    Tokenizer tokenizer = new ICUTokenizer();
    TokenStream stream = new ICUFoldingFilter(tokenizer);
    stream =
        switch (variant) {
          case WORD -> stream;
          case GRAM3_WB ->
              new NGramTokenFilter(
                  new PatternReplaceFilter(stream, WHOLE_TOKEN, "_$1_", false), 3, 3, false);
        };
    return new TokenStreamComponents(tokenizer, stream);
  }

}
