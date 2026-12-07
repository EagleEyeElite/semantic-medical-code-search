package de.conradklaus.semanticsearch.repository.query;

import de.conradklaus.semanticsearch.api.SystemFilter;
import de.conradklaus.semanticsearch.repository.model.ConceptField;
import java.io.IOException;
import java.util.Collection;

import org.apache.lucene.analysis.Analyzer;
import org.apache.lucene.analysis.TokenStream;
import org.apache.lucene.analysis.tokenattributes.CharTermAttribute;
import org.apache.lucene.index.Term;
import org.apache.lucene.index.VectorSimilarityFunction;
import org.apache.lucene.search.*;
import org.apache.lucene.search.knn.KnnSearchStrategy;

public class ConceptQueryBuilder {

  private final Analyzer analyzer;

  public ConceptQueryBuilder(Analyzer analyzer) {
    this.analyzer = analyzer;
  }

  /**
   * The query analysed with {@code field}'s analyzer, its distinct terms OR-combined as term
   * queries -- one BM25 term per analysed token. No QueryParser: it would put the n-grams of one
   * word at one position and blend them into a single SynonymQuery, which scores a word, not its
   * n-grams. Capped at IndexSearcher's clause limit; a query that analyses to nothing matches
   * nothing.
   */
  public Query buildAnyTermQuery(ConceptField field, String queryString) throws IOException {
    return buildAnyTermQuery(field.getFieldName(), queryString);
  }

  /** As above, on a field by name: a language's own field, {@code text_word@en}. */
  public Query buildAnyTermQuery(String field, String queryString) throws IOException {
    java.util.Set<String> terms = new java.util.LinkedHashSet<>();
    try (TokenStream stream = analyzer.tokenStream(field, queryString)) {
      CharTermAttribute term = stream.addAttribute(CharTermAttribute.class);
      stream.reset();
      while (stream.incrementToken()) {
        terms.add(term.toString());
      }
      stream.end();
    }
    if (terms.isEmpty()) {
      return new MatchNoDocsQuery("the query analyses to no terms");
    }
    BooleanQuery.Builder builder = new BooleanQuery.Builder();
    terms.stream()
        .limit(IndexSearcher.getMaxClauseCount())
        .forEach(
            t ->
                builder.add(
                    new TermQuery(new Term(field, t)), BooleanClause.Occur.SHOULD));
    return builder.build();
  }

  /**
   * Erstellt eine KnnFloatVectorQuery für die Suche nach Konzepten basierend auf einem Vektor.
   *
   * @param field Das Feld, in dem die Vektor-Suche durchgeführt wird.
   * @param queryVector Der Vektor, der für die Suche verwendet wird.
   * @param filterQuery Optionales Filter-Query, um die Ergebnisse weiter einzuschränken.
   * @return Eine KnnFloatVectorQuery, die den Vektor und das optionale Filter-Query enthält.
   */
  public Query buildEmbeddingQuery(ConceptField field, float[] queryVector, Query filterQuery, int limit) {
    return buildEmbeddingQuery(field.getFieldName(), queryVector, filterQuery, limit);
  }

  /**
   * Wie oben, mit freiem Feldnamen — Multi-Model-Indizes tragen Vektorfelder wie
   * "embedding.&lt;model&gt;.&lt;variant&gt;", die kein ConceptField-Enum-Wert sind.
   */
  public Query buildEmbeddingQuery(String fieldName, float[] queryVector, Query filterQuery, int limit) {

    if (filterQuery != null) {
      return new KnnFloatVectorQuery(fieldName, queryVector, limit, filterQuery);
    } else {
      return new KnnFloatVectorQuery(fieldName, queryVector, limit);
    }
  }

  /**
   * Filter on CodeSystem and, optionally, on a specific version of it.
   *
   * <p>One index carries several releases side by side (ICD-10-GM across years, a pinned LOINC
   * release, a SNOMED edition), so a URL-only filter never described precisely what was searched.
   * Each entry becomes one SHOULD clause: either the URL alone, or the URL AND the version.
   *
   * @param filters CodeSystem filters; null or empty means no filtering (every document)
   */
  public Query buildSystemFilterQuery(Collection<SystemFilter> filters) {

    if (filters == null || filters.isEmpty()) {
      return new MatchAllDocsQuery();
    }

    BooleanQuery.Builder any = new BooleanQuery.Builder();
    for (SystemFilter filter : filters) {
      Query urlQuery =
          new TermQuery(new Term(ConceptField.URL.getFieldName(), filter.url()));
      if (filter.version() == null) {
        any.add(urlQuery, BooleanClause.Occur.SHOULD);
      } else {
        any.add(
            new BooleanQuery.Builder()
                .add(urlQuery, BooleanClause.Occur.MUST)
                .add(
                    new TermQuery(
                        new Term(ConceptField.VERSION.getFieldName(), filter.version())),
                    BooleanClause.Occur.MUST)
                .build(),
            BooleanClause.Occur.SHOULD);
      }
    }
    return any.build();
  }

  /**
   * Erstellt eine Query, um mehrere exakte Keywords (OR-Verknüpfung) in einem Feld zu finden.
   * Z.B. "Electronics" ODER "Books" in einem Kategorie-Feld.
   *
   * @param field Das Keyword-Feld.
   * @param keywords Eine Sammlung von exakten Keywords.
   * @return Eine BooleanQuery mit SHOULD-Klauseln.
   */
  public Query buildKeywordMultiValueQuery(ConceptField field, Collection<String> keywords) {

    if (keywords == null || keywords.isEmpty()) {
      return new MatchAllDocsQuery(); // Keine Keywords, also keine Ergebnisse
    }

    BooleanQuery.Builder builder = new BooleanQuery.Builder();
    for (String keyword : keywords) {
      builder.add(new TermQuery(new Term(field.getFieldName(), keyword)), BooleanClause.Occur.SHOULD);
    }

    return builder.build();
  }

}
