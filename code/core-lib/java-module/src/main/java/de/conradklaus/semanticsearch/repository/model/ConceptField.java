package de.conradklaus.semanticsearch.repository.model;

import java.util.List;
import lombok.Getter;
import org.apache.lucene.document.*;
import org.apache.lucene.index.VectorSimilarityFunction;

@Getter
public enum ConceptField {
  //  public static final String FIELD_URL = "url";
  //  public static final String FIELD_VERSION = "version";
  //  public static final String FIELD_CODE = "code";
  //  public static final String FIELD_TEXT_RAW = "text_raw";
  //  public static final String FIELD_EMBEDDING = "embedding";

  URL("url", Field.Store.YES, KeywordField.class.getSimpleName()),
  VERSION("version", Field.Store.YES, KeywordField.class.getSimpleName()),
  CODE("code", Field.Store.YES, KeywordField.class.getSimpleName()),
  TEXT_RAW("text_raw", Field.Store.YES, TextField.class.getSimpleName()),
  // The designation's language (BCP 47 primary subtag: "de", "en"). Stored for the response,
  // and the filter a vector search selects a language with: the lexical fields are one per
  // language (inLanguage), the vector fields one for every language (see inLanguage).
  LANG("lang", Field.Store.YES, KeywordField.class.getSimpleName()),
  // The lexical chain (LexicalChainAnalyzer), one field per variant.
  TEXT_WORD("text_word", Field.Store.NO, TextField.class.getSimpleName()),
  TEXT_GRAM3_WB("text_gram3_wb", Field.Store.NO, TextField.class.getSimpleName()),
  EMBEDDING("embedding", Field.Store.NO, KnnFloatVectorField.class.getSimpleName());

  /**
   * The language a designation is in when its row does not say (every CSV before the column was
   * filled in was German), and the one a search runs in when the request names none.
   */
  public static final String DEFAULT_LANGUAGE = "de";

  /** Every language a document may be written in; the analyzer covers each one's fields. */
  public static final List<String> LANGUAGES = List.of("de", "en");

  /** Separates a searchable field's name from its language: {@code text_word@de}. */
  public static final String LANGUAGE_SEPARATOR = "@";

  /**
   * The lexical field that holds {@code field} for documents in {@code language}: {@code
   * text_word@de}, {@code text_gram3_wb@en}.
   *
   * <p>Every lexical field exists once per language, and a document writes only its own
   * language's. Every language is suffixed, German too (since core-lib 0.2.10): a field name says
   * which language it holds, and an unsuffixed name is a field no language owns ({@link
   * #TEXT_RAW}, {@link #URL}, ...). A blank {@code language} is {@link #DEFAULT_LANGUAGE}.
   *
   * <p>Why fields and not a filter on {@link #LANG}: BM25 takes its term statistics (document
   * frequency, document count, average length) from the whole field, before any filter. 638,243
   * English SNOMED designations in one {@code text_word} would re-weight every German query's
   * terms, unevenly -- "diabetes" occurs in both languages, "Karzinom" in one -- and reorder
   * German results that no German document changed. Per field, a German search sees German
   * statistics and nothing else.
   *
   * <p>Vector fields are NOT per language (since 2026-11-04): {@code
   * embedding.<model>.<variant>} holds every language's vectors in one HNSW graph, and a search
   * in one language filters on {@link #LANG}. A cosine score has no statistics taken from the
   * field, and the models embed German and English into one space, so the language a designation
   * is in changes nothing about where its vector belongs. Measured before the change (index
   * ba556a18's vectors, 2026-11-03): every benchmark row of one graph searched under a language
   * filter equal to its own language's graph -- nDCG@10 to four decimals on all twenty sweep
   * splits, no metric further apart than two builds of the per-language graphs.
   */
  public static String inLanguage(String field, String language) {
    String lang = language == null || language.isBlank() ? DEFAULT_LANGUAGE : language;
    return field + LANGUAGE_SEPARATOR + lang;
  }

  /**
   * The language a searchable field holds: {@code text_word@en} is "en", {@code text_word@de}
   * "de"; null for a field no language owns ({@code text_raw}).
   */
  public static String languageOf(String field) {
    int at = field.lastIndexOf(LANGUAGE_SEPARATOR);
    return at < 0 ? null : field.substring(at + 1);
  }

  /** The field name without its language: {@code text_word@en} is {@code text_word}. */
  public static String baseOf(String field) {
    int at = field.lastIndexOf(LANGUAGE_SEPARATOR);
    return at < 0 ? field : field.substring(0, at);
  }

  public String getFieldName(String language) {
    return inLanguage(this.fieldName, language);
  }

  public Field createField(String value, String language) {
    return new TextField(getFieldName(language), value, this.stored);
  }

  private final String fieldName;
  private final Field.Store stored;
  private final String fieldType;

  ConceptField(String fieldName, Field.Store stored, String fieldType) {
    this.fieldName = fieldName;
    this.stored = stored;
    this.fieldType = fieldType;
  }

  public Field createField(String value) {
    if (TextField.class.getSimpleName().equals(this.getFieldType())) {
      return new TextField(this.fieldName, value, this.stored);
    } else if (KeywordField.class.getSimpleName().equals(this.getFieldType())) {
      return new StringField(this.fieldName, value, this.stored);
    } else {
      throw new IllegalArgumentException("Unsupported field type: " + this.getFieldType());
    }
  }

  /** A vector in the field every language shares ({@link #inLanguage}): {@code embedding}. */
  public Field createField(float[] value) {
    if (KnnFloatVectorField.class.getSimpleName().equals(this.getFieldType())) {
      return new KnnFloatVectorField(this.fieldName, value, VectorSimilarityFunction.COSINE);
    } else {
      throw new IllegalArgumentException(
          "Unsupported field type for vector: " + this.getFieldType());
    }
  }
}
