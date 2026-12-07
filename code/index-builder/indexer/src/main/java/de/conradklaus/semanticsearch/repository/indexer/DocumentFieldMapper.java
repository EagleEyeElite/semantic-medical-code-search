package de.conradklaus.semanticsearch.repository.indexer;

import static de.conradklaus.semanticsearch.converter.packages.common.CommonCodeSystemConstants.EMBEDDING_CS_CONCEPT_EMBEDDING_VALUE_URL;

import de.conradklaus.semanticsearch.model.loaddata.ConceptRepresentation;
import de.conradklaus.semanticsearch.repository.model.ConceptField;
import de.conradklaus.semanticsearch.tools.VectorHelper;
import lombok.extern.slf4j.Slf4j;
import org.apache.lucene.document.Document;
import org.hl7.fhir.r4.model.CodeSystem;

@Slf4j
public class DocumentFieldMapper {

  public DocumentFieldMapper() {}

  public Document toLuceneDocument(ConceptRepresentation concept) {

    Document doc = new Document();
    String language = languageOf(concept);

    doc.add(ConceptField.URL.createField(concept.getResourceUrl()));
    doc.add(ConceptField.VERSION.createField(concept.getResourceVersion()));
    doc.add(ConceptField.CODE.createField(concept.getConceptCode()));
    doc.add(ConceptField.LANG.createField(language));
    // The lexical fields are the designation's language's own (ConceptField.inLanguage): a
    // German document writes text_word@de, an English one text_word@en, so neither language's
    // BM25 statistics contain the other's documents. text_raw is only displayed and keeps one
    // name. The vector fields below are one for every language (one HNSW graph); a search in
    // one language filters on lang.
    doc.add(ConceptField.TEXT_WORD.createField(concept.getConceptDisplay(), language));
    doc.add(ConceptField.TEXT_GRAM3_WB.createField(concept.getConceptDisplay(), language));
    doc.add(ConceptField.TEXT_RAW.createField(concept.getConceptDisplay()));

    // Vector fields: the column name IS the field name, one per (model x variant), all
    // COSINE. There is deliberately no unnamed default among them -- the first model's
    // templated column used to be written as plain "embedding", which made one model the
    // index's own and left everything downstream treating it as a default. Searchers pick a
    // model by naming its field; index-metadata.json's vector_fields records what each holds.
    if (concept.getExtraEmbeddings() != null) {
      for (String fieldName : concept.getExtraEmbeddings().keySet()) {
        concept.getExtraEmbeddings().get(fieldName).stream()
            .filter(value -> value != null && !value.isBlank())
            .findFirst()
            .ifPresent(
                value ->
                    doc.add(
                        new org.apache.lucene.document.KnnFloatVectorField(
                            fieldName,
                            VectorHelper.deriveVector(value),
                            org.apache.lucene.index.VectorSimilarityFunction.COSINE)));
      }
    }

    return doc;
  }

  /**
   * The designation's language as its primary subtag, lower case: {@code en-US} is "en". A row
   * that does not say is German, which every CSV before the column was filled in was.
   */
  static String languageOf(ConceptRepresentation concept) {
    String tag = concept.getConceptDisplayLanguage();
    if (tag == null || tag.isBlank()) {
      return ConceptField.DEFAULT_LANGUAGE;
    }
    String primary = tag.trim().toLowerCase(java.util.Locale.ROOT).split("[-_]", 2)[0];
    if (!ConceptField.LANGUAGES.contains(primary)) {
      throw new IllegalArgumentException(
          "conceptDisplayLanguage '"
              + tag
              + "' of "
              + concept.getResourceUrl()
              + "#"
              + concept.getConceptCode()
              + " is not one of "
              + ConceptField.LANGUAGES
              + ": the index has no fields for it");
    }
    return primary;
  }

  public Document toLuceneDocument(
      String system, String version, CodeSystem.ConceptDefinitionComponent concept) {

    Document doc = new Document();

    doc.add(ConceptField.URL.createField(system));
    doc.add(ConceptField.VERSION.createField(version));
    doc.add(ConceptField.CODE.createField(concept.getCode()));
    doc.add(ConceptField.TEXT_WORD.createField(concept.getDisplay()));
    doc.add(ConceptField.TEXT_GRAM3_WB.createField(concept.getDisplay()));
    doc.add(ConceptField.TEXT_RAW.createField(concept.getDisplay()));
    doc.add(
        ConceptField.EMBEDDING.createField(
            VectorHelper.deriveVector(
                concept
                    .getExtensionByUrl(EMBEDDING_CS_CONCEPT_EMBEDDING_VALUE_URL)
                    .getValue()
                    .toString())));

    for (CodeSystem.ConceptDefinitionDesignationComponent designation : concept.getDesignation()) {
      if (designation.hasValue()) {
        doc.add(ConceptField.TEXT_WORD.createField(designation.getValue()));
        doc.add(ConceptField.TEXT_GRAM3_WB.createField(designation.getValue()));
        doc.add(ConceptField.TEXT_RAW.createField(designation.getValue()));
      }
    }

    return doc;
  }
}
