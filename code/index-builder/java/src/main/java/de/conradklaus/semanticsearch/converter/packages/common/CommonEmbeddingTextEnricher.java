package de.conradklaus.semanticsearch.converter.packages.common;

import static de.conradklaus.semanticsearch.converter.packages.common.CommonCodeSystemConstants.EMBEDDING_CS_CONCEPT_EMBEDDING_TEXT_URL;
import static de.conradklaus.semanticsearch.converter.packages.common.CommonCodeSystemConstants.EMBEDDING_CS_TITLE_URL;

import java.util.*;
import java.util.stream.Collectors;
import lombok.extern.slf4j.Slf4j;
import org.hl7.fhir.r4.model.CodeSystem;
import org.hl7.fhir.r4.model.StringType;

/**
 * Renders the {@code concept_sentence_de} embedding-input template for the FHIR-package
 * terminologies.
 *
 * <p>The index records the template by NAME, per vector field, and never checks it: attribution is
 * the point. With {@code builder.commit} already in the metadata, the name is what makes an old
 * benchmark number resolve back to the code that produced the strings. There is deliberately no
 * version -- a template that changes meaningfully gets a new name.
 *
 * <p>No vector embeds this sentence any more: lucene-index-builder's {@code templates.py} renders
 * every field's text at the embedding step, {@code templated} included, and reads only this
 * sentence's preamble (the code system's name and title). Its synonym and definition clauses --
 * the ORPHAcodes concepts carry both -- are what the Python sentence leaves out, because the
 * ORPHA synonym benchmark queries with exactly those synonyms. The preamble is the contract.
 */
@Slf4j
public class CommonEmbeddingTextEnricher {

  /** The name this sentence was embedded under, {@code templates.CONCEPT_SENTENCE_DE}. */
  public static final String TEMPLATE_NAME = "concept_sentence_de";

  private static final String DEFAULT_LANGUAGE = "en";

  public CommonEmbeddingTextEnricher() {}

  public void enrich(List<CodeSystem> codeSystemList) {

    log.info("Enriching CodeSystem concept with embedding texts");

    // Iterieren über die übergebene Liste von CodeSystemen
    for (CodeSystem cs : codeSystemList) {
      String title = retrieveTitle(cs);
      String name = retrieveName(cs);

      for (CodeSystem.ConceptDefinitionComponent concept : cs.getConcept()) {
        generateEmbeddingText(concept, title, name, cs);
      }
    }
  }

  private void generateEmbeddingText(
      CodeSystem.ConceptDefinitionComponent concept,
      String title,
      String name,
      CodeSystem codeSystem) {


    StringBuilder embeddingText = new StringBuilder();

    // 0. Überprüfen, ob Konzept überhaupt eine Display-Designation hat
    if (!concept.hasDisplay() && concept.hasDesignation()) {
      // Erste Designation als Display verwenden
      concept.setDisplay(concept.getDesignation().getFirst().getValue());
      // Erste Designation entfernen, da sie nun als Display fungiert
      concept.getDesignation().remove(0);
    }

    // 1. Allgemeiner Kontext des CodeSystems
    embeddingText
        .append("Das Konzept ist Teil des Codesystems '")
        .append(name)
        .append("', einem System für '")
        .append(title)
        .append("'. ");

    // 2. Sprachspezifische Informationen sammeln
    // Wir gruppieren alle Bezeichnungen nach ihrer Sprache, mit Fallback-Logik.
    Map<String, List<CodeSystem.ConceptDefinitionDesignationComponent>> designationsByLang =
            concept.getDesignation().stream()
            .collect(Collectors.groupingBy(des -> getLanguage(des, codeSystem)));

    // Fallback für Konzepte, die nur einen 'display' Wert, aber keine Designations haben.
    //
    // TODO: this branch's definition clause reads " wird definiert als '...'." -- a leading space
    // and no comma -- while the per-language branch below reads ", wird definiert als '...'.".
    // Same field, two renderings, decided by which branch a concept happens to take. Kept as-is
    // so this refactor does not change a single byte of any existing index; fix deliberately,
    // under a new template name.
    //
    // TODO: when a concept has neither a display nor any designation, NEITHER this branch nor the
    // loop below fires and the embedding input is the preamble alone -- a vector carrying only the
    // code system's name and title, identical for every such concept in that system.
    if (designationsByLang.isEmpty() && concept.hasDisplay()) {
      embeddingText.append("Default: Das Konzept '").append(concept.getDisplay()).append("'");
      if (concept.hasDefinition()) {
        embeddingText
            .append(" wird definiert als '")
            .append(concept.getDefinition())
            .append("'.");
      }
    }

    // 3. Für jede Sprache einen eigenen Abschnitt generieren
    //
    // TODO: three known defects here, all kept deliberately so this refactor is byte-identical on
    // existing data. Fix them together, under a new template name:
    //   1. no separator is appended between sections, so a concept with two languages and no
    //      definition renders "...Das Konzept 'X'English: Das Konzept 'X'..." run together;
    //   2. displayName is concept.getDisplay() for EVERY language, so the English section prints
    //      the German label and the language's own designations are demoted to synonyms;
    //   3. designationsByLang is a HashMap, so section order is hash order -- two builds of the
    //      same concept can order the languages differently.
    for (Map.Entry<String, List<CodeSystem.ConceptDefinitionDesignationComponent>> entry :
        designationsByLang.entrySet()) {
      String lang = entry.getKey();
      List<CodeSystem.ConceptDefinitionDesignationComponent> designations = entry.getValue();

      String displayName = concept.getDisplay();
      List<String> synonyms = findDesignations(designations);

      embeddingText
          .append(getLanguagePrefix(lang))
          .append(": Das Konzept '")
          .append(displayName)
          .append("'");

      if (!synonyms.isEmpty()) {
        embeddingText
            .append(", auch bekannt als '")
            .append(String.join("', '", synonyms))
            .append("'");
      }

      if (concept.hasDefinition()) {
        embeddingText
            .append(", wird definiert als '")
            .append(concept.getDefinition())
            .append("'.");
      }
    }

    // Füge den generierten Text als eine Art Annotation oder Beschreibung hinzu
    concept.addExtension(
        EMBEDDING_CS_CONCEPT_EMBEDDING_TEXT_URL, new StringType(embeddingText.toString()));
  }

  /**
   * Ermittelt die Sprache für eine Designation mit einer Fallback-Strategie. Reihenfolge:
   * Designation-Sprache -> CodeSystem-Sprache -> Default ('en').
   */
  private static String getLanguage(
      CodeSystem.ConceptDefinitionDesignationComponent designation, CodeSystem codeSystem) {
    if (designation.hasLanguage()) {
      return designation.getLanguage();
    }
    if (codeSystem.hasLanguage()) {
      return codeSystem.getLanguage();
    }
    return DEFAULT_LANGUAGE;
  }

  /** Gibt einen sprachabhängigen Präfix zurück. */
  private static String getLanguagePrefix(String langCode) {
    switch (langCode.toLowerCase().split("-")[0]) {
      case "de":
        return "Deutsch";
      case "en":
        return "English";
      case "fr":
        return "Français";
      case "es":
        return "Español";
      case "it":
        return "Italiano";
      default:
        return langCode;
    }
  }

  /** Findet alle Synonyme für eine Sprache. */
  private static List<String> findDesignations(
      List<CodeSystem.ConceptDefinitionDesignationComponent> designations) {
    return designations.stream()
        .map(CodeSystem.ConceptDefinitionDesignationComponent::getValue)
        .distinct()
        .collect(Collectors.toList());
  }

  private String retrieveTitle(CodeSystem cs) {

    if (cs.getExtensionByUrl(EMBEDDING_CS_TITLE_URL) != null) {
      return cs.getExtensionByUrl(EMBEDDING_CS_TITLE_URL).getValue().toString();
    } else {
      return cs.getTitle();
    }
  }

  private String retrieveName(CodeSystem cs) {

    if (cs.getExtensionByUrl(CommonCodeSystemConstants.EMBEDDING_CS_NAME_URL) != null) {
      return cs.getExtensionByUrl(CommonCodeSystemConstants.EMBEDDING_CS_NAME_URL)
          .getValue()
          .toString();
    } else {
      return cs.getName();
    }
  }
}
