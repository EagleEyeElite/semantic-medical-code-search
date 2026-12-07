package de.conradklaus.semanticsearch.converter.packages.common;

import static de.conradklaus.semanticsearch.converter.packages.common.CommonCodeSystemConstants.EMBEDDING_CS_CONCEPT_EMBEDDING_TEXT_URL;

import de.conradklaus.semanticsearch.model.export.ExportModel;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import lombok.extern.slf4j.Slf4j;
import org.hl7.fhir.r4.model.CodeSystem;

@Slf4j
public class CommonCsvExporter {

  public static void exportToCsv(
      Path filePath, List<CodeSystem> csList, String packageName, String packageVersion) {

    // Ensure parent directory exists
    try {
      if (filePath.getParent() != null) {
        Files.createDirectories(filePath.getParent());
      }
    } catch (IOException e) {
      throw new RuntimeException("Failed to create output directory", e);
    }

    List<ExportModel> packageExportModels = new ArrayList<>();

    for (CodeSystem cs : csList) {
      // Supplements are already merged into their base CodeSystem by
      // CommonSupplementProcessor before this point -- exporting them again used to
      // index every icd10who/icdo3/icf concept TWICE (once under the base URL, once
      // under the *-translation URL; verified byte-identical: same codes, same
      // displays). One row per concept, under the base system only.
      if (cs.getContent() == CodeSystem.CodeSystemContentMode.SUPPLEMENT) {
        log.info("Skipping supplement CodeSystem for CSV export (already merged into base): {}", cs.getUrl());
        continue;
      }
      packageExportModels.addAll(exportCodeSystemToCsv(cs, packageName, packageVersion));
    }

    ExportModel.toCsv(packageExportModels, filePath);
  }

  private static List<ExportModel> exportCodeSystemToCsv(
      CodeSystem cs, String packageName, String packageVersion) {

    List<ExportModel> result = new ArrayList<>();

    for (CodeSystem.ConceptDefinitionComponent comp : cs.getConcept()) {

      String embeddingText = "";

      if (comp.getExtensionByUrl(EMBEDDING_CS_CONCEPT_EMBEDDING_TEXT_URL) != null)
        embeddingText =
            comp.getExtensionByUrl(EMBEDDING_CS_CONCEPT_EMBEDDING_TEXT_URL).getValue().toString();

      result.add(
          new ExportModel(
              packageName,
              packageVersion,
              "CodeSystem",
              cs.getUrl(),
              cs.getVersion(),
              comp.getCode(),
              comp.getDisplay(),
              "de",
              "display",
              embeddingText,
              synonymsJson(comp)));
    }

    return result;
  }

  /**
   * The concept's designations other than its display, distinct, in package order, as a JSON
   * array -- the same list CommonEmbeddingTextEnricher writes into its synonym clause.
   */
  static String synonymsJson(CodeSystem.ConceptDefinitionComponent comp) {
    List<String> synonyms =
        comp.getDesignation().stream()
            .map(CodeSystem.ConceptDefinitionDesignationComponent::getValue)
            .filter(v -> v != null && !v.isBlank() && !v.equals(comp.getDisplay()))
            .distinct()
            .toList();
    StringBuilder json = new StringBuilder("[");
    for (int i = 0; i < synonyms.size(); i++) {
      if (i > 0) json.append(',');
      json.append('"');
      for (char c : synonyms.get(i).toCharArray()) {
        switch (c) {
          case '"' -> json.append("\\\"");
          case '\\' -> json.append("\\\\");
          case '\n' -> json.append("\\n");
          case '\r' -> json.append("\\r");
          case '\t' -> json.append("\\t");
          default -> {
            if (c < 0x20) json.append(String.format("\\u%04x", (int) c));
            else json.append(c);
          }
        }
      }
      json.append('"');
    }
    return json.append(']').toString();
  }
}
