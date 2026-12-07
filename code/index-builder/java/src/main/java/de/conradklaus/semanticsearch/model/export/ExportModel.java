package de.conradklaus.semanticsearch.model.export;

import com.opencsv.bean.ColumnPositionMappingStrategy;
import com.opencsv.bean.CsvBindByName;
import com.opencsv.bean.StatefulBeanToCsv;
import com.opencsv.bean.StatefulBeanToCsvBuilder;
import com.opencsv.exceptions.CsvDataTypeMismatchException;
import com.opencsv.exceptions.CsvRequiredFieldEmptyException;
import java.io.IOException;
import java.io.Writer;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import lombok.AllArgsConstructor;

@AllArgsConstructor
public class ExportModel {

  @CsvBindByName(column = "packageName")
  private String packageName;

  @CsvBindByName(column = "packageVersion")
  private String packageVersion;

  @CsvBindByName(column = "resourceType")
  private String resourceType;

  @CsvBindByName(column = "resourceUrl")
  private String resourceUrl;

  @CsvBindByName(column = "resourceVersion")
  private String resourceVersion;

  @CsvBindByName(column = "conceptCode")
  private String conceptCode;

  @CsvBindByName(column = "conceptDisplay")
  private String conceptDisplay;

  @CsvBindByName(column = "conceptDisplayLanguage")
  private String conceptDisplayLanguage;

  @CsvBindByName(column = "conceptDisplayType")
  private String conceptDisplayType;

  @CsvBindByName(column = "embeddingInput")
  private String embeddingInput;

  /**
   * The concept's other designations, a JSON array of strings ({@code []} for none): the
   * {@code synonyms} ingredient of core-lib's renderer (semsearch_embedding.render). Until this
   * column they existed only inside embeddingInput's ", auch bekannt als" clause, as prose.
   */
  @CsvBindByName(column = "conceptSynonyms")
  private String conceptSynonyms;

  // Statische Methode zum Serialisieren einer Liste von ExportModel-Objekten in CSV unter
  // Verwendung von OpenCSV
  public static void toCsv(List<ExportModel> exportModels, Path outputPath) {

    ColumnPositionMappingStrategy<ExportModel> strategy = new ColumnPositionMappingStrategy<>();
    strategy.setType(ExportModel.class);
    strategy.setColumnMapping(
        "packageName",
        "packageVersion",
        "resourceType",
        "resourceUrl",
        "resourceVersion",
        "conceptCode",
        "conceptDisplay",
        "conceptDisplayLanguage",
        "conceptDisplayType",
        "embeddingInput",
        "conceptSynonyms");

    try (Writer writer = Files.newBufferedWriter(outputPath)) {
      StatefulBeanToCsv<ExportModel> beanToCsv =
          new StatefulBeanToCsvBuilder<ExportModel>(writer)
              .withMappingStrategy(strategy)
              .withSeparator('|')
              .withQuotechar('"')
              .build();

      // Manuelles Schreiben der Header-Zeile
      writer.append(
          String.join(
              "|",
              "\"packageName\"",
              "\"packageVersion\"",
              "\"resourceType\"",
              "\"resourceUrl\"",
              "\"resourceVersion\"",
              "\"conceptCode\"",
              "\"conceptDisplay\"",
              "\"conceptDisplayLanguage\"",
              "\"conceptDisplayType\"",
              "\"embeddingInput\"",
              "\"conceptSynonyms\""));
      writer.append("\n"); // Zeilenumbruch nach dem Header

      beanToCsv.write(exportModels);
    } catch (IOException | CsvDataTypeMismatchException | CsvRequiredFieldEmptyException e) {
      throw new RuntimeException("Error writing CSV file", e);
    }
  }
}
