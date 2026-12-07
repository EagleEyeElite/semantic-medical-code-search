package de.conradklaus.semanticsearch.model.loaddata;

import com.opencsv.CSVParser;
import com.opencsv.CSVParserBuilder;
import com.opencsv.CSVReader;
import com.opencsv.CSVReaderBuilder;
import com.opencsv.bean.CsvBindAndJoinByName;
import com.opencsv.bean.CsvBindByName;
import com.opencsv.bean.CsvToBean;
import com.opencsv.bean.CsvToBeanBuilder;
import java.io.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Iterator;
import java.util.List;
import java.util.Spliterator;
import java.util.Spliterators;
import java.util.stream.Stream;
import java.util.stream.StreamSupport;
import lombok.Getter;
import lombok.Setter;
import org.apache.commons.io.input.BOMInputStream;

@Getter
@Setter
/**
 * One row of the embedded-CSV interchange format between the index-builder's converter, its
 * Python embedding stage and the Lucene indexer. This module (shared-model) is the ONE place
 * this class is defined: it used to exist twice (converter + indexer module, same package),
 * where parent-first classloading silently shadowed one copy with the other and a one-sided
 * change surfaced as NoSuchMethodError at indexing time. An enforcer rule in both consumer
 * modules fails the build if the class is ever copied back in.
 */
public class ConceptRepresentation {

  // packageName|packageVersion|resourceType|resourceUrl|resourceVersion|conceptCode|conceptDisplay|conceptDisplayLanguage|conceptDisplayType|embedding
  @CsvBindByName(column = "packageName", required = false)
  private String packageName;

  @CsvBindByName(column = "packageVersion", required = false)
  private String packageVersion;

  @CsvBindByName(column = "resourceType", required = false)
  private String resourceType;

  @CsvBindByName(column = "resourceUrl", required = false)
  private String resourceUrl;

  @CsvBindByName(column = "resourceVersion", required = false)
  private String resourceVersion;

  @CsvBindByName(column = "conceptCode", required = false)
  private String conceptCode;

  @CsvBindByName(column = "conceptDisplay", required = false)
  private String conceptDisplay;

  @CsvBindByName(column = "conceptDisplayLanguage", required = false)
  private String conceptDisplayLanguage;

  @CsvBindByName(column = "conceptDisplayType", required = false)
  private String conceptDisplayType;

  @CsvBindByName(column = "embedding", required = false)
  private String embedding;

  /**
   * Additional vector columns, one per (model x embedding-input variant) beyond the default:
   * {@code embedding.<model>.<variant>}, e.g. {@code embedding.BioLORD-2023-M.bare}. Bound by
   * regex because the set of models/variants is a build-time choice of the orchestrator, not a
   * schema constant. The indexer turns each into an equally named KnnFloatVectorField, so one
   * index carries several models instead of one rebuild per model. The plain {@code embedding}
   * column above stays the default field for byte-compatibility with existing consumers.
   */
  @CsvBindAndJoinByName(column = "embedding\\..*", elementType = String.class, required = false)
  private org.apache.commons.collections4.MultiValuedMap<String, String> extraEmbeddings;

  public static List<ConceptRepresentation> parseFileAsList(Path path) {

    try {

      BufferedReader reader =
          new BufferedReader(
              new InputStreamReader(
                  new BOMInputStream(Files.newInputStream(path)), StandardCharsets.UTF_8));

      CSVParser parser = new CSVParserBuilder().withSeparator('|').build();
      CSVReader csvReader = new CSVReaderBuilder(reader).withCSVParser(parser).build();

      CsvToBean<ConceptRepresentation> cb =
          new CsvToBeanBuilder<ConceptRepresentation>(csvReader)
              .withType(ConceptRepresentation.class)
              .build();

      return cb.parse();
    } catch (Exception e) {
      throw new RuntimeException(e);
    }
  }

  // parser, der einen Stream von ConceptRepresentation-Objekten aus einer CSV-Datei liest
  public static Stream<ConceptRepresentation> parseFileAsStream(Path path) {
    try {

      BufferedReader reader =
          new BufferedReader(
              new InputStreamReader(
                  new BOMInputStream(Files.newInputStream(path)), StandardCharsets.UTF_8));

      CSVParser parser = new CSVParserBuilder().withSeparator('|').build();
      CSVReader csvReader = new CSVReaderBuilder(reader).withCSVParser(parser).build();
      CsvToBean<ConceptRepresentation> cb =
          new CsvToBeanBuilder<ConceptRepresentation>(csvReader)
              .withType(ConceptRepresentation.class)
              .withExceptionHandler(new LoggingCsvExceptionHandler()) // Handle exceptions
              .build();
      return cb.stream();
    } catch (Exception e) {
      throw new RuntimeException(e);
    }
  }

  public static Stream<ConceptRepresentation> parseFileAsStreamSafe(Path path) {
    try {
      InputStream input = Files.newInputStream(path);
      InputStreamReader isr = new InputStreamReader(input, StandardCharsets.UTF_8);
      BufferedReader reader = new BufferedReader(isr);

      CSVParser parser = new CSVParserBuilder().withSeparator('|').build();
      CSVReader csvReader = new CSVReaderBuilder(reader).withCSVParser(parser).build();

      CsvToBean<ConceptRepresentation> cb =
          new CsvToBeanBuilder<ConceptRepresentation>(csvReader)
              .withType(ConceptRepresentation.class)
              .withExceptionHandler(new LoggingCsvExceptionHandler())
              .build();

      Iterator<ConceptRepresentation> iterator = cb.iterator();

      // ACHTUNG: stream.close() muss reader + csvReader schließen!
      Spliterator<ConceptRepresentation> spliterator =
          Spliterators.spliteratorUnknownSize(iterator, 0);

      return StreamSupport.stream(spliterator, false)
          .onClose(
              () -> {
                try {
                  csvReader.close();
                  reader.close();
                  input.close();
                } catch (IOException e) {
                  throw new UncheckedIOException(e);
                }
              });

    } catch (Exception e) {
      throw new RuntimeException(e);
    }
  }
}
