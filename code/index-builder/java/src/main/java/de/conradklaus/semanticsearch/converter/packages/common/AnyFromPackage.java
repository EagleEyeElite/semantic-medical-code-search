package de.conradklaus.semanticsearch.converter.packages.common;

import de.conradklaus.semanticsearch.converter.fhirpackage.FhirTermsResourceLoader;
import de.conradklaus.semanticsearch.converter.fhirpackage.exception.InvalidConfigurationException;
import de.conradklaus.semanticsearch.converter.fhirpackage.model.FhirTerminologyPackage;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.List;
import java.util.stream.Collectors;
import java.util.stream.Stream;

public class AnyFromPackage {
    // TODO das sollte der 1. Schritt sein!

    // TODO ok, die datei LoadExample, ist vlt. doch falsch, diese function is wahrscheinlich das wahre!
    // TODO Load example ist falsch!, hier ist richitg


    // TODO Durchgespeilt nun mit: https://terminologien.bfarm.de/CodeSystem-ops-einmalk-2025.download.html
    private static final Path DEFAULT_WORGING_DIR_PATH = Paths.get("/tmp/package-extract");
  private static final Path DEFAULT_OUTPUT_DIR_PATH = Paths.get("/tmp/java-generated-csv");

  public static void main(String[] args) throws InvalidConfigurationException {

    // Process every FHIR package (*.tgz) staged in input/. Each package is
    // loaded, enriched and exported to its own CSV in DEFAULT_OUTPUT_DIR_PATH;
    // the Python orchestrator then embeds every CSV and the indexer builds a
    // single combined Lucene index across all terminologies.
    Path inputDir = Paths.get("input");
    List<Path> packages;
    try (Stream<Path> paths = Files.list(inputDir)) {
      packages =
          paths
              .filter(Files::isRegularFile)
              .filter(p -> p.toString().endsWith(".tgz"))
              .sorted()
              .collect(Collectors.toList());
    } catch (IOException e) {
      throw new InvalidConfigurationException(
          "Failed to list FHIR packages in " + inputDir.toAbsolutePath() + ": " + e.getMessage());
    }

    if (packages.isEmpty()) {
      throw new InvalidConfigurationException(
          "No .tgz FHIR packages found in " + inputDir.toAbsolutePath());
    }

    for (Path packageFile : packages) {
      String baseName = packageFile.getFileName().toString().replaceFirst("\\.tgz$", "");
      System.out.println("=== Processing FHIR package: " + baseName + " ===");
      process(
          packageFile,
          DEFAULT_WORGING_DIR_PATH,
          DEFAULT_OUTPUT_DIR_PATH,
          Paths.get("output").resolve(baseName + ".csv"));
    }
  }

  public static void process(
      Path packageFilePath, Path workingDirPath, Path outputDirPath, Path embeddingsFilePath) {

    // Paket aus dem angegebenen Pfad laden
    FhirTermsResourceLoader loader = new FhirTermsResourceLoader();
    loader.load(packageFilePath, workingDirPath);

    FhirTerminologyPackage fhirTerminologyPackage = loader.getFhirPackages().getFirst();
    String packageName = fhirTerminologyPackage.getManifest().getName();
    String packageVersion = fhirTerminologyPackage.getManifest().getVersion();

    // Supplements fusionieren
    CommonSupplementProcessor.process(loader.getCodeSystemMap().values().stream().toList());

    // Metadaten anreichern
    AnyMetadataEnricher metadataEnricher = new AnyMetadataEnricher();
    metadataEnricher.enrich(loader.getCodeSystemMap().values().stream().toList());

    // Input für Embeddingtexte generieren
    CommonEmbeddingTextEnricher genericEmbeddingTextEnricher = new CommonEmbeddingTextEnricher();
    genericEmbeddingTextEnricher.enrich(loader.getCodeSystemMap().values().stream().toList());

    String csvFileName = packageName + "-" + packageVersion + ".csv";
    Path csvFilePath = outputDirPath.resolve(csvFileName != null ? csvFileName : "output.csv");

    // Inhalte mit Embeddingtexten in CSV exportieren
    CommonCsvExporter.exportToCsv(
        csvFilePath,
        loader.getCodeSystemMap().values().stream().toList(),
        fhirTerminologyPackage.getManifest().getName(),
        fhirTerminologyPackage.getManifest().getVersion());

    // Embeddings anreichern (sofern vorhanden)
    CodeSystemEmbeddingEnricher codeSystemEmbeddingEnricher =
        new CodeSystemEmbeddingEnricher(embeddingsFilePath);
    codeSystemEmbeddingEnricher.enrich(loader.getCodeSystemMap().values().stream().toList());

    CommonPackageGenerator.generate(fhirTerminologyPackage, outputDirPath);
  }
}
