package de.conradklaus.semanticsearch.converter.fhirpackage;

import ca.uhn.fhir.context.FhirContext;
import ca.uhn.fhir.parser.IParser;
import com.fasterxml.jackson.databind.ObjectMapper;
import de.conradklaus.semanticsearch.converter.fhirpackage.exception.PackageGenerationException;
import de.conradklaus.semanticsearch.converter.fhirpackage.model.packageindex.PackageIndex;
import de.conradklaus.semanticsearch.converter.fhirpackage.model.packageindex.PackageIndexFile;
import de.conradklaus.semanticsearch.converter.fhirpackage.npm.NpmPackage;
import de.conradklaus.semanticsearch.converter.fhirpackage.util.PackageJsonTemplateProcessor;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.text.SimpleDateFormat;
import java.util.*;
import lombok.Builder;
import lombok.extern.slf4j.Slf4j;
import org.apache.commons.lang3.StringUtils;
import org.hl7.fhir.instance.model.api.IBaseResource;
import org.hl7.fhir.r4.model.MetadataResource;

@Slf4j
public class PackageGeneration {

  private static final String PACKAGE_INDEX_FILENAME = ".index.json";
  private static final String PACKAGE_AUTHOR = "BfArM";

  static final String PACKAGE_NAME_PATTERN = "^[a-zA-Z0-9@\\/][a-zA-Z0-9@\\/\\.\\-_]*$";
  static final String PACKAGE_VERSION_PATTERN = "^[0-9]+\\.[0-9]+[0-9+a-zA-Z\\.\\-]+$";
  private final FhirContext ctx;
  private final IParser jsonParser;

  private final String canonical;
  private final String packageVersion;
  private final String packageName;

  private final String packageTitle;
  private final String packageDescription;
  private final String packageAuthor;
  private final Date packageDate;
  private final Path templateDirectory;

  @Builder
  private PackageGeneration(
      String packageName,
      String packageVersion,
      String canonical,
      String packageTitle,
      String packageDescription,
      String packageAuthor,
      Date packageDate,
      Path templateDirectory)
      throws PackageGenerationException {

    if (!packageVersion.matches(PACKAGE_VERSION_PATTERN)) {
      throw new PackageGenerationException(
          String.format(
              "Package version does not match the required pattern for npm package versions %s",
              PACKAGE_VERSION_PATTERN));
    }
    if (!packageName.matches(PACKAGE_NAME_PATTERN)) {
      throw new PackageGenerationException(
          String.format(
              "Package name does not match the required pattern for npm package names %s",
              PACKAGE_NAME_PATTERN));
    }

    this.packageName = packageName;
    this.packageVersion = packageVersion;
    this.canonical = canonical;
    this.packageTitle = packageTitle;
    this.packageDescription = packageDescription;
    this.packageAuthor = packageAuthor;
    this.packageDate = packageDate;
    this.templateDirectory = templateDirectory;

    this.ctx = FhirContext.forR4Cached();
    this.jsonParser = ctx.newJsonParser().setPrettyPrint(true);
  }


  public void generatePackage(List<MetadataResource> resourceList, Path outputDirectory)
      throws PackageGenerationException {

    Path fhirPackageFile = null;

    try {
      // FHIR Package erzeugen
      fhirPackageFile = createFhirPackage(resourceList);

      // FHIR Package in das Ausgabeverzeichnis kopieren
      copyFhirPackageToOutputDirectory(fhirPackageFile, outputDirectory);

    } catch (Exception e) {
      e.printStackTrace();
    } finally {

      // Löschen der temporären Dateien
      try {
        if (fhirPackageFile != null) {
          log.debug("Deleting directory: " + fhirPackageFile.getParent().toAbsolutePath());
          FileHelper.deleteFiles(fhirPackageFile.getParent());
        }
      } catch (Exception e) {
        log.warn("Error while deleting temp files: " + e.getMessage());
      }
    }
  }

  private Path createFhirPackage(List<MetadataResource> parsedResources) {

    // Metadaten für das Package Manifests (package.json)
    NpmPackage manifest = new NpmPackage();
    manifest.setCanonical(canonical);
    manifest.setVersion(packageVersion);
    manifest.setName(packageName);
    manifest.setTitle(packageTitle);
    manifest.setDescription(packageDescription);
    manifest.setDate(
        packageDate != null ? generatePackageDate(packageDate) : generatePackageDate(new Date()));
    manifest.setAuthor(StringUtils.isNoneEmpty(packageAuthor) ? packageAuthor : PACKAGE_AUTHOR);
    manifest.setFhirVersions(List.of("4.0.1"));
    manifest.setDependencies(Map.of("hl7.fhir.r4.core", "4.0.1"));


    String packageName = manifest.getName();

    String packageNameAndVersion = packageName + "-" + manifest.getVersion();
    log.info("Creating FHIR Package {}", packageNameAndVersion);

    Path tempWorkingDir = null;
    Path packageDir = null;
    try {
      tempWorkingDir = Files.createTempDirectory(packageNameAndVersion + "-");
      packageDir = tempWorkingDir.toAbsolutePath().resolve(FhirPackageConstants.PACKAGE_DIR_NAME);
      Files.createDirectory(packageDir);
    } catch (IOException e) {
      throw new PackageGenerationException(
          "Error while creating temporary directories: " + e.getMessage(), e);
    }

    // Erstellen der Manifest-Datei (package.json)
    createPackageManifest(packageDir, manifest);
    // if a template directory has been passed
    if (templateDirectory != null) {
      var packageJsonPath = packageDir.resolve(FhirPackageConstants.PACKAGE_FILE_NAME);
      PackageJsonTemplateProcessor processor =
          PackageJsonTemplateProcessor.builder()
              .templateDirectory(templateDirectory)
              .packageJsonPath(packageJsonPath)
              .build();
      processor.process();
    }

    // Erstellen der Index-Datei (.index.json) und kopieren der indizierten Ressourcen
    generatePackageContentAndIndexFromResources(packageDir, parsedResources);

    // Erstellen des FHIR Packages (.tgz)
    Path fhirPackageFile = null;
    try {
      var packageAsTarFile = Files.createTempFile(tempWorkingDir, "package", ".tar");
      fhirPackageFile = tempWorkingDir.resolve(packageNameAndVersion + ".tgz");

      try {
        log.debug("Compressing tar archive.");
        packageAsTarFile =
            FhirPackageHelper.createTarArchive(
                packageAsTarFile.getFileName().toString(),
                packageAsTarFile.getParent(),
                packageDir);

        FileHelper.requireDirectory(packageAsTarFile.getParent());
        log.debug("Creating package file {}", fhirPackageFile);
        FhirPackageHelper.compress(packageAsTarFile, fhirPackageFile);
      } finally {
        // delete temporary file
        Files.deleteIfExists(packageAsTarFile);
      }
    } catch (Exception e) {
      throw new PackageGenerationException(
          "Error while creating package file (.tgz): " + e.getMessage(), e);
    }

    return fhirPackageFile;
  }

  public static Path createPackageManifest(Path outputDirectory, NpmPackage packageManifest)
      throws PackageGenerationException {

    try {
      Path packageManifestFile = writeManifestFile(outputDirectory, packageManifest);
      // return temporary package manifest file
      return packageManifestFile;

    } catch (Exception e) {
      throw new PackageGenerationException(
          "Error while creating package manifest file: " + e.getMessage(), e);
    }
  }

  public static Path writeManifestFile(Path outputDirectory, NpmPackage packageManifest)
      throws IOException {

    // create temporary package manifest file from object
    log.debug("Writing package manifest to directory: {}", outputDirectory.toAbsolutePath());
    Path packageManifestFile = NpmPackage.write(outputDirectory, packageManifest);
    return packageManifestFile;
  }

  private Path generatePackageContentAndIndexFromResources(
      Path outputDirectory, List<MetadataResource> parsedResources)
      throws PackageGenerationException {

    // The package index lists all resources contained within the FHIR package
    PackageIndex packageIndex = new PackageIndex();

    // Iterate over all metadata resources (e.g. CodeSystem, ValueSet, ConceptMap, ...)
    for (MetadataResource currentResource : parsedResources) {

      try {
        // Wir benötigen für jede Ressource einen 'entry' im package index
        PackageIndexFile packageFile = new PackageIndexFile();

        // Durchsetzen der Namenskonvention für die Dateinamen: Resource-Typ + "-" + Resource-id +
        // ".json"
        String fileName = currentResource.fhirType() + "-" + currentResource.getIdPart() + ".json";
        packageFile.setFilename(fileName);
        packageFile.setResourceType(currentResource.fhirType());
        packageFile.setId(currentResource.getIdElement().getIdPart());
        packageFile.setUrl(currentResource.getUrl());
        packageFile.setVersion(currentResource.getVersion());

        // lets add this file entry to the package index
        packageIndex.addFileToIndex(packageFile);

        // serialize FHIR resource to package directory
        // remember that the spac asks for JSON files
        Path destinationFileName = outputDirectory.resolve(fileName);
        writeResource(currentResource, destinationFileName);

      } catch (Exception e) {
        throw new PackageGenerationException(
            "Error while creating package index object and/or serializing FHIR resource files: "
                + e.getMessage(),
            e);
      }
    }

    // serialize package index to file
    try {
      ObjectMapper mapper = new ObjectMapper();
      Path packageIndexFile = outputDirectory.resolve(PACKAGE_INDEX_FILENAME);
      log.debug("Writing package index file to: " + packageIndexFile.toAbsolutePath());
      mapper.writerWithDefaultPrettyPrinter().writeValue(packageIndexFile.toFile(), packageIndex);

      return packageIndexFile;

    } catch (Exception e) {
      throw new PackageGenerationException(
          "Error while serializing package index file: " + e.getMessage(), e);
    }
  }

  /**
   * Writes a FHIR resource to a file.
   *
   * @param resource the FHIR resource to write
   * @param path the path to the file
   * @throws IOException if an error occurs while writing the file
   */
  private void writeResource(IBaseResource resource, Path path) throws IOException {
    String notificationString = jsonParser.encodeResourceToString(resource);
    log.debug("Writing FHIR resource data to {}", path);
    Files.writeString(path, notificationString, StandardCharsets.UTF_8);
  }

  /**
   * Copies the FHIR package to the output directory.
   *
   * @param fhirPackage the FHIR package to copy
   * @param outputDirectory the output directory
   * @throws PackageGenerationException if an error occurs while copying the FHIR package
   */
  private void copyFhirPackageToOutputDirectory(Path fhirPackage, Path outputDirectory)
      throws PackageGenerationException {

    // create destination directory, if it not exists already
    if (!Files.isDirectory(outputDirectory, LinkOption.NOFOLLOW_LINKS)) {
      try {
        Files.createDirectories(outputDirectory);
      } catch (IOException e) {
        throw new PackageGenerationException("Error while creating package output directory.", e);
      }
    }

    // copy FHIR package to output location
    try {
      Path sourceFile = fhirPackage.toAbsolutePath();
      Path destinationFile = outputDirectory.toAbsolutePath().resolve(fhirPackage.getFileName());
      Files.copy(sourceFile, destinationFile, StandardCopyOption.REPLACE_EXISTING);
    } catch (IOException e) {
      throw new PackageGenerationException(
          "Error while copying FHIR package file to output directory.", e);
    }
  }

  private static String generatePackageDate(Date date) {
    String format = "yyyyMMddHHmmss";
    SimpleDateFormat sdf = new SimpleDateFormat(format);
    return sdf.format(date);
  }

}
