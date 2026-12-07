package de.conradklaus.semanticsearch.converter.fhirpackage;

import ca.uhn.fhir.context.FhirContext;
import ca.uhn.fhir.parser.IParser;
import com.fasterxml.jackson.databind.DeserializationFeature;
import com.fasterxml.jackson.databind.ObjectMapper;
import de.conradklaus.semanticsearch.converter.fhirpackage.model.FhirTerminologyPackage;
import de.conradklaus.semanticsearch.converter.fhirpackage.model.ResourceUserData;
import de.conradklaus.semanticsearch.converter.fhirpackage.model.packageindex.PackageIndex;
import de.conradklaus.semanticsearch.converter.fhirpackage.model.packageindex.PackageIndexFile;
import de.conradklaus.semanticsearch.converter.fhirpackage.model.packagemanifest.PackageManifest;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.*;
import java.util.stream.Collectors;
import java.util.stream.Stream;
import lombok.Getter;
import lombok.extern.slf4j.Slf4j;
import org.apache.commons.collections4.MultiValuedMap;
import org.apache.commons.collections4.multimap.ArrayListValuedHashMap;
import org.hl7.fhir.instance.model.api.IBaseResource;
import org.hl7.fhir.r4.model.*;

@Slf4j
public class FhirTermsResourceLoader {

  public static final String SNOMEDCT = "http://snomed.info/sct";
  public static final String LOINC = "http://loinc.org";

  private static final String PACKAGE_INDEX_FILE = ".index.json";
  private static final String PACKAGE_MANIFEST_FILE = "package.json";
  private static final String PACKAGE_FOLDER = "package";
  private static final String FILE_EXTENSION_JSON = ".json";
  private static final String FILE_EXTENSION_XML = ".xml";
  private static final String FILE_EXTENSION_TGZ = ".tgz";
  private static final String FILE_EXTENSION_TAR_GZ = ".tar.gz";

  private static final List<String> RESOURCE_FILES_TO_PROCESS =
      List.of(CodeSystem.class.getSimpleName(), ValueSet.class.getSimpleName());
  // MultiValuedMap to store all CodeSystems versions
  private final FhirContext fhirContext = FhirContext.forR4();

  private final IParser jsonParser = fhirContext.newJsonParser();
  private final IParser xmlParser = fhirContext.newXmlParser();
  private final List<Path> processedTarBalls = new ArrayList<>();
  private final MultiValuedMap<Path, String> dependencyRetrievalFails =
      new ArrayListValuedHashMap<>();
  private final List<String> resolvedDependencies = new ArrayList<>();
  private final List<String> resourceLoadErrors = new ArrayList<>();
  private final List<Path> tarBallFails = new ArrayList<>();

  private String defaultScope;

  @Getter private final List<FhirTerminologyPackage> fhirPackages = new ArrayList<>();
  @Getter private final Map<String, CodeSystem> codeSystemMap = new HashMap<>();
  @Getter private final Map<String, ValueSet> valueSetMap = new HashMap<>();

  public FhirTermsResourceLoader() {}

  /**
   * Methode zum Laden von Ressourcen in die InMemory-Repräsentation. Ressourcen müssen in Form von
   * Tar-Balls (FHIR-Packages) vorliegen. Die Terminologie-Ressourcen werden in eine einfache
   * HashMap in der FhirTermsInMemoryRepresentation (idToResourceMap) übernommen.
   */
  public void load(Path packageInput, Path packageUnzipLocation) {

    try {

      // Laden von Paketinhalten
      unzipAndLoadPackageContent(packageInput, packageUnzipLocation);

      log.info("############################## PROCESSED TAR BALLS ##############################");
      processedTarBalls.stream().map(Path::getFileName).forEach(path -> log.info(path.toString()));
      log.info("#################################################################################");
      if (!dependencyRetrievalFails.isEmpty()) {
        log.error(
            "############################## FAILED DEPENDENCIES ##############################");
        dependencyRetrievalFails
            .asMap()
            .forEach(
                (key, value) -> {
                  String message = "package: ".concat(key.getFileName().toString()).concat(" --> ");
                  log.error(message);
                  value.forEach(log::error);
                });
        log.error(
            "#################################################################################");
      }

      if (!tarBallFails.isEmpty()) {
        log.error("############################## PROCESSING FAILS ##############################");
        tarBallFails.stream().map(Path::getFileName).forEach(path -> log.error(path.toString()));
        log.error("##############################################################################");
      }

      if (!resourceLoadErrors.isEmpty()) {
        log.error(
            "############################## CODESYSTEM ERRORS ##############################");
        resourceLoadErrors.forEach(log::error);
        log.error(
            "###############################################################################");
      }

    } catch (IOException e) {
      log.error(e.getMessage());
    }
  }

  /**
   * Entpacken und Laden der Inhalte eines FHIR-Pakets
   *
   * @param packageInput Speicherort der FHIR-Pakete
   * @param packageUnzipLocation Speicherort für die Inhalte der entpackten FHIR-Pakete
   * @throws IOException
   */
  private void unzipAndLoadPackageContent(Path packageInput, Path packageUnzipLocation)
      throws IOException {

    // Prüfen ob packageFolder ein Ordner oder eine Datei ist
    if (Files.exists(packageInput) && Files.isDirectory(packageInput)) {
      unzipFromDirectoryAndLoadPackageContent(packageInput, packageUnzipLocation);
    } else if (Files.exists(packageInput) && Files.isRegularFile(packageInput)) {
      unzipFromSingleTgzFileAndLoadPackageContent(packageInput, packageUnzipLocation);
    } else {
      log.error("Invalid package folder: {}", packageInput);
    }
  }

  private void unzipFromDirectoryAndLoadPackageContent(
      Path packageFolder, Path packageUnzipLocation) throws IOException {

    // iterate over all tgz files in the package folder
    try (Stream<Path> paths = Files.list(packageFolder)) {

      // Liste der Paketdateien erstellen
      List<Path> tarFiles =
          paths
              .filter(Files::isRegularFile)
              .filter(
                  path ->
                      path.toString().endsWith(FILE_EXTENSION_TGZ)
                          || path.toString().endsWith(FILE_EXTENSION_TAR_GZ))
              .toList();

      // Wenn alle tarballs bereits verarbeitet wurden, wird die Methode beendet (beendet die
      // rekursive Aufrufstruktur)
      if (tarFiles.size() == processedTarBalls.size()) {
        return;
      }

      // Über alle Tarballs iterieren
      for (Path tarFile : tarFiles) {
        try {

          // Bei bereits verarbeiteten Tarballs wird der Vorgang übersprungen
          if (processedTarBalls.contains(tarFile)) {
            continue;
          }

          unzipFromSingleTgzFileAndLoadPackageContent(tarFile, packageUnzipLocation);

        } catch (IOException | IllegalArgumentException e) {
          // Fehler beim Entpacken oder Laden der Dateien werden "protokolliert"
          tarBallFails.add(tarFile);
        }
        // Hinzufügen des verarbeiteten Tarballs zur Liste
        //        processedTarBalls.add(tarFile);
      }
      // Rekursiver Methodenaufruf, um auch die heruntergeladenen Abhängigkeiten verarbeiten zu
      // können.
      unzipAndLoadPackageContent(packageFolder, packageUnzipLocation);
    }
  }

  private void unzipFromSingleTgzFileAndLoadPackageContent(Path tarFile, Path packageUnzipLocation)
      throws IOException {

    // ObjectMapper erstellen und so konfigurieren, dass er bei der Verarbeitung unbekannter
    // Eigenschaften/Elemente abbricht
    ObjectMapper mapper =
        new ObjectMapper().configure(DeserializationFeature.FAIL_ON_UNKNOWN_PROPERTIES, false);

    // Inhalte extrahieren
    log.info("Unzipping FhirTerms Package: {}", tarFile);
    Path tempDir = FileHelper.createTemporaryDirectory();
    Path unzipLocation =
        packageUnzipLocation.resolve(
            tarFile.getFileName().toString().replace(FILE_EXTENSION_TGZ, ""));
    Path decompressed = FhirPackageHelper.decompress(tarFile, tempDir);
    FhirPackageHelper.unTar(decompressed, unzipLocation);
    FileHelper.deleteFiles(tempDir);

    // Hauptablageort für die entpackten Dateien
    Path packageDirectory = unzipLocation.resolve(PACKAGE_FOLDER);

    // Wir erstellen uns eine neue FhirTerminologyPackage Instanz
    FhirTerminologyPackage fhirTerminologyPackage = new FhirTerminologyPackage();

    // Package Manifest Datei (package.json) laden und (falls gewünscht) Abhängigkeiten
    // auflösen
    Path packageManifestFile = packageDirectory.resolve(PACKAGE_MANIFEST_FILE);
    PackageManifest packageManifest = null;
    if (Files.exists(packageManifestFile)) {
      packageManifest = mapper.readValue(packageManifestFile.toFile(), PackageManifest.class);
      fhirTerminologyPackage.setManifest(packageManifest);
    }

    // Package Index Datei laden (.index.json)
    Path packageIndexFile = packageDirectory.resolve(PACKAGE_INDEX_FILE);

    // Sofern es eine Package Index Datei gibt, werden lediglich die Ressourcen geladen, die
    // in der Datei aufgeführt sind. Ansonsten werden alle Ressourcen im Ordner geladen.
    if (Files.exists(packageIndexFile)) {

      // log.info("Loading FhirTerms Package Index: {}", packageIndexFile);
      PackageIndex packageIndex = mapper.readValue(packageIndexFile.toFile(), PackageIndex.class);

      fhirTerminologyPackage.setIndex(packageIndex);

      List<PackageIndexFile> resourceFiles =
          packageIndex.getFiles().stream()
              .filter(file -> RESOURCE_FILES_TO_PROCESS.contains(file.getResourceType()))
              .toList();

      // Alle aufgeführten Ressourcen laden und verarbeiten
      for (PackageIndexFile file : resourceFiles) {
        // log.info("Loading FhirTerms Package File: {}", file.getFilename());
        Path resourceFile = packageDirectory.resolve(file.getFilename());
        if (Files.exists(resourceFile)) {
          parseResourceFile(resourceFile, packageManifest, fhirTerminologyPackage);
        }
      }

    } else {
      // Es existiert keine Paket-Index-Datei, daher werden alle Ressourcen im Ordner geladen
      log.warn("Package Index not found: {}", packageIndexFile);
      log.info("trying to load Resources from folder {}", packageDirectory);
      loadResourcesFromFolder(packageDirectory, packageManifest, fhirTerminologyPackage);
    }

    processedTarBalls.add(tarFile);

    // Hinzufügen des FhirTerminologyPackage zur Liste der Pakete
    fhirPackages.add(fhirTerminologyPackage);

    // Clean up extracted directory
    try {
      FileHelper.deleteFiles(unzipLocation);
      log.info("Cleaned up extracted directory: {}", unzipLocation);
    } catch (Exception e) {
      log.warn("Failed to clean up extracted directory: {}", unzipLocation, e);
    }

  }

  /**
   * Übernehmen der (fehlerfreien) CodeSystem-Ressourcen in die InMemory-Repräsentation nachdem die
   * Voraussetzungen dafür erfüllt sind.
   *
   * @param codeSystem CodeSystem-Ressource
   */
  private void processCodeSystem(CodeSystem codeSystem) {

    // TODO: Umgang mit Supplement CodeSystem Ressourcen klären: Diese müssen ja eigentlich andere
    //  CodeSysteme - sofern vorhanden - ergänzen. Das wird u.U. ein Reihenfolgeproblem beim laden.
    //  Ferner dürfen Supplements nicht mit den üblichen Operationen genutzt werden. Das ist aber an
    //  anderer Stelle zu klären. Die Frage ist, ob Supplements überhaupt auftauchen sollten?! Im
    //  Package ist das sicherlich okay, aber im Server?

    // CodeSystem-Ressourcen, die nicht unseren Qualitätsstandards entsprechen, werden ignoriert
    // TODO: Vielleicht müssen wir an dieser STelle noch strikter sein und den Startvorgang des
    //  Servers abbrechen. Ggf. sollte sich das Verhalten auch konfigurieren lassen
    if (!isHealthyCodeSystem(codeSystem)) return;

    // TODO: Wir brauchen einen generischen Mechanismus, um urls zu claimen, die vom Loader nicht
    //  angezogen werden dürfen oder bei denen die Verarbeitung komplett abbricht.
    // Sofern es sich um SNOMED-CT oder LOINC handelt, ignorieren wir die Ressourcen
    if (codeSystem.getUrl().equals(SNOMEDCT) || codeSystem.getUrl().equals(LOINC)) {
      log.warn(
          "Skip loading CodeSystem with url {} (remember: SNOMED and LOINC are supported by different Terminology Managers)",
          codeSystem.getUrl());
      return;
    }

    // TODO: Wir sollten nochmal überlegen, ob wir aufs erste auch "fragment" verbieten wollen.
    // Sofern das CodeSystem als Content NOT-PRESENT hat, ignorieren wir die Ressource
    if (codeSystem.getContent().equals(CodeSystem.CodeSystemContentMode.NOTPRESENT)) {
      log.warn("CodeSystem {} (Content = NOT-PRESENT) --> skipping", codeSystem.getUrl());
      return;
    }

    // TODO: Weitere Überlegungen bezüglich hierarchischer Strukturen anstellen und überlegen, ob
    //  diese immer als parent und child Properties abgebildet werden sollten. Implikationen
    //  bezüglich der CS-Metadaten (property) beachten, d.h. ggf. Property-Definition ergänzen.

    // Hinzufügen der Ressource zur flachen InMemory-Repräsentation
    if (codeSystemMap.containsKey(codeSystem.getIdPart())) {
      // TODO: Anscheinend wird diese Exception irgendwo gefangen und führt nicht zum Abbruch des
      //  Servers. Das ist nicht gut, da wir hier einen Fehler haben, der nicht ignoriert werden
      throw new RuntimeException(
          "CodeSystem with id "
              + codeSystem.getIdPart()
              + " already exists in InMemoryRepresentation");
    }
    codeSystemMap.put(codeSystem.getIdPart(), codeSystem);

    // TODO: Wir haben noch eine offene Frage bezüglich des Umgangs mit alternativen Canonicals,
    //  die im Identifier-Element als official gepflegt werden. Es hat sich nicht als praktikabel
    //  herausgestellt, diese direkt unter ihrem System zu registrieren.

  }

  /**
   * Übernehmen der (fehlerfreien) ValueSet-Ressourcen in die InMemory-Repräsentation nachdem die
   * Voraussetzungen dafür erfüllt sind.
   *
   * @param valueSet CodeSystem-Ressource
   */
  private void processValueSet(ValueSet valueSet) {

    // TODO: ValueSet-Ressourcen, die nicht unseren Qualitätsstandards entsprechen, werden ignoriert

    // TODO: Wir brauchen einen generischen Mechanismus, um urls zu claimen, die vom Loader nicht
    //  angezogen werden dürfen oder bei denen die Verarbeitung komplett abbricht.

    // TODO: Überlegen, wie wir an dieser Stelle mit Expansions umgehen wollen

    // Hinzufügen der Ressource zur flachen InMemory-Repräsentation
    if (valueSetMap.containsKey(valueSet.getIdPart())) {
      // TODO: Anscheinend wird diese Exception irgendwo gefangen und führt nicht zum Abbruch des
      //  Servers. Das ist nicht gut, da wir hier einen Fehler haben, der nicht ignoriert werden
      throw new RuntimeException(
          "ValueSet with id " + valueSet.getIdPart() + " already exists in InMemoryRepresentation");
    }
    valueSetMap.put(valueSet.getIdPart(), valueSet);
  }

  /**
   * Überprüft, ob die CodeSystem-Ressource unsere Mindestqualitätsanforderungen für die
   * Auslieferung erfüllt
   *
   * @param codeSystem CodeSystem-Ressource die überprüft werden soll
   * @return true, wenn die Ressource die Mindestqualitätsanforderungen erfüllt, ansonsten false
   */
  private boolean isHealthyCodeSystem(CodeSystem codeSystem) {
    // Wir haben ein paar defekte CodeSystem-Ressourcen mit Pipe-Symbolen in der canonical URL.
    // Diese verarbeiten wir erstmal nicht, da sie nur Ärger bereiten.
    if (codeSystem.getUrl().contains("|")) {
      log.warn(
          "Skip loading CodeSystem with url '{}' (We don't allow Pipe-Symbols within an URL)",
          codeSystem.getUrl());
      return false;
    }
    // Wir erwarten, dass geladene CodeSysteme eine URL und eine Version haben
    if (codeSystem.getUrl() == null || codeSystem.getVersion() == null) {
      log.warn(
          "Skip loading CodeSystem with url '{}' and version '{}' (systen and version needed)",
          codeSystem.getUrl(),
          codeSystem.getVersion());
      return false;
    }

    // Anscheinend gab es keine schwerwiegenden Problem
    return true;
  }

  /**
   * @param file Zu verarbeitende Ressourcen-Datei
   * @param packageManifest Paket Manifest - Repräsentation der package.json Datei (Angaben werden
   *     z.T. in das meta-Element übernommen)
   * @param fhirTerminologyPackage
   */
  private void parseResourceFile(
      Path file, PackageManifest packageManifest, FhirTerminologyPackage fhirTerminologyPackage) {

    // Manifest-Dateien werden ignoriert
    if (file.getFileName().toString().equals(PACKAGE_MANIFEST_FILE)) {
      return;
    }

    try {
      // Selektieren des passenden Parsers anhand der Dateiendung
      IParser parser = jsonParser;
      if (file.getFileName().toString().endsWith(FILE_EXTENSION_XML)) {
        parser = xmlParser;
      }

      // Ressource parsen
      IBaseResource resource = parser.parseResource(Files.readString(file));

      // Hinzufügen des Package-Namens und der Version als Source (für spätere Suche)
      if (packageManifest != null) {

        // Nur für die bfarm-Terminologien können wir die Annahme treffen, dass sie aus der
        // offiziellen NPM-Registry stammen. Entsprechend kennen wir damit die ursprüngliche
        // "Source".
        // Alle anderen Ressourcen bekommen keine source Information gesetzt. Zusätzlich wird bei
        // nicht vom BfArM stammenden Ressourcen, die id entfernt und neu gesetzt.
        if (packageManifest.getName().startsWith("bfarm.terminologien.")) {

          Meta metadata = (Meta) resource.getMeta();
          metadata.setSource(
              "https://terminologien.bfarm.de/packages/"
                  .concat(packageManifest.getName())
                  .concat("/")
                  .concat(packageManifest.getVersion()));
        }

        resource.setUserData(ResourceUserData.USERDATA_PACKAGENAME, packageManifest.getName());
        resource.setUserData(
            ResourceUserData.USERDATA_PACKAGEVERSION, packageManifest.getVersion());
      }

      // TODO: vernünftigen Umgang mit Scoping überlegen. Das ist erstmal nur eine fürchterlich
      //  schlechte Variante
      Set<String> scopeSet = new HashSet<>();
      String packageScope = packageManifest.getName() + "-" + packageManifest.getVersion();
      scopeSet.add(packageScope);
      resource.setUserData(ResourceUserData.USERDATA_SCOPE_SET, scopeSet);

      // Neugenerierung des 'id'-Elementes - Wir generieren für jede Ressource eine neue name based
      // UUID, um sicherzustellen, dass wir jede geladene Ressource eindeutig identifizieren
      // können. Somit haben auch CodeSysteme mit gleicher url und gleicher version grundsetzlich
      // verschiedene UUIDs, wenn sie aus verschiedenen Paketen stammen. Dies ist zum Beispiel im
      // Kontext von ICD-10-GM notwendig, wenn eine Corrigenda erscheint.
      LoaderHelper.generateNewId(resource, packageManifest);

      // Setzen eines Zeitstempels - Dieser entspricht prinzipiell dem Zeitpunkt, an dem die
      // Ressource geladen wurde
      resource.getMeta().setLastUpdated(new Date());

      // Verarbeitung der Ressource und Übernahme in die InMemory-Repräsentation (idToResourceMap)
      if (resource instanceof CodeSystem codeSystem) {
        processCodeSystem(codeSystem);
        if (fhirTerminologyPackage != null)
          fhirTerminologyPackage.getCodeSystemList().add(codeSystem);
      } else if (resource instanceof ValueSet valueSet) {
        processValueSet(valueSet);
        if (fhirTerminologyPackage != null) fhirTerminologyPackage.getValueSetList().add(valueSet);
      } else if (resource instanceof ConceptMap conceptMap) {
        log.warn("Resource Type {} not supported", resource.getClass().getSimpleName());
        // TODO: implement ConceptMap
      }
    } catch (Exception e) {
      log.error("failed to parse resource from file {} - {} ", file, e.getMessage());
      resourceLoadErrors.add(file.getFileName().toString());
    }
  }

  private void loadResourcesFromFolder(
      Path inputFolder,
      PackageManifest packageManifest,
      FhirTerminologyPackage fhirTerminologyPackage) {
    try (Stream<Path> stream = Files.walk(inputFolder)) {
      var allJsonAndXmlFiles =
          stream
              .filter(
                  file ->
                      !Files.isDirectory(file)
                          && (file.getFileName().toString().endsWith(FILE_EXTENSION_JSON)
                              || file.getFileName().toString().endsWith(FILE_EXTENSION_XML)))
              .collect(Collectors.toSet());

      for (var resourceFile : allJsonAndXmlFiles) {
        parseResourceFile(resourceFile, packageManifest, fhirTerminologyPackage);
      }

    } catch (Exception e) {
      log.error("failed to walk directory {} ", inputFolder);
    }
  }
}
