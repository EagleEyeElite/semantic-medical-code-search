package de.conradklaus.semanticsearch.converter.fhirpackage;

import java.util.UUID;

import de.conradklaus.semanticsearch.converter.fhirpackage.model.packagemanifest.PackageManifest;
import lombok.extern.slf4j.Slf4j;
import org.hl7.fhir.instance.model.api.IBaseResource;
import org.hl7.fhir.r4.model.MetadataResource;

@Slf4j
public class LoaderHelper {
  private LoaderHelper() {}

  /**
   * Generiert eine eindeutige ID für ein Resource-Objekt
   *
   * @param url URL der Resource
   * @param version Version der Resource
   * @param packageName Name des Packages, in welchem die Ressource enthalten ist
   * @param packageVersion Version des Packages, in welchem die Ressource enthalten ist
   * @return Eindeutige ID (Name-based UUID)
   */
  private static String generateId(
      String url, String version, String packageName, String packageVersion) {

    if (url != null) {
      // Zusammenstellen der für die Genreierung einer eindeutigen ID notwendigen Informationen
      String composedId = "";
      composedId = version == null ? url : url.concat("-").concat(version);
      composedId = packageName == null ? composedId : composedId.concat("-").concat(packageName);
      composedId =
          packageVersion == null ? composedId : composedId.concat("-").concat(packageVersion);

      // Generieren einer name-based-UUID
      return UUID.nameUUIDFromBytes(composedId.getBytes()).toString();
    } else {
      // Für den Fall, dass wir keine URL haben, generieren wir eine zufällige UUID
      return UUID.randomUUID().toString();
    }
  }

  /**
   * Generiert eine neue 'id' für eine Resource auf Grundlage von Ressourceninformationen (url,
   * version) und Paketinformationen (name, version)
   *
   * @param resource Resource, für welche die 'id' generiert werden soll
   * @param packageManifest PackageManifest, welches das Paket beschreibt, aus dem die Resource
   *     ursprünglich stammt
   */
  public static void generateNewId(IBaseResource resource, PackageManifest packageManifest) {

    if (resource instanceof MetadataResource metadataResource) {
      String generatedId =
          generateId(
              metadataResource.getUrl(),
              metadataResource.getVersion(),
              packageManifest.getName(),
              packageManifest.getVersion());
      metadataResource.setId(generatedId);
      log.debug("Generated id for {}#{} : {}", metadataResource.getUrl(), metadataResource.getVersion(), generatedId);
    }
  }
}
