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
   * Sofern die Resource keine 'id' hat, wird eine generiert und gesetzt.
   *
   * @param resource Resource, für welche die 'id' generiert werden soll
   * @param packageManifest PackageManifest, welches das Paket beschreibt, aus dem die Resource
   *     ursprünglich stammt
   */
  public static void addIdToResourceIfNotPresent(
      IBaseResource resource, PackageManifest packageManifest) {

    if (resource instanceof MetadataResource metadataResource && (!metadataResource.hasId())) {
      log.debug("Resource does not have an id {}", metadataResource.getUrl());
      // Any combination of upper- or lower-case ASCII letters ('A'..'Z', and 'a'..'z', numerals
      // ('0'..'9'), '-' and '.', with a length limit of 64 characters. (This might be an integer,
      // an un-prefixed OID, UUID or any other identifier pattern that meets these constraints.)
      //	xs:string 	JSON string
      //	Regex: [A-Za-z0-9\-\.]{1,64}
      String generatedId =
          generateId(
              metadataResource.getUrl(),
              metadataResource.getVersion(),
              packageManifest.getName(),
              packageManifest.getVersion());

      // Generierte Id setzen
      metadataResource.setId(generatedId);
      log.debug("Generated id for {} : {}", metadataResource.getUrl(), generatedId);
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
