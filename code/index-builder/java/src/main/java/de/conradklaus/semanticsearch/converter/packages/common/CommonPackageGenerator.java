package de.conradklaus.semanticsearch.converter.packages.common;

import de.conradklaus.semanticsearch.converter.fhirpackage.FhirTermsResourceLoader;
import de.conradklaus.semanticsearch.converter.fhirpackage.PackageGeneration;
import de.conradklaus.semanticsearch.converter.fhirpackage.exception.InvalidConfigurationException;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.List;

import de.conradklaus.semanticsearch.converter.fhirpackage.model.FhirTerminologyPackage;
import org.hl7.fhir.r4.model.MetadataResource;

public class CommonPackageGenerator {

  public static void generate(
      FhirTerminologyPackage fhirTerminologyPackage,
      Path outputDirPath) {

    // Neues Package generieren
    PackageGeneration packageGeneration =
        PackageGeneration.builder()
            .packageName(fhirTerminologyPackage.getManifest().getName())
            .packageVersion(fhirTerminologyPackage.getManifest().getVersion() + "-extended")
            .packageTitle(fhirTerminologyPackage.getManifest().getTitle())
            .packageDescription(fhirTerminologyPackage.getManifest().getDescription())
            .packageAuthor(fhirTerminologyPackage.getManifest().getAuthor())
            .build();

    List<MetadataResource> resources = new ArrayList<>();
    resources.addAll(fhirTerminologyPackage.getCodeSystemList());
    resources.addAll(fhirTerminologyPackage.getValueSetList());
    resources.addAll(fhirTerminologyPackage.getConceptMapList());

    packageGeneration.generatePackage(
            resources,
            outputDirPath);
  }




}
