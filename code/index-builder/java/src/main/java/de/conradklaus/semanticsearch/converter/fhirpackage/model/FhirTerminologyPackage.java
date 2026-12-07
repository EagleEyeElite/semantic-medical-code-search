package de.conradklaus.semanticsearch.converter.fhirpackage.model;

import de.conradklaus.semanticsearch.converter.fhirpackage.model.packageindex.PackageIndex;
import de.conradklaus.semanticsearch.converter.fhirpackage.model.packagemanifest.PackageManifest;
import lombok.Getter;
import lombok.Setter;
import org.hl7.fhir.r4.model.CodeSystem;
import org.hl7.fhir.r4.model.ConceptMap;
import org.hl7.fhir.r4.model.ValueSet;

import java.util.ArrayList;
import java.util.List;

@Getter
@Setter
public class FhirTerminologyPackage {
    private PackageManifest manifest;
    private PackageIndex index;
    private List<CodeSystem> codeSystemList = new ArrayList<>();
    private List<ValueSet> valueSetList = new ArrayList<>();
    private List<ConceptMap> conceptMapList = new ArrayList<>();

}
