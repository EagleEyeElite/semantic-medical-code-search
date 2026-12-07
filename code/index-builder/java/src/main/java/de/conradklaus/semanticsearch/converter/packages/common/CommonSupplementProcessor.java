package de.conradklaus.semanticsearch.converter.packages.common;

import java.util.*;
import lombok.extern.slf4j.Slf4j;
import org.hl7.fhir.r4.model.CodeSystem;

@Slf4j
public class CommonSupplementProcessor {

  public static void process(List<CodeSystem> codeSystemList) {
    Map<String, CodeSystem> baseCodeSystemMap = new HashMap<>();
    Map<String, CodeSystem> supplementCodeSystemMap = new HashMap<>();

    log.info("Integrationg Supplements into Base CodeSystems");

    // Base-CodeSystem-Objekte nach URL und Version gruppieren
    codeSystemList.stream()
        .filter(cs -> cs.getContent() == CodeSystem.CodeSystemContentMode.COMPLETE)
        .forEach(
            cs -> {
              String key = cs.getUrl() + "|" + cs.getVersion();
              baseCodeSystemMap.putIfAbsent(key, cs);
            });

    // Supplements-CodeSystem-Objekte nach Supplements gruppieren
    codeSystemList.stream()
        .filter(cs -> cs.getContent() == CodeSystem.CodeSystemContentMode.SUPPLEMENT)
        .forEach(
            cs -> {
              String key = cs.getSupplements();
              supplementCodeSystemMap.putIfAbsent(key, cs);
            });

    // Iterieren über die Base-CodeSystem-Objekte
    for (Map.Entry<String, CodeSystem> entry : baseCodeSystemMap.entrySet()) {
      String baseKey = entry.getKey();
      if (supplementCodeSystemMap.containsKey(baseKey)) {
        log.info("Base CodeSystem: {} has Supplement. Start joining information.", baseKey);
        CodeSystem baseCs = entry.getValue();
        CodeSystem supplementCs = supplementCodeSystemMap.get(baseKey);

        // Map zum Nachschlagen von ConceptDefinitions erzeugen
        Map<String, CodeSystem.ConceptDefinitionComponent> supplementConceptMap = new HashMap<>();
        supplementCs
            .getConcept()
            .forEach(
                concept -> {
                  String code = concept.getCode();
                  supplementConceptMap.putIfAbsent(code, concept);
                });

        baseCs
            .getConcept()
            .forEach(
                concept -> {
                  String code = concept.getCode();
                  if (supplementConceptMap.containsKey(code)) {
                    // alle Supplement Designations zum Basis-Konzept hinzufügen
                    supplementConceptMap
                        .get(code)
                        .getDesignation()
                        .forEach(designation -> concept.addDesignation(designation));
                    // alle Properties des Supplements zum Basis-Konzept hinzufügen
                    supplementConceptMap
                        .get(code)
                        .getProperty()
                        .forEach(property -> concept.addProperty(property));
                  }
                });
      }
    }
  }
}
