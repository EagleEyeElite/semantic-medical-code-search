package de.conradklaus.semanticsearch.converter.packages.common;

import static de.conradklaus.semanticsearch.converter.packages.common.CommonCodeSystemConstants.EMBEDDING_CS_NAME_URL;
import static de.conradklaus.semanticsearch.converter.packages.common.CommonCodeSystemConstants.EMBEDDING_CS_TITLE_URL;

import java.util.*;
import lombok.extern.slf4j.Slf4j;
import org.hl7.fhir.r4.model.CodeSystem;
import org.hl7.fhir.r4.model.StringType;

@Slf4j
public class AnyMetadataEnricher {

  public static final String ICD10GM = "http://fhir.de/CodeSystem/bfarm/icd-10-gm";

  public AnyMetadataEnricher() {}

  public void enrich(List<CodeSystem> codeSystemList) {

    // TODO: Wir könnten hier über ein Sprachmodell eine kurze prägnante Beschreibung generieren lassen
    codeSystemList.forEach(
        cs -> {
          cs.addExtension(EMBEDDING_CS_NAME_URL, new StringType(cs.getName()));
          cs.addExtension(EMBEDDING_CS_TITLE_URL, new StringType(cs.getTitle()));
        });
  }
}
