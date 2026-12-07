package de.conradklaus.semanticsearch.converter.packages.common;

import static de.conradklaus.semanticsearch.converter.packages.common.CommonCodeSystemConstants.EMBEDDING_CS_CONCEPT_EMBEDDING_VALUE_URL;

import de.conradklaus.semanticsearch.model.loaddata.ConceptRepresentation;
import java.nio.file.Path;
import java.util.*;
import java.util.stream.Stream;
import lombok.extern.slf4j.Slf4j;
import org.hl7.fhir.r4.model.CodeSystem;
import org.hl7.fhir.r4.model.StringType;

@Slf4j
public class CodeSystemEmbeddingEnricher {

  private final Path embeddingFile;

  public CodeSystemEmbeddingEnricher(Path embeddingFileLocation) {
    embeddingFile = embeddingFileLocation;
  }

  public void enrich(List<CodeSystem> codeSystemList) {

    if (embeddingFile == null || !embeddingFile.toFile().exists()) {
      // The normal case: vectors are written by the embedding stage, straight
      // into the index, and a precomputed file is the exception. Logged at
      // WARN, this put twelve warnings into every build that were not.
      log.info("No precomputed embedding file ({}); the concepts are converted without one", embeddingFile);
      return;
    }

    Map<String, Map<String, CodeSystem.ConceptDefinitionComponent>> conceptMap = new HashMap<>();

    for (CodeSystem cs : codeSystemList) {
      String csUrl = cs.getUrl();
      String csVersion = cs.getVersion();
      String csKey = csUrl + "|" + csVersion;

      conceptMap.put(csKey, new HashMap<>());
      for (CodeSystem.ConceptDefinitionComponent concept : cs.getConcept()) {
        conceptMap.get(csKey).put(concept.getCode(), concept);
      }
    }

    Stream<ConceptRepresentation> conceptStream =
        ConceptRepresentation.parseFileAsStreamSafe(embeddingFile);

    conceptStream.forEach(
        c -> {
          String csKey = c.getResourceUrl() + "|" + c.getResourceVersion();
          CodeSystem.ConceptDefinitionComponent concept =
              conceptMap.get(csKey).get(c.getConceptCode());
          concept.addExtension(
              EMBEDDING_CS_CONCEPT_EMBEDDING_VALUE_URL, new StringType(c.getEmbedding()));
        });
  }
}
