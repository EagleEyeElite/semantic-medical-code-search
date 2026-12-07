package de.conradklaus.semanticsearch.clients.tx;

import ca.uhn.fhir.context.FhirContext;
import ca.uhn.fhir.rest.client.apache.ApacheRestfulClientFactory;
import ca.uhn.fhir.rest.client.api.IGenericClient;
import ca.uhn.fhir.rest.gclient.StringClientParam;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import lombok.extern.slf4j.Slf4j;
import org.hl7.fhir.r4.model.*;

/**
 * A HAPI client for the external FHIR terminology server (TERMzilla): {@code $find-matches},
 * {@code $lookup}, {@code _content} search.
 *
 * <p>TODO: unreferenced — safe to delete. Nothing in this service constructs it; the whole class
 * is reachable only from its own methods. It is the last query-time dependency search-service has
 * on an external terminology server, and that server is not part of this deployment (it lives in
 * another team's namespace, and only calls US, for $semantic-search). The one operation this
 * project still consumes from it is {@code ValueSet/$expand}, and that happens in
 * lucene-index-builder's snapshot publishing step at snapshot-minting time, not here.
 *
 * <p>Kept for now by request; delete when someone confirms no downstream branch depends on it.
 */
@Slf4j
public class FhirTerminologyTool {

  private final FhirContext ctx = FhirContext.forR4();
  private final IGenericClient client;

  public FhirTerminologyTool(String fhirBaseUrl) {

    ApacheRestfulClientFactory factory = (ApacheRestfulClientFactory) ctx.getRestfulClientFactory();
    factory.setSocketTimeout(120000);
    factory.setConnectTimeout(120000);
    factory.setConnectionRequestTimeout(120000);
    client = ctx.newRestfulGenericClient(fhirBaseUrl);
    // client.registerInterceptor(new LoggingInterceptor(true));
  }

  public List<Coding> searchConcepts(String keyword) {

    List<Coding> codingList = new ArrayList<>();

    Bundle results =
        client
            .search()
            .forResource(CodeSystem.class)
            .where(new StringClientParam("_content").matches().value(keyword))
            .returnBundle(Bundle.class)
            .execute();

    Set<String> urls = new HashSet<>();

    for (Bundle.BundleEntryComponent entry : results.getEntry()) {
      Resource resource = entry.getResource();
      if (resource instanceof CodeSystem) {
        urls.add(((CodeSystem) resource).getUrl());
      }
    }

    for (String url : urls) {

      Parameters fmParameters = new Parameters();
      fmParameters.addParameter().setName("system").setValue(new UriType(url));
      fmParameters.addParameter().setName("exact").setValue(new BooleanType(false));

      Parameters.ParametersParameterComponent p = fmParameters.addParameter();
      p.setName("property");
      p.addPart().setName("code").setValue(new CodeType("display"));
      p.addPart().setName("value").setValue(new StringType(keyword));

      Parameters response =
          client
              .operation()
              .onType(CodeSystem.class)
              .named("$find-matches")
              .withParameters(fmParameters)
              .execute();

      for (Parameters.ParametersParameterComponent parameter : response.getParameter()) {
        if (parameter.getName().equals("match")) {
          Coding coding = (Coding) parameter.getPart().get(0).getValue();
          codingList.add(coding);
        }
      }
    }

    return codingList;
  }

  public List<CodeSystem> getCodeSystemList(String codeSystemUrl) {
    // Anfrage gegen Terminologie Server vorbereiten und stellen
    Bundle bundle =
        client
            .search()
            .forResource(CodeSystem.class)
            .where(new StringClientParam("url").matches().value(codeSystemUrl))
            .returnBundle(Bundle.class)
            .execute();

    if (bundle.getEntry().isEmpty()) {
      log.warn("No CodeSystem found for URL: {} and version: {}", codeSystemUrl);
      return List.of();
    } else {
      log.info("Found {} CodeSystems for URL: {}", bundle.getEntry().size(), codeSystemUrl);

      // Return all CodeSystems found
      List<CodeSystem> codeSystems = new ArrayList<>();
      for (Bundle.BundleEntryComponent entry : bundle.getEntry()) {
        Resource resource = entry.getResource();
        if (resource instanceof CodeSystem) {
          codeSystems.add((CodeSystem) resource);
        }
      }

      return codeSystems;
    }
  }

  public CodeSystem getCodeSystem(String codeSystemUrl, String version) {
    // Anfrage gegen Terminologie Server vorbereiten und stellen
    Bundle bundle =
        client
            .search()
            .forResource(CodeSystem.class)
            .where(new StringClientParam("url").matches().value(codeSystemUrl))
            .where(new StringClientParam("version").matches().value(version))
            .returnBundle(Bundle.class)
            .execute();

    if (bundle.getEntry().isEmpty()) {
      log.warn("No CodeSystem found for URL: {} and version: {}", codeSystemUrl, version);
      return null;
    } else {
      log.info(
          "Found {} CodeSystems for URL: {} and version: {}",
          bundle.getEntry().size(),
          codeSystemUrl,
          version);
      // Return first CodeSystem found
      return (CodeSystem) bundle.getEntry().get(0).getResource();
    }
  }

  public List<ValueSet.ValueSetExpansionContainsComponent> expandCodeSystem(
      String codeSystemUrl, String version) {
    // Anfrage gegen Terminologie Server vorbereiten und stellen
    ValueSet.ValueSetComposeComponent compose = new ValueSet.ValueSetComposeComponent();
    compose.addInclude().setSystem(codeSystemUrl).setVersion(version);

    ValueSet valueSet = new ValueSet();
    valueSet.setCompose(compose);

    return expandVs(valueSet, true);
  }

  public List<ValueSet.ValueSetExpansionContainsComponent> expandVs(
      ValueSet valueSet, boolean includeDesignations) {
    ValueSet.ValueSetExpansionContainsComponent expansion =
        new ValueSet.ValueSetExpansionContainsComponent();

    // Anfrage gegen Terminologie Server vorbereiten und stellen
    Parameters parameters = new Parameters();
    parameters.addParameter().setName("valueSet").setResource(valueSet);
    if (includeDesignations)
      parameters.addParameter().setName("includeDesignations").setValue(new BooleanType(true));
    // parameters.addParameter().setName("designations").setValue(new StringType("de-DE"));
    parameters.addParameter().setName("count").setValue(new IntegerType(1000000));
    Parameters params = null;
    try {
      params =
          client
              .operation()
              .onType(ValueSet.class)
              .named("$expand")
              .withParameters(parameters)
              .execute();
    } catch (Exception e) {
      throw new RuntimeException(e);
    }

    ValueSet vs = (ValueSet) params.getParameterFirstRep().getResource();

    return vs.getExpansion().getContains();
  }

  /**
   * Sucht die Elternkonzepte eines Konzeptes in einem bestimmten CodeSystem.
   *
   * @param codeSystemUrl URL des CodeSystems
   * @param version Version des CodeSystems
   * @param code Der Code, dessen Eltern gesucht werden sollen
   * @return Liste der Elternkonzepte als Coding-Objekte
   */
  public List<Coding> lookupParents(String codeSystemUrl, String version, String code) {

    // Anfrage gegen Terminologie Server vorbereiten
    Parameters parameters = new Parameters();
    parameters.addParameter().setName("system").setValue(new UriType(codeSystemUrl));
    parameters.addParameter().setName("version").setValue(new StringType(version));
    parameters.addParameter().setName("code").setValue(new CodeType(code));
    parameters.addParameter().setName("property").setValue(new StringType("parent"));

    try {

      // Request ausführen
      Parameters response =
          client
              .operation()
              .onType(CodeSystem.class)
              .named("$lookup")
              .withParameters(parameters)
              .useHttpGet()
              .execute();

      // Extrahieren der property-Parameter aus der Antwort
      List<Parameters.ParametersParameterComponent> propertyParamList =
          response.getParameters("property");

      // Wenn keine properties-Parameter gefunden wurden, leere Liste zurückgeben
      if (propertyParamList == null || propertyParamList.isEmpty()) return List.of();

      Set<String> parentCodes = new HashSet<>();

      propertyParamList.stream()
          .filter(p -> p.getPartFirstRep().getValue().toString().contentEquals("parent"))
          .forEach(
              p ->
                  p.getPart().stream()
                      .filter(pp -> pp.getName().equals("value"))
                      .forEach(pp -> parentCodes.add(pp.getValue().toString())));

      List<Coding> parentCodings = new ArrayList<>();
      for (String parent : parentCodes) {
        Coding coding = new Coding().setSystem(codeSystemUrl).setVersion(version).setCode(parent);
        parentCodings.add(coding);
      }
      return parentCodings;
    } catch (Exception e) {
      log.warn("Konzept {} nicht gefunden: {}", code, e.getMessage());
      return List.of();
    }
  }

  public String lookupCode(String codeSystemUrl, String version, String code) {
    // Anfrage gegen Terminologie Server vorbereiten und stellen
    Parameters parameters = new Parameters();
    parameters.addParameter().setName("system").setValue(new UriType(codeSystemUrl));
    parameters.addParameter().setName("version").setValue(new StringType(version));
    parameters.addParameter().setName("code").setValue(new CodeType(code));

    try {
      Parameters response =
          client
              .operation()
              .onType(CodeSystem.class)
              .named("$lookup")
              .withParameters(parameters)
              .useHttpGet()
              .execute();
      return response.getParameter("display").getValue().toString();

    } catch (Exception e) {
      log.warn("Konzept nicht gefunden");
      return "Konzept nicht gefunden";
    }
  }
}
