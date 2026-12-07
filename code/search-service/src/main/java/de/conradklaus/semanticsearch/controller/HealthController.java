package de.conradklaus.semanticsearch.controller;

import java.util.Map;
import org.springframework.http.MediaType;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.RestController;

/**
 * Liveness/readiness endpoint for the OpenShift probes. The path comes
 * from ssb.health-path (/api/health), which until now was only a config
 * value nothing implemented. Reaching this handler means Tomcat is up
 * and the application context (including the Lucene index opening and
 * the embedding fingerprint check) finished startup.
 */
@RestController
public class HealthController {

  @GetMapping(value = "${ssb.health-path}", produces = MediaType.APPLICATION_JSON_VALUE)
  public Map<String, String> health() {
    return Map.of("status", "ok");
  }
}
