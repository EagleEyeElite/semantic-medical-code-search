package de.conradklaus.semanticsearch.controller;

import java.util.Map;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.RestController;

/** The latest frame the GPU job pushed, for a caller that cannot hold a socket. Never wakes it. */
@RestController
public class GpuStatusController {
  private final GpuStatusHub hub;

  public GpuStatusController(GpuStatusHub hub) {
    this.hub = hub;
  }

  @GetMapping("/api/v1/gpu/latest")
  public ResponseEntity<Map<String, Object>> latest() {
    Map<String, Object> latest = hub.latest();
    return latest == null ? ResponseEntity.noContent().build() : ResponseEntity.ok(latest);
  }
}
