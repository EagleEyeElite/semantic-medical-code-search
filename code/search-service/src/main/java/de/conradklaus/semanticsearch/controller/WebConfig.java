package de.conradklaus.semanticsearch.controller;

import de.conradklaus.semanticsearch.SsbConfiguration;
import org.springframework.context.annotation.Configuration;
import org.springframework.web.servlet.config.annotation.CorsRegistry;
import org.springframework.web.servlet.config.annotation.WebMvcConfigurer;

@Configuration
public class WebConfig implements WebMvcConfigurer {

  private final SsbConfiguration properties;

  public WebConfig(SsbConfiguration properties) {
    this.properties = properties;
  }

  /**
   * The allowed origins come from configuration instead of being a hardcoded wildcard, so a
   * deployment that knows its callers can narrow them without a code change. Methods stay open
   * because the API only serves GET and POST anyway.
   */
  @Override
  public void addCorsMappings(CorsRegistry registry) {
    String[] origins = properties.getCorsAllowedOrigins().split("\\s*,\\s*");
    registry.addMapping("/**").allowedOrigins(origins).allowedMethods("*").allowedHeaders("*");
  }
}
