package de.conradklaus.semanticsearch.clients.embedclient;

import java.util.List;
import lombok.AllArgsConstructor;
import lombok.Getter;
import lombok.Setter;
import lombok.ToString;

@Getter
@Setter
@AllArgsConstructor
@ToString
public class SingleResult {
  private String doc;
  private float score;

  // Standardkonstruktor für Jackson Deserialisierung
  public SingleResult() {}


}
