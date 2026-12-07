package de.conradklaus.semanticsearch.model.rest;

import java.util.List;
import lombok.*;

@Getter
@Setter
@Builder
@ToString
@NoArgsConstructor
@AllArgsConstructor
public class SearchResponse {

  private SearchMode searchMode;
  private List<MatchCandidate> matches;
}
