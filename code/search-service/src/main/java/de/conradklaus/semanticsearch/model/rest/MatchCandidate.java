package de.conradklaus.semanticsearch.model.rest;

import lombok.*;

@Getter
@Setter
@Builder
@ToString
@NoArgsConstructor
@AllArgsConstructor
public class MatchCandidate {

    private float score;
    private String system;
    private String version;
    private String code;
    private String display;
    /** The language of the designation that matched: "de", "en". */
    private String lang;
}
