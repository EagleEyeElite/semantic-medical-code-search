package de.conradklaus.semanticsearch;

import io.github.cdimascio.dotenv.Dotenv;
import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;
import org.springframework.scheduling.annotation.EnableScheduling;

@SpringBootApplication
// NOTE for whoever adds the first @Scheduled method here: the import below has
// been present for a long time and the annotation was not, so anything
// scheduled would have compiled, wired, and silently never run. Enable it
// deliberately when something needs it.
//
// Nothing does yet. The core-lib check that might have wanted a timer is
// enforced per request instead — see EmbedAndRerankClient#embedBatch — because
// polling a SLURM-backed GPU service on a timer stops its idle timeout from
// ever firing.
public class SemanticSearchBackend {

    // Startpunkt der Anwendung
    public static void main(String[] args) {
        // Load .env file and set environment variables
        Dotenv dotenv = Dotenv.configure()
                .ignoreIfMissing()
                .load();

        // Set system properties from .env
        dotenv.entries().forEach(entry ->
                System.setProperty(entry.getKey(), entry.getValue())
        );

        SpringApplication.run(SemanticSearchBackend.class, args);
    }
}
