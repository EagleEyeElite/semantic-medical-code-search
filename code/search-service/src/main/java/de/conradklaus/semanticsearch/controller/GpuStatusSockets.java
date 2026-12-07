package de.conradklaus.semanticsearch.controller;

import java.net.URI;
import java.util.Arrays;
import lombok.extern.slf4j.Slf4j;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.context.annotation.Configuration;
import org.springframework.web.socket.CloseStatus;
import org.springframework.web.socket.TextMessage;
import org.springframework.web.socket.WebSocketSession;
import org.springframework.web.socket.config.annotation.EnableWebSocket;
import org.springframework.web.socket.config.annotation.WebSocketConfigurer;
import org.springframework.web.socket.config.annotation.WebSocketHandlerRegistry;
import org.springframework.web.socket.handler.TextWebSocketHandler;

/**
 * Two WebSocket endpoints around {@link GpuStatusHub}.
 *
 * <ul>
 *   <li>{@code /ws/gpu/push?token=...} -- the producer. The GPU job sends frames; nothing is sent
 *       back. Closed at once without the configured token: a status anyone could push is a status
 *       nobody can trust.
 *   <li>{@code /ws/gpu} -- consumers. Every frame the job pushes, and the latest one on connect.
 * </ul>
 */
@Slf4j
@Configuration
@EnableWebSocket
public class GpuStatusSockets implements WebSocketConfigurer {
  private final GpuStatusHub hub;
  private final String pushToken;
  private final String[] allowedOrigins;

  public GpuStatusSockets(
      GpuStatusHub hub,
      @Value("${ssb.gpu-push-token:}") String pushToken,
      @Value("${ssb.cors-allowed-origins:*}") String allowedOrigins) {
    this.hub = hub;
    this.pushToken = pushToken == null ? "" : pushToken.trim();
    this.allowedOrigins =
        Arrays.stream(allowedOrigins.split(",")).map(String::trim).toArray(String[]::new);
  }

  @Override
  public void registerWebSocketHandlers(WebSocketHandlerRegistry registry) {
    registry.addHandler(new ProducerHandler(), "/ws/gpu/push").setAllowedOrigins(allowedOrigins);
    registry.addHandler(new ConsumerHandler(), "/ws/gpu").setAllowedOrigins(allowedOrigins);
  }

  /** Whether a producer's token is the configured one (never true when none is configured). */
  boolean accepts(URI uri) {
    if (pushToken.isEmpty() || uri == null) return false;
    String query = uri.getQuery();
    if (query == null) return false;
    for (String pair : query.split("&")) {
      int eq = pair.indexOf('=');
      if (eq > 0 && pair.substring(0, eq).equals("token")) {
        return pushToken.equals(pair.substring(eq + 1));
      }
    }
    return false;
  }

  class ProducerHandler extends TextWebSocketHandler {
    @Override
    public void afterConnectionEstablished(WebSocketSession session) throws Exception {
      if (!accepts(session.getUri())) {
        log.warn("GPU status push refused: no or wrong token");
        session.close(CloseStatus.POLICY_VIOLATION);
        return;
      }
      log.info("GPU job pushing status from {}", session.getRemoteAddress());
      hub.producerConnected(session);
    }

    @Override
    public void afterConnectionClosed(WebSocketSession session, CloseStatus status) {
      hub.producerClosed(session);
    }

    @Override
    protected void handleTextMessage(WebSocketSession session, TextMessage message) {
      if (accepts(session.getUri())) hub.publish(message.getPayload());
    }
  }

  class ConsumerHandler extends TextWebSocketHandler {
    @Override
    public void afterConnectionEstablished(WebSocketSession session) {
      hub.addConsumer(session);
    }

    @Override
    public void afterConnectionClosed(WebSocketSession session, CloseStatus status) {
      hub.removeConsumer(session);
    }
  }
}
